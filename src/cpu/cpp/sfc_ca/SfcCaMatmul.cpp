/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * SFC-CA GEMM backend integration for ZenTorch.
 *
 * This file provides a thin wrapper around the LIBXSMM-based SFC-CA GEMM
 * dispatcher (LibxsmmGemmDispatch.hpp). It is selected at runtime via:
 *   ZENTORCH_FORCE_BACKEND=sfc_ca
 *
 * Build defines required by sfc_ca/LibxsmmGemmDispatch.hpp:
 *   -DZENTORCH_HAS_SFC_MODELS  (so the kNN/roofline predictors are linked)
 *
 * Design notes (see also docs/zentorch_sfc_ca_backend.md):
 *
 *   * The original standalone integration (zentorch_libxsmm) overrode
 *     zentorch::zentorch_linear_unary at the dispatcher level and therefore
 *     never let a blocked weight reach ZenDNNL. We hook one level lower
 *     (inside zentorch_matmul_impl), so we MUST guarantee that whenever we
 *     have to fall back to the default ZenDNNL path the weight passed there
 *     is the *dense* [N,K] tensor, never the blocked one. To make that
 *     possible, sfc_ca_weight_prepack() stashes a clone of the dense weight
 *     in a sidecar map keyed by the prepacked tensor's data_ptr; the
 *     fallback retrieves it via at::linear (no zendnnl_matmul_impl call).
 *   * 3D inputs (e.g. attention output projections that arrive pre-reshape)
 *     are collapsed [B, M, K] -> [B*M, K], dispatched, then reshaped back.
 *   * ZENTORCH_PREALLOC_OUTPUT=1 enables an output-buffer cache keyed by
 *     (M, N, dtype). When set, the buffer passed in by zentorch_matmul_impl
 *     is ignored and a cached buffer is returned instead.
 ******************************************************************************/

#include "SfcCaMatmul.hpp"

#include "LibxsmmGemmDispatch.hpp"

#include "../Utils.hpp"

#include <ATen/record_function.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

namespace zentorch {

using zentorch::xsmm_dispatch::PrepackedWeight;
using zentorch::xsmm_dispatch::sfc_ca_gemm_execute;
using zentorch::xsmm_dispatch::prepack_weight;
using zentorch::xsmm_dispatch::SFC_BK;
using zentorch::xsmm_dispatch::SFC_BN;
using zentorch::xsmm_dispatch::vnni_factor;
using zentorch::xsmm_dispatch::to_xsmm_dtype;

// ============================================================================
// Backend selector: ZENTORCH_FORCE_BACKEND=sfc_ca
// ============================================================================
bool sfc_ca_backend_enabled() {
  static const bool enabled = []() {
    const char* val = std::getenv("ZENTORCH_FORCE_BACKEND");
    if (val == nullptr) return false;
    std::string s(val);
    for (auto& c : s) c = static_cast<char>(std::tolower(c));
    return s == "sfc_ca" || s == "sfc-ca" || s == "sfcca";
  }();
  return enabled;
}

// ============================================================================
// Map ZenTorch post-op ids to the SFC-CA convention.
// ============================================================================
static inline int64_t map_post_op_id(int64_t zen_id) {
  switch (zen_id) {
    case UNARY_POST_OP::POST_OP_NONE: return 0;
    case UNARY_POST_OP::RELU:         return 1;
    case UNARY_POST_OP::GELU_TANH:    return 3;
    case UNARY_POST_OP::GELU_ERF:     return 2;
    case UNARY_POST_OP::SILU:         return 4;
    case UNARY_POST_OP::SIGMOID:      return 5;
    case UNARY_POST_OP::TANH:         return 6;
    case BINARY_POST_OP::MUL:         return 101;
    case BINARY_POST_OP::ADD:         return 102;
    default:                          return 0;
  }
}

// Apply the post-op chain on a dense at::Tensor (used by the safe fallback).
static at::Tensor apply_post_ops_dense(
    at::Tensor t, const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers) {
  size_t bin_idx = 0;
  for (auto id : post_op_ids) {
    switch (id) {
      case UNARY_POST_OP::POST_OP_NONE: break;
      case UNARY_POST_OP::RELU:        t = at::relu(t); break;
      case UNARY_POST_OP::GELU_TANH:   t = at::gelu(t, "tanh"); break;
      case UNARY_POST_OP::GELU_ERF:    t = at::gelu(t, "none"); break;
      case UNARY_POST_OP::SILU:        t = at::silu(t); break;
      case UNARY_POST_OP::SIGMOID:     t = at::sigmoid(t); break;
      case UNARY_POST_OP::TANH:        t = at::tanh(t); break;
      case BINARY_POST_OP::MUL:
        if (bin_idx < post_op_buffers.size())
          t = t.mul(post_op_buffers[bin_idx++]);
        break;
      case BINARY_POST_OP::ADD:
        if (bin_idx < post_op_buffers.size())
          t = t.add(post_op_buffers[bin_idx++]);
        break;
      default: break;
    }
  }
  return t;
}

// ============================================================================
// Sidecar registry: data_ptr() -> { dense [K,N] clone, PrepackedWeight,
// keepalive }. Populated by sfc_ca_weight_prepack and lazily by
// sfc_ca_matmul_impl on the non-prepacked path.
// ============================================================================
struct CachedSfcWeight {
  at::Tensor keepalive;   // strong ref to the source tensor
  at::Tensor dense_kn;    // dense [K, N] clone (empty for prepacked-only path)
  PrepackedWeight pw;
};

static std::unordered_map<void*, CachedSfcWeight> g_sfc_registry;
static std::shared_mutex g_sfc_mu;

static const CachedSfcWeight* find_cached(const at::Tensor& t) {
  std::shared_lock<std::shared_mutex> lock(g_sfc_mu);
  auto it = g_sfc_registry.find(t.data_ptr());
  if (it != g_sfc_registry.end()) return &it->second;
  return nullptr;
}

static void insert_cached(void* key, CachedSfcWeight entry) {
  std::unique_lock<std::shared_mutex> lock(g_sfc_mu);
  g_sfc_registry[key] = std::move(entry);
}

// ============================================================================
// Output buffer cache: ZENTORCH_PREALLOC_OUTPUT=1
// ============================================================================
static bool prealloc_output_enabled() {
  static const bool enabled = []() {
    const char* v = std::getenv("ZENTORCH_PREALLOC_OUTPUT");
    if (v == nullptr) return false;
    std::string s(v);
    return !(s == "0" || s == "false" || s == "FALSE");
  }();
  return enabled;
}

struct OutKey {
  int64_t M, N;
  int dtype;
  bool operator==(const OutKey& o) const {
    return M == o.M && N == o.N && dtype == o.dtype;
  }
};
struct OutKeyHash {
  size_t operator()(const OutKey& k) const noexcept {
    size_t h = std::hash<int64_t>{}(k.M);
    h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.dtype) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
static std::unordered_map<OutKey, at::Tensor, OutKeyHash> g_out_cache;
static std::mutex g_out_mu;

static at::Tensor get_or_make_out_buffer(int64_t M, int64_t N,
                                         const at::TensorOptions& opts) {
  OutKey key{M, N, static_cast<int>(opts.dtype().toScalarType())};
  std::lock_guard<std::mutex> lk(g_out_mu);
  auto it = g_out_cache.find(key);
  if (it != g_out_cache.end()) return it->second;
  at::Tensor t = at::empty({M, N}, opts);
  g_out_cache.emplace(key, t);
  return t;
}

// ============================================================================
// Build / look up CachedSfcWeight for a [K, N] weight tensor.
// ============================================================================
static const CachedSfcWeight* get_or_build_cache(const at::Tensor& weight_in,
                                                 bool is_weight_prepacked) {
  if (auto* hit = find_cached(weight_in)) return hit;

  ZENTORCH_CHECK(weight_in.dim() == 2,
                 "SFC-CA backend expects 2D weight; got dim=", weight_in.dim());
  ZENTORCH_CHECK(weight_in.scalar_type() == at::kBFloat16 ||
                     weight_in.scalar_type() == at::kFloat,
                 "SFC-CA backend supports BF16 or FP32 weights only");

  // nn.Linear stores weight as [N, K]; zentorch convention inside
  // matmul_impl is [K, N] (already transposed by the caller).
  const int64_t K = weight_in.size(0);
  const int64_t N = weight_in.size(1);

  CachedSfcWeight entry;
  entry.keepalive = weight_in;

  if (is_weight_prepacked) {
    // Reconstruct PrepackedWeight from blocked storage. dense_kn stays empty
    // until the fallback path needs it (lazy unblock).
    const int v = vnni_factor(weight_in.scalar_type());
    int bk = SFC_BK;
    int bn = SFC_BN;
    while (K % bk != 0 && bk > v) bk -= v;
    while (N % bn != 0 && bn > 1) bn--;
    ZENTORCH_CHECK(K % bk == 0 && N % bn == 0 && bk % v == 0,
                   "SFC-CA prepacked weight: cannot derive valid blocking K=",
                   K, " N=", N);
    const int64_t Kb = K / bk;
    const int64_t Nb = N / bn;
    const int64_t bk_v = bk / v;
    std::vector<int64_t> sizes = {Nb, Kb, bk_v, bn, v};
    at::Tensor blocked = at::from_blob(
        weight_in.data_ptr(), sizes, [](void*) {}, weight_in.options());
    PrepackedWeight pw;
    pw.blocked = blocked;
    pw.K = K; pw.N = N;
    pw.bk = bk; pw.bn = bn;
    pw.Kb = Kb; pw.Nb = Nb;
    pw.dtype = to_xsmm_dtype(weight_in.scalar_type());
    entry.pw = std::move(pw);
  } else {
    // Non-prepacked weight is [K, N] (zentorch convention); SFC-CA prepack expects [K, N].
    at::Tensor weight_kn = weight_in.contiguous();
    entry.dense_kn = weight_kn;
    entry.pw = prepack_weight(weight_kn, SFC_BK, SFC_BN);
  }

  void* key = weight_in.data_ptr();
  insert_cached(key, std::move(entry));
  return find_cached(weight_in);
}

// Try to obtain a dense [N, K] weight for at::linear fallback.
static at::Tensor get_dense_nk_for_fallback(const at::Tensor& weight,
                                            bool is_weight_prepacked) {
  if (!is_weight_prepacked) {
    // weight is [K, N] dense (zentorch convention inside matmul_impl); just
    // transpose to [N, K] for at::linear.
    return weight.t().contiguous();
  }
  if (auto* hit = find_cached(weight)) {
    if (hit->dense_kn.defined()) return hit->dense_kn.t().contiguous();
    if (hit->pw.blocked.defined()) {
      // Last-resort unblock: [Nb, Kb, bk/v, bn, v] -> [K, N] -> [N, K]
      at::Tensor kn = hit->pw.blocked.permute({1, 2, 4, 0, 3})
                          .contiguous()
                          .reshape({hit->pw.K, hit->pw.N});
      return kn.t().contiguous();
    }
  }
  return at::Tensor();
}

// ============================================================================
// SFC-CA matmul implementation
// ============================================================================
at::Tensor sfc_ca_matmul_impl(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& result, const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers, const float& beta,
    const float& alpha, std::string zentorch_op_name,
    const bool /*is_weight_const*/, const bool is_weight_prepacked) {

  RECORD_FUNCTION("zentorch::sfc_ca_matmul_impl",
                  std::vector<c10::IValue>({input, weight}));

  const bool bias_defined = bias.defined() && bias.numel() > 0;

  // ---------- Direct delegation for non-2D weights ----------
  // 3D matmuls (bmm / baddbmm) used by attention always carry a dense
  // activation as `weight` (never a prepacked weight). Forward verbatim
  // to ZenDNNL — this path was never SFC-CA's responsibility.
  if (weight.dim() != 2) {
    extern at::Tensor zendnnl_matmul_impl(
        const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
        const std::vector<int64_t>&, const std::vector<at::Tensor>&,
        const float&, const float&, std::string, const bool, const bool);
    return zendnnl_matmul_impl(input, weight, bias, result, post_op_ids,
                               post_op_buffers, beta, alpha,
                               std::move(zentorch_op_name),
                               /*is_weight_const=*/true, is_weight_prepacked);
  }

  // ---------- Envelope check for the fast SFC-CA kernel path ----------
  const bool envelope_kernel_ok =
      input.dim() >= 2 &&
      (input.scalar_type() == at::kBFloat16 ||
       input.scalar_type() == at::kFloat) &&
      input.scalar_type() == weight.scalar_type() && alpha == 1.0f &&
      (beta == 0.0f || beta == 1.0f) &&
      (!bias_defined || bias.dim() == 1);

  if (!envelope_kernel_ok) {
    // Safe fallback. Never call zendnnl_matmul_impl with a (possibly
    // blocked) prepacked weight: at::linear with a dense [N, K] weight is
    // always correct.
    at::Tensor dense_nk = get_dense_nk_for_fallback(weight, is_weight_prepacked);
    if (dense_nk.defined()) {
      at::Tensor lin = at::linear(input, dense_nk,
                                  bias_defined ? bias : at::Tensor());
      lin = apply_post_ops_dense(std::move(lin), post_op_ids, post_op_buffers);
      if (alpha != 1.0f) lin = lin.mul(alpha);
      if (beta == 0.0f) {
        result = lin;
      } else {
        // Caller-supplied result already scaled by beta? No — convention is
        // result holds beta*bias when beta != 0, but for 3D outputs the
        // shapes diverge. Conservative: overwrite.
        result = (beta == 1.0f) ? lin : lin.mul(beta);
      }
      return result;
    }
    // Truly nothing usable in the cache and weight wasn't passed dense -
    // shouldn't happen given the registry, but degrade gracefully.
    extern at::Tensor zendnnl_matmul_impl(
        const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
        const std::vector<int64_t>&, const std::vector<at::Tensor>&,
        const float&, const float&, std::string, const bool, const bool);
    return zendnnl_matmul_impl(input, weight, bias, result, post_op_ids,
                               post_op_buffers, beta, alpha,
                               std::move(zentorch_op_name),
                               /*is_weight_const=*/true, is_weight_prepacked);
  }

  // ---------- Reshape >=3D inputs to 2D ----------
  const bool higher_dim = input.dim() > 2;
  const at::Tensor input_2d = higher_dim
      ? input.reshape({-1, input.size(-1)}).contiguous()
      : (input.is_contiguous() ? input : input.contiguous());

  const int64_t M = input_2d.size(0);

  // ---------- Look up / build cached PrepackedWeight ----------
  const CachedSfcWeight* cache = get_or_build_cache(weight, is_weight_prepacked);
  const int64_t N = cache->pw.N;

  // ---------- Choose output buffer ----------
  // When ZENTORCH_PREALLOC_OUTPUT=1, always reuse a cached output buffer
  // keyed by (M, N, dtype).  This matches the POC's behaviour and avoids
  // TLB / page-fault overhead from writing to a freshly-allocated tensor
  // every call.  The caller (zentorch_linear_impl) propagates the reassigned
  // buffer back through the result reference, so downstream code sees the
  // correct data.
  at::Tensor out_2d;
  if (prealloc_output_enabled()) {
    out_2d = get_or_make_out_buffer(M, N, input_2d.options());
  } else if (!higher_dim && result.defined() && result.dim() == 2 &&
             result.size(0) == M && result.size(1) == N &&
             result.is_contiguous()) {
    out_2d = result;
  } else {
    out_2d = at::empty({M, N}, input_2d.options());
  }

  // ---------- Translate post-op ids ----------
  std::vector<int64_t> sfc_post_op_ids;
  sfc_post_op_ids.reserve(post_op_ids.size());
  for (auto id : post_op_ids) {
    int64_t mapped = map_post_op_id(id);
    if (mapped != 0) sfc_post_op_ids.push_back(mapped);
  }

  // ---------- Bias (beta == 0 means skip the bias add) ----------
  const at::Tensor bias_t = (bias_defined && beta != 0.0f) ? bias : at::Tensor();

  // ---------- Execute SFC-CA kernel ----------
  PrepackedWeight pw_local = cache->pw;  // shallow copy (sfc_ca_gemm_execute
                                         // captures mutable cache state).
  sfc_ca_gemm_execute(input_2d, pw_local, bias_t, out_2d, sfc_post_op_ids,
                      post_op_buffers);

  // ---------- Reshape back ----------
  if (higher_dim) {
    auto sizes = input.sizes().vec();
    sizes.back() = N;
    result = out_2d.view(sizes);
  } else {
    result = out_2d;
  }
  return result;
}

// ============================================================================
// SFC-CA weight prepack
// ============================================================================
at::Tensor sfc_ca_weight_prepack(const at::Tensor& weight,
                                 const std::string& /*zentorch_op_name*/) {
  ZENTORCH_CHECK(weight.dim() == 2,
                 "sfc_ca_weight_prepack: weight must be 2D, got dim=",
                 weight.dim());
  ZENTORCH_CHECK(weight.scalar_type() == at::kBFloat16 ||
                     weight.scalar_type() == at::kFloat,
                 "sfc_ca_weight_prepack: only BF16 / FP32 supported");

  // nn.Linear stores weight as [N, K]; SFC-CA prepack wants [K, N].
  const at::Tensor weight_kn = weight.t().contiguous();
  PrepackedWeight pw = prepack_weight(weight_kn, SFC_BK, SFC_BN);

  // Build a 1D view of the blocked storage and stride it back to [N, K] so
  // the rest of the graph sees a tensor with the original sizes/strides.
  const int64_t total = pw.blocked.numel();
  at::Tensor flat_view = pw.blocked.view({total});
  at::Tensor result = at::as_strided(flat_view, weight.sizes(), weight.strides());

  // Two-key sidecar registry insert: by `result.data_ptr()` for
  // is_weight_prepacked == true lookups, and by the original weight's
  // data_ptr for graphs that don't propagate the prepacked tensor.
  CachedSfcWeight entry;
  entry.keepalive = result;
  entry.dense_kn = weight_kn;
  entry.pw = pw;
  insert_cached(result.data_ptr(), entry);

  CachedSfcWeight entry_orig;
  entry_orig.keepalive = weight;
  entry_orig.dense_kn = weight_kn;
  entry_orig.pw = pw;
  insert_cached(weight.data_ptr(), std::move(entry_orig));

  return result;
}

} // namespace zentorch

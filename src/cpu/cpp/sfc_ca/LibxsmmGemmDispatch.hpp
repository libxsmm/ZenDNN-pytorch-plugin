/******************************************************************************
 * Production-Quality LIBXSMM GEMM Kernel Dispatch for ZenTorch Integration
 *
 * This file provides a self-contained, production-quality GEMM dispatch layer
 * using LIBXSMM's BRGEMM (Batch-Reduce GEMM) kernels with:
 *
 *   1. Kernel caching (JIT'd kernels reused across calls with matching shapes)
 *   2. Tile configuration hoisting (AMX tileconfig/tilerelease done once per
 *      parallel region, not per kernel invocation)
 *   3. Weight format conversion with caching (flat → blocked VNNI)
 *   4. SFC-CA (Space-Filling Curve Cache-Aware) GEMM for large prefill
 *   5. Fused post-ops (bias, ReLU, GeLU, SiLU, Add, Mul) via LIBXSMM meltw
 *
 * Integration point: replaces `zentorch_matmul_impl()` calls when
 * ZENTORCH_FORCE_BACKEND is set to "sfc_ca".
 *
 * Build requirements:
 *   - LIBXSMM (static, built with AVX=2 to get AMX/AVX512 JIT support)
 *   - OpenMP
 *   - C++17
 *
 * Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
 * Based on tpp-pytorch-extension patterns (BSD-3-Clause).
 ******************************************************************************/

#ifndef ZENTORCH_LIBXSMM_GEMM_DISPATCH_HPP_
#define ZENTORCH_LIBXSMM_GEMM_DISPATCH_HPP_

#include <ATen/ATen.h>
#include <torch/torch.h>

#include <libxsmm.h>
#include <omp.h>

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// Environment variable helpers
// ============================================================================
static inline int env2int(const char* name, int default_val) {
  const char* val = std::getenv(name);
  return val ? std::atoi(val) : default_val;
}

static inline const char* env2str(const char* name, const char* default_val) {
  const char* val = std::getenv(name);
  return val ? val : default_val;
}

// ============================================================================
// SFC utilities (Gilbert/Hilbert curve for 2D → 1D mapping)
// ============================================================================
namespace sfc {

static inline int sgn(int x) { return (x > 0) - (x < 0); }

static int gilbert_d2xy_r(int dst_idx, int cur_idx,
                           int* xres, int* yres,
                           int ax, int ay, int bx, int by) {
  int w = abs(ax + ay);
  int h = abs(bx + by);
  int dax = sgn(ax), day = sgn(ay);
  int dbx = sgn(bx), dby = sgn(by);
  int di = dst_idx - cur_idx;

  if (h == 1) { *xres += dax * di; *yres += day * di; return 0; }
  if (w == 1) { *xres += dbx * di; *yres += dby * di; return 0; }

  int ax2 = ax >> 1, ay2 = ay >> 1;
  int bx2 = bx >> 1, by2 = by >> 1;
  int w2 = abs(ax2 + ay2), h2 = abs(bx2 + by2);

  if (2 * w > 3 * h) {
    if ((ax2 & 1) && (w2 > 2)) { ax2 += dax; ay2 += day; }
    int nxt = cur_idx + abs((ax2 + ay2) * (bx + by));
    if (dst_idx < nxt) {
      return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, ax2, ay2, bx, by);
    } else {
      *xres += ax2; *yres += ay2;
      return gilbert_d2xy_r(dst_idx, nxt, xres, yres, ax - ax2, ay - ay2, bx, by);
    }
  } else {
    if ((bx2 & 1) && (h2 > 2)) { bx2 += dbx; by2 += dby; }
    int nxt1 = cur_idx + abs((bx2 + by2) * (ax2 + ay2));
    int nxt2 = nxt1 + abs((ax + ay) * ((bx - bx2) + (by - by2)));

    if (dst_idx < nxt1) {
      return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, bx2, by2, ax2, ay2);
    } else if (dst_idx < nxt2) {
      *xres += bx2; *yres += by2;
      return gilbert_d2xy_r(dst_idx, nxt1, xres, yres, ax, ay, bx - bx2, by - by2);
    } else {
      *xres += (ax - dax) + (bx2 - dbx);
      *yres += (ay - day) + (by2 - dby);
      return gilbert_d2xy_r(dst_idx, nxt2, xres, yres, -bx2, -by2,
                             -(ax - ax2), -(ay - ay2));
    }
  }
}

static inline void gilbert_d2xy(int* x, int* y, int idx, int w, int h) {
  *x = 0; *y = 0;
  if (w >= h) gilbert_d2xy_r(idx, 0, x, y, w, 0, 0, h);
  else        gilbert_d2xy_r(idx, 0, x, y, 0, h, w, 0);
}

} // namespace sfc

// ============================================================================
// Forward declarations for performance models (link against sfc_ca_gemm/*.c)
// If not available, use weak stub implementations with heuristic defaults.
// ============================================================================
#ifndef ZENTORCH_HAS_SFC_MODELS
// Fallback heuristic: kbf=1, K_layers=K (i.e., no K-layer splitting)
static int predict_config_roofline_simple_stub(long long /*M*/, long long /*N*/, long long K,
                                                int* kbf, int* K_layers) {
  *kbf = 1;
  *K_layers = (int)K;
  return 0;
}
static void predict_config_knn_stub(int /*M*/, int /*N*/, int K, int* out_kbf, int* out_K_layers) {
  *out_kbf = 1;
  *out_K_layers = K;
}
#define predict_config_roofline_simple predict_config_roofline_simple_stub
#define predict_config_knn predict_config_knn_stub
#else
extern "C" {
  int predict_config_roofline_simple(long long M, long long N, long long K,
                                      int* kbf, int* K_layers);
  void predict_config_knn(int M, int N, int K, int* out_kbf, int* out_K_layers);
}
#endif

namespace zentorch {
namespace xsmm_dispatch {

// ============================================================================
// Configuration constants
// ============================================================================
static const int USE_SFC_CA_GEMM_CFG = env2int("USE_SFC_CA_GEMM", 0);
static const int SFC_BM = env2int("ZENTORCH_SFC_BM", 32);
static const int SFC_BN = env2int("ZENTORCH_SFC_BN", 32);
static const int SFC_BK = env2int("ZENTORCH_SFC_BK", 32);
static const int SFC_MSTEP = env2int("ZENTORCH_SFC_MSTEP", 1);
static const int SFC_NSTEP = env2int("ZENTORCH_SFC_NSTEP", 1);
static constexpr int MAX_K_LAYERS = 16;

// ============================================================================
// VNNI blocking factor for a given dtype
// ============================================================================
static inline int vnni_factor(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBFloat16: return 2;
    case at::kHalf:     return 2;
    case at::kChar:     return 4;
    case at::kByte:     return 4;
    default:            return 1;
  }
}

static inline libxsmm_datatype to_xsmm_dtype(at::ScalarType dtype) {
  switch (dtype) {
    case at::kFloat:    return LIBXSMM_DATATYPE_F32;
    case at::kBFloat16: return LIBXSMM_DATATYPE_BF16;
    case at::kHalf:     return LIBXSMM_DATATYPE_F16;
    case at::kChar:     return LIBXSMM_DATATYPE_I8;
    case at::kByte:     return LIBXSMM_DATATYPE_I8;
    default:            return LIBXSMM_DATATYPE_BF16;
  }
}

// ============================================================================
// SFC Index Map: Maps 1D SFC index → 2D (m_block, n_block) coords
// Cached globally by (Mb, Nb) key. Thread-safe.
// ============================================================================
struct SfcIndexMap {
  std::vector<uint32_t> m_indices;
  std::vector<uint32_t> n_indices;
  uint32_t Mb, Nb;
};

class SfcIndexMapCache {
public:
  static SfcIndexMapCache& instance() {
    static SfcIndexMapCache cache;
    return cache;
  }

  const SfcIndexMap& get(uint32_t Mb, uint32_t Nb) {
    auto key = (uint64_t(Mb) << 32) | Nb;
    {
      std::shared_lock<std::shared_mutex> rlock(mu_);
      auto it = cache_.find(key);
      if (it != cache_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wlock(mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    SfcIndexMap map;
    map.Mb = Mb; map.Nb = Nb;
    int64_t n_tasks = int64_t(Mb) * Nb;
    map.m_indices.resize(n_tasks);
    map.n_indices.resize(n_tasks);

    // m_step/n_step: SFC traverses a coarsened grid, then expands each coarse
    // cell into m_step × n_step fine blocks. This improves locality for larger
    // block groups while maintaining the SFC's spatial coherence at coarse level.
    const uint32_t m_step = (uint32_t)std::max(1, SFC_MSTEP);
    const uint32_t n_step = (uint32_t)std::max(1, SFC_NSTEP);
    // Coarsened grid dimensions (SFC traverses in col-major: width=Nb_c, height=Mb_c)
    const uint32_t Mb_coarse = Mb / m_step;
    const uint32_t Nb_coarse = Nb / n_step;
    const int64_t n_coarse_tasks = int64_t(Mb_coarse) * Nb_coarse;

    if (Mb_coarse > 0 && Nb_coarse > 0 && m_step * n_step > 1) {
      // Coarsened SFC with step expansion (row-major: width=Mb_c, height=Nb_c)
      for (int64_t i = 0; i < n_coarse_tasks; i++) {
        int col_idx, row_idx;
        sfc::gilbert_d2xy(&col_idx, &row_idx, (int)i, (int)Mb_coarse, (int)Nb_coarse);
        for (uint32_t ms = 0; ms < m_step; ms++) {
          for (uint32_t ns = 0; ns < n_step; ns++) {
            int64_t fi = i * m_step * n_step + ms * n_step + ns;
            if (fi < n_tasks) {
              map.m_indices[fi] = (uint32_t)(col_idx * m_step + ms);
              map.n_indices[fi] = (uint32_t)(row_idx * n_step + ns);
            }
          }
        }
      }
      // Handle remainder tasks (if Mb/Nb not divisible by step) — fill linearly
      int64_t filled = n_coarse_tasks * m_step * n_step;
      for (int64_t i = filled; i < n_tasks; i++) {
        map.m_indices[i] = (uint32_t)((i - filled) / Nb);
        map.n_indices[i] = (uint32_t)((i - filled) % Nb);
      }
    } else {
      // Default: step=1, fine-grained SFC (row-major: width=Mb, height=Nb)
      for (int64_t i = 0; i < n_tasks; i++) {
        int col_idx, row_idx;
        sfc::gilbert_d2xy(&col_idx, &row_idx, (int)i, (int)Mb, (int)Nb);
        map.m_indices[i] = (uint32_t)col_idx;
        map.n_indices[i] = (uint32_t)row_idx;
      }
    }

    auto [ins_it, _] = cache_.emplace(key, std::move(map));
    return ins_it->second;
  }

private:
  std::unordered_map<uint64_t, SfcIndexMap> cache_;
  std::shared_mutex mu_;
};

// ============================================================================
// Blocked Weight Cache: Converts flat [K,N] → blocked VNNI [Nb][Kb][bk/v][bn][v]
// Keyed by data pointer + shape + block size. Thread-safe.
// ============================================================================
struct BlockedWeightKey {
  const void* data_ptr;
  int64_t K, N;
  int bk, bn;
  bool operator==(const BlockedWeightKey& o) const {
    return data_ptr == o.data_ptr && K == o.K && N == o.N && bk == o.bk && bn == o.bn;
  }
};

struct BlockedWeightKeyHash {
  size_t operator()(const BlockedWeightKey& k) const {
    size_t h = std::hash<const void*>{}(k.data_ptr);
    h ^= std::hash<int64_t>{}(k.K) << 1;
    h ^= std::hash<int64_t>{}(k.N) << 2;
    h ^= std::hash<int>{}(k.bk) << 3;
    h ^= std::hash<int>{}(k.bn) << 4;
    return h;
  }
};

class BlockedWeightCache {
public:
  static BlockedWeightCache& instance() {
    static BlockedWeightCache cache;
    return cache;
  }

  /**
   * Get or create blocked VNNI weight from flat [K, N] tensor.
   *
   * Output layout: [Nb][Kb][bk/vnni][bn][vnni]
   *   where Nb = N/bn, Kb = K/bk, vnni = vnni_factor(dtype)
   *
   * This is the blocked weight layout expected by LIBXSMM's BRGEMM with
   * VNNI format: consecutive K-blocks are stored as [bk/vnni][bn][vnni]
   * to enable efficient AMX/AVX512-VNNI dot-product instructions.
   */
  at::Tensor get_or_create(const at::Tensor& weight_flat, int bk, int bn) {
    TORCH_CHECK(weight_flat.dim() == 2 && weight_flat.is_contiguous());
    BlockedWeightKey key{weight_flat.data_ptr(), weight_flat.size(0),
                         weight_flat.size(1), bk, bn};

    {
      std::shared_lock<std::shared_mutex> rlock(mu_);
      auto it = cache_.find(key);
      if (it != cache_.end()) return it->second.second;
    }
    std::unique_lock<std::shared_mutex> wlock(mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second.second;

    auto blocked = do_convert(weight_flat, bk, bn);
    cache_[key] = {weight_flat, blocked};  // Hold ref to original to prevent address reuse
    return blocked;
  }

  void clear() {
    std::unique_lock<std::shared_mutex> lock(mu_);
    cache_.clear();
  }

private:
  static at::Tensor do_convert(const at::Tensor& w, int bk, int bn) {
    const int64_t K = w.size(0);
    const int64_t N = w.size(1);
    const int v = vnni_factor(w.scalar_type());
    TORCH_CHECK(K % bk == 0 && N % bn == 0,
                "Weight dims must be divisible by block sizes");
    TORCH_CHECK(bk % v == 0, "bk must be divisible by VNNI factor");

    const int64_t Kb = K / bk;
    const int64_t Nb = N / bn;
    const int64_t bk_v = bk / v;

    // Output: [Nb][Kb][bk/v][bn][v] stored contiguously
    at::Tensor blocked = at::empty({Nb, Kb, bk_v, bn, v}, w.options());

    const int64_t elem_size = w.element_size();
    const char* src_raw = reinterpret_cast<const char*>(w.data_ptr());
    char* dst_raw = reinterpret_cast<char*>(blocked.data_ptr());

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t nb = 0; nb < Nb; nb++) {
      for (int64_t kb = 0; kb < Kb; kb++) {
        // src[k][n] → dst[nb][kb][kk/v][nn][kk%v]
        // where k = kb*bk + kk, n = nb*bn + nn
        char* dst_block = dst_raw + ((nb * Kb + kb) * bk_v * bn * v) * elem_size;
        for (int64_t kk_v = 0; kk_v < bk_v; kk_v++) {
          for (int64_t nn = 0; nn < bn; nn++) {
            for (int vi = 0; vi < v; vi++) {
              int64_t kk = kk_v * v + vi;
              int64_t k = kb * bk + kk;
              int64_t n = nb * bn + nn;
              int64_t src_offset = (k * N + n) * elem_size;
              int64_t dst_offset = ((kk_v * bn + nn) * v + vi) * elem_size;
              std::memcpy(dst_block + dst_offset, src_raw + src_offset, elem_size);
            }
          }
        }
      }
    }

    return blocked;
  }

  std::unordered_map<BlockedWeightKey, std::pair<at::Tensor, at::Tensor>, BlockedWeightKeyHash> cache_;
  std::shared_mutex mu_;
};

// ============================================================================
// LIBXSMM Kernel Cache: Caches JIT'd BRGEMM + tileconfig + tilerelease
// Keyed by (M, N, K, lda, ldb, ldc, dtype, beta, brcount, stride_a, stride_b).
// ============================================================================
struct KernelConfig {
  int64_t bm, bn, bk;
  int64_t lda, ldb, ldc;
  libxsmm_datatype dtype_a, dtype_b, dtype_c, dtype_comp;
  int64_t brcount;
  float beta;

  bool operator==(const KernelConfig& o) const {
    return bm == o.bm && bn == o.bn && bk == o.bk &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
           dtype_a == o.dtype_a && dtype_b == o.dtype_b &&
           dtype_c == o.dtype_c && brcount == o.brcount &&
           beta == o.beta;
  }
};

struct KernelConfigHash {
  size_t operator()(const KernelConfig& k) const {
    size_t h = 0;
    h ^= std::hash<int64_t>{}(k.bm) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.bn) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.bk) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.lda) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.ldb) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.ldc) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.dtype_a) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.brcount) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct CachedKernels {
  libxsmm_gemmfunction brgemm_kernel;          // BRGEMM with tc flags stripped
  libxsmm_tilecfgfunction tileconfig_kernel;   // Tile config only
  libxsmm_tilecfgfunction tilerelease_kernel;  // Tile release only
  libxsmm_meltwfunction_unary zero_kernel;     // Zero a bm×bn block (ldc stride)
  libxsmm_meltwfunction_unary bias_copy_kernel; // Copy bias row into block
};

class KernelCache {
public:
  static KernelCache& instance() {
    static KernelCache cache;
    return cache;
  }

  const CachedKernels& get(const KernelConfig& cfg) {
    // Fast path: read-only lookup (no serialization between threads)
    {
      std::shared_lock<std::shared_mutex> rlock(mu_);
      auto it = cache_.find(cfg);
      if (it != cache_.end()) return it->second;
    }
    // Slow path: dispatch new kernel (rare — only on first call per config)
    std::unique_lock<std::shared_mutex> wlock(mu_);
    auto it = cache_.find(cfg);
    if (it != cache_.end()) return it->second; // double-check after lock upgrade
    CachedKernels kernels = dispatch_kernels(cfg);
    auto [ins_it, _] = cache_.emplace(cfg, kernels);
    return ins_it->second;
  }

private:
  static CachedKernels dispatch_kernels(const KernelConfig& cfg) {
    CachedKernels k{};

    // BRGEMM shape — matches TPP extension BrgemmTPP::build_kernel() exactly:
    //   User perspective: C[bm][bn] += A[bm][bk] * B_vnni[bk][bn]
    //   BrgemmTPP swaps for LIBXSMM column-major:
    //     l_shape.m   = user_N  = bn   (output feature block)
    //     l_shape.n   = user_M  = bm   (batch/sequence block)
    //     l_shape.k   = user_K  = bk   (contraction block)
    //     l_shape.lda = user_ldb = bn   (weight leading dim within block)
    //     l_shape.ldb = user_lda = K    (activation leading dim = full K)
    //     l_shape.ldc = user_ldc = N    (output leading dim = full N)
    //   param.a = weight (VNNI), param.b = activation
    //   LIBXSMM_GEMM_FLAG_VNNI_A: weight (param.a) is in VNNI format
    //   stride_a = bk*bn*sizeof(T): weight stride between K-blocks
    //   stride_b = bk*sizeof(T): activation stride between K-blocks

    libxsmm_gemm_shape l_shape;
    memset(&l_shape, 0, sizeof(l_shape));
    l_shape.m = cfg.bn;          // LIBXSMM m = user N = bn
    l_shape.n = cfg.bm;          // LIBXSMM n = user M = bm
    l_shape.k = cfg.bk;          // contraction = bk
    l_shape.lda = cfg.bn;        // weight leading dim within block = bn (ldb in user terms)
    l_shape.ldb = cfg.lda;       // activation leading dim = K (lda in user terms)
    l_shape.ldc = cfg.ldc;       // output leading dim = N
    l_shape.a_in_type = cfg.dtype_b;  // LIBXSMM A = weight type
    l_shape.b_in_type = cfg.dtype_a;  // LIBXSMM B = activation type
    l_shape.out_type = cfg.dtype_c;
    l_shape.comp_type = cfg.dtype_comp;

    // Flags: VNNI_A = weight (LIBXSMM's A operand) is in VNNI format
    unsigned int l_flags = LIBXSMM_GEMM_FLAG_VNNI_A;
    // Strip tile config from main kernel (hoisted to parallel region boundary)
    unsigned int l_flags_notc = l_flags |
        LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG |
        LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;

    // Beta=0 for first K-round, beta=1 for accumulation
    if (cfg.beta == 0.0f) {
      l_flags_notc |= LIBXSMM_GEMM_FLAG_BETA_0;
    }

    libxsmm_gemm_batch_reduce_config l_brconfig;
    memset(&l_brconfig, 0, sizeof(l_brconfig));
    l_brconfig.br_type = LIBXSMM_GEMM_BATCH_REDUCE_STRIDE;
    // stride_a = weight stride between K-blocks = bk * bn * sizeof(Tw)
    l_brconfig.br_stride_a_hint = cfg.bk * cfg.bn * libxsmm_typesize(cfg.dtype_b);
    // stride_b = activation stride between K-blocks = bk * sizeof(Tin)
    l_brconfig.br_stride_b_hint = cfg.bk * libxsmm_typesize(cfg.dtype_a);
    l_brconfig.br_unroll_hint = (int)cfg.brcount;

    auto l_prefetch = LIBXSMM_GEMM_PREFETCH_NONE;

    // Dispatch main BRGEMM kernel (no tile config/release embedded)
    k.brgemm_kernel = libxsmm_dispatch_brgemm(l_shape, l_flags_notc,
                                               l_prefetch, l_brconfig);

    // Dispatch tile config kernel (called once at start of parallel region)
    unsigned int tc_flags = l_flags | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG;
    k.tileconfig_kernel = libxsmm_dispatch_tilecfg_gemm(l_shape, tc_flags);

    // Dispatch tile release kernel (called once at end of parallel region)
    unsigned int tr_flags = l_flags | LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
    k.tilerelease_kernel = libxsmm_dispatch_tilecfg_gemm(l_shape, tr_flags);

    // Zero kernel: zero a bm×bn output block with stride ldc
    // In LIBXSMM meltw terms: m=bn (cols), n=bm (rows), stride=N
    libxsmm_meltw_unary_shape zero_shape;
    memset(&zero_shape, 0, sizeof(zero_shape));
    zero_shape.m = cfg.bn;
    zero_shape.n = cfg.bm;
    zero_shape.ldi = cfg.ldc;
    zero_shape.ldo = cfg.ldc;
    zero_shape.in0_type = cfg.dtype_c;
    zero_shape.out_type = cfg.dtype_c;
    zero_shape.comp_type = cfg.dtype_comp;
    k.zero_kernel = libxsmm_dispatch_meltw_unary(
        LIBXSMM_MELTW_TYPE_UNARY_XOR, zero_shape, LIBXSMM_MELTW_FLAG_UNARY_NONE);

    // Bias copy kernel: broadcast 1×bn bias into bm×bn block
    libxsmm_meltw_unary_shape bias_shape;
    memset(&bias_shape, 0, sizeof(bias_shape));
    bias_shape.m = cfg.bn;
    bias_shape.n = cfg.bm;
    bias_shape.ldi = cfg.bn;  // bias is [bn] repeated across bm rows
    bias_shape.ldo = cfg.ldc;
    bias_shape.in0_type = cfg.dtype_c;
    bias_shape.out_type = cfg.dtype_c;
    bias_shape.comp_type = cfg.dtype_comp;
    k.bias_copy_kernel = libxsmm_dispatch_meltw_unary(
        LIBXSMM_MELTW_TYPE_UNARY_REPLICATE_COL_VAR, bias_shape,
        LIBXSMM_MELTW_FLAG_UNARY_NONE);

    return k;
  }

  std::unordered_map<KernelConfig, CachedKernels, KernelConfigHash> cache_;
  std::shared_mutex mu_;
};

// ============================================================================
// GEMM Plan Cache: Caches the FULL execution plan per (M, N, K, bk, bn, dtype).
// After warmup, every GEMM call with matching dimensions does ONE hash lookup
// to get everything: block sizes, kNN prediction, SFC map, kernel pointers.
// Eliminates per-call: predict_config_knn(), env2int(), while-loops, etc.
// ============================================================================
struct GemmPlanKey {
  int64_t M, N, K;
  int bk, bn;
  libxsmm_datatype dtype;

  bool operator==(const GemmPlanKey& o) const {
    return M == o.M && N == o.N && K == o.K && bk == o.bk && bn == o.bn &&
           dtype == o.dtype;
  }
};

struct GemmPlanKeyHash {
  size_t operator()(const GemmPlanKey& k) const {
    size_t h = std::hash<int64_t>{}(k.M);
    h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.bk) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.bn) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct SfcCaPlan {
  int64_t bm, bm_rem, Mb, Nb, Kb;  // bm_rem=0 means M divides evenly
  int64_t Mb_full;                   // Number of full bm-sized blocks
  int64_t K_layers, Kb_per_layer, Kb_last_layer, brcount;
  const SfcIndexMap* sfc_map;     // Pointer to cached SFC map (stable after insert)
  const CachedKernels* kernels_b0; // Pointer to cached kernel (stable)
  const CachedKernels* kernels_b1;
  const CachedKernels* kernels_b0_rem; // Remainder kernels (nullptr if no remainder)
  const CachedKernels* kernels_b1_rem;
  // K-layer reduction kernels (cached, dispatched once at plan creation)
  libxsmm_meltwfunction_binary add_kernel;       // bm×bn binary add (stride N)
  libxsmm_meltwfunction_binary add_kernel_rem;   // bm_rem×bn binary add
  libxsmm_meltwfunction_unary reduce_kernel;     // reduce TPP (K_layers>2)
  libxsmm_meltwfunction_binary add_row_kernel;   // row-wise add after reduce
};

class GemmPlanCache {
public:
  static GemmPlanCache& instance() {
    static GemmPlanCache cache;
    return cache;
  }

  // Get or create SFC-CA execution plan
  const SfcCaPlan& get_sfc_plan(int64_t M, int64_t N, int64_t K,
                                 int bk, int bn, libxsmm_datatype xdtype,
                                 int64_t Nb, int64_t Kb) {
    GemmPlanKey key{M, N, K, bk, bn, xdtype};
    {
      std::shared_lock<std::shared_mutex> rlock(mu_);
      auto it = sfc_plans_.find(key);
      if (it != sfc_plans_.end()) return it->second;
    }
    // Slow path: compute plan (only happens during warmup)
    std::unique_lock<std::shared_mutex> wlock(mu_);
    auto it = sfc_plans_.find(key);
    if (it != sfc_plans_.end()) return it->second;

    SfcCaPlan plan;
    plan.bm = SFC_BM;
    plan.bm_rem = M % plan.bm;
    plan.Mb_full = M / plan.bm;
    plan.Mb = plan.Mb_full + (plan.bm_rem > 0 ? 1 : 0);
    plan.Nb = Nb;
    plan.Kb = Kb;

    // Performance model prediction (expensive kNN — cached here)
    // NOTE: prediction models were trained with LIBXSMM column-major convention
    // where model_M = user_N and model_N = user_M, so we swap M and N.
    int predicted_kbf = 1, predicted_K_layers = 1;
    if (M <= 4) {
      // For very small M, disable K-layer splitting — single brgemm call
      predicted_K_layers = 1;
      predicted_kbf = 1;
    } else if (USE_SFC_CA_GEMM_CFG == 1) {
      predict_config_roofline_simple(N, M, K, &predicted_kbf, &predicted_K_layers);
    } else {
      // Default: KNN predictor (USE_SFC_CA_GEMM_CFG=0 or 2)
      predict_config_knn((int)N, (int)M, (int)K, &predicted_kbf, &predicted_K_layers);
    }

    // Env var overrides (0 = use predictor, >0 = force value)
    static const int k_layers_override = env2int("ZENTORCH_SFC_KLAYERS", 0);
    static const int kbf_override = env2int("ZENTORCH_SFC_KBF", 0);

    // DEBUG: print predictor results
    printf("[SfcPlan] M=%lld N=%lld K=%lld → predicted kbf=%d K_layers=%d "
           "(override: kbf=%d K_layers=%d, USE_SFC_CA_GEMM_CFG=%d)\n",
           (long long)M, (long long)N, (long long)K,
           predicted_kbf, predicted_K_layers,
           kbf_override, k_layers_override, USE_SFC_CA_GEMM_CFG);

    plan.K_layers = std::min((int64_t)MAX_K_LAYERS,
        (k_layers_override > 0) ? (int64_t)k_layers_override : (int64_t)predicted_K_layers);
    plan.Kb_per_layer = (Kb + plan.K_layers - 1) / plan.K_layers;
    plan.Kb_last_layer = Kb - (plan.K_layers - 1) * plan.Kb_per_layer;
    int effective_kbf = (kbf_override > 0) ? kbf_override : predicted_kbf;
    plan.brcount = (plan.Kb_per_layer + effective_kbf - 1) / effective_kbf;

    printf("[SfcPlan] → final K_layers=%lld Kb_per_layer=%lld brcount=%lld (effective_kbf=%d)\n",
           (long long)plan.K_layers, (long long)plan.Kb_per_layer,
           (long long)plan.brcount, effective_kbf);

    // Cache SFC map pointer (SfcIndexMapCache stores maps permanently)
    plan.sfc_map = &SfcIndexMapCache::instance().get((uint32_t)plan.Mb, (uint32_t)plan.Nb);

    // Cache kernel pointers for full bm blocks
    KernelConfig cfg_beta0{plan.bm, (int64_t)bn, (int64_t)bk, K, (int64_t)bk, N,
                            xdtype, xdtype, xdtype, LIBXSMM_DATATYPE_F32,
                            plan.brcount, 0.0f};
    KernelConfig cfg_beta1 = cfg_beta0;
    cfg_beta1.beta = 1.0f;
    plan.kernels_b0 = &KernelCache::instance().get(cfg_beta0);
    plan.kernels_b1 = &KernelCache::instance().get(cfg_beta1);

    // Remainder kernels (for the last M-block if M % bm != 0)
    if (plan.bm_rem > 0) {
      KernelConfig cfg_rem_b0{plan.bm_rem, (int64_t)bn, (int64_t)bk, K, (int64_t)bk, N,
                               xdtype, xdtype, xdtype, LIBXSMM_DATATYPE_F32,
                               plan.brcount, 0.0f};
      KernelConfig cfg_rem_b1 = cfg_rem_b0;
      cfg_rem_b1.beta = 1.0f;
      plan.kernels_b0_rem = &KernelCache::instance().get(cfg_rem_b0);
      plan.kernels_b1_rem = &KernelCache::instance().get(cfg_rem_b1);
    } else {
      plan.kernels_b0_rem = nullptr;
      plan.kernels_b1_rem = nullptr;
    }

    // K-layer reduction kernels (dispatched once, cached in plan)
    plan.add_kernel = nullptr;
    plan.add_kernel_rem = nullptr;
    plan.reduce_kernel = nullptr;
    plan.add_row_kernel = nullptr;
    if (plan.K_layers > 1) {
      // Binary add: bm×bn block with stride N
      libxsmm_meltw_binary_shape add_shape;
      add_shape.m = bn;
      add_shape.n = plan.bm;
      add_shape.ldi = N;
      add_shape.ldi2 = N;
      add_shape.ldo = N;
      add_shape.in0_type = xdtype;
      add_shape.in1_type = xdtype;
      add_shape.out_type = xdtype;
      add_shape.comp_type = LIBXSMM_DATATYPE_F32;
      plan.add_kernel = libxsmm_dispatch_meltw_binary(
          LIBXSMM_MELTW_TYPE_BINARY_ADD, add_shape, LIBXSMM_MELTW_FLAG_BINARY_NONE);

      if (plan.bm_rem > 0) {
        libxsmm_meltw_binary_shape add_shape_rem = add_shape;
        add_shape_rem.n = plan.bm_rem;
        plan.add_kernel_rem = libxsmm_dispatch_meltw_binary(
            LIBXSMM_MELTW_TYPE_BINARY_ADD, add_shape_rem, LIBXSMM_MELTW_FLAG_BINARY_NONE);
      } else {
        plan.add_kernel_rem = plan.add_kernel;
      }

      if (plan.K_layers > 2) {
        const int64_t n_out_copies = plan.K_layers - 1;
        // Reduce: bn elements across n_out_copies layers, stride M*N
        libxsmm_meltw_unary_shape red_shape;
        red_shape.m = bn;
        red_shape.n = n_out_copies;
        red_shape.ldi = M * N;
        red_shape.ldo = bn;
        red_shape.in0_type = xdtype;
        red_shape.out_type = xdtype;
        red_shape.comp_type = LIBXSMM_DATATYPE_F32;
        plan.reduce_kernel = libxsmm_dispatch_meltw_unary(
            LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ADD, red_shape,
            LIBXSMM_MELTW_FLAG_UNARY_REDUCE_COLS);

        // Row-wise add: bn-wide, 1 row, ldi=bn, ldi2=N, ldo=N
        libxsmm_meltw_binary_shape row_add_shape;
        row_add_shape.m = bn;
        row_add_shape.n = 1;
        row_add_shape.ldi = bn;
        row_add_shape.ldi2 = N;
        row_add_shape.ldo = N;
        row_add_shape.in0_type = xdtype;
        row_add_shape.in1_type = xdtype;
        row_add_shape.out_type = xdtype;
        row_add_shape.comp_type = LIBXSMM_DATATYPE_F32;
        plan.add_row_kernel = libxsmm_dispatch_meltw_binary(
            LIBXSMM_MELTW_TYPE_BINARY_ADD, row_add_shape, LIBXSMM_MELTW_FLAG_BINARY_NONE);
      }
    }

    auto [ins_it, _] = sfc_plans_.emplace(key, plan);
    return ins_it->second;
  }

private:
  std::unordered_map<GemmPlanKey, SfcCaPlan, GemmPlanKeyHash> sfc_plans_;
  std::shared_mutex mu_;
};

// ============================================================================
// GEMM TFLOPS Profiling: Measures average TFLOPS across all GEMM calls
// Enable with: export ZENTORCH_GEMM_PROFILE=1
// ============================================================================
class GemmProfiler {
public:
  static GemmProfiler& instance() {
    static GemmProfiler prof;
    return prof;
  }

  bool enabled() const { return enabled_; }
  bool per_shape() const { return per_shape_; }
  bool print_config() const { return print_config_; }

  void record(int64_t M, int64_t N, int64_t K, double elapsed_s,
              int64_t K_layers = 0, int64_t brcount = 0) {
    if (!enabled_) return;
    double flops = 2.0 * M * N * K;
    double tflops = flops / elapsed_s / 1e12;
    total_flops_.fetch_add((uint64_t)flops, std::memory_order_relaxed);
    total_ns_.fetch_add((uint64_t)(elapsed_s * 1e9), std::memory_order_relaxed);
    call_count_.fetch_add(1, std::memory_order_relaxed);
    double cur_min = min_tflops_.load(std::memory_order_relaxed);
    while (tflops < cur_min && !min_tflops_.compare_exchange_weak(cur_min, tflops)) {}
    double cur_max = max_tflops_.load(std::memory_order_relaxed);
    while (tflops > cur_max && !max_tflops_.compare_exchange_weak(cur_max, tflops)) {}

    // Per-shape profiling
    if (per_shape_) {
      ShapeKey key{M, N, K};
      std::lock_guard<std::mutex> lk(shape_mu_);
      auto& s = shape_stats_[key];
      s.calls++;
      s.total_ns += (uint64_t)(elapsed_s * 1e9);
      s.total_flops += (uint64_t)flops;
      if (tflops < s.min_tflops) s.min_tflops = tflops;
      if (tflops > s.max_tflops) s.max_tflops = tflops;
      if (K_layers > 0) s.K_layers = K_layers;
      if (brcount > 0)  s.brcount = brcount;
    }
  }

  void print_stats() {
    uint64_t calls = call_count_.load();
    if (calls == 0) { fprintf(stderr, "[GEMM_PROFILE] No GEMM calls recorded.\n"); return; }
    uint64_t total_ns = total_ns_.load();
    uint64_t total_flops = total_flops_.load();
    double avg_tflops = (double)total_flops / (double)total_ns * 1e9 / 1e12;
    double total_s = (double)total_ns / 1e9;
    fprintf(stderr, "[GEMM_PROFILE] %lu calls, total %.3fs, avg %.2f TFLOPS "
            "(min=%.2f, max=%.2f)\n",
            (unsigned long)calls, total_s, avg_tflops,
            min_tflops_.load(), max_tflops_.load());

    // Print per-shape breakdown (sorted by total time, descending)
    if (per_shape_) {
      std::lock_guard<std::mutex> lk(shape_mu_);
      struct ShapeEntry {
        int64_t M, N, K;
        uint64_t calls, total_ns, total_flops;
        double min_tflops, max_tflops;
        int64_t K_layers, brcount;
      };
      std::vector<ShapeEntry> entries;
      entries.reserve(shape_stats_.size());
      for (auto& [key, s] : shape_stats_) {
        entries.push_back({key.M, key.N, key.K, s.calls, s.total_ns, s.total_flops,
                           s.min_tflops, s.max_tflops, s.K_layers, s.brcount});
      }
      // Sort by total time (most expensive shapes first)
      std::sort(entries.begin(), entries.end(),
                [](const auto& a, const auto& b) { return a.total_ns > b.total_ns; });

      fprintf(stderr, "\n[GEMM_PROFILE] Per-shape breakdown:\n");
      fprintf(stderr, "  %5s %6s %6s | %5s | %8s | %7s %7s %7s | %3s %4s |\n",
              "M", "N", "K", "calls", "time(ms)", "avg_TF", "min_TF", "max_TF",
              "Kl", "kbf");
      fprintf(stderr, "  %s\n", std::string(80, '-').c_str());
      for (auto& e : entries) {
        double avg_tf = (double)e.total_flops / (double)e.total_ns * 1e9 / 1e12;
        double time_ms = (double)e.total_ns / 1e6;
        if (e.M <= 4) {
          // For small M (bandwidth-bound): show effective GB/s
          // Bytes per call: read A[M,K] + read B[N,K] + write C[M,N], all BF16 (2 bytes)
          double bytes_per_call = (double)(e.M * e.K + e.N * e.K + e.M * e.N) * 2.0;
          double total_bytes = bytes_per_call * e.calls;
          double avg_gbps = total_bytes / (double)e.total_ns;  // GB/s (ns→s cancels with bytes→GB)
          fprintf(stderr, "  %5ld %6ld %6ld | %5lu | %8.2f | %7.2f %7.2f %7.2f | %3ld %4ld | %6.1f GB/s\n",
                  (long)e.M, (long)e.N, (long)e.K,
                  (unsigned long)e.calls, time_ms, avg_tf, e.min_tflops, e.max_tflops,
                  (long)e.K_layers, (long)e.brcount, avg_gbps);
        } else {
          fprintf(stderr, "  %5ld %6ld %6ld | %5lu | %8.2f | %7.2f %7.2f %7.2f | %3ld %4ld |\n",
                  (long)e.M, (long)e.N, (long)e.K,
                  (unsigned long)e.calls, time_ms, avg_tf, e.min_tflops, e.max_tflops,
                  (long)e.K_layers, (long)e.brcount);
        }
      }
    }
  }

  void reset() {
    total_flops_ = 0; total_ns_ = 0; call_count_ = 0;
    min_tflops_ = 1e9; max_tflops_ = 0.0;
    if (per_shape_) {
      std::lock_guard<std::mutex> lk(shape_mu_);
      shape_stats_.clear();
    }
  }

  ~GemmProfiler() {
    if (enabled_) print_stats();
  }

private:
  GemmProfiler() : enabled_(std::getenv("ZENTORCH_GEMM_PROFILE") != nullptr),
                   per_shape_(std::getenv("ZENTORCH_GEMM_PROFILE") != nullptr),
                   print_config_(std::getenv("ZENTORCH_GEMM_CONFIG") != nullptr),
                   min_tflops_(1e9), max_tflops_(0.0) {}
  bool enabled_;
  bool per_shape_;
  bool print_config_;
  std::atomic<uint64_t> total_flops_{0};
  std::atomic<uint64_t> total_ns_{0};
  std::atomic<uint64_t> call_count_{0};
  std::atomic<double> min_tflops_{1e9};
  std::atomic<double> max_tflops_{0.0};

  // Per-shape tracking
  struct ShapeKey {
    int64_t M, N, K;
    bool operator==(const ShapeKey& o) const { return M==o.M && N==o.N && K==o.K; }
  };
  struct ShapeKeyHash {
    size_t operator()(const ShapeKey& k) const {
      size_t h = std::hash<int64_t>{}(k.M);
      h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
      return h;
    }
  };
  struct ShapeStats {
    uint64_t calls = 0;
    uint64_t total_ns = 0;
    uint64_t total_flops = 0;
    double min_tflops = 1e9;
    double max_tflops = 0.0;
    int64_t K_layers = 0;   // from SFC plan
    int64_t brcount = 0;    // from SFC plan
  };
  std::unordered_map<ShapeKey, ShapeStats, ShapeKeyHash> shape_stats_;
  std::mutex shape_mu_;
};
// ============================================================================
// Fused Post-Op: Unified struct holding 1+ TPP kernels for any post-op type.
// Supports simple unary (relu, gelu, tanh), compound (silu = sigmoid + mul),
// and binary (add, mul with external buffer).
// ============================================================================
struct FusedPostOp {
  enum Type { NONE = 0, UNARY, SILU, BINARY_ADD, BINARY_MUL };
  Type type = NONE;
  libxsmm_meltwfunction_unary unary_kernel = nullptr;   // For UNARY ops or sigmoid step of SILU
  libxsmm_meltwfunction_binary binary_kernel = nullptr; // For BINARY ops or mul step of SILU
  int64_t ld_tmp = 0;  // Temp buffer stride for SILU (= bn)

  bool valid() const {
    switch (type) {
      case UNARY: return unary_kernel != nullptr;
      case SILU: return unary_kernel != nullptr && binary_kernel != nullptr;
      case BINARY_ADD: case BINARY_MUL: return binary_kernel != nullptr;
      default: return false;
    }
  }

  // Apply this post-op to a block. c_out points to the output block.
  // For BINARY ops, buf_block points to the corresponding buffer block.
  // out_elem_size needed for SILU temp allocation.
  inline void apply(void* c_out, int64_t bm_use, int64_t bn,
                    size_t out_elem_size, const void* buf_block = nullptr) const {
    switch (type) {
      case UNARY: {
        libxsmm_meltw_unary_param p;
        p.in.primary = c_out;
        p.out.primary = c_out;
        unary_kernel(&p);
        break;
      }
      case SILU: {
        // SiLU = x * sigmoid(x): sigmoid → temp, then x * temp → x
        char sig_tmp[bm_use * bn * out_elem_size];
        libxsmm_meltw_unary_param sp;
        sp.in.primary = c_out;
        sp.out.primary = sig_tmp;
        unary_kernel(&sp);  // sigmoid: in(ld=N) → out(ld=bn)
        libxsmm_meltw_binary_param mp;
        mp.in0.primary = c_out;       // x at stride N
        mp.in1.primary = sig_tmp;     // sigmoid(x) at stride bn
        mp.out.primary = c_out;       // x * sigmoid(x) at stride N
        binary_kernel(&mp);
        break;
      }
      case BINARY_ADD: case BINARY_MUL: {
        libxsmm_meltw_binary_param bp;
        bp.in0.primary = c_out;
        bp.in1.primary = const_cast<void*>(buf_block);
        bp.out.primary = c_out;
        binary_kernel(&bp);
        break;
      }
      default: break;
    }
  }
};

struct PostOpKernelKey {
  int64_t rows, cols, ldi, ldo;
  libxsmm_datatype dtype;
  int op_type; // 0=relu, 1=gelu_erf, 2=gelu_tanh, 3=silu, 4=sigmoid, 5=tanh
               // 10=binary_add, 11=binary_mul

  bool operator==(const PostOpKernelKey& o) const {
    return rows == o.rows && cols == o.cols && ldi == o.ldi && ldo == o.ldo &&
           dtype == o.dtype && op_type == o.op_type;
  }
};

struct PostOpKernelKeyHash {
  size_t operator()(const PostOpKernelKey& k) const {
    size_t h = std::hash<int64_t>{}(k.rows);
    h ^= std::hash<int64_t>{}(k.cols) << 1;
    h ^= std::hash<int>{}(k.op_type) << 2;
    h ^= std::hash<int>{}(k.dtype) << 3;
    return h;
  }
};

// Key for FusedPostOp compound cache (includes ld_tmp for SiLU)
struct FusedPostOpKey {
  int64_t rows, cols, ld_in, ld_tmp;
  libxsmm_datatype dtype;
  int64_t op_id;  // user-facing op ID (1=relu, 2=gelu, 3=gelu_tanh, 4=silu, etc.)

  bool operator==(const FusedPostOpKey& o) const {
    return rows == o.rows && cols == o.cols && ld_in == o.ld_in &&
           ld_tmp == o.ld_tmp && dtype == o.dtype && op_id == o.op_id;
  }
};

struct FusedPostOpKeyHash {
  size_t operator()(const FusedPostOpKey& k) const {
    size_t h = std::hash<int64_t>{}(k.rows);
    h ^= std::hash<int64_t>{}(k.cols) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.ld_in) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.op_id) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

class PostOpCache {
public:
  static PostOpCache& instance() {
    static PostOpCache cache;
    return cache;
  }

  // ========================================================================
  // PRIMARY API: Get a FusedPostOp for any op_id (single cache lookup).
  //
  // op_id mapping (matches zentorch convention):
  //   1=relu, 2=gelu_erf, 3=gelu_tanh, 4=silu, 5=sigmoid, 6=tanh
  //   101=binary_mul, 102=binary_add
  //
  // For block-fused dispatch:
  //   rows=bm_use, cols=bn, ld_in=N (output matrix stride), ld_tmp=bn (temp stride)
  // ========================================================================
  const FusedPostOp& get_fused_postop(int64_t rows, int64_t cols,
                                       int64_t ld_in, int64_t ld_tmp,
                                       libxsmm_datatype dtype, int64_t op_id) {
    FusedPostOpKey key{rows, cols, ld_in, ld_tmp, dtype, op_id};
    {
      std::shared_lock<std::shared_mutex> rlock(mu_);
      auto it = fused_cache_.find(key);
      if (it != fused_cache_.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wlock(mu_);
    auto it = fused_cache_.find(key);
    if (it != fused_cache_.end()) return it->second;

    FusedPostOp fop;
    if (op_id >= 1 && op_id <= 6 && op_id != 4) {
      // Simple unary: relu, gelu, sigmoid, tanh
      fop.type = FusedPostOp::UNARY;
      fop.unary_kernel = dispatch_unary(rows, cols, ld_in, ld_in, dtype, (int)op_id - 1);
    } else if (op_id == 4) {
      // SiLU = x * sigmoid(x): compound TPP (sigmoid + mul)
      fop.type = FusedPostOp::SILU;
      fop.ld_tmp = ld_tmp;
      // Sigmoid: read from matrix (ldi=ld_in), write to temp (ldo=ld_tmp)
      fop.unary_kernel = dispatch_unary(rows, cols, ld_in, ld_tmp, dtype, 4 /*sigmoid*/);
      // Mul: in0=matrix(ld_in), in1=temp(ld_tmp), out=matrix(ld_in)
      fop.binary_kernel = dispatch_binary_hetero(rows, cols, ld_in, ld_tmp, ld_in, dtype, 11);
    } else if (op_id == 101) {
      fop.type = FusedPostOp::BINARY_MUL;
      fop.binary_kernel = dispatch_binary(rows, cols, ld_in, dtype, 11);
    } else if (op_id == 102) {
      fop.type = FusedPostOp::BINARY_ADD;
      fop.binary_kernel = dispatch_binary(rows, cols, ld_in, dtype, 10);
    }

    auto [ins_it, _] = fused_cache_.emplace(key, fop);
    return ins_it->second;
  }

  // Legacy single-kernel accessors (still useful for reduction add kernels etc.)
  libxsmm_meltwfunction_unary get_unary(int64_t rows, int64_t cols,
                                         int64_t ldi, int64_t ldo,
                                         libxsmm_datatype dtype, int op_type) {
    return dispatch_unary(rows, cols, ldi, ldo, dtype, op_type);
  }

  libxsmm_meltwfunction_binary get_binary(int64_t rows, int64_t cols,
                                           int64_t ld, libxsmm_datatype dtype,
                                           int op_type) {
    return dispatch_binary(rows, cols, ld, dtype, op_type);
  }

private:
  // Dispatch a unary meltw kernel (cached by shape+op)
  libxsmm_meltwfunction_unary dispatch_unary(int64_t rows, int64_t cols,
                                              int64_t ldi, int64_t ldo,
                                              libxsmm_datatype dtype, int op_type) {
    libxsmm_meltw_unary_shape shape;
    memset(&shape, 0, sizeof(shape));
    shape.m = cols;
    shape.n = rows;
    shape.ldi = ldi;
    shape.ldo = ldo;
    shape.in0_type = dtype;
    shape.out_type = dtype;
    shape.comp_type = LIBXSMM_DATATYPE_F32;

    libxsmm_meltw_unary_type mtype;
    switch (op_type) {
      case 0: mtype = LIBXSMM_MELTW_TYPE_UNARY_RELU; break;
      case 1: mtype = LIBXSMM_MELTW_TYPE_UNARY_GELU; break;     // gelu_erf
      case 2: mtype = LIBXSMM_MELTW_TYPE_UNARY_GELU; break;     // gelu_tanh
      case 4: mtype = LIBXSMM_MELTW_TYPE_UNARY_SIGMOID; break;
      case 5: mtype = LIBXSMM_MELTW_TYPE_UNARY_TANH; break;
      default: return nullptr;
    }
    return libxsmm_dispatch_meltw_unary(mtype, shape, LIBXSMM_MELTW_FLAG_UNARY_NONE);
  }

  // Dispatch a binary meltw kernel with uniform stride
  libxsmm_meltwfunction_binary dispatch_binary(int64_t rows, int64_t cols,
                                                int64_t ld, libxsmm_datatype dtype,
                                                int op_type) {
    libxsmm_meltw_binary_shape shape;
    memset(&shape, 0, sizeof(shape));
    shape.m = cols;
    shape.n = rows;
    shape.ldi = ld;
    shape.ldi2 = ld;
    shape.ldo = ld;
    shape.in0_type = dtype;
    shape.in1_type = dtype;
    shape.out_type = dtype;
    shape.comp_type = LIBXSMM_DATATYPE_F32;

    libxsmm_meltw_binary_type mtype;
    switch (op_type) {
      case 10: mtype = LIBXSMM_MELTW_TYPE_BINARY_ADD; break;
      case 11: mtype = LIBXSMM_MELTW_TYPE_BINARY_MUL; break;
      default: return nullptr;
    }
    return libxsmm_dispatch_meltw_binary(mtype, shape, LIBXSMM_MELTW_FLAG_BINARY_NONE);
  }

  // Dispatch a binary meltw kernel with heterogeneous strides
  libxsmm_meltwfunction_binary dispatch_binary_hetero(int64_t rows, int64_t cols,
                                                       int64_t ldi0, int64_t ldi1, int64_t ldo,
                                                       libxsmm_datatype dtype, int op_type) {
    libxsmm_meltw_binary_shape shape;
    memset(&shape, 0, sizeof(shape));
    shape.m = cols;
    shape.n = rows;
    shape.ldi = ldi0;
    shape.ldi2 = ldi1;
    shape.ldo = ldo;
    shape.in0_type = dtype;
    shape.in1_type = dtype;
    shape.out_type = dtype;
    shape.comp_type = LIBXSMM_DATATYPE_F32;

    libxsmm_meltw_binary_type mtype;
    switch (op_type) {
      case 10: mtype = LIBXSMM_MELTW_TYPE_BINARY_ADD; break;
      case 11: mtype = LIBXSMM_MELTW_TYPE_BINARY_MUL; break;
      default: return nullptr;
    }
    return libxsmm_dispatch_meltw_binary(mtype, shape, LIBXSMM_MELTW_FLAG_BINARY_NONE);
  }

  std::unordered_map<FusedPostOpKey, FusedPostOp, FusedPostOpKeyHash> fused_cache_;
  std::shared_mutex mu_;
};

// ============================================================================
// Scratch Buffer Pool (pre-allocated ONCE, reused across all GEMMs)
// ============================================================================

class ScratchPool {
public:
  static ScratchPool& instance() {
    static ScratchPool pool;
    return pool;
  }

  /**
   * Pre-allocate scratch buffer for SFC-CA K-layer reduction.
   * Call ONCE at model load time (e.g., after prepacking all weights).
   *
   * @param max_M       Maximum M dimension expected (e.g., max_seq_len or prefill size)
   * @param max_N       Maximum N dimension across all linear layers
   * @param elem_size   Element size in bytes (2 for BF16, 4 for FP32)
   *
   * Allocates: (MAX_K_LAYERS - 1) * max_M * max_N * elem_size bytes
   */
  void preallocate(int64_t max_M, int64_t max_N, size_t elem_size) {
    size_t bytes = (size_t)(MAX_K_LAYERS - 1) * max_M * max_N * elem_size;
    std::lock_guard<std::mutex> lock(mu_);
    if (bytes > capacity_) {
      if (buffer_) libxsmm_free(buffer_);
      buffer_ = libxsmm_aligned_malloc(bytes, 2097152); // 2MB aligned
      TORCH_CHECK(buffer_ != nullptr,
                  "ScratchPool: failed to allocate ", bytes, " bytes");
      capacity_ = bytes;
      memset(buffer_, 0, bytes);
    }
  }

  /**
   * Get pre-allocated scratch pointer. Lock-free on the hot path when
   * preallocate() was called with sufficient size at init time.
   */
  void* get(size_t bytes) {
    // Fast path: pre-allocated buffer is large enough (no lock needed)
    if (bytes <= capacity_) {
      return buffer_;
    }
    // Slow path: first call or unexpected size — allocate under lock
    std::lock_guard<std::mutex> lock(mu_);
    if (bytes > capacity_) {
      if (buffer_) libxsmm_free(buffer_);
      buffer_ = libxsmm_aligned_malloc(bytes, 2097152); // 2MB aligned
      TORCH_CHECK(buffer_ != nullptr,
                  "ScratchPool: failed to allocate ", bytes, " bytes");
      capacity_ = bytes;
      memset(buffer_, 0, bytes);
    }
    return buffer_;
  }

  size_t capacity() const { return capacity_; }

private:
  void* buffer_ = nullptr;
  size_t capacity_ = 0;
  std::mutex mu_;
};

// ============================================================================
// Pre-packed Weight: Created once at model load time, used on every inference
// ============================================================================

/**
 * PrepackedWeight holds the VNNI-blocked weight tensor and associated metadata.
 * Created ONCE during model initialization (off the critical path) and passed
 * to GEMM execute functions by const reference on every forward call.
 *
 * Usage pattern:
 *   // At model load time (NOT on inference path):
 *   auto prepacked = prepack_weight(linear.weight, bk, bn);
 *
 *   // At inference time (critical path, no blocking/conversion happens):
 *   sfc_ca_gemm_execute(input, prepacked, bias, result, ...);
 */
struct PrepackedWeight {
  at::Tensor blocked;  // [Nb][Kb][bk/v][bn][v] VNNI-blocked weight tensor
  int64_t K;           // Original K dimension
  int64_t N;           // Original N dimension
  int bk;             // Block size K
  int bn;             // Block size N
  int64_t Kb;         // Number of K-blocks (K / bk)
  int64_t Nb;         // Number of N-blocks (N / bn)
  libxsmm_datatype dtype; // LIBXSMM dtype
};

/**
 * Pre-pack a weight tensor into VNNI-blocked format.
 *
 * Call this ONCE during model loading / initialization.
 * This is NOT on the inference critical path.
 *
 * @param weight_flat  [K, N] flat contiguous weight tensor
 * @param bk           Block size for K dimension (default: from env or 32)
 * @param bn           Block size for N dimension (default: from env or 32)
 * @return PrepackedWeight struct ready for use in GEMM execute functions
 */
inline PrepackedWeight prepack_weight(const at::Tensor& weight_flat,
                                       int bk = 0, int bn = 0) {
  TORCH_CHECK(weight_flat.dim() == 2 && weight_flat.is_contiguous(),
              "prepack_weight: expects 2D contiguous weight");

  const int64_t K = weight_flat.size(0);
  const int64_t N = weight_flat.size(1);
  const int v = vnni_factor(weight_flat.scalar_type());

  // Default block sizes from env
  if (bk <= 0) bk = SFC_BM; // Use SFC block size as default
  if (bn <= 0) bn = SFC_BN;

  // Adjust for divisibility
  while (K % bk != 0 && bk > 1) bk--;
  while (N % bn != 0 && bn > 1) bn--;
  while (bk % v != 0 && bk > v) bk -= v;

  TORCH_CHECK(K % bk == 0 && N % bn == 0 && bk % v == 0,
              "prepack_weight: cannot find valid blocking for K=", K, " N=", N);

  PrepackedWeight pw;
  pw.blocked = BlockedWeightCache::instance().get_or_create(weight_flat, bk, bn);
  pw.K = K;
  pw.N = N;
  pw.bk = bk;
  pw.bn = bn;
  pw.Kb = K / bk;
  pw.Nb = N / bn;
  pw.dtype = to_xsmm_dtype(weight_flat.scalar_type());
  return pw;
}

/**
 * Pre-allocate SFC-CA scratch buffer for the entire model.
 * Call ONCE after all weights are prepacked (or at model init time).
 *
 * @param max_M       Maximum sequence length / batch size expected at inference
 * @param max_N       Maximum output dimension (N) across all linear layers
 * @param dtype       Element type (kBFloat16 or kFloat)
 *
 * Example:
 *   // After prepacking all weights for Llama-3.1-8B (max N = 14336):
 *   preallocate_scratch_for_inference(4096, 14336, at::kBFloat16);
 */
inline void preallocate_scratch_for_inference(
    int64_t max_M, int64_t max_N, at::ScalarType dtype = at::kBFloat16) {
  size_t elem_size = (dtype == at::kBFloat16) ? 2 : 4;
  ScratchPool::instance().preallocate(max_M, max_N, elem_size);
}

// ============================================================================
// Main GEMM Entry Points (primary API: accepts PrepackedWeight)
// ============================================================================

/**
 * SFC-CA GEMM: Space-Filling Curve Cache-Aware GEMM
 *
 * C[M,N] += A[M,K] × B_prepacked
 *
 * This is the PRIMARY execution API. Weight is already in VNNI-blocked format
 * (created by prepack_weight() at model load time). NO weight conversion
 * happens on this path.
 *
 * @param input       [M, K] flat, contiguous, BF16/FP32
 * @param prepacked   Pre-packed weight (created off critical path)
 * @param bias        [N] or empty
 * @param result      [M, N] output (pre-allocated)
 * @param post_op_ids     Fused post-ops
 * @param post_op_buffers Buffers for binary post-ops
 */
inline void sfc_ca_gemm_execute(
    const at::Tensor& input,
    const PrepackedWeight& prepacked,
    const at::Tensor& bias,
    at::Tensor& result,
    const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers) {

  const int64_t M = input.size(0);
  const int64_t K = prepacked.K;
  const int64_t N = prepacked.N;
  const auto dtype = input.scalar_type();
  const auto xdtype = to_xsmm_dtype(dtype);

  const int bk = prepacked.bk, bn = prepacked.bn;

  // Get cached execution plan (one hash lookup after warmup)
  const auto& plan = GemmPlanCache::instance().get_sfc_plan(
      M, N, K, bk, bn, xdtype, prepacked.Nb, prepacked.Kb);

  const int64_t bm = plan.bm;
  const int64_t bm_rem = plan.bm_rem;
  const int64_t Mb = plan.Mb;
  const int64_t Mb_full = plan.Mb_full;
  const int64_t Nb = plan.Nb;
  const int64_t Kb = plan.Kb;
  const int64_t K_layers = plan.K_layers;
  const int64_t Kb_per_layer = plan.Kb_per_layer;
  const int64_t Kb_last_layer = plan.Kb_last_layer;
  const int64_t brcount = plan.brcount;
  const auto& sfc_map = *plan.sfc_map;
  const auto& kernels_b0 = *plan.kernels_b0;
  const auto& kernels_b1 = *plan.kernels_b1;

  // Print GEMM config once per unique shape (ZENTORCH_GEMM_CONFIG=1)
  if (GemmProfiler::instance().print_config()) {
    static std::unordered_set<uint64_t> printed_configs;
    static std::mutex cfg_mu;
    uint64_t shape_hash = (uint64_t)M * 100003 + (uint64_t)N * 1009 + (uint64_t)K;
    std::lock_guard<std::mutex> lk(cfg_mu);
    if (printed_configs.find(shape_hash) == printed_configs.end()) {
      printed_configs.insert(shape_hash);
      fprintf(stderr, "[GEMM_CONFIG] SFC_CA M=%ld N=%ld K=%ld | bm=%ld bn=%d bk=%d | "
              "Mb=%ld Nb=%ld Kb=%ld | K_layers=%ld Kb_per_layer=%ld brcount(kbf)=%ld | "
              "bm_rem=%ld\n",
              (long)M, (long)N, (long)K, (long)bm, bn, bk,
              (long)Mb, (long)Nb, (long)Kb, (long)K_layers,
              (long)Kb_per_layer, (long)brcount, (long)bm_rem);
    }
  }

  const at::Tensor& weight_blocked = prepacked.blocked;

  // Pointers
  const char* A_ptr = (const char*)input.data_ptr();
  const char* B_ptr = (const char*)weight_blocked.data_ptr();
  char* C_ptr = (char*)result.data_ptr();
  const char* bias_ptr = (bias.defined() && bias.numel() > 0)
                          ? (const char*)bias.data_ptr() : nullptr;

  const size_t elem_size = input.element_size();
  const size_t out_elem_size = result.element_size();

  // Get pre-allocated scratch for K_layers > 1 (no allocation on hot path)
  void* scratch_base = nullptr;
  if (K_layers > 1) {
    size_t scratch_bytes = (size_t)(K_layers - 1) * M * N * out_elem_size;
    scratch_base = ScratchPool::instance().get(scratch_bytes);
  }

  // ========================================================================
  // PARALLEL REGION: tile config hoisted to region boundaries
  //
  // Decode optimization: when Mb_full==0, every tile is a remainder tile
  // (bm_rem rows).  Hoist the remainder tileconfig directly and skip the
  // per-tile reconfig/restore dance (saves 2 × tileconfig per SFC tile).
  // ========================================================================
  const bool all_remainder = (Mb_full == 0 && bm_rem > 0);

  // Pick the kernels & tileconfig/release to hoist based on whether all
  // tiles are remainder tiles (decode, M < bm) or mixed (prefill).
  const auto& hoisted_kernels = all_remainder ? *plan.kernels_b0_rem : kernels_b0;

  double t0_gemm = 0;
  if (GemmProfiler::instance().enabled()) t0_gemm = omp_get_wtime();

  #pragma omp parallel
  {
    // HOIST: Configure AMX tiles ONCE at parallel region entry
    if (hoisted_kernels.tileconfig_kernel) {
      hoisted_kernels.tileconfig_kernel(nullptr);
    }

    // Main SFC-ordered GEMM loop
    for (int64_t i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
      const bool is_last_k = (i_k + brcount >= Kb_per_layer);

      #pragma omp for nowait
      for (int64_t i_sfc = 0; i_sfc < Mb * Nb * K_layers; i_sfc++) {
        const int64_t i_k_layer = i_sfc / (Mb * Nb);
        const int64_t sfc_idx = i_sfc % (Mb * Nb);

        const int64_t i_mb = sfc_map.m_indices[sfc_idx];
        const int64_t i_nb = sfc_map.n_indices[sfc_idx];

        // Determine effective block height: full bm or remainder
        const bool is_remainder = (bm_rem > 0 && i_mb == Mb_full);
        const int64_t bm_use = is_remainder ? bm_rem : bm;

        // Select kernels: remainder uses separate JIT'd kernels
        const auto& k_b0 = is_remainder ? *plan.kernels_b0_rem : kernels_b0;
        const auto& k_b1 = is_remainder ? *plan.kernels_b1_rem : kernels_b1;

        // Compute effective brcount for this iteration
        int64_t Kb_this_layer = (i_k_layer == K_layers - 1)
                                 ? Kb_last_layer : Kb_per_layer;
        int64_t brcount_use = std::min(brcount, Kb_this_layer - i_k);

        // Row offset for this M-block (remainder block starts at Mb_full*bm)
        const int64_t row_offset = is_remainder ? (Mb_full * bm) : (i_mb * bm);

        // Pointer to C block (or scratch for K_layers > 1)
        void* c_block;
        if (i_k_layer == 0) {
          c_block = C_ptr + (row_offset * N + i_nb * bn) * out_elem_size;
        } else {
          c_block = (char*)scratch_base +
              ((i_k_layer - 1) * M * N + row_offset * N + i_nb * bn) * out_elem_size;
        }

        // Each thread always initializes the local block of the C copy
        // it is working on (even if brcount_use == 0 for this layer).
        // This ensures scratch is never left uninitialized for reduction.
        if (i_k == 0) {
          if (i_k_layer == 0 && bias_ptr) {
            for (int64_t row = 0; row < bm_use; row++) {
              void* c_row = (char*)c_block + row * N * out_elem_size;
              memcpy(c_row, bias_ptr + i_nb * bn * out_elem_size, bn * out_elem_size);
            }
          } else {
            libxsmm_meltw_unary_param zero_p;
            zero_p.out.primary = c_block;
            k_b0.zero_kernel(&zero_p);
          }
        }

        // Skip BRGEMM if this layer has no K-blocks left
        if (brcount_use <= 0) continue;

        // K offset within full K dimension for this layer + i_k
        const int64_t kb_offset = i_k + i_k_layer * Kb_per_layer;

        // Pointer to A block: A[row_offset][kb_offset * bk]
        const void* a_block = A_ptr + (row_offset * K + kb_offset * bk) * elem_size;

        // Pointer to B block: B_blocked[i_nb][kb_offset][...] (contiguous in Kb dim)
        const void* b_block = B_ptr + (i_nb * Kb + kb_offset) * bk * bn * elem_size;

        // BRGEMM call: accumulate brcount_use K-blocks
        libxsmm_gemm_param gemm_param;
        unsigned long long count_ull = (unsigned long long)brcount_use;
        gemm_param.op.tertiary = &count_ull;
        gemm_param.a.primary = (void*)b_block;  // weight (VNNI) → LIBXSMM A
        gemm_param.b.primary = (void*)a_block;  // activation → LIBXSMM B
        gemm_param.c.primary = c_block;

        // Remainder blocks need different AMX tile config (bm_rem != bm).
        // When all_remainder is true, the remainder tileconfig is already
        // hoisted — skip the per-tile reconfig/restore entirely.
        if (!all_remainder && is_remainder && k_b0.tileconfig_kernel) {
          k_b0.tileconfig_kernel(nullptr);
        }

        // Use beta=0 kernel for first round, beta=1 for accumulation
        if (i_k == 0 && !bias_ptr) {
          k_b0.brgemm_kernel(&gemm_param);
        } else {
          k_b1.brgemm_kernel(&gemm_param);
        }

        // Restore main kernel tile config after remainder block
        if (!all_remainder && is_remainder && kernels_b0.tileconfig_kernel) {
          kernels_b0.tileconfig_kernel(nullptr);
        }

        // Fuse post-ops inline for K_layers==1 (output block is complete after last K-round)
        if (K_layers == 1 && is_last_k && !post_op_ids.empty()) {
          void* c_out = C_ptr + (row_offset * N + i_nb * bn) * out_elem_size;
          int buf_idx = 0;
          for (size_t op_i = 0; op_i < post_op_ids.size(); op_i++) {
            int64_t op = post_op_ids[op_i];
            const auto& fop = PostOpCache::instance().get_fused_postop(
                bm_use, bn, N, bn, xdtype, op);
            if (!fop.valid()) continue;
            if (fop.type == FusedPostOp::BINARY_ADD || fop.type == FusedPostOp::BINARY_MUL) {
              if (buf_idx < (int)post_op_buffers.size()) {
                const at::Tensor& buf = post_op_buffers[buf_idx];
                if (buf.is_contiguous() && buf.numel() >= M * N) {
                  const char* buf_ptr = reinterpret_cast<const char*>(buf.data_ptr());
                  fop.apply(c_out, bm_use, bn, out_elem_size,
                            buf_ptr + (row_offset * N + i_nb * bn) * out_elem_size);
                }
              }
              buf_idx++;
            } else {
              fop.apply(c_out, bm_use, bn, out_elem_size);
            }
          }
        }
      } // end omp for

      // No barrier needed: schedule(static) ensures each thread processes
      // the same i_sfc indices every K-round. Each thread only accumulates
      // (beta=1) into output blocks it owns. Same no-barrier pattern as TPP.

    } // end i_k loop

    // HOIST: Release AMX tiles ONCE at parallel region exit
    if (hoisted_kernels.tilerelease_kernel) {
      hoisted_kernels.tilerelease_kernel(nullptr);
    }

  } // end omp parallel

  // ========================================================================
  // K-layer reduction (if K_layers > 1): add scratch partials + fused post-ops
  // Uses LIBXSMM reduce TPP for K_layers > 2 (matches reference sfc_ca_gemm).
  //
  // Scratch layout: (K_layers-1) contiguous copies of [M,N] with stride M*N.
  // For K_layers==2: simple binary add (1 scratch + C → C).
  // For K_layers>2:  REDUCE_X_OP_ADD across (K_layers-1) copies → temp,
  //                  then binary add temp + C → C. Row-by-row for flat C.
  // ========================================================================
  if (K_layers > 1) {
    // Use cached reduction kernels from the plan (dispatched once at warmup)
    auto add_kernel = plan.add_kernel;
    auto add_kernel_rem = plan.add_kernel_rem;
    auto reduce_kernel = plan.reduce_kernel;
    auto add_row_kernel = plan.add_row_kernel;

    #pragma omp parallel for schedule(static) collapse(2)
    for (int64_t i_mb = 0; i_mb < Mb; i_mb++) {
      for (int64_t i_nb = 0; i_nb < Nb; i_nb++) {
        const bool is_rem = (bm_rem > 0 && i_mb == Mb_full);
        const int64_t bm_use_red = is_rem ? bm_rem : bm;
        const int64_t row_off = is_rem ? (Mb_full * bm) : (i_mb * bm);
        void* c_out = C_ptr + (row_off * N + i_nb * bn) * out_elem_size;

        if (K_layers == 2) {
          // Simple case: one scratch + C → C
          void* c_scratch = (char*)scratch_base +
              (row_off * N + i_nb * bn) * out_elem_size;
          libxsmm_meltw_binary_param add_p;
          add_p.in0.primary = c_scratch;
          add_p.in1.primary = c_out;
          add_p.out.primary = c_out;
          auto kern = is_rem ? add_kernel_rem : add_kernel;
          kern(&add_p);
        } else {
          // K_layers > 2: reduce all (K_layers-1) scratch partials → temp,
          // then add temp to C. Process row-by-row since C has stride N
          // but reduce output is contiguous (stride bn).
          char reduce_scratch[bn * out_elem_size];
          for (int64_t r = 0; r < bm_use_red; r++) {
            void* scratch_row = (char*)scratch_base +
                ((row_off + r) * N + i_nb * bn) * out_elem_size;
            libxsmm_meltw_unary_param red_p;
            red_p.in.primary = scratch_row;
            red_p.out.primary = reduce_scratch;
            reduce_kernel(&red_p);

            // Add reduced result to C row
            void* c_row = (char*)c_out + r * N * out_elem_size;
            libxsmm_meltw_binary_param add_p;
            add_p.in0.primary = reduce_scratch;
            add_p.in1.primary = c_row;
            add_p.out.primary = c_row;
            add_row_kernel(&add_p);
          }
        }
        // Fuse post-ops immediately after reduction (block is cache-hot)
        if (!post_op_ids.empty()) {
          int buf_idx = 0;
          for (size_t op_i = 0; op_i < post_op_ids.size(); op_i++) {
            int64_t op = post_op_ids[op_i];
            const auto& fop = PostOpCache::instance().get_fused_postop(
                bm_use_red, bn, N, bn, xdtype, op);
            if (!fop.valid()) continue;
            if (fop.type == FusedPostOp::BINARY_ADD || fop.type == FusedPostOp::BINARY_MUL) {
              if (buf_idx < (int)post_op_buffers.size()) {
                const at::Tensor& buf = post_op_buffers[buf_idx];
                if (buf.is_contiguous() && buf.numel() >= M * N) {
                  const char* buf_ptr = reinterpret_cast<const char*>(buf.data_ptr());
                  fop.apply(c_out, bm_use_red, bn, out_elem_size,
                            buf_ptr + (row_off * N + i_nb * bn) * out_elem_size);
                }
              }
              buf_idx++;
            } else {
              fop.apply(c_out, bm_use_red, bn, out_elem_size);
            }
          }
        }
      }
    }
  }

  // Post-ops are now fused into the main loop (K_layers==1) or
  // the reduction loop (K_layers>1). No separate pass needed.

  if (GemmProfiler::instance().enabled()) {
    double elapsed = omp_get_wtime() - t0_gemm;
    GemmProfiler::instance().record(M, N, K, elapsed, K_layers, brcount);
  }
}

// ============================================================================
// Convenience overload: Accept flat [K,N] weight (for non-perf-critical paths)
// Performs weight blocking inline — suitable for correctness tests or
// first-call warmup, but NOT for benchmarked inference paths.
// ============================================================================
inline void sfc_ca_gemm_execute(
    const at::Tensor& input,
    const at::Tensor& weight_flat,
    const at::Tensor& bias,
    at::Tensor& result,
    const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers) {
  auto pw = prepack_weight(weight_flat, SFC_BK, SFC_BN);
  sfc_ca_gemm_execute(input, pw, bias, result, post_op_ids, post_op_buffers);
}

} // namespace xsmm_dispatch
} // namespace zentorch

#endif // ZENTORCH_LIBXSMM_GEMM_DISPATCH_HPP_

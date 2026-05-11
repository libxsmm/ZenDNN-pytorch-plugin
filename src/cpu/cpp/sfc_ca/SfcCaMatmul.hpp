/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Public API for the SFC-CA (Space-Filling Curve, Cache-Aware) GEMM backend.
 * This is an alternative matmul backend selected via:
 *   ZENTORCH_FORCE_BACKEND=sfc_ca
 ******************************************************************************/

#pragma once

#include <ATen/ATen.h>
#include <string>
#include <vector>

namespace zentorch {

// ============================================================================
// Backend selector helper
// ============================================================================
// Returns true if the env var ZENTORCH_FORCE_BACKEND is set to "sfc_ca"
// (case-insensitive). Result is cached after the first call.
bool sfc_ca_backend_enabled();

// ============================================================================
// SFC-CA matmul implementation. Drop-in replacement for zendnnl_matmul_impl.
//
// `weight` is expected in PyTorch layout [K, N] (i.e. the same layout that
// the rest of zentorch_matmul_impl uses internally after the linear
// transpose). When `is_weight_prepacked == true`, the underlying tensor was
// produced by sfc_ca_weight_prepack() and the SFC-CA blocked layout will be
// reconstructed from its data_ptr and the (K, N) sizes.
// ============================================================================
at::Tensor sfc_ca_matmul_impl(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
    at::Tensor& result, const std::vector<int64_t>& post_op_ids,
    const std::vector<at::Tensor>& post_op_buffers, const float& beta,
    const float& alpha, std::string zentorch_op_name,
    const bool is_weight_const, const bool is_weight_prepacked);

// ============================================================================
// SFC-CA weight prepack. Drop-in replacement for the body of
// zentorch_weight_prepack_for_linear when SFC-CA backend is active.
//
// `weight` has the same layout as the input to
// zentorch_weight_prepack_for_linear (i.e. nn.Linear weight: [N, K]).
// ============================================================================
at::Tensor sfc_ca_weight_prepack(const at::Tensor& weight,
                                 const std::string& zentorch_op_name);

} // namespace zentorch

# SFC-CA GEMM Backend (LIBXSMM) — Native Integration in zentorch

This document describes how to build, configure, and benchmark the
**SFC-CA** (Space-Filling-Curve, Communication-Avoiding) GEMM backend that is
natively integrated into zentorch under `src/cpu/cpp/sfc_ca/`. The
backend is compiled unconditionally into `libzentorch.so` and selected
at runtime through a single environment variable; the default ZenDNNL
behaviour is unchanged when the variable is unset.

---

## Table of Contents

1. [What Is Integrated](#what-is-integrated)
2. [Build](#build)
3. [Runtime Selection](#runtime-selection)
4. [Performance-Critical Configuration](#performance-critical-configuration)
5. [GEMM Profiling & Diagnostics](#gemm-profiling--diagnostics)
6. [Architecture & Dispatch Flow](#architecture--dispatch-flow)
7. [Output Buffer Optimisation](#output-buffer-optimisation)
8. [Predictor Selection (kNN vs Roofline)](#predictor-selection-knn-vs-roofline)
9. [Envelope & Fallback](#envelope--fallback)
10. [Example](#example)
11. [vLLM Benchmark](#vllm-benchmark)
12. [Known Issues / TODO](#known-issues--todo)

---

## What Is Integrated

| File / directory | Role |
|---|---|
| `src/cpu/cpp/sfc_ca/LibxsmmGemmDispatch.hpp` | Self-contained LIBXSMM-based matmul dispatcher. Contains the SFC-CA kernel dispatch, tile configuration, kNN/roofline predictor integration, `GemmProfiler`, and `PrepackedWeight` management. |
| `src/cpu/cpp/sfc_ca/sfc_models/*.{c,h}` | kNN classifier + roofline predictor C models, used to select `K_layers` / `brcount` per (M, N, K) shape. |
| `src/cpu/cpp/sfc_ca/SfcCaMatmul.{hpp,cpp}` | Wrapper exposing `sfc_ca_backend_enabled()`, `sfc_ca_weight_prepack()`, and `sfc_ca_matmul_impl()` to the rest of zentorch. Manages the `CachedSfcWeight` registry, preallocated output buffer cache, post-op id translation, and the safe fallback path. |
| `src/cpu/cpp/Matmul.cpp` | At the top of `zentorch_matmul_impl()`, if the SFC-CA backend is enabled, dispatches to `sfc_ca_matmul_impl()`; otherwise falls through to ZenDNNL. Also registers `print_gemm_profile()` and `reset_gemm_profile()` as callable torch ops. |
| `src/cpu/cpp/WeightReorder.cpp` | At the top of `zentorch_weight_prepack_for_linear()`, if the SFC-CA backend is enabled, dispatches to `sfc_ca_weight_prepack()`. |
| `src/cpu/cpp/Linear.cpp` | Propagates reassigned output buffers (from the preallocated output cache) back to the caller. |

The integration reuses the **libxsmm** that ZenDNNL already vendors
(`${ZENDNNL_INSTALL_PREFIX}/deps/libxsmm/`) — no new third-party
download or submodule is added.

---

## Build

Standard zentorch build; no extra flags are needed:

```bash
cd ZenDNN-pytorch-plugin
python setup.py build_ext --inplace
```

Incremental rebuild after editing SFC-CA source files:

```bash
touch src/cpu/cpp/sfc_ca/SfcCaMatmul.cpp   # or whichever file changed
make -j $(nproc) -C build/temp.linux-x86_64-cpython-310
```

Deploy the rebuilt `.so` into the active environment:

```bash
# Copy to the build output directory
cp build/temp.linux-x86_64-cpython-310/lib/libzentorch.so \
   build/lib.linux-x86_64-cpython-310/zentorch/

# Copy to site-packages
SITE_PKG=$(python -c "import zentorch, os; print(os.path.dirname(zentorch.__file__))")
cp build/temp.linux-x86_64-cpython-310/lib/libzentorch.so "$SITE_PKG/"
```

CMake automatically:

* compiles `src/cpu/cpp/sfc_ca/*.cpp` and `src/cpu/cpp/sfc_ca/sfc_models/*.c`,
* defines `ZENTORCH_HAS_SFC_MODELS` so the kNN/roofline predictors are linked,
* exposes the libxsmm headers from the bundled ZenDNNL install,
* enables AVX-512 and AMX ISA flags (`-mavx512f -mavx512bw -mavx512vl -mamx-tile -mamx-bf16 -mamx-int8`),
* links `OpenMP::OpenMP_CXX`.

---

## Runtime Selection

```bash
export ZENTORCH_FORCE_BACKEND=sfc_ca   # also accepts: sfc-ca, sfcca
```

When unset (or set to any other value), the matmul and prepack paths
behave exactly as before (ZenDNNL).

---

## Performance-Critical Configuration

| Variable | Value | Purpose |
|---|---|---|
| `ZENTORCH_FORCE_BACKEND` | `sfc_ca` | Activates the SFC-CA dispatch path. |
| `ZENTORCH_PREALLOC_OUTPUT` | `1` | Reuses a cached output buffer keyed by (M, N, dtype) instead of writing to a freshly-allocated tensor each call. |
| `USE_SFC_CA_GEMM` | `1` | Selects the roofline predictor for `K_layers`/`brcount` (recommended). Without this, the kNN classifier is used. |
| `LIBXSMM_X86_AMX_GEMM_STREAMING_A` | `0` | Disables AMX streaming reads for the A matrix (standard tuning). |
| `LIBXSMM_X86_AMX_GEMM_STREAMING_B` | `0` | Disables AMX streaming reads for the B matrix (standard tuning). |
| `OMP_NUM_THREADS` | e.g. `64` | Number of OpenMP threads (should match physical core count). |
| `KMP_AFFINITY` | `granularity=fine,compact,1,0` | Intel OpenMP thread affinity. |
| `KMP_BLOCKTIME` | `1` | Intel OpenMP blocking time (milliseconds). |

---

## GEMM Profiling & Diagnostics

### Environment variables

| Variable | Purpose |
|---|---|
| `ZENTORCH_GEMM_PROFILE=1` | Enables per-call GEMM timing. Prints a per-shape breakdown at process exit and on demand via `torch.ops.zentorch.print_gemm_profile()`. |
| `ZENTORCH_GEMM_CONFIG=1` | Prints the SFC-CA tile configuration (K_layers, brcount, block sizes) on first occurrence of each (M, N, K) shape. |

### Python-callable profiler ops

```python
import torch
import zentorch

# ... run some inference ...

# Print accumulated GEMM stats
torch.ops.zentorch.print_gemm_profile()

# Reset counters (e.g. after warmup)
torch.ops.zentorch.reset_gemm_profile()
```

### Sample profiler output

```
[GEMM_PROFILE] Per-shape breakdown:
      M      N      K | calls | time(ms) |  avg_TF  min_TF  max_TF |  Kl  kbf |
  ----------------------------------------------------------------------------------
   1024  28672   4096 |   ... |  ...     |   ...    ...    ...    |   2   64 |
   1024   4096  14336 |   ... |  ...     |   ...    ...    ...    |   7   64 |
   1024   6144   4096 |   ... |  ...     |   ...    ...    ...    |   3   43 |
   1024   4096   4096 |   ... |  ...     |   ...    ...    ...    |   4   32 |
```

Columns: `Kl` = K_layers, `kbf` = brcount (batch-reduce factor).
Shapes with M <= 4 also report GB/s (bandwidth-bound regime).

---

## Architecture & Dispatch Flow

### Weight prepacking

```
nn.Linear weight [N, K]
  -> zentorch_weight_prepack_for_linear()   (WeightReorder.cpp)
    -> sfc_ca_weight_prepack()              (SfcCaMatmul.cpp)
      -> weight.t().contiguous()  ->  [K, N]
      -> prepack_weight(weight_kn, BK, BN)  (LibxsmmGemmDispatch.hpp)
        -> blocked VNNI tensor [Nb, Kb, bk/v, bn, v]
      -> CachedSfcWeight {keepalive, dense_kn, pw} stored in g_sfc_registry
      -> return at::as_strided(blocked_flat, [N, K], original_strides)
```

The returned tensor has the **original shape `[N, K]`** but the
**storage is the blocked VNNI buffer**. This keeps the downstream graph
type-compatible with ZenDNNL's prepack contract.

### GEMM execution

```
zentorch_linear_unary_impl()                  (Linear.cpp)
  -> create fresh output tensor result
  -> zentorch_linear_impl()
    -> zentorch_matmul_impl()                  (Matmul.cpp)
      -> sfc_ca_matmul_impl()                 (SfcCaMatmul.cpp)
        1. envelope_kernel_ok check
        2. reshape input to 2D if needed
        3. get_or_build_cache(weight) -> CachedSfcWeight*
        4. choose output buffer:
           - if ZENTORCH_PREALLOC_OUTPUT=1 -> cached buffer (warm)
           - else -> caller's buffer or at::empty
        5. map post-op ids (zentorch -> SFC-CA convention)
        6. sfc_ca_gemm_execute()              (LibxsmmGemmDispatch.hpp)
    -> propagate reassigned output buffer back to caller
```

---

## Output Buffer Optimisation

When `ZENTORCH_PREALLOC_OUTPUT=1` is set, `sfc_ca_matmul_impl` uses a
cached output buffer (keyed by `{M, N, dtype}`) instead of the
freshly-allocated tensor provided by the caller. This is critical for
performance because:

1. **Fresh allocations** cause TLB misses and page faults — the kernel
   writes to cold virtual pages on every call.
2. **Cached buffers** keep the output memory warm in the TLB and CPU
   caches across calls to the same shape.

The `zentorch_linear_impl` function in `Linear.cpp` detects when the
SFC-CA backend has written to a different buffer than the caller
provided, and propagates the new buffer reference back so the return
value is correct.

---

## Predictor Selection (kNN vs Roofline)

The SFC-CA dispatcher uses a predictor to choose `K_layers` and
`brcount` for each (M, N, K) shape:

| `USE_SFC_CA_GEMM` | Predictor | Description |
|---|---|---|
| unset or `0` | kNN classifier | Looks up the nearest training shapes. |
| `1` | Roofline model | Analytical model based on cache hierarchy. Recommended. |

Both predictors are compiled from the C sources in
`src/cpu/cpp/sfc_ca/sfc_models/`.

---

## Envelope & Fallback

`sfc_ca_matmul_impl` handles 2D matmuls of identical-dtype BF16/FP32
inputs with `alpha == 1`, `beta in {0, 1}`, and an optional 1-D bias.

Matmuls outside this envelope (3-D weight tensors, mixed dtypes,
non-unit alpha) **safely fall back** to `at::linear` using a dense
`[N, K]` weight clone stashed during prepacking. The fallback path
never passes SFC-CA-blocked storage to ZenDNNL.

Note: >=3D **inputs** (e.g. `[B, M, K]`) are collapsed to `[B*M, K]`
before dispatch and reshaped back afterward — these are handled
natively, not via fallback.

---

## Example

Run `examples/llama_sfc_ca_example.py`:

```bash
OMP_NUM_THREADS=64 \
KMP_AFFINITY=granularity=fine,compact,1,0 KMP_BLOCKTIME=1 \
LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 \
ZENTORCH_FORCE_BACKEND=sfc_ca ZENTORCH_PREALLOC_OUTPUT=1 \
ZENTORCH_GEMM_PROFILE=1 ZENTORCH_GEMM_CONFIG=1 \
USE_SFC_CA_GEMM=1 \
numactl -m 0 -C 0-63 \
python examples/llama_sfc_ca_example.py
```

This runs a Llama-3.1-8B BF16 generate through
`torch.compile(backend="zentorch")` with the SFC-CA GEMM backend.

---

## vLLM Benchmark

For comprehensive benchmarking with vLLM (prefill + decode throughput,
GEMM profiling, per-shape TFLOPS):

```bash
OMP_NUM_THREADS=64 KMP_AFFINITY=granularity=fine,compact,1,0 KMP_BLOCKTIME=1 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_AOT_COMPILE=0 \
TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
VLLM_CPU_OMP_THREADS_BIND=0-63 VLLM_CPU_KVCACHE_SPACE=40 \
LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 \
ZENTORCH_GEMM_PROFILE=1 ZENTORCH_GEMM_CONFIG=1 \
ZENTORCH_FORCE_BACKEND=sfc_ca ZENTORCH_PREALLOC_OUTPUT=1 \
USE_SFC_CA_GEMM=1 \
numactl -m 0 -C 0-63 python bench_comprehensive.py \
  --input-lens 1024 --batch-sizes 1 --output-len 256 \
  --num-iters 3 --print-output --skip-validation
```

The benchmark tool `bench_comprehensive.py` reports per-shape TFLOPS,
prefill and decode throughput. See `BENCHMARKING_GUIDE.md` for details.

---

## Known Issues / TODO

1. **`ZENTORCH_PREALLOC_OUTPUT=1` should become the default** when the
   SFC-CA backend is active. Currently it must be set explicitly.

2. **PyTorch 2.10 inductor codegen bug.** A codegen regression
   (`'tmp3' was not declared`) in the vectorized `aten.embedding`
   bounds check affects decode-phase compilation with HuggingFace
   `generate()`. The `examples/llama_sfc_ca_example.py` includes a
   workaround (monkey-patching `CppVecOverrides.indirect_assert`).
   vLLM's own codegen path is not affected.

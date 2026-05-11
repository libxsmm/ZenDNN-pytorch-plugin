# Quick-Start: Building & Benchmarking zentorch with the SFC-CA GEMM Backend

This guide covers a **fresh-folder setup** of zentorch (branch
`feature_integrate_sfc_ca_gemm_backend`) with the SFC-CA GEMM backend,
and how to run the exemplary vLLM benchmark with full GEMM performance
reporting and output correctness checking.

---

## Prerequisites

| Requirement | Details |
|---|---|
| **OS** | Linux (tested on RHEL 8 / Ubuntu 22.04) |
| **Conda** | Miniforge3 or Anaconda (Python 3.10) |
---

## 1. Clone and Checkout

```bash
git clone https://github.com/amd/ZenDNN-pytorch-plugin.git
cd ZenDNN-pytorch-plugin
git checkout feature_integrate_sfc_ca_gemm_backend
git submodule update --init --recursive
```

---

## 2. Create Conda Environment

```bash
conda create -n zentorch_sfc_ca python=3.10 -y
conda activate zentorch_sfc_ca

# Step 1: Install PyTorch CPU 2.10.0 + torchvision + torchaudio
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu

# Step 2: Install zentorch build dependencies
pip install -r requirements.txt

# Step 3: Install vLLM 0.19.1 CPU wheel (--no-deps prevents pulling CUDA PyTorch)
pip install https://github.com/vllm-project/vllm/releases/download/v0.19.1/vllm-0.19.1+cpu-cp38-abi3-manylinux_2_35_x86_64.whl --no-deps

# Step 4: Install vLLM runtime dependencies (pinned to match vllm 0.19.1)
pip install -r requirements-vllm-cpu.txt --no-deps
```

> **Note:** Using `--no-deps` in steps 3 and 4 avoids pip's dependency
> resolver pulling in conflicting transitive dependencies. All required
> packages are explicitly listed in `requirements-vllm-cpu.txt`.

---

## 3. Build and Install zentorch

The C++ build requires a compute node (or machine with full build tools).
On SLURM clusters, run the build inside `srun` or `salloc`.

### Option A: Build wheel, then install (recommended)

```bash
# Build the C++ extension + package the wheel (takes ~5 min first time)
python setup.py bdist_wheel

# Install the wheel (includes entry_points for vLLM plugin)
pip install dist/zentorch-5.2.1-cp310-cp310-linux_x86_64.whl
```

### Option B: Build in-place + editable install

```bash
# Build C++ extension
python setup.py build_ext --inplace

# Install in editable mode (must use --no-build-isolation to avoid
# pip pulling CUDA PyTorch into a temporary build environment)
pip install -e . --no-build-isolation
```

> **Note:** `pip install -e .` (without `--no-build-isolation`) will fail
> because the build system pulls `torch` from PyPI (CUDA version) into an
> isolated env, which conflicts with our CPU-only torch.

### Verify the install

```bash
python -c "import zentorch; print('zentorch loaded:', zentorch.__file__)"
```

### Verify vLLM Plugin Activation

```bash
python -c "
import vllm
from vllm.platforms import current_platform
print('Platform:', type(current_platform).__name__)
"
```

Expected output:
```
INFO [...] Platform plugin zentorch is activated
Platform: ZenCPUPlatformImpl
```

> **Troubleshooting:** If the plugin is not detected, check that
> `entry_points.txt` exists in the zentorch dist-info directory.
> The wheel install (Option A) always creates it. Editable installs
> (Option B) also create it. If you copied zentorch files manually,
> you must re-install via one of the options above.
> See [vLLM Plugin README](src/cpu/python/zentorch/vllm/README.md#troubleshooting).

---

## 4. Run the Example (HuggingFace generate)

This runs Llama-3.1-8B through `torch.compile(backend="zentorch")`
with the SFC-CA GEMM backend and generates 32 tokens:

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

Expected: GEMM config lines during compile, then generated text output.

---

## 5. Run the vLLM Benchmark (with GEMM profiling)

### 5a. On a bare-metal machine

```bash
# Clear caches for a clean run
rm -rf ~/.cache/vllm/torch_compile_cache /tmp/torchinductor_$USER

OMP_NUM_THREADS=64 \
KMP_AFFINITY=granularity=fine,compact,1,0 \
KMP_BLOCKTIME=1 \
TORCHINDUCTOR_FREEZING=1 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 \
VLLM_USE_AOT_COMPILE=0 \
TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
VLLM_CPU_OMP_THREADS_BIND=0-63 \
VLLM_CPU_KVCACHE_SPACE=40 \
LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 \
LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 \
ZENTORCH_GEMM_PROFILE=1 \
ZENTORCH_GEMM_CONFIG=1 \
ZENTORCH_FORCE_BACKEND=sfc_ca \
ZENTORCH_PREALLOC_OUTPUT=1 \
ZENTORCH_WEIGHT_PREPACK=1 \
ZENDNNL_MATMUL_ALGO=1 \
USE_SFC_CA_GEMM=1 \
numactl -m 0 -C 0-63 python bench_comprehensive.py \
  --input-lens 1024 --batch-sizes 1 --output-len 256 \
  --num-iters 3 --print-output
```

### 5b. On a SLURM cluster

```bash
# Allocate a node
salloc -p <partition> -N 1 --exclusive -t 4:00:00
# Note the JOBID

srun --jobid=<JOBID> bash -c '
eval "$(conda shell.bash hook)" && conda activate zentorch_sfc_ca &&
cd $HOME/ZenDNN-pytorch-plugin &&
rm -rf ~/.cache/vllm/torch_compile_cache /tmp/torchinductor_$USER &&
OMP_NUM_THREADS=64 KMP_AFFINITY=granularity=fine,compact,1,0 KMP_BLOCKTIME=1 \
TORCHINDUCTOR_FREEZING=1 \
VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_AOT_COMPILE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
VLLM_CPU_OMP_THREADS_BIND=0-63 VLLM_CPU_KVCACHE_SPACE=40 \
LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 \
ZENTORCH_GEMM_PROFILE=1 ZENTORCH_GEMM_CONFIG=1 \
ZENTORCH_FORCE_BACKEND=sfc_ca ZENTORCH_PREALLOC_OUTPUT=1 ZENTORCH_WEIGHT_PREPACK=1 \
ZENDNNL_MATMUL_ALGO=1 USE_SFC_CA_GEMM=1 \
numactl -m 0 -C 0-63 python bench_comprehensive.py \
  --input-lens 1024 --batch-sizes 1 --output-len 256 \
  --num-iters 3 --print-output 2>&1'
```

---

## 6. Understanding the Output

### Environment validation

The benchmark validates Intel OpenMP, torch.compile, and weight
prepacking are active. Any issues are flagged as `[ISSUE]` lines.

### GEMM configuration (ZENTORCH_GEMM_CONFIG=1)

During model warmup and first inference, you will see lines like:

```
[GEMM_CONFIG] SFC_CA M=1024 N=28672 K=4096 | bm=32 bn=32 bk=32 | Mb=32 Nb=896 Kb=128 | K_layers=2 Kb_per_layer=64 brcount(kbf)=64 | bm_rem=0
```

These confirm the SFC-CA backend is dispatching, and show the tile
configuration chosen by the predictor.

### GEMM profiler (ZENTORCH_GEMM_PROFILE=1)

At process exit, a per-shape breakdown is printed:

```
[GEMM_PROFILE] Per-shape breakdown:
      M      N      K | calls | time(ms) |  avg_TF  min_TF  max_TF |  Kl  kbf |
  ----------------------------------------------------------------------------------
   1024  28672   4096 |   ... |  ...     |   ...    ...    ...    |   2   64 |
   1024   4096  14336 |   ... |  ...     |   ...    ...    ...    |   7   64 |
   ...
```

- **avg_TF**: Average TFLOPS for this shape
- **Kl**: K_layers used by the SFC predictor
- **kbf**: brcount (batch-reduce factor)
- Shapes with M<=4 also show GB/s (bandwidth-bound regime)

### Throughput summary

The benchmark prints a summary table with prefill and decode throughput.

### Output verification (--print-output)

The benchmark prints the first 200 chars of generated output. With
`--skip-validation` omitted, it also checks that input token counts
match expectations.

---

## 7. Incremental Rebuild (development)

After editing C++ source files:

```bash
# Touch changed files to trigger rebuild
touch src/cpu/cpp/sfc_ca/SfcCaMatmul.cpp

# Rebuild (fast, only recompiles changed files)
make -j $(nproc) -C build/temp.linux-x86_64-cpython-310

# Deploy
SITE_PKG=$(python -c "import zentorch, os; print(os.path.dirname(zentorch.__file__))")
cp build/temp.linux-x86_64-cpython-310/lib/libzentorch.so "$SITE_PKG/"
```

---

## 8. Environment Variable Reference

| Variable | Value | Purpose |
|---|---|---|
| `TORCHINDUCTOR_FREEZING` | `1` | Enable weight freezing in inductor (required for perf) |
| `ZENTORCH_FORCE_BACKEND` | `sfc_ca` | Select SFC-CA GEMM backend |
| `ZENTORCH_PREALLOC_OUTPUT` | `1` | Reuse output buffers (critical for perf) |
| `ZENTORCH_WEIGHT_PREPACK` | `1` | Enable weight prepacking for blocked layouts |
| `ZENDNNL_MATMUL_ALGO` | `1` | Use ZenDNN matmul algorithm selection |
| `USE_SFC_CA_GEMM` | `1` | Use roofline predictor (recommended) |
| `ZENTORCH_GEMM_PROFILE` | `1` | Enable GEMM profiling |
| `ZENTORCH_GEMM_CONFIG` | `1` | Print tile configs |
| `OMP_NUM_THREADS` | `64` | OpenMP thread count |
| `KMP_AFFINITY` | `granularity=fine,compact,1,0` | Thread pinning |
| `KMP_BLOCKTIME` | `1` | OpenMP idle wait time |
| `VLLM_ENABLE_V1_MULTIPROCESSING` | `0` | Single-process vLLM |
| `VLLM_CPU_OMP_THREADS_BIND` | `0-63` | vLLM thread binding |
| `VLLM_CPU_KVCACHE_SPACE` | `40` | KV cache size in GB |
| `LIBXSMM_X86_AMX_GEMM_STREAMING_A` | `0` | Disable AMX streaming A |
| `LIBXSMM_X86_AMX_GEMM_STREAMING_B` | `0` | Disable AMX streaming B |

For detailed architecture documentation, see `docs/zentorch_sfc_ca_backend.md`.

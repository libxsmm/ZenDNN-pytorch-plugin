# ******************************************************************************
# * Copyright (c) 2025 Advanced Micro Devices, Inc.
# * All rights reserved.
# *
# * Llama-3.1-8B example exercising the SFC-CA GEMM backend, end-to-end
# * through torch.compile(backend="zentorch") + HuggingFace generate().
# *
# * The SFC-CA backend is selected at import time via:
# *   ZENTORCH_FORCE_BACKEND=sfc_ca
# *
# * Recommended invocation:
# *
# *   OMP_NUM_THREADS=64 \
# *   LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 \
# *   ZENTORCH_GEMM_PROFILE=1 ZENTORCH_GEMM_CONFIG=1 \
# *   ZENTORCH_FORCE_BACKEND=sfc_ca ZENTORCH_PREALLOC_OUTPUT=1 \
# *   numactl -m 0 -C 0-63 \
# *   python examples/llama_sfc_ca_example.py
# ******************************************************************************

import os
import time
import atexit

import torch
from torch._inductor import config as inductor_config

# Workaround: PyTorch 2.10 inductor has a codegen bug in the vectorized
# aten.embedding bounds check: TORCH_CHECK references 'tmp3' which is
# not declared in the generated scope. This triggers on decode-graph
# recompilation with different sequence lengths. The bug exists in
# CppVecOverrides.indirect_assert() in torch._inductor.codegen.cpp.
# Fix: monkey-patch indirect_assert to return the variable unchanged
# (skips the bounds check but avoids the compile error).
inductor_config.size_asserts = False

import torch._inductor.codegen.cpp as _cpp_codegen
_CppVecBoundsCheck = getattr(_cpp_codegen, 'CppVecOverrides', None)
if _CppVecBoundsCheck is not None:
    _orig_indirect_assert = _CppVecBoundsCheck.indirect_assert
    @staticmethod
    def _patched_indirect_assert(var, lower, upper, mask=None):
        # Skip the bounds assertion to avoid the tmp3 codegen bug.
        return ""
    _CppVecBoundsCheck.indirect_assert = _patched_indirect_assert

import zentorch  # noqa: F401  (registers the torch.compile backend)
from transformers import AutoModelForCausalLM, AutoTokenizer

print("\n" + "=" * 10 + " Llama-3.1-8B SFC-CA Example " + "=" * 10 + "\n")
print(f"ZENTORCH_FORCE_BACKEND  = {os.environ.get('ZENTORCH_FORCE_BACKEND', '<unset>')}")
print(f"ZENTORCH_PREALLOC_OUTPUT = {os.environ.get('ZENTORCH_PREALLOC_OUTPUT', '<unset>')}")
print(f"ZENTORCH_GEMM_PROFILE   = {os.environ.get('ZENTORCH_GEMM_PROFILE', '<unset>')}")
print(f"OMP_NUM_THREADS         = {os.environ.get('OMP_NUM_THREADS', '<unset>')}")

model_id = "meta-llama/Llama-3.1-8B"
print(f"Loading model: {model_id}")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    return_dict=True,
)
model.eval()

prompt = "Once upon a time in a distant galaxy,"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
print(f"Prompt: {prompt!r}  (tokens: {input_ids.shape[-1]})")

# torch.compile through the zentorch backend: enables the AOT
# weight-prepack graph pass. When ZENTORCH_FORCE_BACKEND=sfc_ca, the
# prepack and matmul ops route through SFC-CA at runtime.
inductor_config.freezing = True
model.forward = torch.compile(model.forward, backend="zentorch")

generate_kwargs = dict(
    do_sample=False,
    num_beams=1,
    max_new_tokens=32,
    min_new_tokens=32,
)

# Register atexit handler to print GEMM profile at exit
# (useful for profiling since generate() may raise on some shapes)
if os.environ.get("ZENTORCH_GEMM_PROFILE"):
    def _print_profile():
        try:
            # The C++ GemmProfiler destructor also prints, but we
            # force-flush stderr here so the output is not lost.
            import sys
            sys.stderr.flush()
        except Exception:
            pass
    atexit.register(_print_profile)

with torch.inference_mode(), torch.no_grad(), torch.amp.autocast("cpu", enabled=True):
    # Warmup (triggers compile + prepack on first invocation).
    print("Warmup ...", flush=True)
    _ = model.generate(input_ids, **generate_kwargs)

    print("Timed run ...", flush=True)
    t0 = time.perf_counter()
    output = model.generate(input_ids, **generate_kwargs)
    elapsed = time.perf_counter() - t0

ntokens = generate_kwargs["max_new_tokens"]
print(f"\nGenerated {ntokens} tokens in {elapsed:.3f}s "
      f"({ntokens / elapsed:.2f} tok/s)")
print("Output:", tokenizer.batch_decode(output, skip_special_tokens=True)[0])

print("\n" + "=" * 10 + " Done " + "=" * 10 + "\n")

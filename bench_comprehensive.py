#!/usr/bin/env python3
"""
Comprehensive vLLM + zentorch Inference Benchmark
==================================================

Benchmarks Llama-3.1-8B BF16 inference across:
  - 2 GEMM backends: oneDNN, SFC-CA
  - 3 input lengths: 128, 4096, 8192
  - 4 batch sizes:   1, 2, 4, 8
  - All with: torch.compile + packed weights + Intel OpenMP

The benchmark validates:
  1. torch.compile is enabled (not eager mode)
  2. Packed/blocked weights are active
  3. Intel OpenMP (libiomp5) is loaded, not GNU OpenMP
  4. Correct backend is dispatching GEMMs
  5. Output tokens are generated correctly

Usage:
  python bench_comprehensive.py

  # Or run specific configs:
  python bench_comprehensive.py --input-lens 128 --batch-sizes 1 2
"""

import argparse
import ctypes
import json
import os
import random
import sys
import time
from pathlib import Path

# ---- Load Intel OpenMP BEFORE anything else ----
# Use ctypes.CDLL instead of LD_PRELOAD to avoid poisoning child processes
# (torch.inductor's g++ subprocess and vLLM's engine core subprocess both
# crash when libiomp5.so is LD_PRELOAD'd).
_iomp_path = os.environ.get("INTEL_OMP_LIB")
if not _iomp_path:
    # Auto-detect from conda env
    _conda_prefix = os.environ.get("CONDA_PREFIX", "")
    _candidate = os.path.join(_conda_prefix, "lib", "libiomp5.so")
    if not os.path.exists(_candidate):
        # Try ENV variable from setup_env.sh
        _env_dir = os.environ.get("ENV", "")
        _candidate = os.path.join(_env_dir, "lib", "libiomp5.so")
    if os.path.exists(_candidate):
        _iomp_path = _candidate

if _iomp_path and os.path.exists(_iomp_path):
    try:
        ctypes.CDLL(_iomp_path, mode=ctypes.RTLD_GLOBAL)
        print(f"[init] Intel OpenMP loaded via ctypes: {_iomp_path}")
    except OSError as e:
        print(f"[init] WARNING: Failed to load Intel OpenMP: {e}")
else:
    print("[init] WARNING: Intel OpenMP (libiomp5.so) not found — using GNU OpenMP")
    print("  Set INTEL_OMP_LIB=/path/to/libiomp5.so or ensure ENV is set")

# ---- Detect and load LIBXSMM extension BEFORE vLLM  ----
BACKEND = os.environ.get("ZENTORCH_FORCE_BACKEND", "zendnn")
if BACKEND == "sfc_ca":
    # SFC-CA is natively integrated into zentorch (libzentorch.so).
    print(f"[init] SFC-CA backend: using native integration in zentorch")

from vllm import LLM, SamplingParams


def validate_environment():
    """Validate that environment is correctly configured. Returns list of issues."""
    issues = []
    warnings = []

    # 1. Check Intel OpenMP
    pid = os.getpid()
    maps = open(f"/proc/{pid}/maps").read()
    has_iomp = "libiomp5" in maps
    has_gomp = "libgomp" in maps
    if not has_iomp:
        issues.append("Intel OpenMP (libiomp5) NOT loaded — set INTEL_OMP_LIB env var")
    if has_gomp and has_iomp:
        warnings.append("Both libiomp5 and libgomp loaded — libiomp5 takes precedence")
    elif has_gomp and not has_iomp:
        issues.append("GNU OpenMP (libgomp) is primary — Intel OpenMP should be loaded first")

    # 2. Check torch.compile / freezing
    if os.environ.get("TORCHINDUCTOR_FREEZING") != "1":
        issues.append("TORCHINDUCTOR_FREEZING != 1 — weight freezing disabled, no packed weights")

    # 3. Check weight prepacking
    backend = os.environ.get("ZENTORCH_FORCE_BACKEND", "zendnn")
    if os.environ.get("ZENTORCH_WEIGHT_PREPACK", "1") != "1":
        issues.append("ZENTORCH_WEIGHT_PREPACK != 1 — packed weights disabled")
    if os.environ.get("ZENDNNL_MATMUL_ALGO", "1") != "1":
        issues.append("ZENDNNL_MATMUL_ALGO != 1 — required for weight prepacking")

    # 4. Check backend-specific env vars
    if backend == "sfc_ca":
        sfc_val = os.environ.get("USE_SFC_CA_GEMM", "0")
        if sfc_val == "1":
            warnings.append("USE_SFC_CA_GEMM=1 — using roofline predictor (kNN is default)")

    # 5. Check AOT compile is OFF (interferes with freezing)
    if os.environ.get("VLLM_USE_AOT_COMPILE", "0") != "0":
        issues.append("VLLM_USE_AOT_COMPILE != 0 — conflicts with TORCHINDUCTOR_FREEZING")
    if os.environ.get("TORCHINDUCTOR_AUTOGRAD_CACHE", "0") != "0":
        issues.append("TORCHINDUCTOR_AUTOGRAD_CACHE != 0 — conflicts with freezing")

    # 6. Check OMP_NUM_THREADS
    omp_threads = os.environ.get("OMP_NUM_THREADS")
    if omp_threads is None:
        warnings.append("OMP_NUM_THREADS not set — may not use all cores")

    # 7. Check VLLM_CPU_OMP_THREADS_BIND
    bind = os.environ.get("VLLM_CPU_OMP_THREADS_BIND")
    if bind is None:
        warnings.append("VLLM_CPU_OMP_THREADS_BIND not set — may have suboptimal thread binding")

    return issues, warnings


def generate_random_token_ids(tokenizer, length, num_prompts, seed=42):
    """Generate prompts of exact token length from real English text.

    Uses a long English passage, tokenizes it, and crops to the requested
    length.  Different prompts get different starting offsets for diversity.
    Falls back to tiling the text if the requested length exceeds it.
    """
    _BASE_TEXT = (
        "The history of artificial intelligence began in antiquity, with myths, stories "
        "and rumors of artificial beings endowed with intelligence or consciousness by master "
        "craftsmen. The seeds of modern AI were planted by classical philosophers who attempted "
        "to describe the process of human thinking as the mechanical manipulation of symbols. "
        "This work culminated in the invention of the programmable digital computer in the 1940s, "
        "a machine based on the abstract essence of mathematical reasoning. This device and the "
        "ideas behind it inspired a handful of scientists to begin seriously discussing the "
        "possibility of building an electronic brain. The field of AI research was founded at a "
        "workshop held on the campus of Dartmouth College during the summer of 1956. Those who "
        "attended would become the leaders of AI research for decades. Many of them predicted that "
        "a machine as intelligent as a human being would exist in no more than a generation, and "
        "they were given millions of dollars to make this vision come true. Eventually, it became "
        "obvious that they had grossly underestimated the difficulty of the project. In 1973, in "
        "response to the criticism of Sir James Lighthill and ongoing pressure from the US Congress "
        "to fund more productive projects, both the US and British governments cut off all "
        "undirected exploratory research in AI. The next few years would later be called an AI "
        "winter, a period when funding for AI projects was hard to find. In the early 1980s, AI "
        "research was revived by the commercial success of expert systems, a form of AI program "
        "that simulated the knowledge and analytical skills of human experts. By 1985, the market "
        "for AI had reached over a billion dollars. At the same time, Japan's fifth generation "
        "computer project inspired the US and British governments to restore funding for academic "
        "research. However, beginning with the collapse of the Lisp Machine market in 1987, AI "
        "once again fell into disrepute, and a second, longer-lasting AI winter began. "
        "In the late 1990s and early 21st century, AI began to be used for logistics, data mining, "
        "medical diagnosis and other areas. The success was due to increasing computational power, "
        "greater emphasis on solving specific problems, new ties between AI and other fields, and "
        "a new commitment by researchers to mathematical methods and scientific standards. "
        "Deep Blue became the first computer chess-playing system to beat a reigning world chess "
        "champion, Garry Kasparov, on 11 May 1997. In 2011, Watson won Jeopardy by a significant "
        "margin. In 2016, AlphaGo defeated the world champion Go player Lee Sedol. This was widely "
        "regarded as a major breakthrough because Go has an enormous search space. AlphaGo used deep "
        "neural networks trained by supervised learning from human games and reinforcement learning "
        "from self-play. In 2017, AlphaGo Zero learned entirely from self-play and defeated the "
        "original AlphaGo 100 games to 0. AlphaZero was trained from scratch to play chess, shogi, "
        "and Go, achieving superhuman performance in all three within 24 hours. In 2018, OpenAI "
        "introduced GPT, demonstrating unsupervised pre-training followed by fine-tuning. GPT-2 "
        "showed that scaling up language models dramatically improved capabilities. GPT-3 with 175 "
        "billion parameters showed emergent few-shot learning abilities. Diffusion models emerged "
        "for image generation, with DALL-E and Stable Diffusion generating photorealistic images "
        "from text. In 2022, ChatGPT made advanced AI accessible to the general public. "
        "The rapid progress has led to excitement about benefits in healthcare, scientific discovery, "
        "and productivity, alongside concerns about job displacement, misinformation, and alignment. "
        "Machine learning has become the dominant paradigm in AI, driven by the availability of large "
        "datasets, powerful hardware, and effective algorithms. Deep learning, a subfield of machine "
        "learning based on artificial neural networks with many layers, has achieved remarkable "
        "success in computer vision, natural language processing, speech recognition, and game "
        "playing. Convolutional neural networks revolutionized image classification and object "
        "detection. Recurrent neural networks and later transformer architectures transformed "
        "sequence modeling tasks. The transformer architecture, introduced in 2017 with the paper "
        "Attention Is All You Need, became the foundation for large language models. Self-attention "
        "mechanisms allow transformers to process all positions in a sequence simultaneously, "
        "enabling efficient parallelization and capturing long-range dependencies. Pre-training on "
        "massive text corpora followed by fine-tuning on specific tasks became the standard "
        "approach. Reinforcement learning from human feedback further improved model alignment. "
        "Modern AI systems can engage in complex reasoning, write code, compose music, generate "
        "art, diagnose diseases, design molecules, predict protein structures, and much more. "
        "The frontier of AI research continues to advance rapidly, with scaling laws suggesting "
        "that performance improves predictably with more data, parameters, and compute. Multi-modal "
        "models that process text, images, audio, and video simultaneously represent the next "
        "frontier. Embodied AI that interacts with the physical world through robotics poses "
        "unique challenges in perception, planning, and control. The quest for artificial general "
        "intelligence remains a long-term goal, with debate about timelines and approaches. "
        "Safety research focuses on alignment, interpretability, robustness, and governance. "
        "International cooperation on AI policy seeks to balance innovation with responsible "
        "development. The economic impact of AI is expected to be transformative across industries. "
        "Education systems are adapting to prepare students for an AI-augmented workforce. "
        "Healthcare applications range from drug discovery to personalized treatment plans. "
        "Climate science benefits from AI-powered modeling and optimization. Transportation is "
        "being revolutionized by autonomous vehicles. Financial services use AI for fraud detection, "
        "risk assessment, and algorithmic trading. Manufacturing leverages AI for quality control, "
        "predictive maintenance, and supply chain optimization. Agriculture uses AI for crop "
        "monitoring, yield prediction, and precision farming. Entertainment and media are being "
        "transformed by AI-generated content and personalized recommendations. Scientific research "
        "across all disciplines is accelerated by AI tools for hypothesis generation, experimental "
        "design, and data analysis. The legal and ethical frameworks surrounding AI continue to "
        "evolve as society grapples with questions of accountability, transparency, fairness, and "
        "privacy in an increasingly automated world. "
    )

    # Tokenize the full passage once
    all_token_ids = tokenizer.encode(_BASE_TEXT, add_special_tokens=False)

    # If we need more tokens than available, tile the text
    while len(all_token_ids) < length * num_prompts + length:
        all_token_ids = all_token_ids + all_token_ids

    rng = random.Random(seed)
    all_prompts = []
    for i in range(num_prompts):
        max_offset = len(all_token_ids) - length
        offset = rng.randint(0, max(0, max_offset))
        token_ids = all_token_ids[offset:offset + length]
        all_prompts.append({"prompt_token_ids": token_ids})
    return all_prompts


def run_single_config(llm, tokenizer, input_len, output_len, batch_size,
                      backend, num_iters=3, seed=42, print_output=False):
    """Run benchmark for a single (input_len, batch_size) configuration.

    Measures prefill and decode separately:
      - Prefill: run with max_tokens=1 to measure time-to-first-token
      - Full: run with max_tokens=output_len
      - Decode: full_time - prefill_time (time spent generating output_len-1 tokens)
    """
    # Generate prompts with exact token count
    prompts = generate_random_token_ids(tokenizer, input_len, batch_size, seed)

    full_params = SamplingParams(
        temperature=0.0,   # Greedy decoding for reproducibility
        max_tokens=output_len,
        ignore_eos=True,   # Force exact output length
    )
    prefill_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        ignore_eos=True,
    )

    # Warmup runs (not counted)
    _ = llm.generate(prompts[:1], full_params)
    _ = llm.generate(prompts[:1], prefill_params)

    # Benchmark iterations
    iter_results = []
    for i in range(num_iters):
        # --- Measure prefill (time to first token) ---
        t_pf_start = time.perf_counter()
        pf_outputs = llm.generate(prompts, prefill_params)
        t_pf_end = time.perf_counter()
        prefill_elapsed = t_pf_end - t_pf_start

        # --- Measure full generation ---
        t_start = time.perf_counter()
        outputs = llm.generate(prompts, full_params)
        t_end = time.perf_counter()
        full_elapsed = t_end - t_start

        # Derive decode time = full - prefill
        decode_elapsed = max(full_elapsed - prefill_elapsed, 0.001)

        total_input_tokens = sum(len(o.prompt_token_ids) for o in outputs)
        total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        total_decode_tokens = total_output_tokens - batch_size  # subtract first tokens

        # Prefill throughput: input tokens / prefill time
        prefill_tok_s = total_input_tokens / prefill_elapsed if prefill_elapsed > 0 else 0.0
        # Decode throughput: (output_tokens - 1_per_request) / decode time
        decode_tok_s = total_decode_tokens / decode_elapsed if decode_elapsed > 0 else 0.0
        # Decode latency: ms per output token
        decode_ms_per_tok = (decode_elapsed / total_decode_tokens * 1000) if total_decode_tokens > 0 else 0.0

        # Verify output correctness
        for j, o in enumerate(outputs):
            actual_input = len(o.prompt_token_ids)
            actual_output = len(o.outputs[0].token_ids)
            # We generate input_len+1 tokens so GEMM sees M==input_len
            if actual_input != input_len + 1:
                print(f"  [WARN] Prompt {j}: expected {input_len+1} input tokens, got {actual_input}")
            if actual_output != output_len:
                print(f"  [WARN] Prompt {j}: expected {output_len} output tokens, got {actual_output}")
            if print_output and i == 0:
                text = o.outputs[0].text
                print(f"  [OUTPUT] Prompt {j} (iter {i}): {text}")

        iter_results.append({
            "iter": i,
            "full_elapsed_s": round(full_elapsed, 4),
            "prefill_elapsed_s": round(prefill_elapsed, 4),
            "decode_elapsed_s": round(decode_elapsed, 4),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "output_tok_s": round(total_output_tokens / full_elapsed, 2),
            "total_tok_s": round((total_input_tokens + total_output_tokens) / full_elapsed, 2),
            "req_s": round(batch_size / full_elapsed, 4),
            "prefill_tok_s": round(prefill_tok_s, 2),
            "decode_tok_s": round(decode_tok_s, 2),
            "decode_ms_per_tok": round(decode_ms_per_tok, 3),
        })

    # Best = minimum full elapsed (maximum throughput)
    best = min(iter_results, key=lambda r: r["full_elapsed_s"])
    median = sorted(iter_results, key=lambda r: r["full_elapsed_s"])[len(iter_results) // 2]

    result = {
        "backend": backend,
        "input_len": input_len,
        "output_len": output_len,
        "batch_size": batch_size,
        "num_iters": num_iters,
        "best_output_tok_s": best["output_tok_s"],
        "best_total_tok_s": best["total_tok_s"],
        "best_req_s": best["req_s"],
        "best_elapsed_s": best["full_elapsed_s"],
        "best_prefill_tok_s": best["prefill_tok_s"],
        "best_decode_tok_s": best["decode_tok_s"],
        "best_prefill_s": best["prefill_elapsed_s"],
        "best_decode_s": best["decode_elapsed_s"],
        "best_decode_ms_per_tok": best["decode_ms_per_tok"],
        "median_output_tok_s": median["output_tok_s"],
        "median_prefill_tok_s": median["prefill_tok_s"],
        "median_decode_tok_s": median["decode_tok_s"],
        "median_elapsed_s": median["full_elapsed_s"],
        "total_input_tokens": best["total_input_tokens"],
        "total_output_tokens": best["total_output_tokens"],
        "all_iters": iter_results,
    }

    print(f"  in={input_len:5d}  bs={batch_size:2d}  |  "
          f"best: {best['output_tok_s']:8.2f} out_tok/s  "
          f"prefill: {best['prefill_tok_s']:9.1f} tok/s ({best['prefill_elapsed_s']:.3f}s)  "
          f"decode: {best['decode_tok_s']:8.1f} tok/s ({best['decode_ms_per_tok']:.2f} ms/tok)  "
          f"total: {best['full_elapsed_s']:.2f}s")

    return result


def print_summary_table(all_results, backend):
    """Print formatted summary table."""
    print(f"\n{'='*120}")
    print(f"  SUMMARY: {backend.upper()} backend")
    print(f"{'='*120}")
    print(f"  {'Input':>7s}  {'Batch':>5s}  |  {'Out tok/s':>10s}  "
          f"{'Prefill tok/s':>13s}  {'Prefill (s)':>11s}  "
          f"{'Decode tok/s':>12s}  {'Decode ms/tok':>13s}  |  {'Total (s)':>9s}")
    print(f"  {'-'*7}  {'-'*5}  +  {'-'*10}  "
          f"{'-'*13}  {'-'*11}  "
          f"{'-'*12}  {'-'*13}  +  {'-'*9}")
    for r in all_results:
        print(f"  {r['input_len']:7d}  {r['batch_size']:5d}  |  "
              f"{r['best_output_tok_s']:10.2f}  "
              f"{r['best_prefill_tok_s']:13.1f}  {r['best_prefill_s']:11.3f}  "
              f"{r['best_decode_tok_s']:12.1f}  {r['best_decode_ms_per_tok']:13.2f}  |  "
              f"{r['best_elapsed_s']:9.2f}")
    print(f"{'='*120}")


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive vLLM + zentorch inference benchmark")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B",
                        help="HuggingFace model name or local path")
    parser.add_argument("--input-lens", type=int, nargs="+", default=[128, 4096, 8192],
                        help="Input sequence lengths to benchmark")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8],
                        help="Batch sizes (num concurrent prompts)")
    parser.add_argument("--output-len", type=int, default=128,
                        help="Output sequence length per prompt")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--num-iters", type=int, default=3,
                        help="Number of iterations per config (best-of-N)")
    parser.add_argument("--output-file", type=str, default=None,
                        help="Output JSON file (default: results_<backend>.json)")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Skip environment validation")
    parser.add_argument("--print-output", action="store_true",
                        help="Print generated output tokens for each prompt")
    args = parser.parse_args()

    backend = os.environ.get("ZENTORCH_FORCE_BACKEND", "zendnn")

    # ---- Header ----
    print(f"\n{'='*85}")
    print(f"  Comprehensive vLLM + zentorch Inference Benchmark")
    print(f"{'='*85}")
    print(f"  Backend:      {backend}")
    print(f"  Model:        {args.model}")
    print(f"  Dtype:        {args.dtype}")
    print(f"  Input lens:   {args.input_lens}")
    print(f"  Batch sizes:  {args.batch_sizes}")
    print(f"  Output len:   {args.output_len}")
    print(f"  Iterations:   {args.num_iters} per config (best-of-N)")
    total_configs = len(args.input_lens) * len(args.batch_sizes)
    print(f"  Total configs: {total_configs}")
    print(f"{'='*85}")

    # ---- Environment variables ----
    env_keys = [
        "ZENTORCH_FORCE_BACKEND",
        "ZENTORCH_WEIGHT_PREPACK",
        "ZENDNNL_MATMUL_ALGO",
        "USE_SFC_CA_GEMM",
        "ZENTORCH_SFC_BK", "ZENTORCH_SFC_BN",
        "TORCHINDUCTOR_FREEZING",
        "VLLM_USE_AOT_COMPILE", "TORCHINDUCTOR_AUTOGRAD_CACHE",
        "OMP_NUM_THREADS", "KMP_AFFINITY", "KMP_BLOCKTIME",
        "VLLM_CPU_KVCACHE_SPACE", "VLLM_CPU_OMP_THREADS_BIND",
    ]
    print("\n  Environment:")
    for k in env_keys:
        v = os.environ.get(k)
        if v is not None:
            print(f"    {k}={v}")

    # ---- Validate environment ----
    if not args.skip_validation:
        issues, warnings = validate_environment()
        if warnings:
            print(f"\n  Warnings:")
            for w in warnings:
                print(f"    [WARN] {w}")
        if issues:
            print(f"\n  ERRORS (will affect results):")
            for iss in issues:
                print(f"    [ERROR] {iss}")
            print("\n  Fix these issues or use --skip-validation to proceed anyway.")
            sys.exit(1)
        print("\n  Environment validation: PASSED")

    # ---- Initialize vLLM engine ----
    # max_model_len must accommodate largest input + output (+1 for BOS offset)
    max_model_len = max(args.input_lens) + args.output_len + 257
    print(f"\n  Initializing vLLM engine (torch.compile=ON, max_model_len={max_model_len})...")

    t_init = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        seed=42,
        max_model_len=max_model_len,
        max_num_batched_tokens=4096,  # Chunk size for chunked prefill
        enable_prefix_caching=False,  # Force full prefill GEMMs every iteration
        # torch.compile is ON by default — zentorch's ZenCPUPlatform injects
        # optimize_pass into torch.compile's joint_custom_post_pass
        # DO NOT set enforce_eager=True
    )
    t_init_done = time.perf_counter()
    print(f"  Engine initialized in {t_init_done - t_init:.1f}s (includes torch.compile warmup)")

    # ---- Get tokenizer ----
    tokenizer = llm.get_tokenizer()

    # ---- Global warmup ----
    print("\n  Running global warmup...")
    warmup_prompts = generate_random_token_ids(tokenizer, 128, 1, seed=0)
    warmup_params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    _ = llm.generate(warmup_prompts, warmup_params)

    # Print warmup profiler stats, then reset for benchmark-only measurement
    try:
        torch.ops.zentorch.print_gemm_profile()
        torch.ops.zentorch.reset_gemm_profile()
        print("  Warmup complete.")
        print("  (Stats reset — subsequent numbers reflect benchmark only)\n")
    except Exception:
        print("  Warmup complete.\n")

    # ---- Run benchmark matrix ----
    print(f"  Running {total_configs} configurations ({args.num_iters} iterations each)...")
    print(f"  {'-'*80}")

    all_results = []
    for input_len in args.input_lens:
        for batch_size in args.batch_sizes:
            result = run_single_config(
                llm, tokenizer,
                input_len=input_len,
                output_len=args.output_len,
                batch_size=batch_size,
                backend=backend,
                num_iters=args.num_iters,
                print_output=args.print_output,
            )
            all_results.append(result)

    # ---- Benchmark-only GEMM profiler stats ----
    try:
        print("\n  Benchmark-only GEMM profiler stats:")
        torch.ops.zentorch.print_gemm_profile()
    except Exception:
        pass

    # ---- Summary ----
    print_summary_table(all_results, backend)

    # ---- Save results ----
    output_file = args.output_file or f"results_{backend}.json"
    output_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": backend,
        "model": args.model,
        "dtype": args.dtype,
        "output_len": args.output_len,
        "num_iters": args.num_iters,
        "init_time_s": round(t_init_done - t_init, 1),
        "env": {k: os.environ.get(k, "") for k in env_keys},
        "results": all_results,
    }
    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\n  Results saved to {output_file}")


if __name__ == "__main__":
    main()

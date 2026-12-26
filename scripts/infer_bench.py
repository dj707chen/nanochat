# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Inference benchmark: measure latency, throughput, memory and bandwidth
utilization of a trained checkpoint, sweeping over the decode batch size.

This is an "eval" in its own right: intelligence metrics (CORE etc.) say
nothing about what a model costs to run. Architecture choices (GQA, sliding
windows, ...) show up here, so improvements can be judged on both axes.

Background: inference has two very different regimes.
- Prefill processes the whole prompt in parallel: big matmuls, compute-bound.
- Decode generates one token at a time: every step re-reads all weights and
  the KV cache to do a tiny amount of math, so it is memory-bandwidth-bound
  and batching is nearly free until compute saturates.
Sweeping the batch size traces out the latency <-> throughput tradeoff curve
between these regimes. MBU (model bandwidth utilization) is the decode
counterpart of training MFU: achieved bytes/sec over the peak bandwidth of
the GPU. It measures how far the implementation is from the physical ceiling.

Output: a human-readable card and table, and then the very last line of stdout
is a single compact JSON document with all of the same data, so that scripts
can consume the benchmark without parsing the pretty formatting:

    result = json.loads(subprocess.run([...], capture_output=True, text=True).stdout.splitlines()[-1])

Examples:

    # benchmark a base model checkpoint on one GPU
    python -m scripts.infer_bench -i base -g d12

    # benchmark the SFT model, custom sweep
    python -m scripts.infer_bench -i sft --batch-sizes 1,4,16,64 --decode-tokens 512

    # machine-readable: grab the last line
    python -m scripts.infer_bench -i base -g d12 | tail -1 | jq .sweep
"""

"""
[AI] KEY IDEAS for newcomers.
  - Autoregressive generation has two phases. PREFILL feeds the whole prompt through the model in one
    pass (lots of arithmetic per byte of weights read -> compute-bound). DECODE then produces one new
    token per step; each step must stream all the weights (and the KV cache of past tokens) from GPU
    memory to do very little arithmetic -> memory-bandwidth-bound.
  - The KV cache stores the attention keys/values of all previous tokens so they are not recomputed each
    step.
  - Latency metrics: TTFT = time to first token (dominated by prefill); TPOT = time per output token
    (one decode step). Throughput = tokens generated per second summed over all rows of the batch.
  - Roofline thinking: MFU = achieved FLOPs/s over the GPU's peak FLOPs/s; MBU = achieved bytes/s over
    the GPU's peak memory bandwidth. Whichever is closer to 100% tells you which resource is the
    bottleneck.
"""
import argparse
import json
import time
from typing import Any
import torch

from nanochat.common import compute_init, compute_cleanup, autodetect_device_type, get_peak_bandwidth, get_peak_flops
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine
from nanochat.gpt import GPT
from nanochat.tokenizer import RustBPETokenizer

# -----------------------------------------------------------------------------
# Measurement
# (the architecture-side cost accounting - FLOPs, KV cache bytes - lives on the
# GPT model itself: estimate_decode_flops, estimate_prefill_flops, kv_bytes_per_token, kv_read_bytes)

"""
[AI] In decode, every step reads (roughly) all parameters once, so the size of the weights in bytes sets the
bandwidth-bound floor on step time. element_size() is bytes per element (e.g. 2 for bf16, 4 for fp32).
"""
def weight_bytes(model: GPT) -> int:
    """Bytes of parameters as stored (each decode step reads all of them)."""
    return sum(p.numel() * p.element_size() for p in model.parameters())

"""
[AI] Times a single generation with `batch_size` parallel rows (all starting from the same prompt) and returns
the time-to-first-token, the wall time of every subsequent decode step, and the peak GPU memory used.
Timing correctness: CUDA kernels are launched asynchronously, so the CPU returns before the GPU has
finished. We therefore call torch.cuda.synchronize() before starting a stopwatch and before reading it;
without it we would only measure kernel *launch* time, not execution time.
"""
def bench_generate(engine: Engine, prompt_tokens: list[int], batch_size: int, decode_tokens: int, temperature: float) -> dict[str, Any]:
    """Run one timed generation. Returns dict of measurements."""
    device = engine.model.get_device()
    """
    [AI] Clear the peak-memory counter so max_memory_allocated() below reports the peak of THIS run only (it
    still includes the resident weights, since those are allocated memory too).
    """
    torch.cuda.reset_peak_memory_stats(device)
    # [AI] Drain any pending GPU work (e.g. from the previous run) so it does not leak into the timing window.
    torch.cuda.synchronize(device)

    """
    [AI] engine.generate is a Python generator: nothing runs until next() is called. Each next() yields one
    token per row (a column of `batch_size` tokens), so we can time each step individually.
    """
    generator = engine.generate(prompt_tokens, num_samples=batch_size,
                                max_tokens=decode_tokens, temperature=temperature)
    # The first next() runs the batch=1 prefill, the KV cache replication to
    # batch_size rows, and samples the first token: that is the TTFT.
    # [AI] perf_counter is a monotonic high-resolution clock, the right tool for measuring elapsed intervals.
    t_start = time.perf_counter()
    next(generator)
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t_start

    # Every subsequent next() is one decode step for all rows.
    # [AI] Per-step wall times, kept as a list so we can report the median (robust to outliers) and the total.
    step_times = []
    """
    [AI] Note: each timed step includes the model forward for the batch AND the engine's Python-side work
    (sampling, per-row bookkeeping, copying sampled ids to the CPU via .tolist()), because that is what a
    real user of Engine.generate experiences. The last next() that raises StopIteration is not recorded.
    """
    while True:
        t0 = time.perf_counter()
        try:
            next(generator)
        except StopIteration:
            break
        """
        [AI] Wait for the step's GPU work to finish before stopping the clock (see bench_generate's header
        comment).
        """
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - t0)

    """
    [AI] Highest number of bytes allocated by PyTorch on this GPU since reset_peak_memory_stats: weights + KV
    cache + activations. (PyTorch's caching allocator may reserve more than this from the driver.)
    """
    peak_vram = torch.cuda.max_memory_allocated(device)
    return dict(ttft=ttft, step_times=step_times, peak_vram=peak_vram)

"""
[AI] Builds a prompt of an exact token length. Exact length matters: prefill cost and the KV-cache size that
decode reads both scale with prompt length, so runs must be comparable.
"""
def build_prompt(tokenizer: RustBPETokenizer, num_tokens: int) -> list[int]:
    """A natural-language prompt of exactly num_tokens tokens (random ids would
    do for speed, but a real prompt keeps argmax decoding from degenerating)."""
    # [AI] A fixed English paragraph; it is repeated below to get enough tokens.
    paragraph = ("The history of science is the study of the development of science, "
                 "including both the natural and social sciences. Science is a body of "
                 "empirical, theoretical, and practical knowledge about the natural world. ")
    """
    [AI] One copy of the paragraph is well over 10 tokens, so num_tokens // 10 copies comfortably exceed
    num_tokens (the assert below guards this); the surplus is cut off by the slice at the end.
    """
    text = paragraph * (num_tokens // 10) # more than enough tokens
    # [AI] Prepend <|bos|> like a real document, then truncate to exactly num_tokens.
    tokens = tokenizer.encode(text, prepend="<|bos|>")
    assert len(tokens) >= num_tokens, "prompt text too short, increase the repetition"
    return tokens[:num_tokens]

# -----------------------------------------------------------------------------

"""
[AI] Flow: parse args -> load model -> print a static "card" of theoretical costs -> measure prefill -> sweep
the decode batch size, measuring TTFT / TPOT / throughput / MBU / MFU / VRAM -> print a table and a final
JSON line.
"""
def main() -> None:
    parser = argparse.ArgumentParser(description="Inference benchmark")
    parser.add_argument("-i", "--source", type=str, default="base", help="Checkpoint source: base|mid|sft")
    parser.add_argument("-g", "--model-tag", type=str, default=None, help="Model tag to load")
    parser.add_argument("-s", "--step", type=int, default=None, help="Step to load (default = last)")
    parser.add_argument("--prompt-tokens", type=int, default=2048, help="Prompt length for prefill")
    parser.add_argument("--decode-tokens", type=int, default=256, help="Tokens to generate per row")
    parser.add_argument("--batch-sizes", type=str, default="1,8,32,128", help="Comma-separated decode batch sizes")
    parser.add_argument("-t", "--temperature", type=float, default=0.0)
    args = parser.parse_args()

    """
    [AI] Timing relies on torch.cuda.synchronize and CUDA memory statistics, hence the CUDA-only assertion
    (MPS/CPU have different APIs). Also it is a single-GPU benchmark: running multiple ranks would contend
    and skew timings.
    """
    device_type = autodetect_device_type()
    assert device_type == "cuda", "infer_bench currently assumes a CUDA GPU (for timing and VRAM measurement)"
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    assert ddp_world_size == 1, "infer_bench is a single GPU benchmark, run without torchrun"

    model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    config = model.config
    engine = Engine(model, tokenizer)

    # Clamp the prompt so prompt + decode fits in the training context
    """
    [AI] The model was trained with a maximum context of sequence_len tokens, so prompt + generated tokens must
    fit.
    """
    max_prompt = config.sequence_len - args.decode_tokens
    prompt_len = min(args.prompt_tokens, max_prompt)
    if prompt_len < args.prompt_tokens:
        print(f"note: clamping prompt to {prompt_len} tokens so prompt+decode fits sequence_len={config.sequence_len}")
    prompt_tokens = build_prompt(tokenizer, prompt_len)

    # ------------------------------------------------------------------------
    # Static card: inference cost implied by the architecture, before measuring
    device_name = torch.cuda.get_device_name(device)
    """
    [AI] Peak memory bandwidth (bytes/s) and peak FLOPs/s are looked up by GPU name from a table; for unknown
    GPUs they are float('inf'), which is why they are turned into None in the JSON payload later.
    """
    peak_bw = get_peak_bandwidth(device_name)
    peak_flops = get_peak_flops(device_name)
    total_vram = torch.cuda.get_device_properties(device).total_memory
    """
    [AI] Static, analytical costs (nothing measured yet): weight bytes, parameter count, KV-cache bytes stored
    per token (per row), and KV bytes actually read per decode step at a representative mid-generation
    context length.
    """
    w_bytes = weight_bytes(model)
    num_params = sum(p.numel() for p in model.parameters())
    kv_store = model.kv_bytes_per_token()
    """
    [AI] Context grows during decode from prompt_len to prompt_len + decode_tokens; use the midpoint as
    representative.
    """
    context_mid = prompt_len + args.decode_tokens // 2 # representative decode context
    """
    [AI] Sliding-window attention layers only read the last `window` tokens of the cache, so this can be
    smaller than kv_store * context_mid (see GPT.kv_read_bytes).
    """
    kv_read = model.kv_read_bytes(context_mid)
    # tokens/sec ceiling at batch 1: every step must at least re-read weights + KV
    """
    [AI] Roofline bound for batch 1: a step cannot be faster than (bytes that must be moved) / (bandwidth), so
    tokens/s <= peak_bw / (weights + KV read). Real runs land below this because of launch overhead,
    Python, etc.
    """
    ceiling_bs1 = peak_bw / (w_bytes + kv_read)
    # how many rows of full-context KV fit next to the weights
    """
    [AI] Rough capacity estimate: VRAM left after the weights, divided by the KV cache of one full-context row.
    It ignores activations and allocator overhead, so it is an upper bound.
    """
    max_rows = int((total_vram - w_bytes) / (kv_store * config.sequence_len))

    print("=" * 100)
    print(f"Model: {args.source} {meta.get('model_tag', '')} (step {meta['step']}) | "
          f"depth {config.n_layer}, dim {config.n_embd}, heads {config.n_head}, kv heads {config.n_kv_head} (GQA)")
    print(f"GPU: {device_name} | peak bandwidth {peak_bw/1e12:.2f} TB/s | peak compute {peak_flops/1e12:.0f} TFLOPS | VRAM {total_vram/2**30:.0f} GiB")
    print("-" * 100)
    """
    [AI] Count parameters per dtype (a model can mix e.g. bf16 and fp32 tensors); this explains the weight
    size.
    """
    dtype_counts: dict[str, int] = {}
    for p in model.parameters():
        dtype_name = str(p.dtype).replace("torch.", "")
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + p.numel()
    param_dtypes = ", ".join(f"{n:,} {dtype_name}" for dtype_name, n in sorted(dtype_counts.items()))
    print(f"Parameters: {num_params:,} ({param_dtypes}) | weight bytes as stored: {w_bytes/2**20:.0f} MiB")
    print(f"KV cache: {kv_store:,} bytes/token stored | {kv_read:,} bytes read/step at context {context_mid} "
          f"(window pattern {config.window_pattern})")
    print(f"Theoretical decode ceiling at batch 1: {ceiling_bs1:,.0f} tok/s | "
          f"max ~{max_rows:,} full-context rows in VRAM")
    print("=" * 100)

    # Everything printed above also goes into the final JSON line for scripts
    """
    [AI] Collect everything in one dict; json.dumps(payload) on the last line makes the output
    machine-readable.
    """
    payload = {
        "source": args.source,
        "step": meta["step"],
        "model_config": meta["model_config"],
        "gpu": device_name,
        # None (not Infinity) for unknown GPUs, so the last line stays valid JSON
        "peak_bandwidth_bytes_per_sec": peak_bw if peak_bw != float("inf") else None,
        "total_vram_bytes": total_vram,
        "num_params": num_params,
        "param_dtypes": dtype_counts,
        "weight_bytes": w_bytes,
        "kv_bytes_per_token": kv_store,
        "kv_read_bytes_per_step": kv_read,
        "context_mid": context_mid,
        "peak_flops_per_sec": peak_flops if peak_flops != float("inf") else None,
        "decode_flops_per_token": model.estimate_decode_flops(context_mid),
        "ceiling_bs1_tok_per_sec": round(ceiling_bs1, 1) if ceiling_bs1 != float("inf") else None,
        "max_full_context_rows": max_rows,
        "prompt_tokens": prompt_len,
        "decode_tokens": args.decode_tokens,
        "temperature": args.temperature,
        "sweep": [],
    }

    # ------------------------------------------------------------------------
    # Prefill measurement: batch 1, a single decode step, so TTFT ~= prefill time.
    # Prefill is compute-bound, so MFU (not MBU) is its distance from the roofline.
    """
    [AI] Warmup: the first call pays one-time costs (CUDA context / kernel loading, cuBLAS heuristics,
    allocator growth, lazy initializations) that would pollute the measurement. Its result is discarded;
    we then time a second run.
    """
    bench_generate(engine, prompt_tokens, 1, 2, args.temperature) # warmup
    """
    [AI] Batch 1 with only 2 new tokens: the first next() (= TTFT) is dominated by processing the full prompt,
    so TTFT is a good estimate of the prefill time.
    """
    prefill_result = bench_generate(engine, prompt_tokens, 1, 2, args.temperature)
    prefill_time = prefill_result["ttft"]
    """
    [AI] MFU = (FLOPs the prefill must do) / time / (GPU peak FLOPs/s), as a percentage. The FLOP count is
    analytical (GPT.estimate_prefill_flops), not a hardware counter. Prefill is compute-bound, so MFU is
    the relevant gauge.
    """
    prefill_mfu = 100 * model.estimate_prefill_flops(prompt_len) / prefill_time / peak_flops
    # [AI] Prompt tokens processed per second during prefill.
    prefill_tok_per_sec = prompt_len / prefill_time
    print(f"Prefill (batch 1, {prompt_len} tokens): {prefill_tok_per_sec:,.0f} tok/s | MFU {prefill_mfu:.1f}%")
    payload["prefill"] = {
        "tok_per_sec": round(prefill_tok_per_sec, 1),
        "mfu_percent": round(prefill_mfu, 2),
        "time_sec": round(prefill_time, 6),
    }

    # ------------------------------------------------------------------------
    # Measured sweep over batch sizes. Decode reads all weights + KV every step:
    # MBU is the distance from the bandwidth roofline (binds at small batch),
    # MFU the distance from the compute roofline (binds at large batch).
    """
    [AI] Sweep over decode batch sizes. At small batch, decode is bandwidth-bound: the weights are read once
    per step no matter how many rows there are, so extra rows are nearly free and throughput rises almost
    linearly. At large batch the arithmetic (and per-row KV reads) start to dominate and the curve
    flattens; TTFT and TPOT grow.
    """
    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]
    header = f"{'batch':>6} {'TTFT ms':>9} {'TPOT ms':>9} {'tok/s':>10} {'MBU %':>7} {'MFU %':>7} {'VRAM GiB':>9} {'steps':>6}"
    print(header)
    print("-" * len(header))
    """
    [AI] For each batch size: one short warmup run (new tensor shapes can trigger new kernel
    selections/allocations), then one timed run.
    """
    for batch_size in batch_sizes:
        # warmup (cublas autotune, allocator warm, attention kernels)
        bench_generate(engine, prompt_tokens, batch_size, 8, args.temperature)
        # timed run
        result = bench_generate(engine, prompt_tokens, batch_size, args.decode_tokens, args.temperature)
        step_times = result["step_times"]
        num_steps = len(step_times)
        if num_steps == 0:
            print(f"{batch_size:>6}  all rows terminated during warmup?! skipping")
            continue
        """
        [AI] TPOT (time per output token = one decode step for all rows): the median is used instead of the
        mean so a few slow steps (GC pauses, allocator events) do not distort it.
        """
        tpot = sorted(step_times)[num_steps // 2] # median decode step time
        """
        [AI] Aggregate decode throughput: total tokens produced (rows * steps) over the total time of those
        steps. This excludes prefill/TTFT, so it measures the steady-state decode rate.
        """
        tok_per_sec = batch_size * num_steps / sum(step_times)
        # MBU: bytes each decode step must move, over what the GPU can move
        # [AI] Per step we must read the weights once (shared by all rows) plus every row's KV cache.
        bytes_per_step = w_bytes + batch_size * kv_read
        """
        [AI] Model bandwidth utilization (%): achieved bytes/s / peak bytes/s. An approximation: it counts only
        weights and KV reads and ignores activation traffic.
        """
        mbu = 100 * (bytes_per_step / tpot) / peak_bw
        # MFU: FLOPs each decode step must do, over what the GPU can do
        # [AI] FLOPs scale with the number of rows (each row decodes one token per step).
        flops_per_step = batch_size * model.estimate_decode_flops(context_mid)
        mfu = 100 * (flops_per_step / tpot) / peak_flops
        vram_gib = result["peak_vram"] / 2**30
        """
        [AI] We expect decode_tokens - 1 timed steps (the first token is counted in TTFT); fewer means all rows
        hit an end-of-sequence token early.
        """
        note = "" if num_steps == args.decode_tokens - 1 else f" (early stop @ {num_steps})"
        print(f"{batch_size:>6} {result['ttft']*1e3:>9.1f} {tpot*1e3:>9.2f} {tok_per_sec:>10,.0f} "
              f"{mbu:>7.1f} {mfu:>7.2f} {vram_gib:>9.2f} {num_steps:>6}{note}")
        payload["sweep"].append({
            # [AI] Structured copy of the table row (rounded for readable JSON).
            "batch_size": batch_size,
            "ttft_sec": round(result["ttft"], 6), # microsecond resolution, plenty for wall clock
            "tpot_sec": round(tpot, 6),
            "tok_per_sec": round(tok_per_sec, 1),
            "mbu_percent": round(mbu, 2),
            "mfu_percent": round(mfu, 4), # decode MFU is tiny at small batch, keep the signal

            "peak_vram_bytes": result["peak_vram"],
            "decode_steps": num_steps,
        })

    # The last line of stdout is the machine-readable version of the whole run
    print("-" * len(header))
    """
    [AI] json.dumps with no indent -> a single line, so `tail -1` / splitlines()[-1] gives exactly this
    document.
    """
    print(json.dumps(payload))

    compute_cleanup()

if __name__ == "__main__":
    main()

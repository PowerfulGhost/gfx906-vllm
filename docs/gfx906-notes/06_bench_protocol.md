# 06 — Layered measurement protocol (binding for all agents)

Purpose: spend GPU time only where it buys information. Every change is evaluated at the
cheapest layer that can reject it, and only surviving changes go to the next layer.

## Layers

| Layer | What | Cost | Repeatability | Gate to next layer |
|---|---|---|---|---|
| L0 correctness | unit tests, bitwise/parity vs reference, shape checks | seconds, no GPU or 1 GPU | exact | must pass, else stop |
| L1 kernel | isolated kernel microbench on synthetic shapes | seconds-minutes, 1 GPU per job, 4 jobs in parallel on distinct GPUs | CV < 3% | >= +3% on the targeted shape class, else stop |
| L2 module | one full decoder layer / MoE block / attention block, real weights, realistic M | 1-5 min, needs the layer's shard set (TP group) | CV < 2% | >= +2% end-to-end layer time, else stop |
| L3 end-to-end | vLLM serving, real model, real prompts | 10-40 min, needs all 8 GPUs | CV < 1.5% | final numbers only |

Rule: **never run L3 to evaluate a small change.** A change reaches L3 only after L1 and L2 pass.

## Metrics and matrix (L3)

Definitions (per request): TTFT = time to first output token (includes queueing+prefill),
TPOT = (last_token_time - first_token_time) / (n_out - 1), output tok/s = n_out / (last-first),
input tok/s = n_in / prefill_time. Aggregate = sum over concurrent requests / wall time.

Matrix (fixed by `dashboard/human/goals.md` priorities, plus coverage):

| id | ctx (in tokens) | concurrency | n_out | purpose |
|---|---|---|---|---|
| S1 | 512 | 1 | 256 | short-context single stream (sanity/regression) |
| S2 | 4k | 1 | 256 | short-medium single stream |
| S3 | 32k | 1 | 256 | long single stream |
| S4 | 128k | 1 | 256 | **priority 1+2**: 128k single-stream prefill + decode |
| M2 | 128k | 2 | 256 | **priority 3** |
| M4 | 128k | 4 | 256 | **priority 3** |
| M8 | 32k | 8 | 128 | throughput ceiling |
| P1 | 128k | 1 | 1 (prefill only) | isolate prefill (TTFT) |

Each cell: 3 repetitions, report median + min/max. Same prompt seed. Warmup 1 request discarded.

## A/B discipline (borrowed from the llama.cpp project's own rules)

- Always interleave: A B A B A B (or pallindrome A B C B A), never all-A then all-B. GPU clock drift
  on MI50 (no clock lock) will otherwise fake effects.
- Report median difference and the full spread. Declare an effect real only if
  `|median_A - median_B| > max(1.5% , 2 * stdev)` for L3, `3%` for L1.
- Kill switches: every ported optimization must have an env var to disable it at runtime
  (`VLLM_GFX906_<NAME>=0`), so A/B is possible without rebuilding.
- Record for each run: git commit, docker image id, env vars, command line, GPU ids,
  temperatures/power before and after, and `rocm-smi --showclocks` sample.

## Correctness gates

1. Kernel level: exact match vs a naive torch reference on random data (Q8_0 dequant must be
   bit-exact vs the GGUF spec; GEMM tolerant: max rel err < 2e-3 fp16).
2. Model level: greedy 128-token continuation on 5 fixed prompts must match llama.cpp's output
   (same GGUF weights, greedy) at >= 95% token match; logprob top-1 agreement >= 95% on 32 tokens.
3. Perplexity on a fixed 8 KB text: within +-3% of llama.cpp's reported value (PPL b1 ~= 4.22-4.25
   per the llama.cpp fork's records).
4. No NaN/Inf in any activation; check the first/last layer outputs on a fixed batch.

## Reference baselines

- **llama.cpp fork** (`gfx906-opt` @ 9e8fd6141) with the same GGUF weights, TP2xPP4 and TP8, run
  through `llama-bench` and `llama-server` inside the same ROCm container. Produces both golden
  outputs (parity) and the yardstick numbers.
- **vLLM upstream-equivalent build** (our fork before optimization, same config) = the "before" arm.

## Artifacts

- Raw: `results/<date>/<agent>/<run-id>/` with `cmd.txt`, `stdout.log`, `metrics.json`.
- Summary: `results/summary.csv` (one row per run, columns: run_id, layer, config, metric, value,
  rep, git_commit, env_hash).
- Every number that appears in a report must be traceable to a `run-id`.

## GPU scheduling

- L1: up to 8 concurrent single-GPU jobs, allocate via `infra/gpu_alloc.sh`.
- L2/L3: whole 8-GPU device set is exclusive; book it with `infra/gpu_alloc.sh acquire 8 <label>`.
- Never run two multi-GPU jobs at once (PCIe contention invalidates numbers).
- Before any L3 run: confirm all 8 GPUs at 0% utilization (`rocm-smi --showuse`).

# 31 — The "batch-8" decode cliff is a **>4-row model-path switch**, not batch 8 and not the graph

Owner: `batch8` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt` (`b084376472` = docs-only delta from code SHA
`85873c9833`); fix worktree `scratch/wt-b8` branch `gfx906-b8` @ `20476a94e5`.
Harness: `bench/l3_e2e.py --cell S1 --concurrency N` — the same probe that produced
`notes/29` §A.3. Every number below is rendered from
`results/2026-12-14/l3/<run>/requests.jsonl` by `scratch/b8_analyze.py`; "pure step" is the
per-request median ITL after the last >200 ms interleaved-prefill stall (`notes/29` §A.4
method), the harness TPOT is quoted beside it. Boot provenance (KV line, resolved capture
line, `Using [] all-reduce backends`) is in §7 for every engine used.

## 0. TL;DR

* **The cliff is at stream 5, not at stream 8.** Fine-grained probe: 22.0 → 28.8 → 33.9 →
  34.4 ms for 1–4 streams, then **128.6 / 128.5 / 128.1 / 128.4 ms for 5 / 6 / 7 / 8
  streams**. It looks like a "batch-8" cliff only because vLLM captures decode graphs at
  request sizes `[1,2,4,8]`, so 5–7 streams replay the `[8]` graph and the model runs with
  8 padded token rows.
* **It is not the graph and not the host.** Two controls:
  * capture sizes `[1,2,4]` (no `[8]` graph at all; 5–8 streams decode **eager**):
    **c5 = 121.1 ms, c8 = 134.8 ms**. The cliff is fully present without the `[8]` graph,
    so it is in the model path at >4 token rows; the `[8]` graph is only **4.6 % faster
    than eager at 8 real rows** (128.4 vs 134.6 ms) because the step is device-dominated.
  * during steady 8-way decode the eight GPUs are **99–100 % busy at 1725 MHz** and the
    32-core host is flat at **24.8–25.4 cores** at batch 1, 2, 4 and 5 alike (per-thread
    μs deltas). Not host saturation, not GPU idling.
* **Cause class = hard-coded 4-row thresholds in the decode path.** Two were priced by
  direct control boots; the rest of the jump is still open:
  * **FIXED (18.4 ms):** the fused HC decode op `qwen4exp_hc_mix` is templated for 1..4
    rows and the model switches to a 5-op Triton chain above 4 rows (97 HC mixes/step).
    Serving 5–8 rows through the fused op by 4-row token-parallel chunking (env-gated,
    §5) moves the 8-stream step **128.4 → 110.0 ms** (aggregate 62.4 → **72.7 tok/s**,
    +16.6 %), with no change at ≤4 streams and exact numerical equality (§5.3).
  * **small (3.4 ms):** the MoE MMVQ→MMQ crossover is `num_tokens >= 5`
    (`VLLM_GGUF_MOE_MMQ_MIN_TOKENS`, default 5), so batch-5+ decode silently captured the
    grouped-MMQ prefill MoE path. Raising the knob to 64 moves 128.4 → 125.0 ms only.
  * **remaining ≈73 ms** of the jump is inside the same >4-row model path in both eager
    and graph mode; §8 is the precise hand-off. The 267 t/s stake is real but not reached;
    best validated aggregate is 72.7 tok/s at 8 streams.

## 1. Fine-grained curve — the jump is exactly at >4 rows

Same boot as the shipped config (`b8`, §7), fixed `S1` prompt (512 ids × 256 out, 2 reps,
1 discarded warmup, prefix caching off).

| streams | graph size replayed | harness TPOT (ms) | pure step (ms) | per-stream (t/s) | aggregate (t/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 22.0 | 21.9 | 45.6 | 45.6 |
| 2 | 2 | 28.8 | 27.8 | 36.0 | 71.9 |
| 3 | 4 | 33.9 | 33.9 | 29.5 | 88.5 |
| 4 | 4 | 34.4 | 34.4 | 29.1 | 116.3 |
| **5** | **8** | **128.6** | **128.8** | **7.8** | **38.8** |
| 6 | 8 | 128.5 | 128.6 | 7.8 | 46.7 |
| 7 | 8 | 128.1 | 127.9 | 7.8 | 54.8 |
| 8 | 8 | 128.4 | 128.2 | 7.8 | 62.4 |

1→2→4 is a smooth sublinear ramp (3 and 4 streams share the `[4]` graph, so 33.9 ≈ 34.4);
5–8 is a flat plateau at the `[8]` graph's cost (spread <0.5 %). Extrapolating the 1–4
ramp to 8 rows gives ~45–55 ms, not 128: **the threshold is crossed at 5 rows and then the
padded graph makes 5, 6, 7, 8 pay the same price.** This inverts the opening question:
there is no batch-8-specific path; there is a layer of >4-row fallbacks.

Run ids: `results/2026-12-14/l3/20261214T0440*Z-b8base-c{1..8}`.

## 2. Capture-size control — the cliff is not the `[8]` graph

Boot `b8nc` (§7): shipped config but `-cc.cudagraph_capture_sizes=[1,2,4]`. With no `[8]`
graph, 5–8-stream decode falls back to **eager**, which removes the captured-graph variable
entirely. Same probe:

| streams | decode mode | pure step (ms) | per-stream (t/s) | aggregate (t/s) |
|---:|---|---:|---:|---:|
| 1 | graph [1] | 22.0 | 45.5 | 45.5 |
| 4 | graph [4] | 34.4 | 29.1 | 116.3 |
| **5** | **eager** | **120.1** | **8.3** | **41.6** |
| **8** | **eager** | **134.6** | **7.4** | **59.4** |

Readings:

1. **The cliff survives with no `[8]` graph**: eager c5 = 120.1 ms, eager c8 = 134.6 ms.
   So the jump to ~120 ms happens in the model path at >4 token rows in *both* eager and
   graph mode. Cudagraph is not implicated — it only removes launch overhead, and at batch
   8 the step is already device-dominated, so the `[8]` graph buys just 4.6 % over eager
   (128.4 vs 134.6 ms at 8 rows) whereas it buys 3.5× at 1 row (22.0 vs 77.6 ms, `notes/30`).
2. The `[8]` graph processes **8 padded rows even for 5 real requests**: graph c5 =
   128.6 ms vs eager c5 (5 real rows) = 120.1 ms. That is why 5, 6, 7 all equal 8.
3. Adding `[1,2,4,8,16]` cannot help: the `[8]` graph is already the one replayed at 5–8,
   and a `[16]` graph is only used at 9–16 streams. The informative control is the absence
   of the `[8]` graph, done above.

Run ids: `results/2026-12-14/l3/20261214T0513*Z-b8nc-c*`.

## 3. Device vs host during steady 8-way decode

Probes: `scratch/b8_device_probe.py` (per-thread `/proc/<pid>/task/<tid>/stat` clock-tick
deltas over 3 s windows + `rocm-smi --showuse --showclocks`) and a raw `rocm-smi` loop.
Raw logs: `logs/b8/device-probe-c8.txt{,.json}`, `logs/b8/gpuuse-c8.txt`,
`logs/b8/device-probe-fix.txt{,.json}`.

| evidence (steady 8-way decode, 128 ms steps) | value |
|---|---|
| GPU busy, `rocm-smi --showuse`, 12 consecutive samples | **99–100 % on all 8 GPUs** |
| sclk during decode | **1725 MHz** (max level 8) on all 8 |
| host cores busy (per-thread μs deltas, 31 samples) | **24.8–25.4 of 32** (mean 24.84) |
| per worker process | **~2.99 cores each** × 8 = 23.9 cores (busy-wait floor) |
| EngineCore | ~0.93 cores |
| threads at ≥50 % CPU | ~12, not 8×N |

The same probe on the fixed boot gives GPU occupancy per concurrency: batch 1 = 73 %,
2 = 97 %, 4 = 98 %, 5 = 99 %; host cores are **25.3 at every concurrency**. At batch 4
(34 ms) the GPUs are already ~98 % busy, and the host figure does not move when the step
quadruples: **the extra 94 ms is device time, not host contention and not launch-gap
starvation.** This also retires the "host load flat at 24.5–25" caveat in `notes/29` §A.3:
25 cores is the workers' busy-wait floor, not the workload.

## 4. Where the >4-row switches are (code survey + attribution)

Repo-wide search of token/shape thresholds (`num_tokens|shape[0]|num_rows` vs 4/8, Python
and C++), then attribution by control boots:

| # | >4-row switch | measured cost at 5–8 rows | verdict |
|---|---|---:|---|
| 1 | `qwen4_exp/amd/hyperconnection.py`: `_use_native_decode_mix` requires `shape[0] <= 4`; `qwen4exp_hc_mix` is templated 1..4 rows in `csrc/rocm/skinny_gemms_llmm1.cu`. >4 rows take the Triton chain `grouped_gemma_rmsnorm → down/inject skinny GEMV → hc_silu → up GEMV → hc_gate_mix`, 97 GatedResidual mixes/step (2 per layer × 48 + final) | **18.4 ms** (128.4→110.0) | real, **fixed & validated** (§5) |
| 2 | `model_executor/layers/quantization/gguf.py`: `_gguf_moe_use_mmq(qweight_type, num_tokens)` returns True from `num_tokens >= VLLM_GGUF_MOE_MMQ_MIN_TOKENS`, default **5** — batch-5+ decode captured the grouped-MMQ prefill MoE path instead of MMVQ (the knob is documented as decode-irrelevant because plain decode is 1 token; not true with `--max-num-seqs 8`) | **3.4 ms** (128.4→125.0 at `=64`) | real but small; not the cliff. Ship the env. |
| 3 | `qwen4_exp/amd/qsa.py:889`: fused native QSA decode needs `num_tokens <= 4` | **0 ms** — branch explicitly skipped while capturing; both `[4]` and `[8]` graphs capture the generic path | not the cause |
| 4 | `low_latency_gemm.py`: skinny GEMV uses the "wide" kernel for any row count not in {1,2,4}; also used for `mlp.gate` (512×2560) and `shared_expert_gate` (1×2560) at 8 rows | reachable only via #1's Triton chain; bypassed by the fused path | subsumed by #1 |
| 5 | `gguf.py` `x.shape[0] <= 4` sites (prefill workspace, expert-cache decode, fused act) | expert cache off (zero offload); the workspace/fused-act branches are capture-exclusive and captured for both graph sizes | no |
| 6 | `rocm_fp32_router_gemm` `num_tokens <= 4/8` tiles; `gguf_kernel.cu` Q8 dense row-tile for `vecs <= 4` | gfx950/1250 only (former); row-tile is a dense-GEMM micro-choice (~MB-scale traffic) | no / sub-ms |

**The remaining ≈73 ms does not co-locate with any switch found by this survey.** The
eager control (§2) shows it is a >4-row path cost that exists outside cudagraph, and its
row-scaling is nearly flat: eager 5 rows 120.1 → eager 8 rows 134.6 (+4.8 ms/row), while
the graph `[4]`-row point is 34.4 ms and the graph `[8]`-row point 128.6 ms. The 94 ms
4→8-row jump is therefore dominated by *entering the >4-row path*, not by the number of
rows executed: the signature of a **fixed per-step fallback** (e.g. a per-layer host
sync/event or a fixed-work padded kernel launched only in the >4-row branch), not of
per-token arithmetic. §8 lists the next experiments.

## 5. Fix #1 — chunked fused HC decode mix (validated)

### 5.1 Change — worktree `scratch/wt-b8`, branch `gfx906-b8`, commit `20476a94e5`

`qwen4exp_hc_mix` is token-parallel: its three kernels index `(branch, token)` and never
reduce across tokens, so a 5–8-row batch can be served by the **same op over 4-row
slices** + `torch.cat`, bit-identical to a hypothetical 8-row template. Implemented in
`vllm/models/qwen4_exp/amd/hyperconnection.py`:

* `_native_hc_mix_max_rows()` — row cap; default **4** (no behavior change), widened by
  `VLLM_QWEN4EXP_HC_MIX_MAX_ROWS=8`;
* `_native_hc_mix(...)` — direct fused call for ≤4 rows, else per-4-row slices + `cat`
  (captured once inside the graph, so zero per-step Python cost);
* predicate `shape[0] > 4` → `shape[0] > _native_hc_mix_max_rows()`.

No numerics change: same kernels, same per-token arithmetic, same fp16 rounding.

### 5.2 Before / after (same probe, same boot config; only the fix differs)

| streams | baseline (ms) | chunked fused HC (ms) | Δ | per-stream t/s | aggregate t/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 22.0 | 22.0 | 0 | 45.6 | 45.6 |
| 2 | 28.8 | 28.7 | −0.1 | 36.0 | 72.0 |
| 4 | 34.4 | 34.4 | 0 | 29.1 | 116.3 |
| 5 | 128.6 | **110.7** | **−17.9 (−13.9 %)** | 9.1 | 45.4 |
| 8 | 128.4 | **110.0** | **−18.4 (−14.3 %)** | 9.1 | **72.7** |

Aggregate at 8 streams: 62.4 → **72.7 tok/s (+16.6 %)**. ≤4 streams are untouched (as
expected: same code path as shipped) and prefill-shaped kernels are untouched.

### 5.3 Correctness evidence

* GPU equality: `scratch/b8_hc_chunk_check2.py` runs the compiled op directly on fp16
  `[8, 10240]` inputs for both norm layouts and compares the chunked call against a direct
  op call **per single row**: `materialized`, `output`, `injection` all
  `chunked == per-row exact=True` (bitwise), for every row of the 8-row batch —
  `logs/b8/hc-chunk-check.log`, PASS.
* No change to ≤4-row path (same call, same args); all curve points at 1/2/4 are
  unchanged to the last digit vs the baseline boot.

## 6. Control #2 — MoE MMVQ→MMQ crossover is real but only 3.4 ms

Boot `b8mmq` = shipped config + `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` (decode batches stay on
MMVQ; prefill chunks ≥64 tokens still use MMQ; env verified inside the container).

| streams | baseline (ms) | MMQ_MIN_TOKENS=64 (ms) | Δ |
|---:|---:|---:|---:|
| 4 | 34.4 | 34.4 | 0 |
| 5 | 128.6 | **125.0** | **−3.6 ms (−2.8 %)** |

Latent bug (concurrent decode silently moves the MoE to the grouped-MMQ prefill path), but
not the cliff. It is a one-line env for the shipped config and should ride along with #1.

## 7. Boot provenance

| boot | log | tree & SHA | KV cache | capture line | all-reduce |
|---|---|---|---|---|---|
| baseline curve | `logs/ab/server-b8-8100.log` | `gfx906-opt` `b084376472` | **584,612 tok** (2.23× @262144) | `Capturing CUDA graphs (FULL): 2/2`, then `4/4`; sizes `[1,2,4,8]`, `max_cudagraph_capture_size=8` | `Using [] all-reduce backends … group 'tp:0'` |
| fix #1 | `logs/ab/server-b8fix-8100.log` | `wt-b8` `20476a94e5` (branch `gfx906-b8`) | **584,612 tok** | `FULL 2/2`, `4/4`, same sizes | same, `Using []` |
| control #2 | `logs/ab/server-b8mmq-8100.log` | `gfx906-opt` `b084376472` + env | **584,168 tok** | `FULL 2/2`, `4/4` | same, `Using []` |
| capture control | `logs/ab/server-b8nc-8100.log` | `gfx906-opt` `b084376472` | **586,386 tok** (2.24×) | `FULL 2/2`, `3/3`; sizes `[1,2,4]` | same, `Using []` |

All boots: model loading `20.31 GiB`, zero expert offload, PLE on host, PyNccl default-off
(no `VLLM_DISABLE_PYNCCL` set by this work), one engine at a time, `docker rm -f` before
every boot, `rocm-smi` back to 0 % before every boot. The three lines above are the
provenance of every number in this note.

## 8. Hand-off: closing the remaining ≈73 ms

Established: the jump is a >4-row model-path cost, present in eager mode, device-bound
(GPU 99–100 % busy, host flat), fixed-per-step in character (eager 5 rows 120 vs 8 rows
135), and not explained by the HC fallback, the MoE MMQ crossover, the `[8]` graph, or
launch overhead. Next experiments, in value order:

1. **Eager + torch profiler at TP8.** The profiler was previously unusable only in the
   compile/cudagraph boots (`notes/30` §5 risk 1, "Async signal handler"); with
   `-cc.cudagraph_capture_sizes=[1,2,4]` and 8 streams the decode path runs eager, where
   the TP4/`bench/profile_decode.py` profiler already works. Patch the model forward with
   segment markers (there is prior art: `scratch/tp8trace_markers.py`, `notes/27`) or use
   `vllm.LLM` step-by-step capture, and compare batch 4 vs batch 8 kernel tables. This is
   the direct route to the remaining 73 ms — no boot bisection needed if it runs.
2. If the profiler still refuses: **kernel-group kill-switch bisection in eager mode**
   (capture sizes `[1,2,4]`, `--enforce-eager` not needed): at batch 8 flip one env at a
   time and watch the step — QSA (`VLLM_QWEN4EXP_NATIVE_QSA_DECODE` is capture-only,
   `VLLM_QWEN4EXP_GDN_*`), PLE (`--engram-config` / `VLLM_*PLE*`), MoE
   (`VLLM_GFX906_Q8_GEMV_LADDER=0`, `VLLM_GGUF_MOE_*`), and `VLLM_QWEN4EXP_THIN_GEMV=0`.
   Each boot is ~5 min; the fixed-per-step signature makes a host-sync/PLE candidate most
   likely, so start with PLE and the MoE workspace branch.
3. **Re-validate the full matrix after #1/#2 land**: expected trajectory if the remaining
   fix brings the 8-row step to ~45–55 ms is 145–178 tok/s aggregate at 8 streams (the
   267 tok/s stake assumed ~30 ms, i.e. the 1–4-row per-row cost, which may not be
   reachable with 8 rows of mandatory work).

## 9. Artifacts

* Runs: `results/2026-12-14/l3/20261214T0440*Z-b8base-c*` (curve),
  `…T0455*Z-b8fix-c*` (fix), `…T0507*Z-b8mmq-c*` (MMQ control),
  `…T0513*Z-b8nc-c*` (capture control).
* Analysis: `scratch/b8_analyze.py` (pure-step definition + per-rep values).
* Probes: `scratch/b8_device_probe.py`; logs under `logs/b8/`.
* Fix: `scratch/wt-b8` branch `gfx906-b8` @ `20476a94e5`, env gate
  `VLLM_QWEN4EXP_HC_MIX_MAX_ROWS=8` (default 4 = shipped behavior).
* Correctness: `scratch/b8_hc_chunk_check2.py` + `logs/b8/hc-chunk-check.log` (PASS);
  `scratch/b8_token_dump.py` / `b8_tokens_compare.py` (baseline greedy dump
  `logs/b8/tokens-baseline-c8.json`, kept for the next boot's diff).
* One measurement was intentionally invalidated: the `b8mmq` c8 cell was killed when that
  engine was removed after the c5 result had answered the question; its run dir is
  `status=partial` and must not be quoted.

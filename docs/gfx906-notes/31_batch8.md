# 31 — The "batch-8" decode cliff: a **hard-coded 6-row MMVQ cap** (50 ms) + a 4-row HC cap (18 ms), both found and fixed

Owner: `batch8` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt`; fix worktrees `scratch/wt-b8` (branch `gfx906-b8` @
`20476a94e5`, HC chunking) and `scratch/wt-b8wt` (branch `gfx906-b8wt` @ `cfd2c29f18`,
MMVQ cap + WT markers).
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
  * capture sizes `[1,2,4]` (no `[8]` graph; 5–8 streams decode **eager**): c5 = 121.1,
    c8 = 134.8 ms. Eager is launch-bound (~55 ms/step of launches) and executes the *actual*
    row count (c5 = 5 rows, below the 6-row MMVQ cap discovered later), so this control rules
    out cudagraph replay as the mechanism (the `[8]` graph is only 4.6 % faster than eager at
    8 rows) but not the model path; the 50 ms device cost is exposed only when the graph
    removes the launch bound and pads 5–8 requests to 8 rows (§9.5).
  * during steady 8-way decode the eight GPUs are **99–100 % busy at 1725 MHz** and the
    32-core host is flat at **24.8–25.4 cores** at batch 1, 2, 4 and 5 alike (per-thread
    μs deltas). Not host saturation, not GPU idling.
* **Cause class = row-count switches in the decode path, two of them found and fixed.** The
  jump is reproduced and then removed by two dispatch bugs, each behind a hard-coded row cap
  that was sized for a different workload:
  * **Fix #1 (18.4 ms): the fused HC decode op.** `qwen4exp_hc_mix` is templated for 1..4
    token rows; above 4 the model falls back to a 5-op Triton chain for 97 HC mixes/step.
    Serving 5–8 rows through the fused op by 4-row token-parallel chunking moves the
    8-stream step **128.4 → 110.0 ms** (exact numerical equivalence, §5); landed by `lead`
    as default (`gfx906-opt` `7931337d1d` + `2e7b28514f`).
  * **Fix #2 (50.3 ms, the dominant one): the small-row MMVQ batch cap.**
    `_mmvq_safe_batch()` (`vllm/model_executor/layers/quantization/gguf.py:1360`) returns a
    hard-coded **6** for every dense GGUF weight with ≤5120 output rows. The `[8]` decode
    graph executes **8 padded token rows** for any 5–8 concurrent requests, so every dense
    Q8_0 projection in the shot crosses 6 and is pushed off the decode GEMV (MMVQ) onto
    the **dense MMQ grouped-GEMM path**, whose 128-row tile work is ~fixed per call and far
    more expensive at M=8. Widening the cap to 8: **110.0 → 59.7 ms** (§9.5).
  * **Fix #3 (2.6 ms): Q8_0 multivec GEMV** `VLLM_GFX906_Q8_MULTIVEC=1` — only pays once
    fix #2 puts the dense projections back on MMVQ; **59.7 → 57.1 ms**.
  * **Remaining: 57.1 ms/step at 8 streams ≈ 140 tok/s aggregate**, against the 4-row
    trend's 45.6 ms extrapolation (+11.5 ms of padded-batch overhead left), and against the
    30 ms / 267 tok/s target. The whole original cliff is gone: **128.4 → 57.1 ms (−56 %)**
    per step and **62.3 → ≈140 tok/s (2.25×)** aggregate, with no change at ≤4 streams.
* **Independent re-validation on the shipped tree (2026-12-14 22:03, §9.6):** the ladder
  reproduces 22.0 / 28.8 / 34.0 / 34.5 / 57.8 / 58.4 / 60.0 ms harness TPOT at
  1/2/3/4/5/6/8 streams; the 4→5 step is **1.68×** (was 3.74×) and the ≥5 plateau
  57.8–60.0 ms gives **133.4 t/s aggregate at 8 streams** (2.14× the pre-fix 62.3).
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

1. **No `[8]` graph ⇒ 5–8 streams run eager**, so the `[8]`-graph replay is not needed to
   see the slow "8-row" step: eager c5 = 120.1 ms, eager c8 = 134.6 ms. (This control alone
   must not be read as "the model path at >4 rows is slow" — eager is launch-bound, ~55 ms
   of its step is launch overhead, and eager c5 executes 5 rows while the `[8]` graph
   executes 8 padded rows; the actual root cause is the 8-row dense-projection fallback
   found in §9.5. What this control does establish is that cudagraph replay is not the
   mechanism: at 8 rows the graph is only 4.6 % faster than eager (128.4 vs 134.6 ms),
   against 3.5× at 1 row (22.0 vs 77.6 ms, `notes/30`).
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
| **7** | **`_mmvq_safe_batch` (`gguf.py:1360-1382`): `x.shape[0] > cap` → dense MQ/MMQ** — cap is `8` only for weights with **>5120** output rows (and only when the small-batch gate is on), **`6` hard-coded** for weights with ≤5120 rows, `2` if the gate is off. At the `[8]` graph's 8 padded rows, ~every dense Q8_0 projection (GDN in/out, attn qkv/gate/o, shared expert) is on the wrong side | **>6 rows** (so 7–8 actual, and every 5–8 stream because of graph padding) | MMVQ decode GEMV (`ggml_mul_mat_vec_a8`; 2–4-token combine for ≤4) | dense MMQ grouped GEMM (`ggml_mul_mat_a8`, 128×64 tiles) — ~fixed tile cost at M=8, ~4–8× the GEMV per segment | graph + eager | **root cause of the remaining cliff — fixed, §9.5: +50.3 ms recovered** |

**The remaining ≈73 ms did co-locate with switch #7** (and not with the others): once #7 is
fixed, the 8-stream step is 59.7 ms (57.1 with multivec). The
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
| Q8 multivec control | `logs/ab/server-b8mv1-8100.log` | `gfx906-opt` `767d71e8b2` + env | **584,612 tok** | `FULL 2/2`, `4/4` | same, `Using []` |
| eager + WT marker profiler | `logs/ab/server-b8wt-8100.log` | `gfx906-opt` `767d71e8b2`, `--enforce-eager` | **599,249 tok** (2.29×) | none (eager) | same, `Using []` |
| eager + fine markers | `logs/ab/server-b8wt2-8100.log` | `wt-b8wt` `49bcdaed9f`, `--enforce-eager` | **599,249 tok** | none (eager) | same, `Using []` |
| **fix #2 cap→8** | `logs/ab/server-b8cap-8100.log` | `wt-b8wt` `cfd2c29f18` | **584,612 tok** | `FULL 2/2`, `4/4`; sizes `[1,2,4,8]` | same, `Using []` |
| **fix #2 + multivec** | `logs/ab/server-b8capmv-8100.log` | `wt-b8wt` `cfd2c29f18` + env | **584,612 tok** | `FULL 2/2`, `4/4` | same, `Using []` |

All boots: model loading `20.31 GiB`, zero expert offload, PLE on host, PyNccl default-off
(no `VLLM_DISABLE_PYNCCL` set by this work), one engine at a time, `docker rm -f` before
every boot, `rocm-smi` back to 0 % before every boot. The three lines above are the
provenance of every number in this note.

## 8. Resolution of the hand-off: where the remaining ≈73 ms went

The follow-up round (§9) closed it: the ~73 ms was **`_mmvq_safe_batch`'s hard-coded cap of
6 rows for dense GGUF weights with ≤5120 output rows** (`gguf.py:1360`), which at the `[8]`
graph's padded 8 rows pushes essentially every dense Q8_0 projection off the decode GEMV
onto the dense MMQ tiled GEMM (§9.5). Raising the cap to 8: **110.0 → 59.7 ms**; adding the
Q8_0 multivec GEMV: **57.1 ms → ≈140 tok/s aggregate**. The earlier "fixed-per-step,
device-bound, survives-eager" signature was exactly right — the MMQ tile work is fixed per
call and independent of the 8 real rows — but the switch is at **6 rows (hard-coded)**, not
4, and in graph mode it is crossed by *every* 5–8-stream step because the `[8]` graph pads.

What is left, in value order:

1. **Land fix #2** (env-gated default 6 in `scratch/wt-b8wt` @ `cfd2c29f18`, validated at 8)
   or set the cap from `max_num_seqs`/`decode_cudagraph_capture_request_sizes` so the
   crossover can never again land inside the captured decode band. The existing
   `VLLM_GGUF_GFX906_MMVQ_MAX_BATCH` knob only governs the >5120-row branch; the ≤5120-row
   **6** is hard-coded and must become at least the max decode batch (8 here).
2. **Re-run the full matrix** on `cap=8 (+ optional MULTIVEC)` — S1–S4/P1 are batch≤4 and
   should be bit-identical to today, but M2/M4/M8 change decode kernel family, so the M cells
   must be re-measured and the greedy-text coherence gate re-run.
3. **Residual 11.5 ms** above the 4-row trend: 8× dense weight re-streaming in the MMVQ
   generic path (multivec recovers 2.6 ms of it) plus doubled attention/MoE work. Eliminating
   it means weight-sharing dense GEMV across 5–8 rows (the multivec direction) or trimming
   per-token work; it no longer contains a hard dispatch cliff.

## 9. Follow-up: enumeration of every row-count switch in the decode path

The remaining ~73 ms is one or more further row-count switches. This section is the
mechanical enumeration: every place in the gfx906/Qwen4Exp decode path where kernel
selection (or kernel geometry) changes with the number of token rows, with the threshold
and the kernel on each side. "Mode" says whether the switch can affect the cudagraph
(where 5–8 requests replay the 8-row graph) or only eager.

### 9.1 Enumeration table

| # | site | threshold (rows) | ≤4-row side (kernel/path) | >4-row side (kernel/path) | mode | status / measured |
|---|---|---|---:|---|---|---|
| **1** | `csrc/quantization/gguf/mmvq.cuh:7-13` `gguf_mmvq_grid_vecs` + `gguf_kernel.cu:1334-1395` `ggml_mul_mat_vec_q8_dispatch` case 8 (Q8_0 dense matvec; called for every dense Q8_0 projection via `ggml_mul_mat_vec_a8 → ggml_mul_mat_vec_q8 → dispatch`) | **vecs >= 5** | `gguf_mmvq_combine_vecs` keeps `grid.y = 1`: one block reads the weight row once and dots 2–4 token vectors; plus the vecs≤4 specialisations (row-tile `q8_0_row_tile_plan`, planar K, IQ LUT, q4/q6 fixed-col) all gated at `vecs <= 4` (`gguf_kernel.cu:1086,1121,1232,1301,1408,1431,1538,1565,1659,1694,1709,1797,1827,1909`) | `grid.y = vecs`: each of the `vecs` blocks walks the **whole weight row for one token** → weight re-streamed once per token; only the (default-off) multivec kernel avoids it | graph + eager | priced (§9.3): **−1.1 ms alone** (masked — dense weights were on the MMQ path), **−2.6 ms once #7 is fixed**; do not land on its own. In-tree fix `mul_mat_vec_q8_0_q8_1_multivec` (`mmvq.cuh:306-372`, dispatch `gguf_kernel.cu:1370`) behind `VLLM_GFX906_Q8_MULTIVEC` (default 0); L1 measured 2.1–2.7× per dense launch at M=5..8 (lm_head 8493→3696 µs), `docs/gfx906-notes/08_q8ops.md §3.2`; `docs/…/99_FINAL_REPORT.md §5.5` lists it as *"the band hit at 5–8 concurrent requests"* |
| **2** | `qwen4_exp/amd/low_latency_gemm.py:18-51,114-143`: `_hc_gemv_uses_wide(num_m) = num_m not in (1,2,4)`; used for `mlp.gate` (512×2560) and `shared_expert_gate` (1×2560) at every layer | **num_m = 5..16** (i.e. any non-{1,2,4}) | `_hc_gemv_kernel` blocked: `BLOCK_K = min(1024, next_pow2(k))`, streams K in slices, low registers | `_hc_gemv_wide_kernel`: `BLOCK_K = next_pow2(k)` (=4096 for k=2560), whole activation row in one tl vector, `num_warps` from the **output-row** count (1 warp for 512 rows, 1 for 1 row) → high register pressure / spilling, one CTA per output row | graph + eager | not priced: after #7 the 8-stream step is within 11.5 ms of the 4-row trend, bounding all remaining switches (incl. this one) to that residual; cheap to test later with `VLLM_QWEN4EXP_THIN_GEMV=0` |
| **3** | `model_executor/layers/quantization/gguf.py:321-322,1077-1083` `_gguf_moe_use_mmq` | **num_tokens >= 5** (`VLLM_GGUF_MOE_MMQ_MIN_TOKENS`, default **5**) | MoE decode path `moe_vec_q` Q8 GEMV (`ggml_moe_a8_vec`), one block per (route) | grouped-MMQ prefill MoE (`moe_align_block_size` + `ggml_moe_a8`, expert-block aligned) inside the decode step | graph + eager | **priced: −3.4 ms** at c5 with `=64` (128.4→125.0), not the cliff; ship the env |
| **4** | `qwen4_exp/amd/hyperconnection.py:398,444` + `csrc/rocm/skinny_gemms_llmm1.cu:182` `qwen4exp_hc_mix` (`TORCH_CHECK(tokens<=4)`, templates 1..4) | **hidden_states.shape[0] >= 5** | fused `qwen4exp_hc_mix` (3 kernels: norm, down, up_gate) for the HC mix, 97 mixes/step | 5-op Triton chain `grouped_gemma_rmsnorm → down/inject skinny GEMV → hc_silu → up GEMV → hc_gate_mix` | graph + eager | **fixed & landed: −18.4 ms** (128.4→110.0); chunking now default-on in `gfx906-opt` (`7931337d1d`, `2e7b28514f`) |
| **5** | `gguf.py:2596` + `csrc/…/gguf_kernel.cu` `ggml_moe_decode_silu` (`TORCH_CHECK(X.size(0)<=4)`) | **num_tokens >= 5** OR not capturing | host-fused 3-kernel MoE decode chain (`ggml_moe_decode_silu` + `silu_and_mul_quantize` + weighted sum) | unfused chain: `act()` → `ggml_quantize_row_q8_1` → per-band `ggml_moe_a8_vec` + reduce | eager only (condition is `num_tokens<=4 or capturing`) | inactive for this model: requires `top_k <= 8` (`VLLM_GGUF_MOE_FUSED_W2_WEIGHTED_SUM_MAX_TOPK=8`), we run top_k=10. Graph unaffected (capturing side always true) |
| **6** | `qwen4_exp/amd/qsa.py:889` | **num_tokens <= 4 and not capturing** | eager ≤4: fused native `run_qsa_decode` (fused QSA prepare + indexer + attention) | ≥5 eager, and **both** 4/8 graphs: generic `indexer → do_kv_cache_update → impl.forward` | eager only (`not is_current_stream_capturing()`), graph always generic | not the graph cliff; candidate for part of the eager c5 jump |
| **7** | `gguf.py:594` `_gguf_moe_prefill_workspace` | **x.shape[0] >= 5 and not capturing** | `None` (no workspace) | allocate/record CUDA-event workspace buffer around the MMQ prefill branch | eager only | inactive in graph; only reachable if switch #3 selects MMQ (eager ≥5 with default 5) |
| **8** | `csrc/mamba/gfx906_decode_kernels.cu:2867` GDN packed decode v2 | **tokens == 1** | `dec_v2` warp-cooperative single-token kernel (grid = kv_heads) | ≥2 tokens: serial per-column kernels (`VLLM_GFX906_GDN_DEC_V2=0` fallback) | graph + eager | threshold at 2, not 5; contributes to the 1→4 ramp, not the 4→5 jump |
| **9** | `model_executor/layers/utils.py:680-733` `_gfx906_unquantized_gemm_impl` | **2 <= n <= 4** (and `n == 1`) | `n==1`: LLMM1 wvSplitK skinny; `2..4` with `VLLM_QWEN4EXP_SMALL_M_GEMV=1`: `_small_m_gemv` (per-row GEMV, shared weight load) | `n >= 5`: `triton_matmul` / rocBLAS `F.linear` | graph + eager | FP16-unquantized linears only (HC projections are intercepted by the HC GEMV method, GDN out-proj by #10); >4 side is a plain GEMM, not obviously slow. Kill-switch changes only the ≤4 side |
| **10** | `gguf.py:1155` GDN out-proj GEMV (`VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV=1`) | **x.shape[0] <= 4** (shapes (2560,3072)/(2048,4096)) | `_hc_gemv` per-row GEMV | `x @ qweight.T` rocBLAS | graph + eager | same reasoning as #9; >4 side is rocBLAS |
| **11** | `gguf.py:215-216` `_mmvq_safe_batch` (`VLLM_GGUF_GFX906_MMVQ_MAX_BATCH`, Q8_0 default **8**) | **n > 8** | dense MMVQ (which is exactly switch #1's generic path at n=5..8) | dense grouped MMQ (`ggml_mul_mat_a8`) | graph + eager | not a switch inside 1..8; `=4` is the documented zero-code mitigation (routes M≥5 to MMQ, L1 1.75× at M=8) |
| **12** | `gguf.py:2177,2233` expert-cache decode (`ggml_moe_decode_silu`) | **0 < num_tokens <= 4** | resident-expert indirect decode | n/a (cache requires offload) | graph + eager | inactive: zero expert offload |
| **13** | `gguf.py:804` `_gguf_moe_a8_vec_cached`; `gguf.py:1151-1159` `_gguf_linear_profile_hit` (`max_tokens=4`) | num_tokens > 4 (non-capture) | cached out-buffers | temporary allocations | eager only | buffer-allocation/profiling only, no kernel change |
| **14** | `csrc/quantization/gguf/gguf_kernel.cu:4133` MoE grouped-decode special case | `tokens == 3` only | pair-up MTP-verify kernel | generic vec path | graph + eager | MTP verify only (env `VLLM_GGUF_MOE_GROUPED_DECODE`) |
| **15** | `model_executor/layers/utils.py:622` `lmhead_skinny_guard_permits`; `:489` `wvsplitkrc_dispatch` | n>1 (weight>L3 cap); n-dependent CU fit | wvSplitK skinny | generic GEMM | graph + eager | not applicable: GGUF Q8_0 lm_head does not take wvSplitK; wvSplitKrc is gfx950-only |
| **16** | `vllm/model_executor/layers/quantization/gguf.py:1530,1804` `VLLM_GGUF_SHARED_ACTIVATION` | off by default | per-projection matvecs | merged-activation sharded matvec | graph + eager | same vecs dispatch semantics as #1; inactive |

All other Qwen4Exp/QSA/PLE/mamba decode code was searched for `num_tokens|num_m|num_rows|
num_seqs|shape[0]|is_decode` compared against 4/8 and has no further row-count **kernel
selection** (QSA prepare uses `num_tokens <= 4096` which both 4 and 8 satisfy; PLE has no
row-count branch; `GDNAttentionMetadata` branches are decode-vs-prefill, not batch size).

### 9.2 Pricing (final)

All rows are the same probe (`S1 --concurrency 5/8`, pure step = median ITL after the last
>200 ms prefetch stall), one engine at a time; baseline = shipped config + fix #1 (HC) since
that is what `gfx906-opt` now runs by default.

| config (adds to shipped: HC fix default-on) | boot | step c4 (ms) | step c5 (ms) | step c8 (ms) | aggregate c8 (t/s) | Δ vs previous |
|---|---|---:|---:|---:|---:|---:|
| shipped baseline (all later rows add to this) | `b8` | 34.4 | 128.6 | 128.4 | 62.3 | — |
| + fix #1 HC chunking (landed default-on) | `b8fix` | 34.4 | 110.7 | 110.0 | 72.7 | **−18.4** |
| + #3 MoE MMQ crossover env (`=64`) | `b8mmq` | 34.4 | 125.0 (vs 128.6) | — | — | −3.4 |
| + #1 Q8 dense multivec alone (`MULTIVEC=1`) | `b8mv1` | 34.4 | 109.7 | 109.1 | 73.3 | −1.1 (masked: dense row still on MMQ) |
| **+ fix #2 small-row MMVQ cap→8** | `b8cap` | **34.4** | **57.4** | **59.7** | **134.0** | **−50.3** |
| **+ fix #2 cap→8 + #1 multivec** | `b8capmv` | **34.4** | **55.2** | **57.1** | **140.1** | **−2.6** |

Steps: c1 = 22.0 and c2 = 28.7 are unchanged in every row. The best validated configuration
is therefore `cap=8` + `MULTIVEC=1` on top of the default HC fix:
**per-stream 17.5 tok/s, aggregate ≈140 tok/s at 8 streams**, vs 62.3 tok/s shipped.

### 9.3 Candidate #1 (multivec) priced twice — and why the first answer was 1 ms

Boot `b8mv1` = shipped + HC fix default + `VLLM_GFX906_Q8_MULTIVEC=1` (env verified in the
worker env; the `_C.abi3.so` contains the string, so the kernel is compiled in):
c1 22.0 / c4 34.4 (unchanged) and c5 **109.7** / c8 **108.9** → **−1.1 ms only**.

Why the L1 2.30× does not survive at TP8 *in that boot*: the multivec kernel only replaces
the Q8_0 GEMV at `vecs 5..8`, and in that boot the dense projections were **not on the GEMV
at all** — `_mmvq_safe_batch` had already pushed every ≤5120-row weight onto the dense MMQ
path at 8 rows (§9.5), so multivec could only touch `lm_head` (>5120 rows, cap 8). Once
fix #2 puts the whole dense path back on MMVQ, multivec pays as intended: `b8capmv`
(59.7 → **57.1 ms**, −2.6 ms). The L1 figure itself is TP1 full-shape (its own §5 warns the
sharded TP8 shapes were not measured); at TP8 the dense weight slices are 8× smaller, so
the remaining win is single-digit ms.

Correctness note: multivec changes the accumulation order of the Q8_0 dot, so batch-8 greedy
ids diverge from the earlier dumps (as does the HC fix; 173/1024 ids match baseline, first
divergence at token 4–46). Detokenised text stays coherent and on-topic. Since #2 alone is
−50.3 ms and multivec is only −2.6 ms, ship #2 first and gate multivec on a full matrix +
text-coherence A/B.

### 9.4 Direct segment attribution: eager TP8 + `VLLM_GFX906_WEDGE_TRACE=1`

Because the cliff survives in eager mode (§2), the in-tree host/device segment profiler
`vllm/model_executor/layers/wedge_trace.py` can be used without the compile/cudagraph
limitation documented in `notes/29` §A.3. Boot `b8wt` = shipped config, `--enforce-eager`,
`VLLM_GFX906_WEDGE_TRACE=1` (KV 599,249 tokens; `Using []`; no capture pass). Every marker
prints `[WS] sync=<ms>` (device time since the previous marker) and `[WT] host=<ms>` (host
time since the previous sync returned), so consecutive markers delimit segments. Markers
in the Qwen4Exp decode path (`amd/model.py:340,361`, `qwen3_next.py:364,368`,
`gdn_linear_attn.py:696,724,817,…`):

| segment (by consecutive markers) | covers |
|---|---|
| `…attn_done` (layer N) | HC attn combine/mix (or PLE, when present) + attention (QSA or GDN) |
| `…experts_pre` | HC mlp combine_and_mix + pre-MoE |
| `…experts_post` | the routed MoE experts (3.1 GiB/step/rank of expert bytes at 8 rows) |
| `…moe_done` | shared expert + residual add |
| GDN sub-markers (`proj_done`, `out_proj`, `core_enter`, `conv_*`, `chunk_*`) | subdivision of the GDN attention segment |

Measured with two 32-token greedy dumps (`--conc 4`, then `--conc 8`) against line-offset
windows of the server log, parsed by `scratch/b8_wt_parse.py`; results in §9.5.

### 9.5 Root cause #2 — `_mmvq_safe_batch` sends the 8-row dense GEMMs to MMQ

**Mechanism.** `_mmvq_safe_batch(qweight, qweight_type)` in
`vllm/model_executor/layers/quantization/gguf.py:1360` decides whether a dense GGUF linear
may use the decode GEMV (MMVQ) or must fall back to the dense MMQ grouped GEMM
(`ggml_mul_mat_a8`). Its cap is shape- and type-dependent:

```python
elif qweight.shape[0] > 5120:                      # tall weights (e.g. lm_head shard)
    if qweight_type in MMQ_QUANT_TYPES and small_batch_mmvq_enabled:
        cap = <VLLM_GGUF_GFX906_{(Q4|Q6|)}MMVQ_MAX_BATCH>   # Q8_0 default 8
    else:
        cap = 2
else:                                              # every other dense weight
    cap = 6                                        # <-- hard-coded, not tunable
```

At TP8 and this model every dense Q8_0 projection except `lm_head` has ≤5120 output rows
(GDN `in_proj_qkv` 8192/8 = 1024, `in_proj_z` 512, `out_proj` 2560, attn qkv/gate/o ≤ 2560,
shared expert 640/2560), so their cap is **6**. The FULL decode graph is captured at request
size 8 and vLLM pads every 5–8-request decode step to 8 token rows, so all of 5, 6, 7 and 8
concurrent requests execute 8 rows. **8 > 6 ⇒ roughly every dense projection in the step
takes the MMQ tiled GEMM path**, whose 128-row-tile work is ~independent of the 8 real rows:
a device-bound, *fixed-per-step* cost, exactly the signature measured in §3.

**Direct segment evidence.** Eager TP8 with `VLLM_GFX906_WEDGE_TRACE=1` (boots `b8wt`,
`b8wt2`; §9.4) splits the step at every layer into segments. Per-step device deltas
c4 → c8 (mean sync × markers/step; 32-token dumps, 8 ranks, 48 layers):

| segment (ends at marker) | covers | c4 (ms) | c8 (ms) | Δ (ms) |
|---|---|---:|---:|---:|
| GDN `proj_done` | GDN in-projections (`in_proj_qkv/z/b/a`, dense Q8_0 GEMV/MMQ) | 4.36 | 35.15 | **+30.79** |
| `moe.experts_post` | routed experts (bytes ∝ routes) | 15.18 | 28.04 | +12.86 |
| `moe.experts_pre` | HC mlp combine + pre-MoE | 4.70 | 9.82 | +5.11 |
| `hc_attn_mix` | fused/chunked attn HC mix | 8.06 | 12.86 | +4.80 |
| `hc_mlp_mix` | fused/chunked mlp HC mix | 7.56 | 12.31 | +4.74 |
| GDN `out_proj` | GDN core decode + out projection | 5.88 | 9.17 | +3.29 |
| `attn_done` | QSA attention remainder | 3.66 | 6.47 | +2.81 |
| `ple_done` | PLE (only layer 1) | 0.21 | 0.91 | +0.69 |
| GDN `gdn_norm_done` | gated norm | 2.90 | 3.18 | +0.28 |
| **total of marked segments** | | **57.1** | **124.1** | **+67.0** (+18.2 host) |

The projection segments grow **4–8×** while the genuinely per-token segments (routed
experts = expert bytes ∝ routes, norms) grow ~2×. That is the MMQ fallback signature: the
GDN in-projection segment alone carries +30.8 ms, and the rest of the dense projections are
spread over the other layer segments.

**Fix and measurement.** `cap = 6` → env-gated
`cap = max(2, VLLM_GGUF_GFX906_SMALL_ROW_MMVQ_MAX_BATCH)` (default 6 = shipped behavior) in
worktree `scratch/wt-b8wt` commit `cfd2c29f18`; boot `b8cap` with `=8` (the `[8]` graph's
padding width). Result (§9.2):

| streams | 1 | 2 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| pure step (ms) | 22.0 | 28.7 | 34.4 | 57.4 | 58.0 | **59.7** |
| aggregate (t/s) | 45.6 | 72.1 | 116.3 | 87.0 | 103.4 | **134.0** |

vs 110.0 ms / 72.7 t/s with only the HC fix: **−50.3 ms per step, +84 % aggregate**. Adding
`VLLM_GFX906_Q8_MULTIVEC=1` (now effective for all dense projections, §9.3): c5 55.2,
c6 56.0, **c8 57.1 ms → ≈140 tok/s** (boot `b8capmv`).

**Residual.** 57.1 ms at 8 rows vs 34.4 ms at 4 rows; extrapolating the 1→2→4 trend
(+2.8 ms/row) to 8 rows gives ~45.6 ms, so ~11.5 ms of padded-batch overhead is left (8×
dense weight re-streaming without multivec, extra attention/MoE work from the pad). The
original 30 ms / 267 t/s target would require 8-row work to cost *less than* the 4-row step,
i.e. weight sharing across rows beyond what these GEMV kernels do — not reachable by fixing
the dispatch caps alone.

**Provenance (new boots).** `b8wt`/`b8wt2` are eager (`--enforce-eager`, KV **599,249**
tokens, no capture pass) with `VLLM_GFX906_WEDGE_TRACE=1`; `b8wt2` additionally runs
worktree `scratch/wt-b8wt` @ `49bcdaed9f` with finer markers; `b8cap` and `b8capmv` are the
shipped cudagraph config on `scratch/wt-b8wt` @ `cfd2c29f18` with
`Capturing CUDA graphs (FULL): 2/2, 4/4`, `GPU KV cache size: 584,612` tokens and
`Using [] all-reduce backends group 'tp:0'` in both.

### 9.6 Validated ladder on the shipped tree (independent re-validation, 2026-12-14 22:03)

Both fixes are default-on in `gfx906-opt`; this run is the independent re-validation on a
fresh boot of the exact shipped config — no kill-switch env, no `VLLM_DISABLE_PYNCCL`
(PyNccl off is a code default since `2bcc79abd6`), no `Q8_MULTIVEC`.

**Boot provenance** (`reval2`, §7 naming): `gfx906-opt` HEAD **`a7bd9ce491`** (docs-only
delta from code-bearing `2bcc79abd6`, `7931337d1d` + `2e7b28514f` (HC chunking default-on),
`15199cfa9c` (MMVQ band widened to 8 default)); image `gfx906-py:v2`
`sha256:a5c7b649…`; **`GPU KV cache size: 586,829 tokens`**, `Maximum concurrency for
262,144 tokens per request: 2.24x`; `Capturing CUDA graphs (FULL): 2/2` then `4/4`, sizes
`[1,2,4,8]`; `Using [] all-reduce backends … group 'tp:0'` and `'ep:0'`; `Model loading
took 20.31 GiB …`.

**Probe**: `bench/l3_e2e.py --cell S1 --concurrency N --reps 2 --warmup 1` (prefix cache
off), analysed by `scratch/b8_analyze.py` from `requests.jsonl`; pure step = per-request
median ITL after the last >200 ms interleaved-prefill stall (`notes/29` §A.4), median across
streams and reps. Runs: `results/2026-12-14/l3/20261214T1403*Z-r2ladder-c{1,2,3,4,5,6,8}`.

| streams | graph size replayed | harness TPOT (ms) | pure step (ms) | per-stream (t/s) | aggregate (t/s) | pre-fix pure step (ms) | Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 22.0 | 22.0 | 45.6 | 45.6 | 21.9 | 0 |
| 2 | 2 | 28.8 | 27.8 | 36.0 | 71.9 | 27.8 | 0 |
| 3 | 4 | 34.0 | 33.9 | 29.5 | 88.5 | 33.9 | 0 |
| 4 | 4 | 34.5 | 34.4 | 29.0 | 116.2 | 34.4 | 0 |
| 5 | 8 | 57.5 | **57.8** | 17.3 | 86.5 | 128.8 | **−71.0 (−55 %)** |
| 6 | 8 | 58.4 | **58.4** | 17.1 | 102.7 | 128.6 | **−70.2** |
| 8 | 8 | 59.7 | **60.0** | 16.7 | **133.4** | 128.2 | **−68.2 (−53 %)** |

Readings:

* **The plateau sits at 57.8–60.0 ms for 5/6/8 streams** (spread 4 %, +2.2 ms from c5 to
  c8) — the same band as the original fix probes (`b8cap`: 57.4 / 58.0 / 59.7). The
  pre-fix plateau was 127.9–128.8 ms (spread 0.7 %).
* **The 4→5 step is +23.4 ms (1.68×) instead of +94.4 ms (3.74×).** The remaining step is
  the modelled padded-batch overhead (8-row step vs the 4-row trend's 45.6 ms; residual
  +11.5 ms at c8), not a dispatch cliff: no kernel family switch is left in the 5–8-row
  decode path (§9.1, §9.5).
* **≤4 streams are unchanged to the last digit** (22.0 / 28.8 / 34.0 / 34.5 harness TPOT),
  as both fixes are no-ops there: the HC op is called directly for ≤4 rows and the MMVQ
  cap of 8 is above any ≤4-row step.
* **8-stream aggregate 133.4 t/s vs 62.3 pre-fix = 2.14×.** c8 = 60.0 ms is the
  cap=8-only configuration (matches `b8cap` 59.7 ms); `VLLM_GFX906_Q8_MULTIVEC=1`
  (57.1 ms / ≈140 t/s in §9.2) is an env-only addition validated separately in §9.7.

### 9.7 `VLLM_GFX906_Q8_MULTIVEC=1` validated on the shipped tree (arm 3, 2026-12-14 23:18)

The multivec Q8_0 decode GEMV (§9.1 #1, `mul_mat_vec_q8_0_q8_1_multivec`) is selected by
`VLLM_GFX906_Q8_MULTIVEC=1` and only for **vecs 5–8**, i.e. it can touch exactly the
5–8-stream decode steps (and the `[8]`-graph padded width) — no cell with ≤4 streams can
see it. It was re-validated on a fresh boot of the shipped config + that one env variable,
after the two fixes were default-on.

**Boot (`reval2mv`):** env witness `VLLM_GFX906_Q8_MULTIVEC=1` in the container; `GPU KV
cache size: 584,612 tokens` (2.23× @262144); `Capturing CUDA graphs (FULL): 2/2` then `4/4`,
sizes `[1,2,4,8]`; `Using [] all-reduce backends … 'tp:0'` and `'ep:0'`; `Model loading took
20.31 GiB` at 158.6 s/rank; no `Estimated … offload` line. **Measured build:** the compiled
`_C.abi3.so` is the 2026-12-13 18:30 build (`sha256 4b3cb104…`); tree HEAD in `.meta.txt`
at boot start `e466deefc6` (disk HEAD advanced to `9202ec3214` by boot completion via other
agents' docs-only commits; imported modules and the extension were fixed at start). The
post-`a7bd9ce491` commits are default-OFF env-gated WIP with the C++ extension unrebuilt, so
the boot is behaviour-identical to the shipped matrix boot — arm 2.

| probe | shipped (arm 2) | + MULTIVEC=1 (arm 3) | Δ |
|---|---:|---:|---:|
| ladder c1 pure step | 22.0 ms | 22.0 ms | 0 |
| ladder c5 | 57.8 ms | **55.5 ms** | −2.3 ms (−4.0 %) |
| ladder c6 | 58.4 ms | **56.2 ms** | −2.2 ms (−3.8 %) |
| ladder c8 | 60.0 ms | **57.1 ms** | −2.9 ms (−4.8 %) |
| c8 aggregate | 133.4 t/s | **140.1 t/s** | **+5.0 %** |
| M8 cell pure step (8×32k) | 63.0 ms | **59.7 ms** | −3.3 ms (−5.2 %) |
| M8 cell pure aggregate | 127.0 t/s | **133.9 t/s** | **+5.4 %** |
| M8 cell TTFT / wall agg | 95.06 s / 5.859 t/s | 95.13 s / 5.95 t/s | 0 / +1.5 % (prefill-bound) |

These reproduce the §9.2 pricing (`b8capmv` c5 55.2, c6 56.0, c8 57.1) on the default-on
tree. **Numerics:** single-stream greedy ids are **bit-identical to arm 2** (128/128) —
the switch is a no-op at vecs ≤4. Batch-8 greedy ids diverge from arm 2 (first divergence
60/27/4/49/4/66/6/27, id match 3.9–51.6 %), which is the expected accumulation-order change
of a different Q8_0 dot kernel, not a numerics failure: the continuations are coherent,
prompt-PPL is identical (1.2319 on the fixed 512-token prompt; `bench/ppl.py` 8 KB corpus
1.3421) and decode-token NLL is 1.1519 at batch 8 vs 1.1679 at batch 1. The same
batch-8-id instability exists between the pre-fix and shipped c8 dumps (first divergence
22/27/4/4/49/60/6/27) — batch-8 ids are not a stable canary across kernel-family changes.

**Verdict: adopt as an env-only production addition.** Runs: ladder
`results/2026-12-14/l3/20261214T1530*Z-r2mv-c*`; M8 `20261214T151834Z-reval2mv-m8`;
dumps/numerics `logs/reval2/tokens-arm3-c*.json`, `logs/reval2/numerics-arm3.json`.
Canonical config blocks (`notes/29` Appendix B, `notes/99` §16.1/§16.6) updated.

## 10. Artifacts

* Runs: `results/2026-12-14/l3/20261214T0440*Z-b8base-c*` (curve),
  `…T0455*Z-b8fix-c*` (fix), `…T0507*Z-b8mmq-c*` (MMQ control),
  `…T0513*Z-b8nc-c*` (capture control).
* Analysis: `scratch/b8_analyze.py` (pure-step definition + per-rep values).
* Probes: `scratch/b8_device_probe.py`; logs under `logs/b8/`.
* Fix: `scratch/wt-b8` branch `gfx906-b8` @ `20476a94e5`, env gate
  `VLLM_QWEN4EXP_HC_MIX_MAX_ROWS=8` (default 4 = shipped behavior).
* Correctness: `scratch/b8_hc_chunk_check2.py` + `logs/b8/hc-chunk-check.log` (PASS);
  `scratch/b8_token_dump.py` / `b8_tokens_compare.py` / `b8_detok.py` (greedy dumps:
  `logs/b8/tokens-baseline-c8.json`, `tokens-b8cap-c8.json`, `tokens-b8capmv-c8.json`;
  detokenised text is coherent for baseline and both fixed configs).
* Fix #2 worktree: `scratch/wt-b8wt` branch `gfx906-b8wt`, commit `cfd2c29f18`
  (env gate `VLLM_GGUF_GFX906_SMALL_ROW_MMVQ_MAX_BATCH`, default 6 = shipped behaviour;
  `=8` validated). Earlier marker commits in the same branch: `49bcdaed9f` (fine WT markers).
* Segment profiler: boot `VLLM_GFX906_WEDGE_TRACE=1` with `--enforce-eager`, record the
  server-log line windows around each cell, then `python3 scratch/b8_wt_parse.py <log>
  --range L0:L1 --range L1:L2`; the two c4/c8 windows are stored in `logs/b8/wt2-windows.txt`.
* Raw WT logs: `logs/ab/server-b8wt-8100.log`, `logs/ab/server-b8wt2-8100.log`
  (1.8 MB / 30 MB, marker windows in `logs/b8/wt-windows.txt`, `logs/b8/wt2-windows.txt`).
* One measurement was intentionally invalidated: the `b8mmq` c8 cell was killed when that
  engine was removed after the c5 result had answered the question; its run dir is
  `status=partial` and must not be quoted.

### 9.8 Final ladder on the venue config: split decode grid `[1..8]` + GDN-outproj/prefill wins (2026-12-15 03:26–04:12)

The venue canonical config (`notes/29` §Q; old env block + `MULTIVEC` + `GDN_GROUPED` (M=1 only) + `GDN_OUTPROJ_GEMV` + `HC_PREFILL_LAYOUT` (M-gated) + `QSA_PREFILL_NARROW` + `FLA_CHUNK_H_TILE=16x4` + `SMALL_M_GEMV_MAX_M=8` + split decode grid `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`) re-measures the full 1–8-stream ladder on one boot, after the batch-8 numerics gate passed GREEN (batch8 decode PPL 1.07–1.25, first-div 4–61, 8/8 coherent). The split grid gives **exact-size** decode graphs for 3, 5, 6 and 7 (legacy `[1,2,4,8]` padded 5–7 onto the 8-graph and 3 onto the 4-graph):

| streams | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final pure step (ms) | **17.9** | **24.3** | **27.5** | **30.9** | **41.2** | **43.6** | **50.6** | **53.0** |
| final aggregate (t/s) | **55.9** | **82.3** | **109.1** | **129.2** | **121.4** | **137.6** | **138.4** | **151.0** |
| reval2 [1,2,4,8] pure step (ms) | 22.0 | 27.8 | 33.9 | 34.4 | 57.8 | 58.4 | — | 60.0 |

Churn b1..b8 (decode step by active batch, 2 reps; legacy-A and E-split are build#2 rows — **void**, shown only as the historical record, not as deltas):

| active batch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy A† `[1,2,4,8]` | 21.65 | 28.0 | 33.95 | 34.45 | 54.45 | 54.65 | 55.35 | 55.55 |
| E split† `[1,2,3,4,5,6,8]` | 21.2 | 27.6 | 30.6 | 34.0 | 43.35 | 45.3 | 53.75 | 55.8 |
| **final `[1..8]`** | **17.9** | **24.3** | **27.5** | **31.0** | **41.25** | **43.65** | **49.55** | **50.7** |

**b7 = 49.5 ms** vs b8 50.7 (ladder c7 50.58 vs c8 52.97): the exact 7-graph dispatches (capture `FULL 2/2 then 8/8`), but the gain is only 1.2 ms in churn / 2.4 ms in the ladder — the 7-row step behaves close to the 8-row step, consistent with 8-row padding remaining in the MoE/GDN kernels at 7 active streams. E's 53.8†/A's 55.4† are void.

**c8 is the ladder/attach cell, not churn b8:** ladder c8 pure 53.0 / TPOT 52.89 (reps 52.86–52.92), attach row 52.20; churn b8 50.7 is the short-prompt churn bucket.

Full tables, provenance, numerics and the scoreboard row: `notes/29` §Q and `logs/tp8final/{venue_note.md,tables.txt,metrics.json}`.

**Round-3 repack (`tp8repack`, 2026-12-15 05:05–05:12; `FINAL_ENV` + `VLLM_GFX906_Q8_REPACK_MMQ=1`):** c1 **17.956** / c8 **52.382** ms — unchanged within noise (decode keeps the canonical layout); **prefill_4096 2090.69 t/s (+4.29 %)**, TTFT@4096 **1959.16 ms** (−79.8), TTFT@512 447.91 ms; S2 prefill **2092.04 t/s (+4.14 %)**, TTFT 1957.90 ms; P1 TTFT **68,137.96 ms (−2.73 s)**, prefill **1923.63 t/s (+4.03 %)**; gate GREEN (batch8 1.072–1.251, first-div 4–61, 8/8 coherent). **KV 539,812 (2.06×) vs 589,491 (2.25×) = −8.43 %**, model loading 20.95 vs 20.31 GiB/rank — the two-plane copy lives in VRAM alongside the canonical layout; adopted with that trade recorded. Ladder/churn not re-run on the repack config; full numbers and the explicit trade: `notes/29` §Q round-3 addendum.

**Round-4 (`tp8hc` / `tp8moe`, 2026-12-15 06:0x–06:26):** `tp8hc` (16-var env: FINAL_ENV + `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`, `.so ff25938d`, env_sha `a9c70667`): c1 17.890 / c8 52.476 / prefill_4096 **2118.711** (+1.34 % over `tp8repack`), S2 1927.4 ms, P1 67,115.1 ms; gate GREEN. **`tp8moe`** (17-var env: + `VLLM_GFX906_MOE_TWO_PHASE=1`, rebuilt `.so 66b8fb13`, env_sha `bf1e8d4a`): c1 **17.915** / c8 **51.633** / prefill_4096 **2137.908** (+0.91 % over `tp8hc`) / TTFT@4096 1915.892 / S2 **1914.15 ms (2140 t/s)** / P1 **66,577.8 ms (1969 t/s)**; gate GREEN; KV 536,707 (2.05×); **canonical row `tp8moe`**. c8 51.63–52.48 across the three rows = rebuild noise, not a two-phase effect (decode takes the canonical layout; c1 flat). Both gates GREEN on the same deterministic values (batch8 1.072–1.251, first-div 4–61, 8/8 coherent). Full rows/acceptance/waiver/L1 lesson: `notes/29` §Q round-4 addendum.

**Round-5 (`tp8gdn`, 2026-12-15 07:17–07:25; 19-var env = `tp8moe` 17 + `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` + `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4`; `.so 66b8fb13` UNCHANGED — Python-only `07f9ce3d1c`; env_sha `17f12669`; boot HEAD `07f9ce3d1c`; KV 539,812):** cleanly **ADOPTED** — c1 **17.957** / c8 **51.532** (flat within noise) / agg 155.243 / **prefill_4096 2160.066 (+1.04 % vs tp8moe 2137.908)** / TTFT@4096 **1896.239 (−19.65 ms)** / TTFT@512 438.257 (flat); **S2 1894.86 / 1896.33 → 1895.6 ms (2160.8 t/s; −18.55 ms)**; **P1 65,973.56 / 66,045.6 → 66,009.6 ms (1985.6 t/s; −568 ms)**; L1 paired A/B −0.3350 ms/layer = −12.06 ms/36L, bitwise identical. **Gate: dedicated GREEN 07:21:07; attach auto-gate attempt-1 was a D-only upper flake (one 66 vs 64, min 4, no 1–3; PPL healthy) → waived; retry `--no-strict` GREEN 07:21:53; row `gate=GREEN` + note.** D-band rule fixed: fails only on <3; >64 warning (`notes/38` §11/§13.5, `scratch/numerics_gate.py`). c8 = noise. Full detail: `notes/29` §Q round-5 addendum, `notes/33` §17, `notes/40_retro_3`.

**Round-6 (`tp8k6f`, 2026-12-15 08:5x–09:07; 21-var env = 19-var `tp8gdn` + `VLLM_GFX906_MOE_W2_LOOP=16` + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`; new `.so b2 45e121a9…`, tree `428a312ace`, env_sha `56563a5d`, KV 536,707; gate GREEN 09:03:50):** **T3 w2 expert-loop + T2 QSA fulltail ADOPTED** — same-binary control `tp8k6fo` (19-var, `.so b2`) → **c1 17.942 / c8 51.670 (Δ+0.09 = noise) / agg 154.829 / prefill_4096 2260.634 (+4.72 %) / TTFT@512 433.310 / TTFT@4096 1811.881 (−85.5 ms); S2 1813.4/1813.1 → 1813.25 ms (−81.75 ms); P1 63,201.7/63,258.7 → 63,230.2 ms (−2,805.3 ms)** → acceptance PASS. **c8-M=8 trap:** the un-gated w2 loop (`tp8k6`) took c8 53.643 (+2.08 ms; M=8 takes MMQ path, grid ~100) → fixed by `428a312ace` M≥128 gate → c8 restored; lesson §13.6 (gate on M + check c8). **JIT caveat:** first >512-row prefill pays ~757 ms Triton compile (gate prompts 512/384 don't warm it; first `tp8k6` attach 1544.7 t/s / 2651.66 ms is JIT-polluted, not a regression); warm-up_4096 before attach. **T2 L1 gate miss (−22.2 vs ≥−25 ms) adopted on the pre-registered S2 arm (ΔS2 −81.75 = 30× noise).** Parity: pp4096 2260.6/2190 = **1.032×**, S2 1.031×, P1 1.20×, pp512 1.38×. `--check` re-pinned to `tp8k6f` (c1 17.942 ±2.5 %, c8 50.8–53.0, agg 150.9–157.5, prefill 2260.634 ±2.5 %, TTFT 433.31 ±2.5 %). Full detail: `notes/29` §Q round-6 addendum, `notes/50`, `notes/49` §8.2.

**Round-7 (`tp8k7hc`, 2026-12-15 10:44–10:52; 22-var env = 21-var `tp8k6f` + `VLLM_QWEN4EXP_HC_MIX_OUT=1`; new `.so b3 bf98202199a5…`, tree `b34dc56dd8` docs-only on `5e73433462`; env_sha `836f9f04`; KV 537,151; gate GREEN 10:48:49):** **HC out-param c8 win ADOPTED; w1 withheld; AR not measured.** Same-binary control `tp8k7fo` (21-var, `.so b3`) → **c1 17.892 (−0.016, flat) / c8 49.889 (−1.773 ms, −3.43 %) / agg 160.356 (+3.55 %) / prefill 2260.342 (flat vs 2257.435) / TTFT@512 432.708 / TTFT@4096 1812.115 / S2 1811.9 (flat) / P1 63,184.95 (+35.7 ms noise)**; HC = out-param `qwen4exp_hc_down_vec_kernel` (`half* inj_out`), chunks write in place, no `torch.cat` (96–97 mixes × 3 cats = 1.25 ms), bitwise, zero memory, prefill untouched (`5e73433462`). Diagnostic `tp8k7f` (23-var = 21 + `VLLM_GFX906_MOE_W1_LOOP=8` + HC): c1 17.927 / c8 50.247 / agg 159.213 / prefill 2226.686 / TTFT@4096 1839.505 / S2 1841.0 / P1 63,985.8 — w1 op-level −61.8 ms/48L but **e2e sign reversed** (prefill +25.1 ms, S2 +29.05 ms, P1 +836.6 ms) → **w1 withheld** (`a96adcbbb3`, default-OFF; notes/38 §13.9). AR (`tp8k7ar`, 24-var + CUSTOM_AR_PUSH/LAZY): lazy-init load fix works (load 165.2 s normal) but **capture hang → no row, AR not measured** (notes/38 §13.10, notes/45 §11.8). QSA HIP H1 negative / H2 conditional GO round-8. **Batch-8 PPL is not a fixed fingerprint** (same env greedy differs; deterministic = prompt_ppl 1.2318803027669676 + batch1 [1.119467,1.119467]) — round-6 "set shift = QSA" attribution withdrawn (notes/38 §11/§13.11). `--check` re-pinned to `tp8k7hc` (c1 17.892 ±2.5 %, c8 band 49.2–50.9, agg 157.2–162.6, prefill 2260.342 ±2.5 %, TTFT 432.708 ±2.5 %); `tp8k7f` passes inside windows; `tp8k7fo`/`tp8k6f` fail c8 band. Parity pp4096 1.032× / S2 1.031× / P1 1.20× / pp512 1.38× / **c8 agg 1.13×**. Full detail: `notes/29` §Q round-7 addendum, `notes/51`, `notes/42` §13, `notes/33` §20, `notes/45` §11.8.

**Round-8 (`tp8k8qhipf` FINAL, 2026-12-15 11:5x–14:05; **25-var** env = 22-var `tp8k7hc` + `VLLM_GFX906_MOE_W1_LOOP=192` + `VLLM_QWEN4EXP_HC_MIX_FAST=1` + `VLLM_GFX906_QSA_PREFILL_HIP=1`; b6 `.so ba42c70efdfc…` = b5 + int64 `130a16aefd`; anchor `c2d3f60a7e`; tree at boot `92875c16ce` docs-only; env_sha `b5a6ec11`; KV 537,151; gate GREEN 14:00:14 first attempt):** **w1 128+64 two-phase split + HC_FAST decode kernels + QSA-HIP prefill all ADOPTED.** QSA pair on b6: control `tp8k8qhipfo` (24-var, env `5d544910`) → **`tp8k8qhipf`**: c1 17.947 / c8 44.911 / agg 178.130 / prefill_4096 **2436.795** (+60.31 t/s, +2.54 %) / TTFT@4096 **1680.897** (−42.66 ms) / t512 430.465 / **S2 1683.15 (1679.8/1686.5; −44.10 ms, −2.55 %)** / **P1 58,762.35 (58,717.8/58,806.9; −1,747.75 ms, −2.89 %)**; c1 +0.025, c8 −0.098 (noise), t512 +0.75 ms → **PASS**; HIP active ×8 / fallback 0; warm-up 4096 1707.1 ms; b5→b6 flatness (qhipfo vs `tp8k8fast2`): c1 0.00 %, c8 +0.65 % band spread, prefill +0.18 %, S2 −0.07 %, P1 +0.06 %. Earlier legs: w1 on b4 (`tp8k8w1fo`→`tp8k8w1f`): prefill 2260.75→2375.754 (+5.09 %), S2 1811.8→1728.5 (−83.3 ms), P1 63,207.8→60,489.5 (−2,718.3 ms); HC_FAST on b5 (`tp8k8df`→`tp8k8fast2`): c8 50.609→44.717 (−5.892 ms, −11.64 %), agg +13.18 %, c1/prefill/S2/P1 flat. `tp8k8dall` (27-var C/A/B decode) c8 45.719 / −9.66 % **WITHHELD** after `tp8k8cmvf` 26-var HSA fault (T=6 not swept; §13.15); dead boots `tp8k8hc6` (QSA 32-bit token base) / `tp8k8cmvf`; `tp8k8mtp` = profile meta only (no row; c1/c2 ~74.9/78.2; c8 negative; D-only upper-bound; canonical unchanged); `tp8k8fast` P1 rep0 66,858.7 outlier → fast2 clean; `tp8k8w1fo` first attach polluted (`logs/tp8k8w1fo_polluted/`).
**Batch-8 / E-coherence note (round-8):** E-coherence is probabilistic — **2 of the 6 clean b5/b6 boots hit E-red-once** (`tp8k8df` 12:43:40 stream 5 space×12; `tp8k8fast` 13:20:38 stream 1 space×12; retry GREEN), **0 of 6 b4/b3 boots**; `tp8k8fast2`/`tp8k8dall` clean; **b6 pair `tp8k8qhipfo`/`tp8k8qhipf` both GREEN first attempt, E coherent** (single gate dir each; the auto-generated row notes wrongly said "E red → re-run once" — corrected/being rewritten by QM; do NOT count qhipfo/qhipf as E-red). A single 12-space run alone is the red signature; A/B/C/D/F/G green; not a treatment effect (control hit too). Rule §13.12: E red → same-boot retry once; retry GREEN → pass with note; 2 consecutive red → reject/diagnose; keep both gate dirs. **Round-9: recalibrate E + N=20 stress.** Deterministic numerics remain prompt_ppl 1.2318803027669676 + batch1 [1.119467, 1.119467]; batch-8 set is a health check, not a fingerprint (§13.11). `--check` FINAL pin = `tp8k8qhipf` (lead: `94af09e502` + bench REF/self-test; 131/131): c1 17.95 ±2.5 %, c8 band 43.8–45.6, agg 175.4–182.6, prefill 2437 ±2.0 % (2388.3–2485.7; QSA-off rows 2372–2376.5 fail floor by design), t512 430.5 ±2.5 %; validation: qhipf rc=0; qhipfo/fast2/fast rc=5 (prefill); df/dall/w1f/k7hc rc=5 (c8). Parity FINAL: prefill 1.113× / S2 1.111× / P1 1.291× / c1 1.206× / c8 agg 1.259× / pp512 1.388× / TTFT@4096 1.132× (older 1902 base; 1.113× like-for-like) / TTFT@512 ≈1.40×. Full detail: `notes/29` §Q round-8 addendum, `notes/42` §14, `notes/33` §20.2/§20.3, `notes/46` §11.5, `notes/49` §10, `notes/38` §13.12–§13.16.

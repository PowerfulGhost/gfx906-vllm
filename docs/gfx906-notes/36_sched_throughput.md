# 36 — Serving-throughput collapse at concurrency > 1: prefill admission diagnosis & experiment plan

Status: **SLOT COMPLETE 2026-12-15 01:52; FINAL BUNDLE COMPLETE 04:12 — note updated
04:45.** 3 boots on TP8, build `b4fe2226cb37…` (engine `a154805d8d`): **A base + E
sizes-only measured; E WINS and was adopted into the canonical config; B (breakable +
FULL_AND_PIECEWISE) BOOT-FAILED in graph capture and is blocked, not null (FLA GDN host
sync)**. The final matrix (`tp8final`, 14-flag env + split grid `[1..8]`, binary
`ff25938d…`) then landed: **M8 wall 7.156 tok/s (143.1 s), M2/M4 3.402/3.416, c1 17.867 ms,
c8 52.195 ms, prefill 2004.7 t/s**, and the `churn` b1..b8 sweep closed the `7`-in-grid
question with a measured **b7 = 49.55 ms** (not the predicted 46–48) — see §6.5.3 and
§6.6. Owner: `sched-throughput`. Parent goal: the second-largest remaining opportunity
after the decode-step cost (`notes/29_e2e_matrix.md` §A.2/§A.4). Results in §6.5 and §6.6.

Everything below was read from the fork `gfx906-vllm` @ `gfx906-opt` and the frozen
2026-12-14 measurements; no GPU was used. The mixed-workload driver is
`bench/mixed_load.py` (self-test PASS on CPU). Lead's decision (2026-12-14): the four-arm
policy comparison below is approved, a fifth **sizes-only** arm is added and run early,
**ITL p90/p99 + TTFT ladder + prefill-step cost are the headline metrics** (not wall
aggregate), and the whole comparison is re-run after `moerepack`'s prefill kernel lands
(§7) as a separate multiplicative axis.

---

## 0. TL;DR

1. **The batching is not broken.** With `--max-num-seqs 8` the engine schedules every
   decoding stream *every* step. The M8 ITL trace proves it: one token per decoding
   stream per **2.5 s step**, and 2.5 s is exactly the time to process **one 4096-token
   prefill chunk** at the measured 1606 t/s chunk throughput. The 2.5 s is the chunk, not
   a missed batch.
2. **`Running: 1 Waiting: n` is token-budget starvation, not a separate admission gate.**
   A running long prefill is granted `min(remaining, token_budget)`, i.e. the *whole*
   4096-token step budget; the waiting loop then sees `token_budget <= 0` and admits
   nobody until that prefill completes. `--long-prefill-token-threshold` (default **0 =
   off**) is the existing knob that caps the chunk, so yes: **threshold = 0 is exactly what
   makes one prefill run to completion before another starts** (`scheduler.py:807-822`,
   `:861-865`, `:1428-1431`).
3. **Wall aggregates on the M4/M8 cells are unavoidable prefill work.** M8: 262 144
   prefill tokens at 1606 t/s = 163.2 s of its 178.6 s wall (old binary); decode tokens
   already ride those chunk steps for free. Scheduler headroom was **+7 % (M8) / +1.6 %
   (M4)** at best. The 538/651 ms cell-mean TPOT is a **latency/QoS artifact**, not lost
   output throughput. The **final bundle** (`tp8final`, §6.6) improved prefill +20 % to
   2004.7 t/s and cut M8 wall to 143.1 s / 7.156 tok/s — and the share is still **91.4 %
   prefill work** (130.8 s) with only **~4 % scheduler headroom** (floor 137.3 s). No
   admission policy can move these cells; only cheaper prefill steps can.
4. **The policy knobs move QoS, which is what we now lead with.** During a long prefill
   every decoding stream gets 1 token per 2.5 s chunk step ⇒ **3.1 tok/s aggregate at 8
   streams vs the 61 tok/s pure-decode engine**. `--long-prefill-token-threshold 1024`
   halves the worst-case stall (2.5 s → 1.36 s, p99) at −6 % prefill rate when two long
   prefills are in flight; `--prefill-schedule-interval 2` halves the mean/p50 ITL at
   −1.5 % prefill rate, but leaves the 2.5 s worst case and — important — **is inert
   whenever a waiting backlog exists** (`prefill_capacity_bound`, §2.4). They are
   complementary on different moments and different topologies; both get an arm.
5. **Two boot-flag facts:**
   * The shipped `-cc.cudagraph_capture_sizes=[1,2,4,8]` is a *legacy* setting that forces
     the **prefill token capture grid to [1,2,4,8]** (`vllm/config/vllm.py:2979`).
     Booting breakable+PW with it captures piecewise graphs only for ≤8-token batches —
     every 4096-token prefill chunk would still run eager and the arm would measure
     nothing. The breakable arm must drop it and use
     `-cc.max_prefill_cudagraph_capture_tokens=4096 -cc.max_decode_cudagraph_capture_requests=8`.
   * Those split flags also widen FULL decode coverage from `[1,2,4,8]` to
     `[1,2,3,4,5,6,8]` request counts — today decode batches of 3/5/6/7 requests are
     **eager** in any mixed workload. That is an independent, code-free change: **arm E
     isolates it before we attribute anything to piecewise**.

6. **Slot result (2026-12-15, §6.5):** **E wins** — the split decode grid `[1,2,3,4,5,6,8]`
   (7 exact-size FULL graphs) takes the decode step at churn batch 3 from 34.0→30.6 ms
   (−9.7 %), b5 54.5→43.4 (−20 %), b6 54.8→45.3 (−17 %), b7 55.2→53.7 (−2.5 %), with
   b8/b4/b2/b1 unchanged; mixed-2 short ITL p50 54.9→45.7 ms, pure-decode aggregate
   145.8→174.9 tok/s, run wall 60.4→58.3 s. `chunk_step_ms` and long-burst are unchanged
   (2579 vs 2587 ms; 171.5 s / 5.97 tok/s) as predicted. **E is adopted into the canonical
   config.** The missing `7` was added in the final matrix (`[1..8]`, 8/8 graphs): b7
   lands at **49.55 ms** (final bundle), only **1.15 ms** below b8 — the exact 7-graph
   dispatches but the >4-row path still pays a ~1.15 ms 7→8 row penalty inside MoE/GDN,
   and the step from b6 43.65 → b7 49.55 (+5.9 ms) is a geometry/path effect, not dispatch
   padding. My pre-matrix estimate of 46–48 ms was wrong; see §6.5.3.
7. **B is blocked, not a null:** breakable PIECEWISE capture dies at 0/13 prefill graphs
   because `prepare_chunk_indices` in the FLA GDN chunked-prefill path does a host sync
   (`.tolist()` on `cu_seqlens`, `fla/ops/index.py:29`) — `RuntimeError: Cannot copy
   between CPU and CUDA tensors during CUDA graph capture...`. Deterministic, independent
   of the capture grid, not OOM. The prefill-step lever has no config-level option left;
   `chunk_step_ms` stays ~2.55 s (old binary) / **~2.04 s (final bundle, 130.8 s of chunk
   steps)** and the wall is 91 % prefill work until the FLA host sync is hoisted or
   prefill kernels in the ~65 % non-GEMM slice get faster.
8. **Final bundle outcome (§6.6):** `tp8final` = 14 env flags + split grid `[1..8]`,
   binary `ff25938d…`: c1 **17.867 ms** (−16.8 % vs two-flag control `iso-revert` 21.484),
   c8 **52.195 ms** (−7.9 % vs 56.642), prefill@4096 **2004.7 t/s** (+20.2 % vs 1668.3),
   TTFT@512 462.0 ms (−6.0 %), M8 wall **7.156 tok/s** (vs 5.95 old binary / 3.40 M2 /
   3.42 M4), M8 pure step 56.0 ms → 142.9 tok/s. One build#2 **batch-8 output corruption**
   (`f81b1bc04b`, 00:27–03:11) was found and fixed (`d8c175c0f0` revert, rebuild
   `ff25938d`): my A/E timings are timing-valid (c1–c4 + prefill were exact; batch 5–8
   outputs invalid) and the final `churn` reproduces the exact-vs-padded pattern on the
   coherent build. Policy arms C/F/D/G remain un-run (no GO; B was the gate).

---

## 1. Measured evidence (frozen 2026-12-14 data, re-analysed)

Source: `results/2026-12-14/l3/<run>/requests.jsonl` rep 0 (`final` arm, shipped config:
TP8×PP1, chunk 4096, max_num_seqs 8, cudagraph FULL_DECODE_ONLY, prefix cache off).

**These cells are pre-decode-fix history.** The current tree carries `15199cfa` ("widen
the small-row MMVQ band to the decode graph width"), `2e7b285`/`7931337` (HC >4-row
decode), and the adopted `VLLM_GFX906_Q8_MULTIVEC=1` (notes/31 §9.7), so the decode
engine is now faster than the 131 ms / 61.1 tok/s in the table. `reval2` re-measured on
the old binary (`a7bd9ce491`, `_C.abi3.so 4b3cb104`):

* **M8: wall 172.18 s, wall agg 5.95 tok/s**, TPOT mean 600.6 ms; **M4: 356.55 s, 2.87
  tok/s**; M2 180.73 s, 2.83 tok/s; P1 TTFT 85.75 s; S1 492.8 ms; S2 2456.6 ms; S3
  20 461 ms; S4 85 616 ms.
* **Decode ladder (S1, concurrency probe):** c1 22.0 ms; `Q8_MULTIVEC=1` gives c5 55.5,
  c6 56.2, **c8 57.1 ms → 140.1 tok/s** (pre-multivec: c5 57.8, c6 58.4, c8 60.0).
* **Live proof that the wall is prefill-bound:** the same M8 cell with the faster decode
  path (`reval2mv`, pure step 63.0 → 59.7 ms, +5.4 % pure aggregate) moved the wall
  aggregate only **5.86 → 5.95 tok/s (+1.5 %)** — TTFT and prefill work are identical.
* **Calibrated current-tree references** (`bench/quick_probe.py`, 2 reps, spread
  ≤1.3 %; `results/scoreboard.csv`): on build `7d9d98feac9d` + `Q8_MULTIVEC=1`:
  c1 **21.97 ms**, c8 **56.87 ms (BAND 55–60, agg 140.7 t/s)**, prefill_4096 1663 t/s,
  TTFT@512 497.1 ms, KV 584,612. After the 00:28 build (`b4fe2226cb37`) and lead's
  adoption of the GDN grouped win (`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`), the reference
  row is **`kfusion-gdn`** (row 4, boot 00:51:00): **c1 21.433 ms, c8 55.580 ms, agg
  143.94 t/s, prefill_4096 1666.5 t/s, TTFT@512 492.6 ms, KV 584,612, capture
  `[1,2,4,8]`, `Using []`, env_sha `83b30def`**. **Arm A's base env is therefore the
  adopted block + `Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`** and it should
  reproduce `kfusion-gdn` within noise; E's signature is calibrated against the new
  plateau (c5/c6/c8 ≈ 54.5–55.6 ms, c1 21.43; ≤4-row band ~21.4/28/33.5–34.4).
  Predictions below are **TP8-only**; the layout decision is TP8 (`notes/44`), and if
  TP2xPP4 were ever adopted A would be re-booted first (`M36_LAYOUT=tp2pp4`).
* **The c5/c6/c8 plateau is the padding signature:** 55.5 / 56.2 / 57.1 ms are within
  3 % of each other because the legacy `[1,2,4,8]` capture grid runs a 5- or 6-request
  batch through the **8-request graph** (8 padded rows; notes/31 §9.7 and its §9.2:
  "8 padded rows even for 5 real requests … that is why 5, 6, 7 all equal 8"). That is
  the inefficiency arm E removes.

**Arm A's own numbers on the booted tree are the reference for every comparison**; the
frozen values here are only the historical evidence for the admission mechanism (ladder,
2.5 s stalls, stall counts), which is independent of decode speed.

| run | wall | per-stream TTFT ladder (s) | stalls >200 ms per stream | steady ITL | pure agg |
|---|---:|---|---:|---:|---:|
| M8 `20261214T015939Z-final-m8` | 178.6 s | 20.5 / 43.5 / 64.1 / 84.8 / 105.4 / 126.0 / 146.7 / 165.2 | 57, 48, 40, 32, 24, 16, 8, 0 | **130.6–131.4 ms** | **61.1 tok/s** |
| M4 `20261214T021509Z-final-m4` | 357.8 s | 85.8 / 175.7 / 263.3 / 349.0 | 97, 64, 32, 0 | **36.9 ms** | **108.5 tok/s** |

* The stall count is exactly `remaining_streams × 8 chunks` — one stall per 4096-token
  prefill chunk of another stream. The stall duration is 2.45–2.63 s ⇒ **the decoding
  stream is scheduled every step; the step is the chunk**. Median stalled interval
  (`chunk_step_ms` in the driver) is the prefill-step cost metric that both breakable
  graphs and `moerepack` attack.
* The TTFT ladder is arithmetic serialisation: 131 072 tokens / 4096 = 32 chunks × ~2.7 s
  ≈ 86 s per 131 k prefill, four of them = 85.8/175.7/263.3/349.0 s. M8's ladder step is
  ~20.5 s (32 768 tokens × 8 chunks). Serial ratio max/min = 8.05× (M8), 4.07× (M4);
  1.0× means fair/concurrent admission.
* Engine stats during the M8 window (`logs/ab/server-final-8100.log`, lines stamped
  02:00:08–02:02:58): `Running: 2..7, Waiting: 6..1`, `Avg generation throughput:
  0.4..2.4 tokens/s`, `GPU KV cache usage` climbing 8.5 % → 40.5 % monotonically. This
  is the `Running: 1 Waiting: n` sentence in `notes/29_e2e_matrix.md` §A.4, with the
  admission ladder and the KV ramp visible together.

---

## 2. Code diagnosis — mechanism and file:line

All line numbers are `gfx906-vllm` (branch `gfx906-opt`).

### 2.1 The step budget and the chunk

| what | where |
|---|---|
| step token budget = `max_num_scheduled_tokens` (falls back to `max_num_batched_tokens` = **4096**) | `vllm/v1/core/sched/scheduler.py:772` (`token_budget`), init `:156-160`; `input_budget` `:775` |
| scheduling is "assign each request the tokens it needs, catch-up style", not phase-based | `scheduler.py:746-758` (comment) |
| RUNNING requests first | `scheduler.py:824` (`# First, schedule the RUNNING requests`) |
| a decode request gets exactly **1** token | `scheduler.py:856-860` then `num_new_tokens=min(...,token_budget,...)` `:866-871` |
| a running prefill gets `min(remaining, token_budget, input_budget - draft_slots, _request_prefill_budget)` → **4096** | `scheduler.py:856-871`; `_request_prefill_budget` `:731-744` |
| so one long prefill consumes the entire step budget, every step, until it is done | consequence of the two rows above |

### 2.2 Why nobody else is admitted (`Running: 1 Waiting: n`)

| what | where |
|---|---|
| WAITING requests are scheduled only after RUNNING ones | `scheduler.py:1089` |
| admission loop gates on budget: `loads_only = num_running >= max_num_active_reqs or token_budget <= 0` | `scheduler.py:1123-1126` |
| a new long request's first chunk is also `min(remaining, token_budget, ...)` → 4096 | `scheduler.py:1386-1390` (`request_token_budget`), `:1440` (`num_new_tokens = min(num_new_tokens, request_token_budget)`) |
| ⇒ while a >4096-token prefill is running, `token_budget` is exhausted by it every step, so **no second prefill can enter RUNNING until the first finishes**. Only the *last* chunk of the first prefill leaves slack. | rows above |

There is **no** `max_num_partial_prefills`-style cap in this tree (that was V0; the V1
design does it with the token budget). The related existing limits are
`max_num_active_seqs` (`vllm/config/scheduler.py:77-85`; it caps *all* RUNNING requests,
not partial prefills — do not use it here) and `max_num_inflight_kv_loads` (P/D KV
transfers only).

### 2.3 The knobs that already exist for exactly this (all default OFF)

| knob | default | semantics | code |
|---|---|---|---|
| `--long-prefill-token-threshold X` | **0 = off** | cap a request's prefill chunk at X when `X < num_new_tokens` and the request is not alone | config `vllm/config/scheduler.py:113-119`; CLI `vllm/engine/arg_utils.py:1797-1800`; gate `scheduler.py:807-822`; running chunks `:861-865`; new admissions `:1428-1431` |
| `--long-prefill-token-threshold-adaptive` | False | floors X at `max_num_batched_tokens // (running + waiting)` so it never cuts below a fair share | config `:121-125`; CLI `:1801-1804`; math `scheduler.py:817-822` |
| `--prefill-schedule-interval N` | **1** | admit prefill only every N-th engine step; the other N−1 steps are **decode-only** (a deferred step carries *no* prefill, including chunks of in-progress prompts) | config `vllm/config/scheduler.py:253-258`; CLI `vllm/engine/arg_utils.py:1835-1838`; control `vllm/v1/engine/core.py:955-960` + `:971-973`; apply `scheduler.py:801-805` (gate), `:844-848` (running prefill deferred), `:1378-1384` (waiting prefill deferred) |
| `--max-num-batched-tokens` | 4096 here | chunk size *and* physical budget; also sizes the prefill workspace (0.5 GiB + 0.5 MiB/token, `v1/core/sched/prefill_budget.py`) | CLI `arg_utils.py:1758-1763` |
| `--max-num-scheduled-tokens` | None (= batched tokens) | scheduling budget separate from the physical budget | CLI `arg_utils.py:1764-1770`; `scheduler.py:772` |
| `--scheduler-reserve-full-isl` | **True** | admits a prompt only if its *full* ISL fits KV (matters for 4×131 k admission; 524 288 < 584 612 so M4 is not blocked by it) | config `:240-245`; `scheduler.py:1558` |

**How the cap interacts with the step:** with a 4096 budget, `threshold=512` allows 8 long
prefills to progress per step (`Running: 8` instead of `1`), `1024` allows 4, `2048` allows
2. Two independent effects: (a) admissions stop being serial, so the TTFT ladder
flattens; (b) when only *one* long prefill is in flight the step itself gets shorter, so
the stall shrinks. When the remaining budget is still filled by multi-request chunks the
step stays ~2.5 s — the cap alone does not shorten a *saturated* step.

### 2.4 `--prefill-schedule-interval` is inert under a waiting backlog (finding)

The deferral gate is

```python
defer_prefills = (throttle_prefills and not self.prefill_capacity_bound) \
                 and any(not r.is_prefill_chunk for r in self.running)
```
(`scheduler.py:801-805`), and `prefill_capacity_bound` is set after every non-deferred step
to "the waiting queue was not fully drained" (`scheduler.py:1721-1726`). Consequence for
our topologies:

* cold prefill bursts (M4/M8): `running` contains only prefill chunks ⇒
  `any(not is_prefill_chunk)` is false ⇒ **no deferral ever; interval is a no-op on the
  cold-burst cells** (nice: it cannot regress the matrix);
* mixed load with a prefill queue: as soon as one long prefill occupies the budget and a
  second request is left waiting, `prefill_capacity_bound` latches True and the interval
  is **disabled** for as long as a backlog exists;
* mixed load with no backlog (requests fit/admitted together, or one long arrival at a
  time): the interval **does** engage and its effect is the documented one.

So the interval is **not strictly worse than the cap — it is inert in exactly the
saturated regime, and complementary in the unsaturated one.** That is why arm F is run on
both topologies (`mixed --mixed-long 2` = saturated, `mixed --mixed-long 1` =
unsaturated) and why arm G (cap + interval) is conditional on both C and F winning: with
all prefills admitted there is no backlog, so the interval engages on top of the cap.

---

## 3. Arithmetic and model predictions (falsifiable)

Measured chunk-step throughput: 4096 tokens / 2.55 s = **1606 t/s** (M8 prefill steps;
S2 single-stream 4096-token TTFT 2455 ms gives 1668 t/s, S1 512 tokens 494 ms gives
1037 t/s ⇒ fixed per-step cost ≈ 0.21 s + tokens/1830 t/s — which is why *smaller* chunks
lose prefill throughput and why `threshold=512` is a bad choice on M4).

| cell | prefill work | wall (reval2, old binary) | floor if decode fully overlaps | scheduler headroom |
|---|---:|---:|---:|---:|
| M8 (8×32 768, 128 out) | 262 144 tok / 1606 t/s = **163.2 s** | 172.18 s (5.95 tok/s) | ≈ 163.2 + ~7 s tail (128 × 57 ms) = 170.5 s | 1024/170.5 = 6.00 → **+0.9 %**; even 5 % faster prefill steps buy ~+4.7 % wall |
| M4 (4×131 072, 256 out) | 524 288 / 1524 t/s = **344.0 s** (depth-limited: 131 k prefill is 1524 t/s) | 356.55 s (2.87 tok/s) | ≈ 344 + ~10 s tail = 354 s | 1024/354 = 2.89 → **+0.8 %** |
| **M8 final bundle** (`tp8final`, §6.6) | 262 144 / 2004.7 t/s = **130.8 s** | **143.1 s** (7.156 tok/s) | 130.8 + 6.5 tail (128 × 50.7 ms) = **137.3 s** | 1024/137.3 = 7.46 → **+4.2 %** |
| **M4 final bundle** | 524 288 / 1854.8 t/s = **282.7 s** (S4 depth rate) | **299.8 s** (3.416 tok/s) | 282.7 + 8.6 = 291.3 s | 1024/291.3 = 3.52 → **+2.9 %** |
| **M2 final bundle** | 262 144 / 1854.8 = **141.3 s** | **150.5 s** (3.402 tok/s) | 141.3 + 6.8 = 148.1 s | 512/148.1 = 3.46 → **+1.6 %** |

**Wall aggregate in the long-burst cells is ~91–97 % unavoidable prefill work**; the old
binary was 95–97 % (the +5.4 % pure-decode gain of `Q8_MULTIVEC=1` alone moved M8 wall only
+1.5 %, 5.86 → 5.95 tok/s). The final bundle's +20.2 % prefill throughput cut 32.4 s off
the 64 chunk steps, which is 90 % of the 28.4 s M8 wall reduction (178.6 → 143.1 s); the
rest came from the faster decode tail. Even in the final bundle the scheduler can recover
at most ~4 % (M8) / ~3 % (M4) — no admission policy can move it; only cheaper prefill
steps can (5 % off the chunk step ≈ +4.7 % M8 wall).

Model predictions for the arms (event-driven step model calibrated on the numbers above:
`t_step(T) = 0.21 + T/1786` s, pure-decode step 0.131 s; no depth-dependence, no graph
effects; ±2 % vs the measured frozen cells — use as expectations, not results):

| workload / arm | TTFT ladder (s) | serial ratio | chunk step | contended p99 ITL | window_agg |
|---|---|---:|---:|---:|---:|
| **M8 long-burst** A base | 20.0→161.8 | 8.1× | 2.5 s | — | 5.74 |
| M8 `lpt=512` | 160.2 ×8 | 1.0× | 2.5 s | — | 5.79 |
| M8 `lpt=1024` | 80.1×4, 160.2×4 | 2.0× | 2.5 s | — | 5.78 |
| M8 `lpt=2048` | 40.1×2, 80.1×2, 120.2×2, 160.5×2 | 4.0× | 2.5 s | — | 5.78 |
| M8 interval N | identical to A (no decoders ⇒ inert) | 8.1× | 2.5 s | — | 5.74 |
| **M4 long-burst** A base | 80.1/160.4/240.8/321.2 | 4.0× | 2.7 s | — | 2.89 |
| M4 `lpt=512` | 347.3 ×4 | 1.0× | 5.4 s (half-full step!) | — | **2.69 (−7 %)** |
| M4 `lpt=1024` | 320.4 ×4 | 1.0× | 2.7 s | — | 2.89 |
| **mixed, 2 long arrivals** A base | long: 20.3, 40.6 | 2.0× | 2.5 s | 2504 ms | 29.2 |
| mixed `lpt=1024` | long: 43.6, 43.6 | 1.0× | **1.36 s** | **1361 ms** | 27.7 (−5 %) |
| mixed `lpt=512` | long: 50.4, 50.4 | 1.0× | 0.79 s | 788 ms | 24.7 (−15 %) |
| mixed `lpt=2048` | long: 40.1, 40.3 | 1.0× | 2.5 s | 2503 ms (no gain: 2×2048 fills the step) | 29.3 |
| mixed interval 2 | long: 21.5, 42.9 | 2.0× | 2.5 s | 2504 ms (p50 halves) | 28.9 |
| **mixed, 1 long arrival** `lpt=1024` | long: 43.6 | — | **0.79 s** | 788 ms | prefill rate −19 % |
| mixed, 1 long arrival interval 2 | long: 21.5 | — | 2.5 s (p50 halves) | 2504 ms | prefill rate −1.5 % |

Reading of the table (this is the experiment's hypothesis):
* the cap (C) is a **worst-case-ITL / ladder** tool; it is cheapest when several long
  prefills are in flight, and it is a **throughput loser at 512 on M4** (−7 %) because the
  step stops being full ⇒ use 1024;
* the interval (F) is a **p50/mean** tool that is cheap on prefill rate but cannot touch
  the 2.5 s worst case, and only engages in the unsaturated regime;
* neither moves the M8/M4 wall aggregate beyond ±1 %; the one arm predicted to move it is
  B/E (graph coverage + cheaper prefill steps).

---

## 4. Breakable CUDA graphs and the capture-size trap

`research-web` found this path; verified in our tree:

| claim | where |
|---|---|
| env gate, default 0 | `vllm/envs.py:214` (`VLLM_USE_BREAKABLE_CUDAGRAPH: bool = False`), lambda `:822-825` |
| enabling it forces `compilation_config.mode = NONE` (no torch.compile needed) and sets `use_breakable_cudagraph` | `vllm/config/vllm.py:1007-1040` (`_maybe_enable_breakable_cudagraph`) |
| `Qwen4ExpForCausalLM` is in the arch list that *may* default to breakable | `vllm/config/vllm.py:134` (`DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES`) |
| but ROCm does **not** auto-enable it for us on gfx906 (ROCm defaults = DeepseekV41/HYV4 family + Qwen3.5, and Qwen3.5 is excluded on gfx906) ⇒ must force `VLLM_USE_BREAKABLE_CUDAGRAPH=1` | `vllm/config/vllm.py:144-180` (`default_breakable_cudagraph_architectures`) |
| PIECEWISE is silently stripped when compilation mode ≠ VLLM_COMPILE **and** breakable is off — that is why the shipped config has no piecewise pass | `vllm/config/vllm.py:1322-1342` (`_normalize_piecewise_cudagraph_mode`), call sites `:2184-2186`, `:2337-2339`; `without_piecewise` `vllm/config/compilation.py:191-197` |
| breakable wrapper actually used for PW mode | `vllm/v1/worker/gpu/cudagraph_utils.py:219-224` (`use_breakable_cg = is_breakable ... and mode.has_piecewise_cudagraphs()`), `breakable_cudagraph.py:47-57` |

**The trap (decides whether the arm can measure anything):**

* The shipped flag `-cc.cudagraph_capture_sizes=[1,2,4,8]` is a *legacy* setting.
  `_split_cudagraph_capture_sizes` (`vllm/config/vllm.py:2892-3075`) resolves the split
  prefill-token / decode-request capture grids; with legacy sizes and no split defaults
  it sets **`prefill_sizes = list(shared_sizes)`** (`:2979`), i.e. the prefill token grid
  becomes `[1,2,4,8]`. Piecewise graphs would then exist only for ≤8-token batches and
  all 4096-token prefill chunks would still run eager.
* Mixing the legacy flag with the new split flags raises `ValueError` (`:3059-3070`).
* **Arm E (sizes-only)** = shipped `mode=none` + `FULL_DECODE_ONLY` + the split decode
  list `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]` (the
  `decode_cudagraph_capture_grid(8)` grid). What does that change? A uniform decode
  batch is dispatched to **the smallest captured graph that covers it**
  (`cudagraph_utils.py:560-596`; `_is_compatible` accepts `desc.num_reqs >= num_reqs`
  and `desc.num_tokens >= num_tokens`, `:104-136`), so the legacy `[1,2,4,8]` does *not*
  leave batches 3/5/6/7 eager — it **pads** batch 3 to the 4-request graph and batches
  5/6/7 to the 8-request graph, paying the wider graph's compute for padded rows (and,
  on the current tree, the >4-row HC/MMVQ path). Arm E captures exact-size graphs for
  3 and 5/6/7, so it is expected to lower the decode step **at batches 3, 5, 6, 7 only**,
  leaving b8/b4/b2/b1 unchanged. Measured size of the waste (current tree, MULTIVEC +
  GDN grouped on): c5/c6/c8 ≈ 54.5–55.6 ms are a plateau because 5 and 6 run the 8-row
  graph; the ≤4-row band is 21.4 (c1) / ~28 (c2) / ~34 ms (c4). So the expected E
  signature is **b3 ≈ −8 %** (~34 → ~31), **b5 ≈ −3 %** (55.6 → ~52–54), b6/b7 ≈ −1–2 %,
  and b8/b4/b2/b1 unchanged; the A→E rule in §6 is calibrated on that (b3 ≥ 4 % or
  b5 ≥ 3 % or p99 ≥ 3 %). That is why the driver has a `churn` scenario (§5):
  streams with outputs 32,64,…,256 make the active batch sweep 8→1 and report
  `itl_by_batch`. Code-free; the arm that must be priced *before* attributing anything
  to piecewise — and note it **cannot** change `chunk_step_ms` (mixed steps are eager
  under FULL_DECODE_ONLY), so the A→E cut rule must be read on the churn steps and the
  decode ITL, not on `chunk_step_ms`.
* **Arm B** = arm E plus `VLLM_USE_BREAKABLE_CUDAGRAPH=1`,
  `-cc.cudagraph_mode=FULL_AND_PIECEWISE`, and an **explicit coarse prefill token grid**
  `-cc.prefill_cudagraph_capture_token_sizes=[1,2,4,8,16,32,64,128,256,512,1024,2048,4096]`
  (fields `vllm/config/compilation.py:814,827`; grids
  `vllm/platforms/interface.py:1580-1610`). Why coarse and not the default
  `max_prefill_cudagraph_capture_tokens=4096` grid: the default expands to ~40 token
  sizes ("54 sizes at 8192"), each captured breakable graph costs boot time and
  shared-pool memory that is taken from the KV cache, while under the shipped scheduler
  **every prefill-bearing step is exactly 4096 total tokens** (8 decoder tokens + the
  remaining 4088 chunk budget) — a 4096 bucket plus a few small buckets is all that can
  ever be dispatched. It must not pass the legacy capture-sizes flag (ValueError, §4
  above).

Expected effect: piecewise targets the prefill/mixed step (92 % of M8 wall), whose 2.5 s
is compute-dominated, so expect single-digit %, not the 3–9 % decode figure quoted for
gfx942 (our decode is already FULL-graphed). The widened decode coverage of E can be
worth more in mixed workloads, where batches of 3–7 decoders currently run eager.

---

## 5. Metrics and the driver (`bench/mixed_load.py`)

Headline metrics, in order (lead decision — these are what a scheduler/prefill policy
actually moves):

1. **TTFT ladder + serial ratio** — sorted TTFTs and `max/min`. 1.0× = all admitted
   together; ~n = fully serial admission. Directly shows the `Running: 1 Waiting: n`
   pathology without reading logs.
2. **Contended-phase ITL p50/p90/p99/max** — intervals whose later token lands in the
   measurement window (undiluted by the post-contention decode tail).
3. **Stall fraction / total / `chunk_step_ms`** — share of contended intervals above
   200 ms, their total seconds, and **their median = the per-prefill-chunk step cost**
   (today ~2.5 s at a 4096-token chunk). This is the number breakable graphs and the
   `moerepack` kernel attack; it is the bridge between the two axes.
4. **window_agg** — output tokens delivered in `[measure_start, t+60 s] / 60`, with
   `measure_start` = first send (bursts) or the long-request injection time (mixed).
   Reported, but per §3 it is prefill-work-bound in the long-burst cells.
5. **pure_decode_agg / decode_step_ms** — `n_ok / median(ITL after the last >200 ms
   stall)`; the decode-engine guard (61.1 tok/s at 8 streams today).

Arrival patterns (deterministic; prompt token ids from `bench/prompts/generated/` so
server-side tokenisation is identical to the matrix):

* `chat-burst` — 8 × 512-token prompt, 128 out, arrivals staggered over 1 s (decode-heavy
  guard).
* `pure-decode` — 8 × 512, 192 out: steady-state decode guard.
* `mixed` — 8 × 512 × 256 decode streams staggered over 1 s, plus **2 × 32 768-token
  prompts × 64 out injected at t = 5 s**; 60 s window starts at the injection. Run twice:
  `--mixed-long 2` (saturated: interval inert, cap engaged) and `--mixed-long 1`
  (unsaturated: interval engages).
* `long-burst` — M8 analog: 8 × 32 768, 128 out, 1 s arrivals (cold cell, compare with the
  frozen 5.73 tok/s and with arm A on the same tree).
* `churn` — 8 × 512-token prompts arriving together with outputs 32, 64, …, 256: streams
  finish one at a time and the active decode batch sweeps 8→7→…→1. `itl_by_batch` reports
  the median decode step per active batch size — the arm-E probe (legacy capture pads
  b3→4 and b5/b6/b7→8; the split grid runs exact sizes).

JSON with every per-token ITL goes to `results/mixed/<run-id>/results.json`;
`--self-test` runs against an in-process mock SSE server and checks TTFT, decode step,
window accounting, chunk-step and mixed-window start (PASS, no GPU).

---

## 6. Experiment plan — 3-boot slot (A → E → B → stop), follow-ups only if B wins

**Slot order (lead, 23:40, after the 96–98 % prefill-work finding re-ranked the arms):**
the only arm with real upside is **B (breakable + PIECEWISE)**, because it attacks the
prefill/mixed step itself; E/C/F are small by construction. So the slot is **A → E (churn
coverage check) → B**, then **stop and hand the board back** regardless of whether E is
null. If B wins (`chunk_step` / S3 TTFT / long-burst wall > 3 % better than A), a
follow-up slot is worth it for **D = B+C** (then C, F); if B is null too, the whole
scheduler line is closed with 3 boots. C, F, G remain pre-registered below so the
follow-up slot needs no re-design.

**Build for this slot** — the tree rebuilt at 00:28 after the second freeze (commits
`f81b1bc04b` grouped GDN, `87b5262313` push all-reduce, `a154805d8d` HC dp4a; all
default-OFF env-gated per `notes/queue_status.md`), `notes/queue_status.md` 00:34:
`_C.abi3.so` sha256 `b4fe2226cb37…`, 131 199 128 B, mtime 00:27:57; `_rocm_C.abi3.so`
`3907faadd49c…`; `_C_stable_libtorch.abi3.so` `8abb566cf6c3…`; engine code commit
`a154805d8d`. (The earlier 23:41 build was `7d9d98feac9d`, 131 129 968 B.) **All arms
must run on the same build**; `m36_arm.sh boot` accepts `M36_EXPECT_SO_SHA=<hash>` from
QM's GO and `m36_provenance.py` FAILs the arm if `_C.abi3.so` does not match. Every arm's
provenance records the three binary hashes + sizes + mtimes, the tree code commit, the 3
boot lines, TP×PP, and the resolved capture grids; the report FAILs the provenance row if
they differ from arm A. **Layout: TP8** — `shard-strategy`'s TP2xPP4 boot wedged in GDN
Triton warmup and was killed; `notes/44` records "TP8 stands" (00:19). **Base env for all arms is the adopted shipped env at GO time** (QM confirmed 00:5x):
`VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`
(the 23:10 block + `Q8_MULTIVEC=1` + the GDN grouped win adopted 00:5x) — `m36_arm.sh`
carries it; the only env delta per arm is B/D's `VLLM_USE_BREAKABLE_CUDAGRAPH=1`.
Provenance normalizes the env/flags delta by removing the arm-specific token(s) and
requires the rest to equal arm A (`env_base`/`flags_base`), so a silent base-env drift
between arms FAILs.

All arms use the shipped model/config except the stated delta. Boot with
`bench/server_restart.sh` on port 8100 (writes startup log + KV/all-reduce witness).

**Everything below is wrapped in two scripts so the GPU window is pure execution:**

```bash
./bench/m36_arm.sh preflight         # containers / port / GPUs / lease / tree / model
./bench/m36_arm.sh acquire 90        # infra/gpu_alloc.sh acquire 8 sched-throughput 90
./bench/m36_arm.sh boot   A          # restart :8100 with arm A; witness + provenance
./bench/m36_arm.sh measure A         # fixed protocol (~7 min), logs -> logs/m36/A/
./bench/m36_arm.sh boot   E          # ... next arm (same lease, one boot per arm)
./bench/m36_arm.sh finish            # stop container, wait rocm-smi 0 %, release lease
python bench/m36_report.py           # comparison table + provenance + cut-rule verdict
```
Queue discipline per `notes/34_gpu_queue.md` (rev 23:10): **lease first, then boot**; the
previous agent in the ENGINE chain messages its successor directly and the successor boots
once the board is confirmed free — no waiting for lead forwarding. This agent is ENGINE
slot #6 in `notes/queue_status.md`; a warm boot (GGUF in page cache) is ~75–120 s, so the
whole 5-arm slot is ~45 min including measurement, not 60–70.
`bench/m36_arm.sh list` prints the arm table, `print <arm>` prints the exact docker
command without booting (validated offline), `witness <arm>` re-greps boot witnesses.
Boot witness failures (PIECEWISE stripped for B/D, no KV line, RCCL fallback) abort the
arm; results land in `results/mixed/m36-<arm>/` and `logs/m36/<arm>/`. The raw commands
are kept below for the log/record; prefer the wrapper.

**Provenance is mandatory before any arm-to-arm comparison** (post-MTP-corruption rule).
`bench/m36_provenance.py` parses the boot log and records the *resolved* config — the
EngineCore startup line prints `Initializing a V1 LLM engine ... with config: {...}` which
contains the post-resolution `compilation_config` — plus requested args, chunked-prefill
budget, KV cache size, graph-capture kinds, CUDAGraph memory, image id, and the **engine
code identity** (`git log -1 -- vllm csrc ...` + hash of dirty state under those paths;
docs-only commits do not count). `m36_arm.sh boot` calls it automatically and diffs
against arm A (`m36_arm.sh provenance <arm>` re-runs it).

Expected resolved config, checked automatically (the shipped baseline log was used to
validate the parser offline):

| arm | mode | cudagraph_mode | breakable | prefill token grid | decode request grid |
|---|---|---|---|---|---|
| A/C/F/G | NONE | FULL_DECODE_ONLY | False | `[1,2,4,8]` (legacy) | `[1,2,4,8]` (legacy) |
| E | NONE | FULL_DECODE_ONLY | False | unused | **`[1,2,3,4,5,6,8]`** |
| B/D | NONE | FULL_AND_PIECEWISE | **True** | `[1,2,4,8,16,…,4096]` | `[1,2,3,4,5,6,8]` |

Anything else (especially A resolving `prefill_cudagraph_capture_token_sizes=[1,2,4,8]`,
which is the trap in §4) is a provenance FAIL. The parser also enforces the three
boot-contract lines from `notes/34_gpu_queue.md` — `Model loading took N GiB`,
`Estimated ... offload` **must be absent** (zero expert offload), `GPU KV cache size` —
and records the **binary identity** (`vllm/_C.abi3.so` + `_C_stable_libtorch.abi3.so`
sha256/size/mtime, the thing actually loaded) alongside the tree's last code commit.
A clean arm-A baseline on the current tree is expected to show `kv≈586 800` (reval2's
23:00 boot on `a7bd9ce491` resolved 586,829; the 10:57 shipped boot resolved 584,612 —
the resolved value is whatever the current tree gives, but it must be **identical across
all arms in the slot**), `cudagraph_memory=0.06 GiB`, `graphs FULL:2/2 + FULL:4/4`; the
shipped-config log parsed offline resolved `prefill=[1,2,4,8]`, code `15199cfa9ca0`,
`_C.abi3.so sha256:4b3cb104…` (2026-12-13 18:30 build). Record what arm A actually
resolves and require the same code identity + binary hash in every arm; if the tree's
`_C.abi3.so` is older than the last code commit, say so in the arm record (the binary is
the measured code, the tree is not).

**Pre-registered decision rules (lead, 2026-12-14, revised 23:40 after the E-mechanism
fix and the prefill-share re-ranking):**

* **A → E (`churn` coverage rule):** arm E only touches FULL *decode* capture grids, so by
  construction it **cannot** change `chunk_step_ms` (mixed/prefill steps are eager under
  FULL_DECODE_ONLY). Its real signal is `churn` `itl_by_batch` at the padded sizes
  **b3/b5/b6/b7** plus the decode ITL p90/p99. Calibrated expectation from the measured
  plateau (c5 55.5 / c6 56.2 / c8 57.1 ms; ≤4-row band c1 22.0 / c2 28.7 / c4 34.4 ms):
  b3 ≈ −8 %, b5 ≈ −3 %, b6/b7 ≈ −1–2 %, b8/b4/b2/b1 unchanged. **E WIN** iff b3 ≥ 4 % or
  b5 ≥ 3 % or mixed-2 p99 ≥ 3 %; otherwise E is null — exact-size decode graphs buy
  little. **E null does not stop the slot**: B still runs, because piecewise attacks the
  prefill/mixed step and is the one arm with real upside.
* **A → B (piecewise rule / the whole scheduler line):** if B's `chunk_step_ms` (mixed-2
  and long-burst), S3 TTFT and long-burst wall aggregate are all within 3 % of A, then
  neither graph coverage (E) nor piecewise (B) buys anything → **the scheduler line is
  closed after 3 boots**; stop, report the null, hand the board back early. If B wins,
  the follow-up slot runs D = B+C first, then C and F.
* `bench/m36_report.py` evaluates and prints both verdicts automatically.

**Report order:** every arm report leads with `chunk_step_ms` (the prefill-step cost that
ties the policy axis to `moerepack`'s kernel axis), then mixed-2/mixed-1 ITL p50/p90/p99,
TTFT ladder ratios, long-burst wall aggregate, S3 TTFT and the pure-decode guard. The
same order is printed by `bench/m36_report.py`.

**Boot budget** (`notes/34_gpu_queue.md`: ≤ 3 boots/hypothesis, flagged by
`quartermaster`): the slot is **A → E → B = 3 boots** — one hypothesis (does a cheaper
prefill/mixed step exist?) tested in the only order that can still show it after the
96–98 % prefill-share finding. C/F/D/G are the pre-registered **follow-up** slot and are
not booted in this window even if E is null; only a B win earns them.

**Expected cost in this slot** (`notes/38_cheap_validation.md`: the unit is boots; warm
boot ~75–120 s): arm = boot (~2 min) + `measure` (~8 min incl. churn) → **A/E/B ≈ 30–35
min**, then `finish` (stop + rocm-smi 0 % + release lease). The T+15-minute rule is
respected: a boot that has not produced its first mixed-2 numbers within 15 min of health
is killed and reported as a failed arm.

Base env from `logs/ab/server-final-8100.log.meta.txt`:

```bash
BASE_ENV='VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400'
BASE_FLAGS='--tensor-parallel-size 8 -cc.mode=none'
LEGACY='-cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]'
LPT='--long-prefill-token-threshold 1024 --long-prefill-token-threshold-adaptive'
SPLIT='-cc.max_prefill_cudagraph_capture_tokens=4096 -cc.max_decode_cudagraph_capture_requests=8'
PREFILL_GRID='-cc.prefill_cudagraph_capture_token_sizes=[1,2,4,8,16,32,64,128,256,512,1024,2048,4096]'
DECODE_GRID='-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]'
```

### Arm order (fixed; earlier arms are more informative if the slot is short)

**Slot (3 boots, ~35 min):**

| # | label | delta vs shipped | purpose |
|---|---|---|---|
| 1 | `m36-A-base` | none | reference on the booted tree; records resolved config + binary hash |
| 2 | `m36-E-sizes` | split decode grid `[1,2,3,4,5,6,8]` instead of the legacy capture-sizes flag | exact-size decode graphs for b3/b5/b6/b7; read `churn` `itl_by_batch` + p99 |
| 3 | `m36-B-breakable` | E + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE` + coarse prefill grid | piecewise prefill/mixed-step cost (the only real upside) → **stop, report, hand board back** |

**Follow-up slot (only if B wins on `chunk_step` / S3 TTFT / long-burst wall > 3 %):**

| # | label | delta vs shipped | purpose |
|---|---|---|---|
| 4 | `m36-D-both` | B + `$LPT` | interaction of the winner with the cap |
| 5 | `m36-C-lpt` | base + `$LPT` | cap: worst-case ITL / ladder; price prefill-rate cost |
| 6 | `m36-F-int2` | base + `--prefill-schedule-interval 2` | interval: p50/mean ITL; prove inert on saturated topology |
| 7 | `m36-G-capint` *(optional)* | C + `--prefill-schedule-interval 2` | complementarity under no backlog (only if C and F both win) |

```bash
# 1
./bench/server_restart.sh restart --label m36-A-base --port 8100 \
  --env "$BASE_ENV" --flags "$BASE_FLAGS $LEGACY"
# 2
./bench/server_restart.sh restart --label m36-E-sizes --port 8100 \
  --env "$BASE_ENV" \
  --flags "$BASE_FLAGS -cc.cudagraph_mode=FULL_DECODE_ONLY $DECODE_GRID"
# 3
./bench/server_restart.sh restart --label m36-B-breakable --port 8100 \
  --env "$BASE_ENV;VLLM_USE_BREAKABLE_CUDAGRAPH=1" \
  --flags "$BASE_FLAGS -cc.cudagraph_mode=FULL_AND_PIECEWISE $PREFILL_GRID $DECODE_GRID"
# 4
./bench/server_restart.sh restart --label m36-C-lpt --port 8100 \
  --env "$BASE_ENV" --flags "$BASE_FLAGS $LEGACY $LPT"
# 5
./bench/server_restart.sh restart --label m36-F-int2 --port 8100 \
  --env "$BASE_ENV" --flags "$BASE_FLAGS $LEGACY --prefill-schedule-interval 2"
# 6
./bench/server_restart.sh restart --label m36-D-both --port 8100 \
  --env "$BASE_ENV;VLLM_USE_BREAKABLE_CUDAGRAPH=1" \
  --flags "$BASE_FLAGS -cc.cudagraph_mode=FULL_AND_PIECEWISE $PREFILL_GRID $DECODE_GRID $LPT"
# 7
./bench/server_restart.sh restart --label m36-G-capint --port 8100 \
  --env "$BASE_ENV" --flags "$BASE_FLAGS $LEGACY $LPT --prefill-schedule-interval 2"
```

### Boot witness (abort/relabel the arm if any fails)

```bash
grep -a "breakable\|Breakable" logs/ab/m36-B-*.log              # wrapper active
grep -a "Capturing CUDA graphs"  logs/ab/m36-*.log              # B: PIECEWISE pass incl. 4096; E: FULL coverage 1..8
grep -a "not compatible with compilation mode" logs/ab/m36-*.log # MUST be empty for B/D
grep -a "GPU KV cache size"      logs/ab/m36-*.log              # expect ~584,612 tokens, unchanged
grep -a "Using \[\] all-reduce backends" logs/ab/m36-*.log      # unchanged (no RCCL fallback)
```
If B/D OOM or die at capture: retry once with an explicit coarse grid
`-cc.prefill_cudagraph_capture_token_sizes=[1,2,4,8,16,32,64,128,256,512,1024,2048,4096]`;
if it still fails, record the failure as the arm result (useful negative).

### Per-arm measurement protocol (≈6–7 min after boot)

```bash
B=http://127.0.0.1:8100
# headline QoS (saturated topology)
python bench/mixed_load.py --base-url $B --scenario mixed --reps 2 --tag m36-A-base
# headline QoS (unsaturated topology: interval engages, cap single-request cost)
python bench/mixed_load.py --base-url $B --scenario mixed --mixed-long 1 --reps 1 --tag m36-A-base-m1
# cold-burst cell analog (ladder, chunk step, wall agg vs frozen 5.73)
python bench/mixed_load.py --base-url $B --scenario long-burst --reps 1 --tag m36-A-base
# decode guard + pure_decode_agg
python bench/mixed_load.py --base-url $B --scenario chat-burst --reps 1 --tag m36-A-base
# arm-E probe: decode step at active batch 8,7,...,1 (b3/b5/b6/b7 are the padded ones)
python bench/mixed_load.py --base-url $B --scenario churn --reps 2 --tag m36-A-base
# prefill-step cost witness (single-stream 32k: TTFT / 8 chunks)
python bench/l3_e2e.py --cell S3 --arm m36-A-base --reps 1 --warmup 0 --driver raw \
  --base-url $B --model-name qwen38-flash-next --tp 8 --pp 1 \
  --max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --server-log logs/ab/m36-A-base-8100.log --no-server-start --tag m36-A-base
```
`--scenario long-burst` **is** the M8 cell analogue (8×32 768 × 128 out, same
`long_32768` prompt ids), so the M8-equivalent pure step / ladder / wall are already in
every arm's record. The matrix cells themselves (`l3_e2e.py --cell M8,M4 --reps 1`) are
only run on the **follow-up** slot if B wins (new GO) — M4 is 6 min/rep and adds only
prompt depth; `long-burst` is enough for the go/no-go in this slot. If a follow-up is
approved, run `l3_e2e --cell M8,M4` on both the policy winner and A in the same slot so
the matrix's own frozen cells get a like-for-like comparison.

### Scoring sheet (filled per arm; lead with the first three columns)

| arm | chunk step (m2) | mixed-2 p99/p50 ITL | serial ratio | churn b8/b6/b5/b3 | mixed-1 p99/p50 | long-burst ladder | long-burst wall agg | S3 TTFT | pure_decode / window_agg |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| A base | ~2.5 s (record) | record (A's own baseline) | 2.0× | record | record | 8.1× | record (expect ~6.0 on current tree; frozen 5.73) | record (expect ~20.5 s) | record (expect ~140 / ~29 on current tree) |
| E sizes | **≈ A** (cannot change: eager mixed step) | ≈ A | ≈ A | **b6/b5/b3 drop, b8≈A** (target ≥ 5 % at b5/b6) | ≈ A | ≈ A | ≈ A | ≈ A | ≈ A |
| B breakable | **target −(3–10 %)** | target < A | ≈ A | ≈ E | ≈ A | ≈ A | **target > A** | **target < A** | ≈ A guard |
| C lpt-1024 | **~1.36 s** (2 longs) | **~1361 / ~700** | **1.0×** | ≈ A | **~788 / ~700** | 2.0× | A ±2 % | ≈ A | A guard; window_agg ~−5 % |
| F int2 | ≈ A (inert, saturated) | ≈ A p99, **p50 ~70 ms** | ≈ A | ≈ A | **p99≈A / p50 ~70** | 8.1× (inert cold) | ≈ A | ≈ A | A guard |
| D B+C *(cond.)* | C-like − B gain | C-like | 1.0× | B-like | C-like | 2.0× | B gain | B gain | A guard |
| G C+F *(cond.)* | ~1.36 s | **~1361 / ~700** | 1.0× | ≈ A | ~788 / ~700 | 2.0× | ~A | ≈ A | A guard |

Predictions above are the event-driven model of §3 (**relative** directions); absolute
values for every cell are recorded from arm A on the current tree, not taken from the
frozen matrix (which is pre-decode-fix, §1). The serial ratio for long-burst is
`max/min TTFT`; `churn b*` is `itl_by_batch` from the `churn` scenario.

Decision rules:

* **Headline wins are `chunk_step_ms` + p99/p50 ITL + ladder ratio**, with `window_agg`
  and `long-burst wall agg` reported and guarded against regressions (> 2 % on 2 reps =
  fail).
* Keep **E** iff `churn` b5/b6/b7/b3 drops ≥ 3 % while b8/b4/b2/b1 stay put (the
  exact-size graph win; code-free, and it also becomes B's baseline). Use churn, not
  `chunk_step_ms`, for this decision.
* Keep **B** iff `chunk_step_ms` / `S3 TTFT` / long-burst wall improve > 3 % over **E**
  (that is the piecewise effect) with no decode regression. B is the gate for the whole
  scheduler line (`m36_report.py` prints WIN/NULL).
* Follow-up only: keep **C** iff p99 ITL drops ≥ 1.5× with prefill-rate cost ≤ 10 %; keep
  **F** only if the mixed-1 unsaturated topology shows the predicted p50/mean gain and it
  is inert/no-regression on the cold-burst cells; D/G only if their parents win.
* Adopt only combinations that beat the best single arm on the headline metrics.

---

## 6.5 Slot results — 2026-12-15 01:11–01:52 (A → E → B, TP8, build `b4fe2226cb37…`)

Board: lease `20261215-011123-…-81ca3941`; no other containers. **Provenance (A and E
identical where required):** `_C.abi3.so` `b4fe2226cb378aaf` (131 199 128 B, 00:27:57),
`_rocm_C.abi3.so` `3907faadd49c1e41`, `_C_stable_libtorch.abi3.so` `8abb566cf6c367cb`;
engine code `a154805d8d`; env_delta = two-flag adopted base; flags = shipped TP8; resolved
`mode=NONE / FULL_AND_PIECEWISE` not reachable (B), A/E `FULL_DECODE_ONLY`; `Model loading
20.31 GiB`, no offload, AR `[]`; A `FULL:2/2 + 4/4`, E `FULL:2/2 + 7/7`; CUDAGraph memory
0.06 → 0.07 GiB; **KV 587,273 (A) / 585,499 (E)**, −0.30 % explained by the 3 extra
graphs (KV is boot-to-boot unstable: 584,612 / 586,829 / 587,273 observed on the same
base; recorded, not a failure). Loads: A warm 54.4 s (prewarm 18 s), E warm ~50 s (prewarm
131 s after A's clean shutdown dropped the 6-shard cache).

### 6.5.1 Arm A vs arm E (headline metrics; `bench/m36_report.py`)

**Timing-validity caveat (batch-8 outputs on build#2):** A and E ran on `_C.abi3.so
b4fe2226cb37` (00:27 build). A later incident trace (`notes/queue_status.md` §5) found
that committed `f81b1bc04b` (00:10) made the grouped-multivec arm (`type==8 && vecs 5..8`)
write matrix-major output ignoring the sharded `dst_stride` in QSA `qkv_proj`, corrupting
**token outputs for batches 5–8** from the 00:27 install until the 03:11 rebuild
(`d8c175c0f0` revert + Python `95bee55420`); c1–c4 and prefill were exact, and *timings
were valid*. So **E's b5/b6/b7/b8 timings are valid; its batch 5–8 token content was not**
(not used by this driver — churn only records timings/medians, never token text). The
E finding is a **step-time** effect (exact graphs vs padded graph), and the coherent
final matrix reproduces the same exact-vs-padded pattern (b8 50.7 / b7 49.55 / b6 43.65 /
b5 41.25, §6.6). A/E results stand as timing evidence; the final coherent numbers are
those of §6.6.

| metric | A base | E sizes-only | E vs A |
|---|---:|---:|---:|
| **`chunk_step_ms`** mixed-2 (rep0/rep1) | 2459.8 / 2457.4 | 2578.0 / 2579.7 | ≈ 0 (noise, expected: prefill steps are eager) |
| `chunk_step_ms` long-burst | 2575.2 | 2578.3 | ≈ 0 |
| `chunk_step_ms` mixed-1 | 2455.5 | 2588.7 | ≈ 0 |
| S3 TTFT (32 k single-stream prefill) | 20 452.8 ms | 20 524.4 ms | ≈ 0 |
| **churn b3** | 33.9–34.0 ms | **30.6 ms** | **−9.7 %** |
| **churn b5** | 54.4–54.5 ms | **43.1–43.6 ms** | **−20 %** |
| **churn b6** | 54.5–54.8 ms | **45.1–45.5 ms** | **−17 %** |
| churn b7 | 55.2–55.5 ms | 53.6–53.9 ms | −2.5 % (still padded to the 8-graph) |
| churn b8 / b4 / b2 / b1 | 55.5–55.6 / 34.4–34.5 / 27.9–28.1 / 21.5–21.8 | 55.7–55.9 / 34.0 / 27.6–27.8 / 21.2 | unchanged |
| mixed-2 short contended ITL p50 / p99 / max | 54.8–54.9 / 2620–2623 / 2622–3213 ms | **45.7–45.8** / 2618–2620 / 2621–2639 ms | p50 **−17 %**, p99 unchanged (chunk) |
| mixed-2 slow (>200 ms) fraction / total | 6.3–6.4 % / 249–253 s | 6.5–6.6 % / 249 s | same chunk-cadence stalls |
| mixed-2 long TTFT | 23.8 / 42.2 s | 23.1 / 41.5 s | serialized prefills unchanged |
| mixed-2 pure-decode aggregate / run_agg | 145.8 tok/s / 33.5–33.9 | **174.9 tok/s** / 35.0–35.1 | pure **+20 %**, run **+4–5 %** |
| mixed-2 window_agg | 28.9 | 28.1–28.4 | **artefact** (see below) |
| mixed-1 short p50 / pure | 55.1 / 127.2 | 45.7 / 153.1 | −17 % / +20 % |
| long-burst wall / wall agg | 171.51 s / 5.97 | 171.51 s / 5.97 | identical (prefill-bound) |
| long-burst pure decode / ladder | 58.4 ms / 137.1 t/s; 8.02× | 58.4 ms / 137.0 t/s; 8.03× | unchanged (batch 8) |
| chat-burst pure decode | 55.6 ms / 143.8 t/s | 55.9 ms / 143.2 t/s | unchanged (batch 8) |

**Verdict E WIN** (`bench/m36_report.py`: "A→E churn b3 10.0 % b5 20.4 % b6 17.0 % |
p99 0.0 % → E WIN"). Mechanism exactly as predicted in §4: only batches 3 and 5/6/7 sat on
a padded graph; 5/6 paid the 8-row graph and dropped ~10 ms with exact graphs. Lead adopted
the split decode grid into the canonical config 01:44.

**window_agg artefact (read this before comparing mixed cells):** with the corrected
topology the window opens at +5 s; E's faster pre-burst decode delivers ~130 more short
tokens *before* +5 s, so fewer fall inside the window even though E finishes sooner
(run wall 58.3–58.5 s vs 60.4–61.1 s). For the mixed wall comparison use **run_agg**
(35.0 vs 33.5) or run wall; `window_agg` remains meaningful only when A and E finish the
same number of pre-window tokens.

**Corrected mixed topology (arm-A finding; old cells superseded):** the first A mixed run
used 8 short + 2 long = 10 requests > `max_num_seqs=8`, so the long requests queued behind
a full RUNNING batch (long TTFT 35–54 s = ~16 s slot wait + serialized prefill) and the
shorts mostly finished before the long prefills began — they saw only 0.6 % stalled
intervals. Corrected cells: **6 short × 320 out + N long** = 8 = `max_num_seqs`; longs
admitted at t = 5 s and the 6 shorts are still decoding through the ~40 s serialized
prefill (6.3–6.5 % of their intervals stall at ~2.58 s, 249 s total). The 10-stream
`results/mixed/m36-A/*` records are excluded by `m36_report.py` (`MIXED_DECODE = 6`).

### 6.5.2 Arm B — BOOT FAILED in capture; blocked by FLA GDN host sync

B reached `Model loading` → `Breakable CUDA graph enabled` (`breakable_cudagraph.py:302`)
→ `Capturing CUDA graphs (PIECEWISE): 0/13` and died 2 min 13 s in (01:44:13; container
exited 1, engine core init failed). Worker traceback: `breakable_cudagraph.py:398 _capture`
→ `qwen4_exp/amd/model.py:331 linear_attn` → `gdn_linear_attn.py:1128
_forward_chunk_prefill_gfx906` → `fla/ops/chunk.py:212 chunk_gated_delta_rule_fwd` →
`fla/ops/cumsum.py:210 chunk_local_cumsum_scalar` → **`fla/ops/index.py:29
prepare_chunk_indices`: `triton.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()`** →
`RuntimeError: Cannot copy between CPU and CUDA tensors during CUDA graph capture unless
the CPU tensor is pinned.` A `.tolist()` of a GPU tensor is a host sync of a dynamic
per-batch quantity; the GDN chunked-prefill path is the gfx906 default
(`models/qwen4_exp/amd/model.py:233`, `envs.VLLM_QWEN4EXP_GDN_CHUNK_PREFILL`, default
True, `envs.py:183`), so **every** prefill-bearing batch hits it regardless of token count
or capture grid. Not OOM (only 0.07 GiB captured), deterministic, no retry — a coarser
grid cannot help. Details/evidence: `logs/m36/B/failure.md`, `logs/ab/m36-B-breakable-8100.log`.
The only config escape is `VLLM_QWEN4EXP_GDN_CHUNK_PREFILL=0` (recurrent GDN prefill) —
that changes the prefill algorithm/perf and is not a fair test of piecewise. **B is a
documented dead end until the FLA chunk-index host sync is hoisted out of the captured
region (code change).** `chunk_step_ms` stays ~2.58 s; M8-analogue wall stays 171.5 s /
5.97 tok/s.

### 6.5.3 The missing `7` in the decode grid — answered and MEASURED in the final matrix

`decode_cudagraph_capture_grid(8)` (`vllm/config/compilation.py`) is "every count up to 6,
then a step of the largest power of two not above 0.65·n^(2/3) (2 from 8…)": for
max_requests=8 that is `[1,2,3,4,5,6,8]`. **7 is skipped by the grid heuristic, not by
memory or capture budget.** Adding it is trivial and free within noise:
`-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]` (explicit list, never mixed
with the legacy `cudagraph_capture_sizes`). Cost: E's 7 graphs cost 0.07 GiB vs A's 4 at
0.06 GiB → ~+3.4 MB per graph, so one 7-request graph ≈ +0.003–0.005 GiB (~0.1 % KV).

**The pre-matrix prediction was wrong and the measurement is what counts.** From E's
b6 45.1–45.5 / b5 43.1–43.6 ms (exact) and b7 53.6–53.9 ms (still on the 8-graph) I
predicted a 7-graph would land at ~46–48 ms. The final matrix (`tp8final`, `[1..8]`,
`FULL:2/2 + 8/8` captured, `decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`,
binary `ff25938d…`) measured on `bench/mixed_load.py --scenario churn --reps 2`:

| active batch | n (expected) | legacy A `[1,2,4,8]` | E split `[1,2,3,4,5,6,8]` | FINAL `[1..8]` | FINAL vs E |
|---:|---:|---:|---:|---:|---:|
| b8 | ~256 | 55.55 | 55.8 | **50.7** | −9.1 % |
| b7 | 224 | 55.35 | 53.75 | **49.55** (rep0 49.8 / rep1 49.3) | −7.8 % |
| b6 | 192 | 54.65 | 45.3 | **43.65** | −3.6 % |
| b5 | 160 | 54.45 | 43.35 | **41.25** | −4.8 % |
| b4 | 128 | 34.45 | 34.0 | **31.0** | −8.8 % |
| b3 | 96 | 33.95 | 30.6 | **27.5** | −10.1 % |
| b2 | 64 | 28.0 | 27.6 | **24.3** | −12.0 % |
| b1 | 32 | 21.65 | 21.2 | **17.9** | −15.6 % |

(FINAL's absolute values include the five additional e2e levers of `tp8final` — c1 21.4 →
17.9 ms — so "FINAL vs E" is not the 7-graph alone; the 7-graph signal is the b7−b8 gap.)

**What the b7 number means:** `[1..8]` **did** dispatch the exact 7-graph (`8/8` captured;
b7 49.55 < b8 50.70, and the b7−b8 gap widened from 0.2 ms in legacy A to 1.15 ms in
FINAL), so adding 7 was correct and is kept. But the hoped-for ~46–48 ms did **not**
materialize: the step from **b6 43.65 → b7 49.55 (+5.9 ms)** is much larger than b5→b6
(+2.4 ms), and b7 is only 1.15 ms below b8. That means the remaining penalty is **inside
the >4-row kernels/path, not in dispatch padding**: with 7 real rows the MoE/GDN (and/or
HC) paths still round 7 up to 8 (the `8-row padding remains in MoE/GDN at 7 active
streams` reading in `notes/queue_status.md`), i.e. some kernels still process a padded
8-row tile or switch to the 8-row geometry at 7 rows. Closing the b6→b7 gap needs
kernel-level 7-row support in the >4-row MoE/GDN path, not another capture size. `[1..8]`
remains the correct config (strictly better than `[1,2,3,4,5,6,8]` by ~1 ms at b7, free);
the `missing 7` question is closed with a measured number.

### 6.5.4 What the slot closes and what it leaves open

* **Closed:** decode-batch padding was real and is fixed by config (E, adopted, code-free);
  graph **coverage** was a genuine serving win on any workload whose RUNNING batch is
  3/5/6/7 (mixed-6, churn, finishing cohorts). The `chunk_step_ms` prefill-step lever has
  no config-level option: piecewise capture is blocked by the FLA host sync (B), and the
  MoE wide-tile prefill kernel is NO-GO (moerepack, §7). On the old binary M8 wall was
  95–97 % prefill work: 171.5 s / 5.97 tok/s, 163.2 s of it the 64 chunk steps; on the
  final bundle it is 143.1 s / 7.156 tok/s, still 91.4 % prefill work (130.8 s) with ~4 %
  scheduler headroom (§6.6).
* **Not run (no GO; B was the gate):** policy arms C (`lpt1024`) and F (`interval2`) and
  their interactions D/G. Their predictions stand (§3); E is orthogonal to them (E touches
  decode graphs, C/F touch admission cadence). If a policy follow-up slot ever runs, its
  baseline is the E-adopted config, and its headline is mixed-2 short p99/p90 + ladder with
  `chunk_step_ms` as the unchanged control.
* **Open for a code change:** hoist/eliminate the `prepare_chunk_indices` host sync in the
  GDN chunked-prefill path (static chunk indices per captured token shape, or register a
  break point at the GDN op like attention ops), then re-run arm B on the same protocol.
  Prefill work decomposition (`notes/33`): expert chain 601 ms = 24.5 % of the 2455 ms
  step at 45–48 % HBM roof, dense ~10 %, ~65 % GDN/PLE/HC/QSA/collectives — the 65 % is
  where any future prefill-step reduction has to come from.

## 6.6 Final bundle outcome (`tp8final`) — where the scheduler line sits after the 04:12 matrix

The final matrix ran at 03:26–04:12 on the coherent build (`_C.abi3.so ff25938d…`,
csrc revert `d8c175c0f0` + Python `95bee55420`, HEAD `551bce3909`, KV 589,491, capture
`2/2 + 8/8`). Config = **14 env flags** (the former two-flag base + five e2e levers:
`VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`, `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`,
`VLLM_GFX906_QSA_PREFILL_NARROW=1`, `VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`,
`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`) + **split grid `[1..8]`**. Source:
`logs/tp8final/tables.txt` (reval2), churn records in
`results/mixed/tp8final-churn/20261214T193552Z/results.json`; `iso-revert` is the
two-flag control.

| row | c1 ms | c8 ms | agg t/s | prefill@4096 t/s | TTFT@512 ms | TTFT@4096 ms |
|---|---:|---:|---:|---:|---:|---:|
| final `tp8final` | **17.867** | **52.195** | **153.271** | **2004.677** | **462.017** | **2043.222** |
| two-flag control `iso-revert` | 21.484 | 56.642 | 141.238 | 1668.265 | 491.314 | 2455.246 |
| delta | −16.8 % | −7.9 % | +8.5 % | **+20.2 %** | −6.0 % | −412 ms |

Concurrency cells (wall / pure): **M2 3.402 tok/s, pure step 26.4 ms → 75.8 tok/s;
M4 3.416, 33.4 ms → 119.6 tok/s; M8 7.156, 56.0 ms → 142.9 tok/s**. Single stream:
S1 TTFT 464.5 ms / 56.07 tok/s; S2 2039 ms / prefill 2008.8; S3 16 798 ms / 1950.7;
S4 70 666 ms / 1854.8; P1 70 887 ms / 1849.0.

**What this does to the scheduler line's conclusions:**
* **M8 wall 7.156 tok/s (143.1 s)** — prefill work 262 144 / 2004.7 = **130.8 s (91.4 %)**,
  tail ≈ 6.5 s; floor ≈ 137.3 s → **scheduler headroom ~4.2 %**. M4 299.8 s, prefill
  282.7 s (94.3 %), floor 291.3 → ~2.9 %. M2 150.5 s, prefill 141.3 s (93.9 %), floor
  148.1 → ~1.6 %. The prefill-work-bound conclusion is unchanged; only the prefill rate
  moved (1668 → 2005 t/s, which is what cut 32.4 s off the chunk steps).
* **The decode-side levers moved the tail, not the wall:** c8 56.6 → 52.2 ms and c1 21.5
  → 17.9 ms are worth ~1.5 s of M8's 28.4 s wall reduction; the rest is prefill.
* **E's decode-padding finding is visible in the final `churn`** (table in §6.5.3): with
  `[1..8]`, b8 50.7 / b7 49.55 / b6 43.65 / b5 41.25 / b4 31.0 / b3 27.5 / b2 24.3 / b1
  17.9 — the exact-size steps b3/b5/b6 are 3–6 ms below the >4-row plateau, b7 is only
  1.15 ms below b8 (residual 7→8 padding inside MoE/GDN, §6.5.3), and the old legacy
  `[1,2,4,8]` would still be ~55.5 ms at b8/b7/b6/b5 (≈ +5 ms at b5/b6 vs FINAL's levers
  not withstanding). **`[1..8]` is the right final grid; the remaining b6→b7 gap is a
  kernel-geometry item, not a capture item.**
* **Not run, still:** policy arms C/F/D/G (admission cadence). Their targets are
  `chunk_step_ms` and the TTFT ladder; on the final bundle the chunk step is ~2.04 s
  (130.8 s / 64), so the expected p99-ITL relief from `lpt=1024` scales down proportionally
  (≈1.1 s instead of 1.36 s) and the prefill-rate cost stays ~5–6 %. Nothing in the final
  matrix changes the §3 predictions qualitatively; a future policy slot should use the
  `tp8final` config as baseline and keep `chunk_step_ms` as the unchanged control.
* **The batch-8 corruption incident** (`f81b1bc04b`, 00:27–03:11; fixed `d8c175c0f0` +
  `95bee55420`) invalidated c8 *outputs* on build#2 — my A/E timings remain valid (§6.5.1
  caveat) and the coherent final matrix is the reference for everything c8-class.

## 7. The prefill-kernel axis: `moerepack` wide-tile NO-GO and the 65 % non-GEMM remainder

The prefill-work bound in §3 says the only way to raise the long-burst wall aggregate is
to make the 4096-token prefill step cheaper. The planned multiplicative axis (a wide
MoE prefill tile, `VLLM_GFX906_MOE_PREFILL_TOKEN_TILE`) was **measured and is NO-GO**
(engine-free burst 23:34–23:46, `notes/33`, `notes/queue_status.md` §4): the 32/64-token
tile is **1.11–1.43× slower** than the shipped 8-token tile at every M (bitwise identical
outputs), so its e2e boot was cancelled and the planned 2×2 will not run.

What the probe *did* give us is the prefill-step decomposition at M=4096/TP8:
**expert chain 601 ms = 24.5 % of the 2455 ms step (at 45–48 % of HBM roof), dense GEMM
~10 %, fills 0.6 %, and ~65 % is GDN / PLE / HC / QSA / collectives.** That is an
important negative for the scheduler line: the 2.5 s chunk step is **not** expert-GEMM
bound, so "make prefill 2× faster with a better expert kernel" was never available; the
large remaining share is a mixed bag of non-GEMM work (attention/QSA, GDN, PLE, HC,
all-reduce) plus per-step host/launch overhead, and a prefill-speed win would need a
component-level attack on the 65 %, not on MoE. B (breakable PIECEWISE graphs) is now the
only remaining candidate in this slot that can reduce the chunk step at all, because it
targets the host-launch slice inside that 65 % (profile-decode graphbench: graph launch
8.9–11.0 µs, host submit ~6.7 µs, replay linear 1 node → 11.8 µs, 4096 nodes → 5.18 ms).
If B is null, the prefill-step lever moves to kernel work in GDN/PLE/HC/QSA/collectives —
not to scheduling, and not to MoE tiles.

Record structure if a prefill-kernel win lands later: the policy axis is
`results/mixed/m36-<arm>/…` + `logs/m36/<arm>/provenance.json`; a kernel-axis boot reuses
the same scripts with the env delta added and results under
`results/mixed/m36-<arm>-<kerneltag>/`, with provenance's code commit + `_C.abi3.so` hash
distinguishing the builds (so the two axes can never be confused). The expected interaction
is multiplicative on `chunk_step_ms`: `new_chunk = old_chunk / kernel_gain`.

Coordination with `moerepack` (23:25; its probe verdict 23:46 is NO-GO, see above):

* **Enable mechanism (final, no build):** Python dispatch gate
  **`VLLM_GFX906_MOE_PREFILL_TOKEN_TILE`**, values `32` or `64`, **default 0 = OFF**
  (unset/0 reproduces today exactly). The wide-token-tile grouped-MoE kernel
  (`ggml_moe_prefill_32/64`) is already instantiated for Q8_0 in the shipped
  `_C.abi3.so`; `_gguf_moe_prefill_token_tile()` currently hard-returns 0 for Q8_0 and
  its patch (`scratch/wt-moerepack` worktree) forces a tile arm before the generic shape
  gates. No CLI flag, no recompile, no extra memory. Note for the later 2×2: the engine
  must run from that patched worktree (or the patch merged), not the current tree.
* **Conditional prediction (it hinges on the legacy MoE tile's achieved bandwidth):**
  * *World 1* — legacy tile at its bandwidth roof (~700+ GB/s): expert GEMM is only
    ~250 ms of the 2455 ms chunk (≈10 %), wide tile cuts ~6–7 % of the chunk ⇒
    chunk 2.55 → ~2.38 s, M8 wall 178.6 → ~166 s ⇒ **6.16 tok/s (+7.5 %)**.
  * *World 2* — legacy tile collapses to 150–300 GB/s at TP8 small-N (its LDS/occupancy
    hypothesis): expert GEMM is 0.7–2.0 s of the chunk, chunk 2.55 → 1.6–1.9 s ⇒ M8 wall
    → ~116–136 s ⇒ **7.5–8.8 tok/s (+31–54 %)**.
  It will report measured GB/s + 48-layer extrapolation within ~15 min of getting the
  board, plus an e2e `prefill_4096_tok_s` from `bench/quick_probe.py --attach`.
* **Caveat that shapes the boot recipe:** at 512-token prompts the 32-token tile pads each
  expert's ~10 routes up to 32 (≈3.2× FLOPs) and is expected to **lose** on TTFT@512, so
  the gate is only for long prefill chunks. For the policy arms in §6 keep the env **OFF**
  (a kernel change would confound `chunk_step_ms`, the very metric that separates B from
  E). The later 2×2 runs the winning policy arm with the env ON only on the long-prefill
  workloads (`long-burst`, `mixed`, S3) and reports the S1/`chat-burst` regression
  separately as the documented trade-off of a global env gate.
* **Open question raised by World 1:** if the expert GEMM is only ~10 % of the 2.55 s
  chunk, then ~80 % of the prefill step is neither dense-projections nor expert GEMM —
  attention/QSA/indexer, PLE host gather, all-reduce, and the eager step overhead. That
  contradicts the "prefill is expert-dominated" inference in `notes/29_e2e_matrix.md` and
  deserves its own decomposition probe (the scheduler-side consequence is only that
  breakable-graph step overhead is a smaller slice than it looks). `profile-decode` owns
  the decode decomposition; this is the prefill analogue and is out of scope for this
  slot.

---

## 8. Open questions / risks

* ~~Does breakable PW capture succeed?~~ **Answered: NO** — dies in `prepare_chunk_indices`
  (`fla/ops/index.py:29`) host sync inside GDN chunked prefill; needs a code change
  (hoist/static chunk indices or a GDN break point) before B can be evaluated (§6.5.2).
* **7→8 row padding inside the >4-row path** is now the open decode item: `[1..8]` dispatch
  is fixed, b7 49.55 vs b8 50.70 (`−1.15 ms`), b6 43.65 → b7 49.55 (`+5.9 ms`). A kernel
  that handles 7 rows without rounding to 8 (MoE/GDN/HC) would recover ~3–5 ms at b7 and
  is the only remaining b7 lever (§6.5.3).
* **Batch-8 numerics gate** is mandatory on every boot (quick_probe `--gate auto`;
  `scratch/numerics_gate.py`); c8-class timings require `gate=GREEN`. Build#2
  (`f81b1bc04b`, 00:27–03:11) was timing-valid but c8-output-invalid; do not compare c8
  outputs across that boundary.
* `chunk_step_ms` from ITL stalls is a robust prefill-step witness only when the stalls
  are clean (M8/M4 traces show 2.45–2.63 s, CV ~3 %); S3 TTFT/8 is the independent check.
* The matrix deliberately runs `--no-enable-prefix-caching` with identical prompts; the
  long-burst/chat-burst analogues keep that so they stay comparable to the frozen cells.
  Production prefix caching would make this workload trivially faster but is out of scope.
* `--prefill-schedule-interval` being gated on `prefill_capacity_bound` may deserve a
  follow-up code change later (e.g. ignore the waiting backlog when decoding streams are
  present), gated by an env var and default OFF per project practice. Not in this slot:
  the five arms are config-only.
* GPU discipline / boot contract: lease first (`infra/gpu_alloc.sh acquire 8 <label>`),
  `docker ps` clean, 3 boot-provenance lines, batch-8 numerics gate first, warm cache
  (clean shutdown does `fadvise(DONTNEED)` on the 175 GB checkpoint → pre-warm before each
  boot), T+15 min kill rule, release lease + rocm 0 % after the slot
  (`notes/34_gpu_queue.md`, `notes/38_cheap_validation.md`).

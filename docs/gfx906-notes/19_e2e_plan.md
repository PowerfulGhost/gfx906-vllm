# 19 — L3 end-to-end measurement plan (owner: `matrix`)

Status: **armed**. Runbook: [`bench/MATRIX_RUNBOOK.md`](../bench/MATRIX_RUNBOOK.md).
Binding protocol: [`06_bench_protocol.md`](06_bench_protocol.md). Harness reference:
[`11_harness.md`](11_harness.md). No L3 number has been measured on the real model yet;
this note is the plan, the arm list and the per-cell budget that make the matrix fit in
one GPU window.

---

## 0. What was hardened while waiting for a working server (CPU only)

| piece | state | evidence |
|---|---|---|
| `bench/l3_e2e.py` | streaming per-request TTFT/TPOT/ITL; per-cell hard timeouts; `--concurrency`; `--max-model-len-guard`; per-cell status ledger | `python bench/l3_e2e.py --self-test` → **PASS** (16/16 checks, mock server) |
| `bench/smoke_cell.py` + `runner.py smoke` | one S1-shaped request, hard 60 s timeout, ≥ 1 tok/s gate, records a run | fast mock → `measurable` rc=0; 0.8 tok/s mock → `slow` rc=3; dead port → `no-server` rc=4 |
| `bench/server_restart.sh` | start/stop/restart one server with env/flag delta, blocks until `/v1/models`, saves `GPU KV cache size` | `bash -n` OK; status/port paths tested (no GPU start) |
| `bench/ab.py` server-restart hook | `--restart-cmd/--stop-cmd/--ready-url/--preflight/--arm-spec/--lease`; palindrome; collects run dirs by new-`metrics.json` diff; multi-metric report | mock run over 4 blocks: `a b b a`, 2 samples/arm, verdict `real` |
| four A/B wrappers | `bench/ab_repack.sh`, `ab_moe_ladder.sh`, `ab_mtp.sh`, `ab_tp.sh` → `bench/ab_l3.py` | `--dry-run` works for all four; refuse without `MATRIX_GPU_WINDOW=1` |
| `bench/parity.py` | `--mode check` golden readiness; server mode sends golden **prompt token ids** and checks echoed ids; saves jsonl | check: 0/5 → PENDING; fake goldens: 5/5 READY; mock server: 100 % PASS / mismatch FAIL |
| `bench/l3_report.py` | matrix table from `metrics.json` + yardstick ratios + PENDING/SKIPPED reasons | existing Qwen3-0.6B S1 run renders correctly |
| `bench/run_matrix.sh` | one command for smoke + S1-S4 + M2/M4/M8/P1 + report; refuses without the window | `--dry-run` prints the full plan, creates no run dir |
| guard on a real server | read-only `/v1/models` + `/metrics` + log parse on `:8100`: `max_model_len=8192`, `kv_cache_tokens=1,357,687` (log and metrics agree); S1/S2 runnable, every 32k/128k cell (S3/S4/M2/M4/M8/P1) skipped with the exact reason | no request sent; per lead, `:8100` is `pp4-debug`'s experiment and is not a measurement target |

Deliverable files: `bench/MATRIX_RUNBOOK.md`, `bench/l3_e2e.py`, `bench/smoke_cell.py`,
`bench/server_restart.sh`, `bench/ab.py`, `bench/ab_l3.py`, `bench/ab_*.sh`,
`bench/parity.py`, `bench/l3_report.py`, `bench/run_matrix.sh`.

---

## 1. Sequence imposed by the coordinator

1. `pp4-debug` reports a serving config. **No measurement before that.**
2. **Golden window** (~10 min, llama.cpp container, 8 GPUs):
   `python bench/runner.py llama --stage golden --order TP2PP4 --tag golden-matrix`
   → `results/golden/llamacpp_g0*.json`; then `bench/parity.py --mode check` must say
   `READY 5/5`. This is requested from `lead`, not started independently.
3. **S1–S4 single-stream**, reported before anything else (smoke gate first, ≥ 1 tok/s).
   One-command form: `MATRIX_GPU_WINDOW=1 bash bench/run_matrix.sh ...` (smoke ->
   S1-S4 -> M2/M4/M8/P1 -> report).
4. **M2/M4/M8 + P1**.
5. **A/B arms in priority order:** `repack` → `moe_ladder` → `mtp` → `tp`.

While `pp4-debug` owns `:8100`, nothing is fired at it. The first command against a
candidate server is the 60 s smoke cell; its TTFT and observed rate go to the
coordinator before a sweep is considered.

---

## 2. Metrics and matrix (recap, binding definitions in notes/06)

Per request: `TTFT = first output token - send` (includes queueing+prefill),
`TPOT = (last - first)/(n_out-1)`, `out_tok_s = n_out/(last-first)`,
`prefill_tok_s = n_in/TTFT`. Aggregate = total output tokens / cell wall clock.
Each cell: 1 discarded warmup + **3 reps**; report median + min/max; L3 noise
gate `CV < 1.5 %`, and an A/B effect is real only if
`|median_A - median_B| > max(1.5 %, 2*stdev)`.

| id | in | conc | out | purpose | per-rep budget | per-cell (4 reps) |
|---|---:|---:|---:|---|---:|---:|
| S1 | 512 | 1 | 256 | sanity/regression | 300 s | 20 min cap |
| S2 | 4096 | 1 | 256 | short prefill | 420 s | 28 min cap |
| S3 | 32768 | 1 | 256 | long single stream | 900 s | 60 min cap |
| S4 | 131072 | 1 | 256 | **priority 1+2** | 1800 s | 120 min cap |
| M2 | 131072 | 2 | 256 | **priority 3** | 1800 s | 120 min cap |
| M4 | 131072 | 4 | 256 | **priority 3** | 2400 s | 160 min cap |
| M8 | 32768 | 8 | 128 | throughput ceiling | 900 s | 60 min cap |
| P1 | 131072 | 1 | 1 | isolate prefill (TTFT) | 900 s | 60 min cap |

Expected wall clock at llama.cpp-yardstick speed (the optimistic case a working
vLLM config should approach), warmup included:

| cell | S1 | S2 | P1 | S3 | M8 | S4 | M2 | M4 | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seconds | 25 | 32 | 304 | 105 | 400 | 333 | 392 | 632 | **~37 min** |

This is the ~40-minute target: 8 cells × (1 warmup + 3 reps) with the per-cell
timeouts only as failure caps. A config that hits a cap is PENDING, not measured.

---

## 3. The four A/B arms (exact deltas, expected effects, kill switches)

All four are **L3 confirmations of effects already measured at L1/L2** (protocol rule:
a change reaches L3 only after the cheaper layers pass). Each A/B block is a fresh
server process; env changes cannot be applied to a live process (all knobs are read
at import / C++ static init).

### 3.1 `ab_repack` — Q8_0 two-plane repacked prefill GEMM (priority 1)

```
A (off): VLLM_GFX906_Q8_REPACK_MMQ=0      # default; canonical MMQ prefill path
B (on):  VLLM_GFX906_Q8_REPACK_MMQ=1      # two-plane layout + 64x128 dp4a tile
```
* Expected: **+34…55 % prefill** (`S2.ttft_ms`, `S2/P1.prefill_tok_s`); decode
  unchanged (the kernel is bitwise identical to MMQ, notes/13_port_mmq.md).
* Cells: `S2,P1` (quick: `S2`), reps 2 → 4 server restarts (~20 min).
* Kill switch: `VLLM_GFX906_Q8_REPACK_MMQ=0` (A is the kill-switch arm; no rebuild).
* Extra VRAM: one additional copy of the dense Q8_0 weights — the reason the
  memory-perfect TP2xPP4 shape is the right host for this arm.
* Witness check: the wrapper requires the server log line `two-plane repacked
  layout` on the ON arm (and rejects `has no ggml_repack_q8_0_two_plane op`), so
  a stale `.so` cannot make the A/B look like a null result.

### 3.2 `ab_moe_ladder` — MoE GEMV geometry ladder + router top-k by rank (priority 2)

```
A (off): VLLM_GFX906_Q8_GEMV_LADDER=0  VLLM_GFX906_TOPK_RANK=0
B (on):  VLLM_GFX906_Q8_GEMV_LADDER=1  VLLM_GFX906_TOPK_RANK=1
```
* Expected: **+3…4 % decode** (48-layer pass measured +3.37/+3.98 %, real weights),
  router top-k kernel **−25.1 %** (16.07 → 12.03 µs); both bitwise-identical ids/weights.
* Defaults are ON on gfx906, so A is the explicit kill-switch arm (both `=0`).
* Cells: `S1,S2` (quick: `S1`), reps 3 → 6 restarts (~15 min). A 3–4 % effect needs
  the 3-rep palindrome; with 2 reps it would sit at the noise threshold.
* Kill switches: `VLLM_GFX906_Q8_GEMV_LADDER=0`, `VLLM_GFX906_TOPK_RANK=0`.

### 3.3 `ab_mtp` — MTP speculative decode depth 2 (priority 3)

```
both arms: model = Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf
A (base):  (no --speculative-config)
B (mtp2):  --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```
* Expected: **+25…35 % decode** (the fork's README measured 69.72 → 93.78 tok/s on
  Qwen4 at 4k/512, depth 2).
* `num_speculative_tokens=2` is the only depth used. **Depth ≥ 4 is refused** by
  `ab_l3.py`: the verify batch leaves the MMVQ fast path (notes/09_gguf_integration.md).
* Cells: `S1,S2` (quick: `S1`), reps 2 → 4 restarts (~18 min, the 191 GB fused file
  load dominates).
* Kill switch: omit `--speculative-config` (A is that arm).

### 3.4 `ab_tp` — deployment shape (priority 1 of the project goals)

```
TP2xPP4 : --tensor-parallel-size 2 --pipeline-parallel-size 4   (8 GPUs)
TP2xPP2 : --tensor-parallel-size 2 --pipeline-parallel-size 2   (4 GPUs)
TP4     : --tensor-parallel-size 4 --pipeline-parallel-size 1   (4 GPUs)  [blocked]
```
* The question is not a percentage: which legal shape serves at all and serves best.
  Known status: TP2xPP4 is memory-perfect (16.1 GiB/rank, 0 offload, 2.04 M KV
  tokens) but stalled at the first step (§7a of notes/16); TP2xPP2 serves at
  ~0.1 tok/s (expert PCIe streaming); TP4 fails in QSA merged-QKV sharding
  (`13312/4 = 3328 = 6.5 x 512`) until agent `qsa-tp4` lands the KV-head replication.
* Cells: `S1,S4` (quick: `S1`), reps 2. `TP4` is excluded unless
  `--include-blocked`; running it before the fix costs a 10-minute ready timeout.
* Kill switch: the shape flags themselves; no env var.

---

## 4. Failure policy (summary; operational detail in the runbook §6)

* **Smoke < 1 tok/s** → no matrix; report TTFT/rate and PENDING.
* **Cell hangs** > its budget → watchdog aborts, partial TTFT/n_out are kept under
  `S*.pending.*`, `matrix_status.json` records PENDING + symptom, sweep continues.
* **/health dies** → all remaining cells PENDING with the health symptom.
* **Server restart fails** → that arm PENDING; the A/B runner aborts (never compares
  against an arm that did not run).
* **Noisy cell** (CV > 3 %) → one re-run; never drop a rep. **A/B** → palindrome order,
  median + spread, `max(1.5 %, 2σ)` rule.
* **Guard-skipped cell** (needs more than `max_model_len` or 95 % of KV) is recorded
  as SKIPPED with the exact numbers; it is not a failure and not a number.

---

## 5. Provenance and the numbers contract

Every cell run is one `results/<date>/l3/<run-id>/` with `cmd.txt`, `stdout.log`,
`env.json` (host, kernel, git commits, docker image id, number-affecting env, rocm-smi
before/after; L3 sets `DSH_SKIP_TORCH_INFO=1` so the client’s env capture cannot create
a HIP context on GPU0 and steal memory from the server), `metrics.json`,
`requests.jsonl` (per-request TTFT/TPOT/ITL), and
`matrix_status.json` (per-cell status + guard reasons). `bench/l3_report.py` renders the
matrix strictly from those files. Every report row carries `run_id`, `cmd`,
`git_commit`, `env_hash`; no number is typed by hand.

**The frozen server needs `--max-num-seqs >= 8`**: M8 is 8-way; with a cap of 4
the eight requests queue in two waves and M8 is no longer the protocol's
throughput ceiling. The guard reads `max_num_seqs` from the server log and marks
such a cell SKIPPED with the exact reason; `server_restart.sh` defaults to 8.

**The frozen `--max-model-len` must be >= 131328** (131072 input + 256 output;
P1 needs 131073). If the working server is pinned at 131072, the guard records
S4/M2/M4/P1 as SKIPPED with `needs n_in+n_out=131328 > max_model_len=131072`;
that is a legitimate finding about the config, not a reason to shrink the cell.

**Prefix caching is OFF for every matrix cell** (`--no-enable-prefix-caching`):
warmup + 3 reps use the same fixed prompt, so a warm prefix cache would turn
`TTFT` into a cache-hit latency and make `prefill_tok_s` meaningless. This is a
recorded config choice, not a hidden default; a cache-specific experiment would
have to use unique prompts per request and be labelled as such.

Server-side facts recorded per config: the exact server argv/env, the docker image id,
the engine git commit, and `GPU KV cache size: N tokens` +
`Maximum concurrency for ...` from the server log (`server_restart.sh` saves
`<log>.kv.txt`). `--max-model-len` is frozen to the working config's value for the
whole matrix so cells stay comparable.

Yardstick for the report (same rig, same Q8_0 weights, llama.cpp fork TP2xPP4):
pp512 857 t/s, pp4096 2190 t/s, pp131072 1728 t/s; tg128 46.2 / 41.5 / 35.3 tok/s at
depth 0 / 32k / 128k ([`11_llamacpp_baseline.md`](11_llamacpp_baseline.md)).

---

## 6. What "done" means for L3

1. Smoke evidence (TTFT + rate) for the working config.
2. `l3_report` table for **S1/S2/S3/S4** on that config, compared with the yardstick,
   with any PENDING/SKIPPED cells and their `matrix_status` reasons.
3. The M2/M4/M8/P1 table (aggregate tok/s, P1 prefill-only).
4. A/B verdicts, in priority order, each with the exact env/flag delta, the median
   delta, the required `max(1.5 %, 2σ)`, and the kill switch.
5. Parity result against the llama.cpp goldens (token match per prompt) and the PPL
   gate if a logprob source exists.
6. One final message linking every run-id; no bare numbers.

Until a config passes the smoke gate, all of the above is **PENDING** — the harness
records the reason rather than inventing a number.

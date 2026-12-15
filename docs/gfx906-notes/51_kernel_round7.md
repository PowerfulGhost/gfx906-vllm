# 51 — Round 7: w1 expert-loop · c8 HC chunk-rejoin · QSA HIP scoping · AR push load-fix

Owner: lead + tracks (A `port-moe`, B `hc-opt`, C `prefill-attn`, D `ar-fuse`); board `quartermaster`.
Window: **2026-12-15 09:50 → ~11:15** (+08:00). Written 09:56 — **kickoff + pre-registered acceptance,
committed BEFORE any round-7 treatment data** (retro-5 §B: round-6 lacked a timestamped pre-registration
quote; this note is the citable artifact for round 7).

State at kickoff: HEAD `030101d26e` == `fork/gfx906-opt`, tree clean; canonical row **`tp8k6f`**
(21-var env, env_sha `56563a5d`, `.so b2 _C 45e121a9…`, tree `428a312ace`, KV 536,707): c1 17.942 /
c8 51.670 / agg 154.829 / prefill_4096 2260.634 / TTFT@512 433.310 / TTFT@4096 1811.881 / S2 1813.25 /
P1 63 230.2; parity pp4096 1.032× / S2 1.031× / P1 1.20× / pp512 1.38×. Board: 0 containers / 0 live
leases. No config/tile lever left; everything below is kernel/transport redesign.

---

## 1. Tracks and lanes

| track | owner | lanes | target | gap it attacks |
|---|---|---|---|---|
| **A — MoE w1 expert-loop** | `port-moe` | dev 0–1 (`w1-r7`) | in-engine op A/B at M=8/512/4096; gate ≥ −40 ms/48L (w1 7.09 ms/layer = 340 ms/48L; 64 % byte roof, 48 % useful) | MoE prefill w1 = the last big MoE row |
| **B — c8 HC 4-row chunk-rejoin** | `hc-opt` | dev 2–3 (`hc-r7`) | c8 −0.8…−2.0 ms (2× `qwen4exp_hc_mix` calls + 3×2 `torch.cat` at rows>4; 329 cats / 1.558 ms raw c8); c1 flat | c8 decode glue/HC (T4's pointer) |
| **C — QSA prefill hand-written HIP (scoping only)** | `prefill-attn` | dev 4–5 (`qsa-r7`) | design + standalone HIP microbench of the inner loop vs the engine's Triton kernel; go/no-go + expected ms/layer | QSA sparse family 296 ms trace @0.78 TF; ≈121 ms/12L residual on the narrow basis |
| **D — AR push load-slowdown diagnosis (CPU-only)** | `ar-fuse` | none (spare 6–7) | mechanism + minimal load-safe fix for the 6× host-load slowdown with `VLLM_GFX906_CUSTOM_AR_PUSH=1`; exact boot env for one in-engine AR timing | AR 5.93 ms @c1 (31 % busy, largest family) / 11.22 ms @c8 (21.6 %) |

Rules (notes/38 §13.6–§13.8): no shared-tree edits before the integration slot; single writer per csrc
file (A `csrc/quantization/gguf/moe.cuh`; B its HC csrc files; C none; D Python-only if any); **commit
before rebuild**; no rebuild/boot while any L1 lease is held; L1 hard stop 10:30 + all leases released;
`VLLM_GFX906_MOE_W1_LOOP` / HC flags default **OFF**; M-tier enumeration mandatory (M=8 = old kernel;
loop gated `n_tokens >= 128` from the start); engine's own op is the "current" arm; paired alternating
A/B — no single-pass sweeps.

## 2. Pre-registered acceptance (same-binary control/treatment pair; written before treatment data)

Boot pair on the new binary epoch **b3** (built from the committed tree; anchor = committed HEAD):
`tp8k7fo` = **control**: 21-var `tp8k6f` env only (no new flags) — gate FIRST → warm-up 4096 prefill
(hidden JIT + attach-cell hygiene, §13.8) → attach → S2 → P1. `tp8k7f` = **treatment**: 21-var +
`VLLM_GFX906_MOE_W1_LOOP=<chunk>` (if A lands) + HC flag(s) (if B lands; Python-only B needs no rebuild)
— same sequence on the same `.so`. If only one track lands, the other flag is simply absent; no boot is
added for a track that has no flag. Optional 3rd boot `tp8k7ar` (only if D lands a load-safe fix and the
load witness is back to ~30 s): 21-var + w1/HC flags + `VLLM_GFX906_CUSTOM_AR_PUSH=1` + the in-engine AR
probe env; gate → warm-up → attach → S2 → P1; used for the decode cells only.

**Control validity**: control ≡ `tp8k6f` within ±0.5 % on c1 / c8 / prefill_4096 / S2 / P1 — otherwise
**hold + report before the treatment boot** (rebuild drift or a tree regression). Gates GREEN on both
arms; prompt_ppl `1.2318803027669676`; batch-1 identical; batch-8 healthy; D-band rule unchanged.

**Legs** (treatment vs same-binary control):

| leg | rule | notes |
|---|---|---|
| **w1** (A) | **ΔS2 ≤ −35 ms and/or ΔTTFT@4096 ≤ −60 ms** | S2 = 4096-token prefill TTFT (1813.25 on `tp8k6f`), so both legs measure the same prefill; ΔP1 ≤ −1.5 s expected (linear in tokens) |
| **HC** (B) | **Δc8 ≤ −0.8 ms** | c8 band 50.8–53.0; c1 may move −0.0…−0.2 ms (48 cats/0.194 ms) — guard only |
| **AR** (D, optional) | **Δc1 ≤ −2.0 ms and/or Δc8 ≤ −4.0 ms**, load witness ≤ ~40 s, \|Δprefill\| ≤ 1 % | adopt only with a valid in-engine AR timing (probe) or a clean same-binary decode delta; if the load is slow or D needs csrc → skip the boot, record `notes/45` §11 residual |
| guards | \|Δc1\| ≤ 0.5 ms unless the AR leg is being adopted; **no c8 regression > +0.3 ms** unless HC/AR leg; prefill not worse than −0.5 % unless w1 leg; gates GREEN | a leg that fails is recorded as a negative, not retried into significance |

Adoption = per-flag: each landed flag is adopted iff its leg passes **and** no guard is violated; the
canonical row becomes the treatment row (`tp8k7f`) with the accepted flags (env = 21 + accepted flags,
env_sha recomputed); if no leg passes, canonical stays `tp8k6f` and the rows are diagnostic.
Diagnostic/rejected rows are kept (no deletion), JIT-polluted attach cells are marked, and the transfer
arithmetic (L1 op-level ms/layer → e2e ms) is reported for each adopted leg.

## 3. What "no lever left" means here

Round-6 close: config/tile lever list exhausted (`notes/99` §20); the queue is kernel redesign:
w1 expert-loop (~−50…−77 ms/48L), QSA hand-written HIP (≈121 ms/12L residual, −220 ms class only if
the 296 ms trace family is replaced wholesale), HC 8-row/Q8 c8 path, HC epilogue fusions (~18–21 ms
each), GDN chunk_h deprioritized (15 %-of-peak dot wall), AR transport (latency-bound 5.93/11.22 ms;
96→48 concat dead — serial chain), warmup tooling (first >512-row prefill +0.76 s cold JIT).
Round 7 attacks w1 (A), the c8 HC split (B), the QSA HIP go/no-go (C), and the AR load blocker (D).

## 4. Scope note (user, 09:50)

Customer services (`llama-server.service`, `llama-webui.service`, `llama-tunnel.service` — stopped since
round 2) are **no longer managed**: no status checks, no touch. The optimization goal continues
unchanged. (They remain stopped + enabled; nothing on the board depends on them.)

## 5. Result

**Same b3 binary on every row** (`_C.abi3.so bf98202199a5c66e…` 131,716,624 B 10:08:37, `_rocm_C`
`aff1dccc37c1dd13…` 40,855,160 B 10:06:27, version `0.1.dev12670+g5e7343346.rocm714`; anchor =
committed HEAD `5e73433462` for `tp8k7fo`/`tp8k7f`, `b34dc56dd8` docs-only for `tp8k7hc`/`tp8k7ar`;
`csrc` newer than `.so` = 0; b2 `45e121a9` backed up). Warm-up 4096 prefill before gate/attach on
every boot; gate FIRST on every row (GREEN: A prompt_ppl 1.2318803027669676, B batch-1
[1.119467, 1.119467], C batch-8 healthy, D ≥ 4, E/G pass).

| row | env | attach c1 / c8 / prefill@4096 | S2 TTFT (reps) | P1 TTFT (reps) | gate | load (max rank) | env_sha |
|---|---|---|---|---|---|---|---|
| `tp8k7fo` **control** | 21-var `tp8k6f` env only | 17.908 / 51.662 / 2257.4 (TTFT 1814.45, t512 432.85) | 1811.95 (1812.6, 1811.3) | 63,149.25 (63,126.8, 63,171.7) | GREEN 10:23:31; D 21–29 | 162.0 s | 56563a5d |
| `tp8k7f` diagnostic (w1+HC) | 23-var = 21 + `MOE_W1_LOOP=8` + `HC_MIX_OUT=1` | 17.927 / 50.247 / 2226.7 (TTFT 1839.51, t512 435.18) | 1841.0 (1839.9, 1842.1) | 63,985.8 (63,961.8, 64,009.8) | GREEN 10:32:35; D 21–29 | 157.2 s | e414c066 |
| `tp8k7hc` **canonical** (HC only) | 22-var = 21 + `HC_MIX_OUT=1` | 17.892 / **49.889** / 2260.3 (TTFT 1812.4, t512 432.7) | 1811.9 (1811.6, 1812.2) | 63,184.95 (63,154.6, 63,215.3) | GREEN 10:48:49; D 4–49 (4s also in tp8k6f) | 159.9 s | 836f9f04 |
| `tp8k7ar` (HC + AR push/lazy) | 24-var = 21 + `HC_MIX_OUT=1` + `CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1` | **not serving** — hung at engine start | — | — | n/a | 165.2 s (normal); lazy line once 10:57:30; then shm_broadcast stall 10:58:29/10:59:29 | — |

**Control validity:** `tp8k7fo` ≡ `tp8k6f` within ±0.5 % on every cell — c1 −0.18 %, c8 −0.02 %,
prefill −0.16 %, S2 −0.07 % (−1.3 ms), P1 −0.13 % (−81 ms) → b3 has no rebuild drift; gates GREEN;
same-binary pairing valid. KV: 536,707 (control) / 537,151 (`tp8k7f`, `tp8k7hc`) — within boot spread
±0.6 %, HC_MIX_OUT zero-memory claim holds.

### 5.1 Verdicts

| track | leg | measured | result |
|---|---|---|---|
| **A w1** (`MOE_W1_LOOP=8`) | ΔS2 ≤ −35 ms and/or ΔTTFT@4096 ≥ +60 t/s | **S2 +29.05 ms (worse, +1.60 %)**; prefill 2257.4 → 2226.7 t/s → TTFT@4096 +25.06 ms (worse); P1 +836.55 ms (+1.32 %) = 32 × 26.1 ms; warm-up +20.3 ms | **FAIL → WITHELD.** `a96adcbbb3` stays in the tree default-OFF; not in any boot of the canonical env. `tp8k7f` kept as the diagnostic row. |
| **B HC** (`HC_MIX_OUT=1`) | Δc8 ≤ −0.8 ms | `tp8k7hc − tp8k7fo`: **Δc8 −1.773 ms** (49.889 vs 51.662; `tp8k7f` arm −1.415 → both pass, boot noise ±0.35); Δc1 −0.02 (guard |Δc1| ≤ 0.5 ✓); prefill +0.13 % (not worse ✓); S2 −0.05 ms; P1 +35.7 ms (+0.06 %, noise) | **PASS → ADOPTED** (`VLLM_QWEN4EXP_HC_MIX_OUT=1`). |
| **D AR** (`CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1`) | Δc1 ≤ −2.0 and/or AR-only Δc8 ≤ −4.0; |Δprefill| ≤ 1 %; load witness normal; gates GREEN | not measurable — `tp8k7ar` hung **before capture**, after the lazy deferred init completed on all ranks: load 165.2 s normal; the `push-path buffers initialised on first use ... after the weight load` line at 10:57:30 is `info_once(scope="global")` (rank 0 only by construction) → init done on all ranks; the hang is after it (prime suspect first-ever in-engine push-kernel execution / `barrier_at_end` deadlock; then capture hazard; then gloo `all_gather_object` under inference mode); `shm_broadcast: No available shared memory broadcast block found in 60 seconds` 10:58:29 and 10:59:29, no capture/progress, no worker traceback; boot killed (see `notes/45` §11.7/§11.8) | **NOT ADOPTED / skipped**; lazy push-AR init is not hang-safe at first use → round-8 ar-fuse item (`notes/45` §11 residual). |

**Canonical row = `tp8k7hc`**: env = 21-var `tp8k6f` env + `VLLM_QWEN4EXP_HC_MIX_OUT=1` = **22 vars**,
env_sha **836f9f04**; `.so b3 bf98202199a5`; tree `b34dc56dd8` (docs-only on `5e73433462`; kernel
binary `bf982021`); c1 17.892 / c8 49.889 / prefill 2260.3 / TTFT@512 432.7 / S2 1811.9 / P1 63,184.95;
gate GREEN. `tp8k7fo` = same-binary control; `tp8k7f` = w1 diagnostic; `tp8k7ar` = aborted boot
(timeout/hang, no row).

**w1 L1→e2e transfer.** L1 op-level: w1 7105 → 5799 µs/layer at M=4096 uniform (−18.4 %, −62.7 ms/48L)
and 6708 → 5034 skew64 (−25.0 %, −80.4 ms/48L), bitwise; b3 op A/B reproduced it (−61.8 / −79.0
ms/48L); expected ΔS2 ≈ −50…−80 ms, ΔP1 ≈ −2.0…−2.6 s. **Measured e2e: ΔS2 +29.05 ms, ΔP1 +836.6 ms**
— the op-level win did not transfer; the sign reversed. This is the round's main negative result and
the transfer lesson: an isolated-op win (bitwise, replicated on the production binary) still needs
the in-forward trace before adoption. Diagnosis in `notes/33` §20.1: routing shape **excluded** by
data (5 routings at M=4096 all −18…−25 %; expert-runs per 8-block chunk bounded ≤ ~2.1; uniform is
the worst case at 1.67 and still −18 %); call/layout identity verified (same `ggml_moe_a8` args,
aligned block 8, `tpp`/`expert_ids` layout, `block_num_y` 5568; gate matches no other op; 48 calls
per prefill, 0 at M=512/c1/c8); b3 binary clean; HC flag decode-only by code → attributable to
`W1_LOOP=8`. Not verified (needs a w1-ON trace): the +26 ms/4096 arithmetic leaves +91 ms
unaccounted (~+1.9 ms/layer net): either the w1 kernel in-forward is 7.6–11.3 ms/layer (loses its
isolated advantage) or the rest of the prefill is ~7 % slower. Leading hypothesis: the loop's
per-expert-run un-pipelined 26.1 KB weight-tile loads (load → sync → compute, 20 K-chunks, no
prefetch) lose the two-phase baseline's register-prefetch latency hiding in the forward context
(in-flight TP8 all-reduce, 8 ranks); weaker: prefill-only power/clock response. Round-8 plan: trace
`moe_q8_0_w1_loop` in a w1-ON boot (≈5.8 ms/layer → effect outside w1; ≈7.6–9 → in-forward latency);
if latency: K-chunk register prefetch (27 VGPR budget at `__launch_bounds__(256,2)`) or a 128+64
two-phase no-padding tile with token-block batching only when blocks/expert ≥ CHUNK; do not
routing-gate. Full record: `notes/33` §20/§20.1; artifacts `scratch/k7_moe/`,
`results/kernel/moe/k7-w1-20261215/`.

### 5.2 Remaining / round-8 candidates

* w1: trace → prefetch/two-phase no-padding tile (above). Still the largest MoE prefill item
  (340 ms/48L; L1 −62.7…−80.4 ms/48L unclaimed).
* AR push: loads safely (165 s, no 300 s cut) and the deferred init completes on all ranks, but the
  boot hangs before capture — prime suspect the first in-engine push-kernel execution; round-8 plan
  (`notes/45` §11.8): lockstep `force_ready()` from `GPUWorker.load_model()` (barrier before/after),
  `broadcast_object_list`/file handle exchange instead of `all_gather_object`, per-rank debug
  markers, `--enforce-eager` boot to separate kernel-vs-capture.
* HC: adopted; further decode rows/attach-order effect (c8 49.889 vs 51.662; band 50.8–53.0 note: the
  adopted row is *below* the old band, a win not a violation).
* No lever left in this round for prefill beyond w1; QSA-HIP scope / GDN / HC down+inject remain the
  big prefill items (`notes/33` §9.3, `notes/51` §3).

### 5.3 Corrections, re-pin and lessons (lead, 11:06)

**AR correction (from `notes/45` §11.8):** the lazy line uses `logger.info_once(..., scope="global")`
→ **rank 0 only prints**; TP0's line at 02:57:30 therefore implies **all 8 ranks completed the
deferred init** (it is the last step of `_ensure_push_ready`). The hang is **after** the init — during
the profile/warmup forward or the capture step, not "7 ranks never entered". Ranked causes: (1)
first-ever in-engine push-kernel execution with a rank-asymmetric path → `barrier_at_end` deadlock
(prime suspect; earlier flag-ON boots never let the kernel run in-engine; L1 only proved it
standalone); (2) capture-context hazard if the init fired inside an active capture; (3) gloo
`all_gather_object` under inference mode; (4) IPC/alloc (no evidence). Round-8: P1 explicit lockstep
`force_ready()` from `GPUWorker.load_model()` after the load (barrier before/after, outside inference
mode and capture); P2 replace `all_gather_object` with `broadcast_object_list`/file exchange; P3
per-rank debug markers; P4 `--enforce-eager` boot to separate kernel-vs-capture. The **load half of
the lazy fix is validated** (PLE phase 31–32 s vs 178–185 s eager; cold total 165 s; lazy line after
all loads) — keep `e6369740d8` on the shelf for round 8; push-8 stays default-OFF, no faster/slower
claim.

**Batch-8 PPL-set stochasticity — withdraw the round-6 attribution.** The gate's batch-8 decode-PPL
set is **not a deterministic fingerprint**: same 21-var env, greedy (`temperature 0.0`), same
`short_512` prompt, 8 concurrent streams: `tp8k6f` (b2) = [1.077, 1.188, 1.052, 1.11, 1.059, 1.064,
1.054, 1.181] vs `tp8k7fo` (b3) = [1.222, 1.099, 1.062, 1.071, 1.222, 1.181, 1.103, 1.179] — the
concurrent batch composition is arrival-jitter dependent → different kernel shapes/numerics → greedy
tokens flip at different positions (D 4–61 vs 21–29). Therefore the round-6 claim **"batch-8 PPL set
shift = QSA fulltail's 3e-5"** is **withdrawn** (not provable: `tp8k6fo` vs `tp8k6f` could be QSA or
jitter). What IS deterministic and identical in every run: **prompt_ppl 1.2318803027669676** and
**batch-1 [1.119467, 1.119467]** — and both are computed on the 512-row prompt → the **narrow**
kernel in both arms (the fulltail guard is rows > 512), so they prove the decode and narrow-prefill
paths bitwise; the fulltail's numeric delta rests on the **kernel-level maxabs 3.05e-5** and the
healthy gate bands (batch-8 all in 1.05–1.25, D ≥ 4, coherent, every boot GREEN). The gate's C/D/E
bands and the D-rule stand as health checks; the "set shift" is not a signal. Corrections applied in
99 §19.2/§17.6, 49 §8.2/§9, 50 §0/§4, 33 §19 (and this note); `notes/38` §11/§12 carry the
explanation.

**`--check` re-pin → `tp8k7hc`** (11:02; `bench/quick_probe.py` + `tools/quick_probe.py` + README,
self-test 120/120): c1 17.892 ±2.5 %, c8 band **49.2–50.9 ms** (agg 157.2–162.6), prefill_4096
2260.342 ±2.5 %, TTFT@512 432.708 ±2.5 %. Validated on real rows: `tp8k7hc` rc=0; `tp8k7f` rc=0
(diagnostic row inside the windows by design — its w1 regression is −1.5 % prefill, inside ±2.5 %);
`tp8k7fo`/`tp8k6f` fail the c8 band (old configs); `tp8k6fo`/`tp8gdn`/`tp8moe`/`tp8hc`/`tp8repack`/
`tp8final`/`tp8k6off` fail prefill by design. `notes/38` §4/§11/§12 updated by reval2.

**New rules (notes/38):** **§13.9 — an op-level win must be confirmed in-forward before adoption**
(w1: op A/B −61.8 ms/48L bitwise on the production binary → e2e +26 ms/chunk; routing and call/layout
excluded; the in-forward context differs from an isolated op loop; the trace is the arbiter).
**§13.10 — a deferred-init fix that removes a load regression must be validated at every phase it
moves into** (lazy AR: load ✓ 31 s PLE vs 178 s eager, capture ✗ hang; witness = per-phase log lines
+ health budget + rank-0-only logging caveat).

**Parity at close:** pp4096 **2260.34/2190 = 1.032×**; S2 2258.9/2190 = 1.031×; P1 2073/1728 =
1.20×; pp512 1182/857 = 1.38×; **c8 agg 160.36/141.5 = 1.13×** (was 1.09×); c1 55.9/46.2 = 1.21×;
32k 1.29×, 128k 1.42× (`tp8final` basis). vs `tp8k6f`: c1 −0.28 %, c8 −3.45 %, agg +3.57 %, prefill
−0.01 %, S2 −0.07 %, P1 −0.07 %. vs `tp8final`: prefill +12.75 %, TTFT@4096 −231.1 ms, S2 −227.1 ms,
P1 −7.70 s, c1 +0.14 %, c8 −4.4 %.

**Round-8 order:** (1) **QSA HIP H2 prototype** (conditional GO; 1.5–2 h standalone; expected 4–6
ms/layer, band 4–8, kill > 8.0; if ≤ 6.0 → wire = +2.5–3 h; the biggest prefill item left, −48…−72
ms/12L); (2) w1 in-forward trace → prefetch/no-padding two-phase fix (−50…−80 ms/48L unclaimed);
(3) AR push capture-init fix (lockstep `force_ready()`); (4) HC P4 q8 8-row (−2.86 ms c8 but +0.69
GiB/rank → KV −9.7 % and non-bitwise) + HC epilogue GEMM fusions (~18–21 ms); (5) GDN chunk_h
deprioritized (15 %-of-peak dot wall). No config/tile lever left.

### 5.3 Round-8 addendum: the w1 in-forward trace + 128+64 two-phase fix — w1 flag ADOPTED; canonical re-pinned to `tp8k8w1f` (23-var, b4)

Round-7 closed with w1 withheld (op-level −18…−25 % but e2e +25–29 ms/4096). Round 8 ran the decisive
trace pair on b3 (control `tp8k8trc` 22-var vs treatment `tp8k8trw` +`MOE_W1_LOOP=8`; one traced
4096-token prefill each, `--profiler-config`, warm-up 4096 → `/start_profile` → request → `/stop_profile`;
`logs/k8_trace/`, analysis `scratch/k8_w1_trace/`): **the round-7 loop is 7.65 ms/layer in-forward vs
6.85 ms/layer for the two-phase baseline** (+0.80 ms/layer = +38.8 ms/4096; the loop is +31 % slower
than its isolated 5.82; the rest of the prefill is flat ±1–4 ms, per-layer uniform, and there is zero
AR/NCCL overlap — single stream). So the +91 ms unaccounted was the w1 kernel itself. A single 192-row
two-phase tile spilled (31.1 ms/layer, +349 %, bitwise) and was rejected; the fix adopted is the
**128+64 two-phase split**: rows 0..127 via the existing `moe_q8_0_twophase<false>` (grid (1, block_num_y))
+ rows 128..191 via a new `moe_q8_0_w1_tp64` (same K-chunk register-prefetch loop; 8 rows/thread, 1
scale/thread, LDS 10.5 KB), 0.75× dot work + 0.75× bytes (2.91 GB), **bitwise identical**, behind
`VLLM_GFX906_MOE_W1_LOOP>=100` (`=192`; default OFF; old loop 8/12/16 kept for A/B; gate unchanged
`ncols_y >= 2048` → M=8/512/1024 byte-for-byte old path; the M=512 split arm is +7 % but gated out).
Commit **`76172037d4`** (`csrc/quantization/gguf/moe.cuh` only, +173/−5, before rebuild); **b4**:
`_C.abi3.so` **`ca83e707ed7632ee…`** 131,757,272 B 11:46:31 (b3 `bf982021`), `_rocm_C 3d4374b5…`,
version `0.1.dev12691+g76172037d.rocm714`, anchor `76172037d`; backup `scratch/_C.abi3.so.ca83e707.bak`.
b4 op A/B (dev 7, median 8, bitwise): M=4096 uniform 6883.3→5155.1 µs/layer (**−25.1 %, −83.0 ms/48L**),
skew64 6636.0→4991.8 (−24.8 %), M=2048 3622.2→2741.8 (−24.3 %), M=8/512/1024 gated off.
**e2e pair (b4; both arms same `.so ca83e707`):**

| row | env | c1 | c8 | agg | prefill@4096 (TTFT@4096) | TTFT@512 | S2 | P1 | gate | env_sha |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `tp8k8w1fo` control | 22-var `tp8k7hc` env only | 17.950 | 49.690 | 160.988 | 2261.0 (1811.6) | 434.26 | 1811.8 (1812.2, 1811.4) | 63,207.8 (63,169.5, 63,246.1) | GREEN | 836f9f04 |
| `tp8k8w1f` **canonical** | 23-var = 22-var + `MOE_W1_LOOP=192` | 17.980 | 50.041 | 159.9 | **2376.0 (1723.9)** | 433.4 | **1728.5 (1730.4, 1726.6)** | **60,489.5 (60,454.2, 60,524.8)** | GREEN | 5d997c40 |
| Δ | only `MOE_W1_LOOP=192` | +0.03 | +0.35 | −1.1 | **+115.0 t/s / −87.7 ms** | −0.9 | **−83.3 ms (−4.60 %)** | **−2,718.3 ms (−4.30 %)** | both GREEN | — |

Control ≡ `tp8k7hc` ±0.4 % (no b4 drift); gates GREEN both (ppl 1.2318803027669676; batch-1 identical;
batch-8 healthy; D ≥ 4). **Legs: ΔS2 −83.3 ms ≤ −35 PASS; ΔTTFT@4096 −87.7 ms / +115 t/s ≥ +60 PASS;
ΔP1 −2,718.3 ms.** Guards: |Δc1| 0.03 PASS; TTFT@512 −0.9 (gated off) PASS; prefill not worse PASS;
**Δc8 +0.35 ms is marginally over the +0.3 guard but is attach-cell noise — w1 not executed at c8
(gate; M=8/512/1024 byte-for-byte; same `.so`; only env delta is the w1 flag); attach-cell c8 history
51.662 / 50.247 / 49.889 / 49.690 / 50.041 (HC arm alone spread +0.36); both arms within ±0.4 % of
`tp8k7hc`; band 49.2–50.9 both in; S2 tpot flat.** A first control attach was polluted by concurrent
lane heavy CPU compiles (c1 18.52 / t512 456.1) and discarded; clean re-run on the same boot is the
row (`logs/tp8k8w1fo_polluted/`). `bin_stale=1 csrc_dirty_since_build=1` on both rows: tree ahead
with unbuilt csrc (C `064d73d5fa` GDN DEC_V2, A+B `38336d9511`, QSA-HIP `3771e5c6ab`, all default-OFF;
not in b4); **both arms same b4 binary (anchor `76172037d4`)**. **Canonical = `tp8k8w1f` (23-var:
`tp8k7hc` env + `VLLM_GFX906_MOE_W1_LOOP=192`, b4 `.so ca83e707`, env_sha 5d997c40).** Full record:
`notes/33` §20.2; trace `scratch/k8_w1_trace/`; fix `scratch/k8_w1_fix/`; artifacts
`results/kernel/moe/k8-w1-fix-20261215/`. Round-9/w1 leftovers: 30-s `W1_LOOP=8` op-level run on b4 to
separate production-TU codegen vs forward context for the loop's in-forward penalty; M=1024 point of the
128+64 split (gate M≥2048); b5 build incl. C/A+B/QSA-HIP csrc.

### 5.4 Round-8b addendum: b5 rebuild (w1 + C + A+B + QSA-HIP wiring + HC_FAST); decode flags WITHHELD after a GDN memory fault; QSA-HIP → b6; HC adopted; b5 canonical = 24-var `tp8k8fast2`

**b5** (`cc5d4abd27` = b4 + C `064d73d5fa` + A+B `38336d9511` + QSA-HIP wiring `3771e5c6ab`/`9af60d70f2`/
`cc5d4abd27` + hc-opt `HC_FAST` `ad93e09ac2` inert; built green 12:35:21; `_C.abi3.so` **`b87f2ebbde25…`**
131,919,296 B 12:35:18; `_rocm_C 08a1f5cf…` 41,550,768 B 12:33:08; version `vllm-0.1.dev12702+gcc5d4abd2.rocm714`;
csrc newer=0). In-engine op A/B: C GDN recurrence T=8 89.74→11.57 µs/layer (−2.814 ms/step; T=2 −2.30, T=4
−2.31; T=1 flat); A GDN in-proj 4→1 rows=8 57.77→37.03 µs/layer (−0.745 ms GEMV, −0.987 full chain, bitwise);
B QSA qkv 3-shard 66.70→36.67 µs/call (−0.360 ms/step, bitwise); QSA-HIP 10.061→5.812 ms/layer at 4096 rows
(1.731×, maxabs 4.657e-5).

**b5 pair** control `tp8k8df` (23-var canonical env) vs `tp8k8dall` (27-var = +`GDN_DEC_V2_T8=1;
GDN_GROUPED_MV=1;QSA_QKV_MV=1;QSA_PREFILL_HIP=1`; same `.so`): **decode leg PASS** c8 50.609 → 45.719 =
**−4.89 ms (−9.66 %)**; agg +10.69 %; c1 +0.004; t512 −0.29 %; **prefill flat** (ΔTTFT@4096 −1.87 ms; ΔS2
−3.1 ms; P1 +46.5 ms) because **QSA-HIP was inactive** (worker never imports `vllm._rocm_C` → `hasattr` false
negative; gate also rejected the engine's canonicalized singleton KV stride/views; fixes `64729cd7fa`/
`f46c5e5c94`/`a93f11fa4c`, Python-only). `tp8k8hc6` (27-var + fixes) then fired (`QSA prefill: HIP kernel
active … k_strides=(2924544, 512, 256, 1)`) but the op's **32-bit token-base `TORCH_CHECK`** crashed warm-up
on the engine's pooled KV (1199×448; `max_base≈3.5e9` elements → ~7 GB > 4 GB): `RuntimeError: qsa_prefill_hip:
KV cache too large for the 32-bit token bases` → engine shutdown, **failed boot/no row** → int64 fix
`130a16aefd`; **QSA-HIP deferred to round 9 / b6** (int64 + engine-geometry op A/B + pair `tp8k8qhipfo`/
`tp8k8qhipf`; `QSA_PREFILL_HIP` not in canonical).

**Fault → 26-var withheld**: `tp8k8cmvf` (26-var = 23-var + `GDN_DEC_V2_T8=1;GDN_GROUPED_MV=1;QSA_QKV_MV=1`,
no QSA-HIP; tree `fcadb71263`; warm-up 2619 ms anomalous) → batch-8 decode gate: C only 2/16 `[1.173, 1.151]`,
D `[4, 4]`, E 8/8 "too short"; **05:11:28 `Memory access fault by GPU node-1 … Page not present or supervisor
privilege` → `VllmWorker-3 died (exit code: None)` → `EngineDeadError`** (6 running). **Faulting kernel:
`fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half, float, int>`, grid `[1536, 6, 1]`, block 256,
GPU idx 1/3/5** → C's new T=2..8 reuse (`064d73d5fa`) at **T=6** (plain decode `tokens` = active requests
8→7→6 as 2 streams finished), not A/B; `tp8k8dall` had one healthy gate → data/order-dependent; **one healthy
boot is not safety** → **C/A/B/QSA_QKV_MV withheld; b5 canonical = 23-var `tp8k8df`** (≡ `tp8k8w1f` b4 ±0.5 % at
c1/prefill/S2/P1; c8 +0.57/+1.14 % attach-cell spread 49.69–50.61; E-red→retry). **Fault root cause — OPEN** (kernel-fusion audit `notes/46 §12`, amended `c969232dcd`; persistent-
graph-pool reuse **refuted** by the safe probe: later captures do not clobber capture-allocated tables;
captured fills restore on replay). Candidates: **(1) profiling throwaway pool** — the CUDA-graph memory
profiling captures the 2 largest FULL graphs (T=8, T=7) into a throwaway pool freed before the real
KV alloc/capture → a per-T `t8_cu_seqlens`/`t8_num_accepted` table created during that profiling capture
would be dangling in the real graphs (T=8 healthy → tables[8] probably eager; T=7 untested); **(2) a
T<8-specific engine input anomaly** (state_indices/na/cu/strides/out at the partial batch) not modelled
by L1. Facts: fault kernel `mtp_v2`; HSA `grid=[1536,6,1]` = `grid.x*block.x=6*256` × `grid.y=6` =
`t8_grid(kv_heads=6, tokens=6)` (T=6 launch; `tokens` = active requests 8→7→6); A/B bounds audited, not
implicated. Fix (kernel untouched; capture guard): all-9 tables eagerly at the first **non-capturing**
decode call; T8 skipped if its first call is inside a capture, tables made on the next non-capturing
call; T8 gate requires `tables_ready`; narrow gate `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8);
`GDN_DEC_V2_T8_DEBUG=1` budgeted dump; **b7 = b6 + fix**; **decisive = b7 debug boot `=2;DEBUG=1` +
staggered 8→7→6→5**; round-9 capture + staggered-batch stress + single-flag bisect.

**HC pair** (`HC_MIX_FAST=1`; 24-var = 23-var + flag; clean 23-var base — HC_FAST not in the crashed boot):

| row | env | c1 | c8 | agg | prefill@4096 (TTFT@4096) | t512 | S2 | P1 | gate | env_sha |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `tp8k8fast` (1st boot) | b5 + 24-var | 17.900 | 45.484 | 175.9 | 2372.0 (1726.8) | 432.9 | 1727.6 (1729.7, 1725.5) | 63,682.05 (**rep0 66,858.7 outlier**, rep1 60,505.4) | GREEN (E red #2 → retry) | 5d544910 |
| `tp8k8fast2` **canonical** | b5 + 24-var (same) | 17.920 | **44.720** | **178.9** | 2372.0 (1726.8) | 431.8 | 1728.4 (1727.7, 1729.1) | **60,473.75 (60,449.1, 60,498.4)** | GREEN first try (E coherent) | 5d544910 |
| Δ `tp8k8fast2` vs `tp8k8df` control | +`HC_MIX_FAST=1` | +0.020 | **−5.890 (−11.64 %)** | +13.16 % | −0.04 % (+0.73 ms) | −0.07 % | −0.05 % | +0.05 % (+29.7 ms) | both GREEN | — |

`tp8k8fast`: c1 17.900 = control exactly, c8 −5.13 ms (−10.14 %), prefill/t512/S2 flat; P1 rep0 transient
outlier (+6.45 s; rep1 +0.10 %) → median +5.36 %. `tp8k8fast2` clean re-boot: **P1 clean (60,449.1/60,498.4 →
60,473.75 = +0.05 % vs control 60,444.05)** → HC row valid; **c1 +0.020 (+0.11 %), c8 −5.890 (−11.64 %), agg
+13.16 %, prefill −0.04 %, t512 −0.07 %, S2 −0.05 %, P1 +0.05 %** → **HC decode leg PASS (≤ −2.5), all flat
guards PASS, gates GREEN; E coherent first gate**. Same-env c8 boot spread 45.484↔44.720 (0.77 ms); control
49.69–50.61 → HC Δc8 = −5.1…−5.9 ms across boots. `tp8k8fast2` attach `dirty=1` = notes/38 §13.15/§13.16 docs
edit in flight (docs-only; `0f218126eb`); `csrc_dirty_since_build=1` = QSA int64 `130a16aefd` tree-ahead, not
in b5, flag off. **Canonical b5 = `tp8k8fast2`: 24-var = 22-var `tp8k7hc` env (already includes `HC_MIX_OUT=1`) +
`MOE_W1_LOOP=192` + `HC_MIX_FAST=1`** (env_sha `5d544910`; b5 `.so b87f2ebb`; tree at boot `27442c24ce`). b4
adoption row `tp8k8w1f` (23-var, b4 `ca83e707`) remains the b4 canonical; b5 = rebuild + HC.

**E-coherence**: **2 of the 6 clean b5/b6 boots** (`tp8k8df`, `tp8k8fast`) had a first-attach E-red (both
`char run ' ' x12`; df also 6-gram ×28) vs 0 in 6 b4/b3 boots; `tp8k8fast2`, `tp8k8dall`, `tp8k8qhipfo`,
`tp8k8qhipf` clean first attempts; anchors bitwise identical, C/D/PPL healthy; b5/b6 default paths = b4
source + flag-gated kernels → likely chance/over-sensitive E; round-9: N=20 fixed-prompt batch-8 coherence
stress b4 vs b5/b6 + recalibrate E; rule `notes/38 §13.12` stands (2nd instance + addendum recorded).
**Dead boots, no rows**: `tp8k8hc6` (QSA-HIP 32-bit), `tp8k8cmvf` (GDN mtp_v2 T=6 memory fault).
**Artifacts**: `logs/tp8k8{df,dall,hc6,cmvf,fast,fast2}/`, `logs/ab/server-tp8k8*-8100.log*`,
`scratch/k8_w1_fix/` (`b5_build.txt`, `k8x_compare.py`, `notes33_s203.md`), `results/kernel/moe/k8-b5-20261215/`;
`notes/33 §20.3`, `notes/38 §13.13–§13.16`, `notes/49 §10`, `notes/46 §11.5`. **Round-9**: C/A/B fault audit
(T=5/6/7 + engine geometry + mixed-batch stress + single-flag bisect); QSA-HIP int64 + b6 pair; E
recalibration/stress; L1-harness rules; `tp8k8mtp` profile (wide-gemv) if slot.

### 5.5 Round-9 addendum: b6 (QSA-HIP int64) — `tp8k8qhipfo`/`tp8k8qhipf` pair → canonical 25-var `tp8k8qhipf`; GDN fault root cause (lifetime) + b7

**b6** (`c2d3f60a7e` = b5 + QSA int64 `130a16aefd` + docs; full rebuild rc=0 13:45:47): `_C.abi3.so`
**`ba42c70efdfccf0f…`** 131,919,304 B 13:45:44 (relinked; `_C` csrc = b5, w1/C/A+B identical);
`_rocm_C.abi3.so` **`32862d76340eb204…`** 41,578,432 B 13:43:36 (QSA int64; b5 `08a1f5cf`); `_C_stable
2221aaf7…`; `_moe_C acbad330…`; version `vllm-0.1.dev12714+gc2d3f60a7.rocm714`; csrc newer=0; backups
`scratch/_C.abi3.so.ba42c70e.bak`, `scratch/_rocm_C.abi3.so.32862d76.bak`. Built-binary QSA-HIP: in-engine
H 5.890 vs T 10.069 ms/layer (1.709×, −4.179 ms/layer; H vs T 2.441e-4); engine-geometry op (1199×448,
stride 2,924,544, base 3.50e9): H 5.859 vs T 10.048 = 1.715×, H vs ref 7.044e-05 = Triton.

| row | env | c1 | c8 | agg | prefill@4096 (TTFT@4096) | t512 | S2 | P1 | gate | binary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `tp8k8qhipfo` control | b6 + 24-var canonical | 17.922 | 45.009 | 177.742 | 2376.48 (1723.56) | 429.71 | 1727.25 (1728.4, 1726.1) | 60,510.1 (60,480.8, 60,539.4) | GREEN 1st try (E coherent) | `_C ba42c70e` / `_rocm_C 32862d76`; tree `ec447350fe`; dirty=0/bin_stale=0/csrc_dirty=0 |
| `tp8k8qhipf` **canonical** | b6 + 25-var = + `QSA_PREFILL_HIP=1` | 17.947 | 44.911 | 178.13 | 2436.80 (1680.90) | 430.47 | 1683.15 (1679.8, 1686.5) | 58,762.35 (58,717.8, 58,806.9) | GREEN 1st try (E coherent) | same b6; tree `92875c16ce`; dirty=0/bin_stale=0/csrc_dirty=0; env_sha `b5a6ec11` |
| Δ | +`QSA_PREFILL_HIP=1` | +0.025 (+0.14 %) | −0.098 (−0.22 %) | +0.22 % | **+60.3 t/s (+2.54 %)** | +0.18 % | **−44.10 ms (−2.55 %)** | **−1,747.75 ms (−2.89 %)** | — | — |

**b6 control ≡ `tp8k8fast2` (b5, same 24-var env)**: c1 −0.01 %, c8 +0.65 % (45.009 vs 44.717; c8 boot
spread 0.72/0.76 ms, band 43.8–45.6), agg −0.65 %, prefill +0.18 %, t512 −0.48 %, S2 −0.07 %, P1 +0.06 %
→ no b5→b6 build drift; vs `tp8k8df` (b5 23-var): c8 −5.60 ms (−11.07 %), agg +12.40 %, rest flat → HC
confirmed on b6. **QSA-HIP leg — PASS (both legs) vs `tp8k8qhipfo`**: prefill 2376.48→2436.80 (+2.54 %);
TTFT@4096 1723.56→1680.90 = **−42.66 ms** (≤ −40 PASS, margin 2.7 ms); S2 1727.25→1683.15 = **−44.10 ms**
(≤ −40 PASS); P1 60,510.1→58,762.35 = **−1,747.75 ms (−2.89 %)** (= 32×4096-row chunks × 12 layers ×
~−4.2 ms/layer); c1 +0.025 ms (≤ 0.3), c8 −0.098 ms (flat, ≤ +0.2), t512 +0.18 % (≤ ±1 %); gates GREEN
both; firing `hip_active_lines=8`, `fallback_lines=0`, `jit_qsa_ft_warn=0`, warm-up 4096 ok at 1707.15 ms
(vs 1745.4; int64 engine-geometry test), P1 reps 58.72/58.81 s; A/B bitwise anchors, C healthy, D ≥3,
E coherent. **Verdict: QSA-HIP ADOPTED; canonical = b6 25-var `tp8k8qhipf`** = 22-var `tp8k7hc` env
(incl. `HC_MIX_OUT=1`) + `MOE_W1_LOOP=192` + `HC_MIX_FAST=1` + `QSA_PREFILL_HIP=1` (env_sha `b5a6ec11`;
`_C ba42c70e` / `_rocm_C 32862d76`; tree `92875c16ce`; clean row). b5 canonical `tp8k8fast2` (24-var);
b4 `tp8k8w1f` (23-var). **C/A/B/QSA_QKV_MV withheld** (b7 = b6 + lifetime fix); round-9 audit per
`notes/46 §12`. **GDN fault root cause — OPEN** (persistent-pool reuse refuted by the safe probe; `notes/46 §12` amended
`c969232dcd`): candidates = profiling throwaway pool (T=8/T=7 captured in a discarded pool before real
KV alloc/capture → lazily-created per-T tables dangling; T=8 healthy → tables[8] probably eager, T=7
untested) or a T<8-specific engine input anomaly; fault kernel `mtp_v2`, `grid=[1536,6,1]` = 6*256 ×
tokens=6; A/B not implicated. Fix (kernel untouched; capture guard): eager all-9 tables at the first
non-capturing decode call; T8 skipped inside a capture; T8 gate requires `tables_ready`; narrow gate
`GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8); debug dump; **b7 = b6 + fix**; decisive = b7 debug
boot `=2;DEBUG=1` + staggered 8→7→6→5; round-9 capture/staggered-batch stress + single-flag bisect.
**E-coherence**: 2 of 5 clean b5/b6 boots (`tp8k8df`, `tp8k8fast`) vs 0/6 b4/b3; fast2/dall/qhipfo/qhipf
clean first attempts; round-9 N=20 stress + recalibration. **Artifacts**: `logs/tp8k8qhip{f o,f}/`,
`logs/ab/server-tp8k8qhip*-8100.log*`, `results/kernel/moe/k8-b6-20261215/`,
`scratch/k8_w1_fix/{b6_build.txt,k8x_compare.py}`; `tp8k8mtp` wide-gemv profile → `logs/k8_mtp/` + notes
(no scoreboard row); `--check` re-pin at close: c1 17.95 ±2.5 %, c8 43.8–45.6 / agg 175.4–182.6, prefill
2436.8 ±2.5 %, t512 430.5 ±2.5 %, S2 1683.15 ±2.5 %, P1 58,762 ±2.5 % (old rows fail by design).

### 5.6 Open item — boot / startup latency (recorded 2026-12-15, NOT fixed; lead request)

Recorded because every e2e A/B arm costs a full process restart (the env knobs are read at
import / C++ static-init, so arms cannot share a process), and **the boot is now the dominant cost
of a small-cell measurement**. Per the lead: record only, do not fix now. Round-9+ item.

Measured on the canonical serving boot `tp8k8serve` (25-var `tp8k8qhipf` env, b6 `_C ba42c70e`,
8×MI50 TP8, 2026-12-15 14:56:59 → ready; `logs/ab/server-tp8k8serve-8100.log`):

| phase | clock (+08) | delta |
|---|---|---|
| container start (`drun` + `vllm serve`) | 14:56:59 | — |
| non-default args parsed / API server imports | 14:57:07 | 8 s |
| `Initializing a V1 LLM engine` (engine core + TP8 spawn/imports) | 14:57:41 | +34 s (**42 s in**) |
| `Loading model from scratch...` | 14:57:49 | +8 s |
| `Model loading took 20.95 GiB memory and 77.64 s` (per rank) | 14:59:07 | **77.6 s** weights |
| `Loaded GGUF PLE table` 6.33 GiB on CPU (40,000,192×170 fp16) — last worker | 15:00:17 | **+70 s** after weights |
| `Warming up Qwen GDN Triton kernels` | 15:00:43 | — |
| cudagraph capture FULL 8 graphs (`Capturing CUDA graphs (FULL)`) | 15:00:45–51 | — |
| `init engine (profile, create kv cache, warmup model) took 20.64 s` | 15:00:51 | **20.6 s** |
| routes registered → `Application startup complete` | 15:00:53–54 | **boot wall ≈ 3 m 55 s** |
| first `/v1/models` 200 (harness poll) | 15:01:14 | — |
| **first-shape Triton JIT**: first 3801-token prefill vs steady | — | **4.21 s vs 1.57 s = +2.6 s one-off** |
| `quick_probe --attach` on a warm server (gate + c1 + prefill_4k + c8) | — | 12.6 s |

So: **~4 min boot + ~2.6 s first-shape JIT** per server start. A same-binary pair = 2 boots
(~8 min) + 2 measures (~8–10 min); a 4-arm matrix ≈ 35–40 min of boot alone; round-8 was
boot-bound (13:39 b6 build → 14:10 last row; every move had to be scheduled in boot slots —
`tp8k8qhipfo`/`tp8k8qhipf` ≈ 4–5 min each, `tp8k8mtp` ≈ 5 min). The harness already papers over
the JIT with a 4096-token warm-up before `prefill_4k` (that is why the warm-up exists); a raw
server's first long prompt pays the +2.6 s once.

Where the time goes — candidates, **not investigated / not fixed** (round-9+ item; none measured
beyond the timestamps above):
1. **weight load 77.6 s** for 8 × 20.95 GiB = 167.6 GiB of GGUF shards (≈ 2.2 GiB/s effective):
   parallel shard read / host page-cache preload / mmap; the GGUF reader path is the first thing
   to profile.
2. **PLE table 6.33 GiB on CPU per worker** (~70 s after weights; loaded 8×): mmap / lazy /
   uint8 storage; see `ngram_embedding.py:532`.
3. **42 s imports + engine/TP8 spawn** before model load starts (torch/ROCm/Triton/vLLM import;
   25 `Unknown vLLM environment variable` warnings are cosmetic).
4. **`init engine` 20.6 s**: profile + KV alloc + `warmup model` + capture 8 FULL decode graphs.
5. **first-shape Triton JIT +2.6 s**: persistent Triton cache dir on the host volume or pre-JIT
   at init would remove it.
6. **harness side**: boot-slot scheduling was manual (QM lease + label); one boot per arm is
   structural today. Opening the handful of A/B flags as runtime-settable knobs would let several
   arms share one process — larger change, not scheduled.
7. **not a serving lever**: boot latency does not affect c1/c8/prefill numbers; it only taxes the
   *measurement* loop (and the user's "服务启动好慢" observation).

Reproduce: `logs/ab/server-tp8k8serve-8100.log` (all phase timestamps; container `StartedAt` →
`Application startup complete`); JIT = two 4096-token `/v1/completions` timings; probe =
`logs/tp8k8serve/quick_probe.out`; gate dir `logs/quick_probe/gate-20261215T070125Z-tp8k8serve`.

### 5.6b Serving recipe — canonical non-MTP + tool calling (verified 2026-12-15 15:13)

Related to §5.6 (same boot-cost currency, recorded because the serving command is not in one
place). The canonical non-MTP service that was running on :8100 at the close:

```bash
# env = the 25-var canonical (tp8k8qhipf) env; flags = canonical flags + the three parser switches
ENV=$(grep -m1 '^env_delta=' logs/ab/server-tp8k8serve-8100.log.meta.txt | cut -d= -f2-)
FLAGS="$(grep -m1 '^flags_delta=' logs/ab/server-tp8k8serve-8100.log.meta.txt | cut -d= -f2-) \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3"
./bench/server_restart.sh start --label tp8k8serve3 --port 8100 \
  --log logs/ab/server-tp8k8serve3-8100.log --env "$ENV" --flags "$FLAGS"
```

- Model: `Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf`; served name `qwen38-flash-next`;
  `:8100` on `0.0.0.0`; KV 537,151 tokens; boot ≈ 4 m (see §5.6); no MTP.
- **Tool format**: the GGUF `tokenizer.chat_template` emits **Qwen3-Coder XML** tool calls
  (`<tool_call>\n<function=NAME>\n<parameter=ARG>\nvalue\n</parameter>\n</function>\n</tool_call>`)
  — so `--tool-call-parser qwen3_coder` (alias `qwen3_xml`; both = `qwen3_engine_tool_parser`).
  **`hermes` does NOT match this template** (that is the JSON `<tool_call>{"name":...}` family).
  `--reasoning-parser qwen3` separates `<think>` into `reasoning_content`; `content` is clean.
- **Prereq**: `mistral_common` in the venv. The engine-parser adapters
  (`vllm/parser/engine/registered_adapters.py:25`) import `vllm.parser.mistral` at import time,
  which imports `mistral_common` → without it any `qwen3*` engine tool/reasoning parser fails at
  boot with `ModuleNotFoundError: No module named 'mistral_common'` (failed boot kept:
  `logs/ab/server-tp8k8serve2-8100.log`). It is listed in `requirements/common.txt:39` but was
  missing from this venv. Fixed by `pip install mistral-common` into the shared venv (1.13.1);
  **no tree/csrc change, no rebuild**. (Other `pip check` conflicts in the venv are pre-existing
  and unrelated.)
- **Verified live** (2026-12-15 15:13, `tp8k8serve3`): plain chat 200 (`content` clean,
  `reasoning_content` split); `tools` + `tool_choice:"auto"` → **200, `finish_reason:"tool_calls"`,
  `tool_calls:[{id, type:"function", function:{name:"get_weather", arguments:'{"city": "Beijing"}'}}]`**;
  multi-turn `role:"tool"` result → 200, answer uses it; named `tool_choice` → 200, returns that
  function call; `tool_choice:"required"` → 200, `tool_calls`; `tool_choice:"none"` → 200, text.
  Before the fix the client got 400 `"auto" tool choice requires --enable-auto-tool-choice and
  --tool-call-parser to be set`. Logs: `logs/ab/server-tp8k8serve3-8100.log`.

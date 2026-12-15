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
| **D AR** (`CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1`) | Δc1 ≤ −2.0 and/or AR-only Δc8 ≤ −4.0; |Δprefill| ≤ 1 %; load witness normal; gates GREEN | not measurable — `tp8k7ar` hung at engine startup after the lazy push-path init (load 165.2 s normal; `push-path buffers initialised on first use ... after the weight load` once, TP0 10:57:30; then `shm_broadcast: No available shared memory broadcast block found in 60 seconds` 10:58:29 and 10:59:29, no capture/progress, no worker traceback; boot killed) | **NOT ADOPTED / skipped**; lazy push-AR init is not hang-safe at first use → round-8 ar-fuse item (`notes/45` §11 residual). |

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
* AR push: lazy first-use init hangs the boot — needs a rank-synchronised init (all ranks build
  buffers after load, before capture, with a barrier) or a push-path probe outside capture; load
  witness itself was normal (165 s).
* HC: adopted; further decode rows/attach-order effect (c8 49.889 vs 51.662; band 50.8–53.0 note: the
  adopted row is *below* the old band, a win not a violation).
* No lever left in this round for prefill beyond w1; QSA-HIP scope / GDN / HC down+inject remain the
  big prefill items (`notes/33` §9.3, `notes/51` §3).

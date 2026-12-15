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

*(filled at close: rows `tp8k7fo`/`tp8k7f`/(`tp8k7ar`), L1 tables, transfer, verdicts, remaining.)*

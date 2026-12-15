# 40 — Retro-4: round-6 phase (kernel-rewrite window, 07:53–09:15)

Window: 2026-12-15 07:53 → 09:15 (+08:00), ~82 min. Written 09:12 (lead; data as of the `tp8k6f`
row + docs in flight). Inputs: `notes/50_kernel_round6.md` (the round-6 record), `notes/40_retro_3.md`,
`notes/38_cheap_validation.md` §13, `notes/34_gpu_queue.md`, scoreboard rows `tp8k6off`/`tp8k6`/
`tp8k6fo`/`tp8k6f`, the four track dirs (`scratch/k6_*`), `git log 30f0771429..HEAD`.

## 0. Headline (numbers first)

- **Delivered**: `tp8k6f` canonical — **prefill parity crossed: 2260.6/2190 = 1.032× (S2 1.031×);
  P1 2073/1728 = 1.20×; pp512 1.38×**; vs `tp8gdn` prefill +4.65 %, S2 −82.35 ms, P1 −2 779 ms; c1/c8
  unchanged (±0.1 ms). Same-binary A/B: S2 −81.75 ms, P1 −2 805 ms, c8 +0.09 (noise) → all three
  acceptance legs pass.
- **Cost**: 4 parallel L1 lanes (07:53–08:40, 0 boots) + **2 rebuilds** (b1 `a721d9e7` 08:09, b2
  `45e121a9` 08:48) + **4 boots** (`tp8k6off` 08:19, `tp8k6` 08:30, `tp8k6fo` 08:48, `tp8k6f`
  08:59) + 1 warm re-attach (08:39:51) → 0 wasted boots; 1 build wasted in effect (b1 = needed to
  discover the M=8 c8 trap — not wasted, it produced the diagnosis).
- **4 tracks → 3 decisive L1 results + 1 calibration correction**: T3 GO (−56.6 ms/48L in-engine,
  bitwise), T2 1.18–1.19× (−22.2 ms/12L; below its own L1 gate; adopted on the S2 arm), T1 negative
  (0 ms; dot wall 15 % of peak; scan mathematically rejected), T4 negative (launch marginal 1.96 µs,
  not 4.2 → 37 §7② arithmetic off by ~2×).

## 1. Velocity

- 07:53–08:40 (47 min): 4 lanes in parallel → T3 split diagnostic + prototype + in-engine op A/B
  (3905→2725 µs/layer) before 08:12; T1 full negative by 08:01; T4 census + prototype by 08:13; T2
  best 1.18–1.19× by 08:12. **This is the fastest evidence rate of the night** (4 kernel questions
  answered in <50 min; round-5 was 25 min for one −12 ms config lever).
- 08:12–08:40: T3 csrc + rebuild b1 + boots b1 (control/treatment) → **S2 −83.85 ms / P1 −2.82 s
  but c8 +2.1 ms** → root-caused in code (`_gguf_moe_mmq_min_tokens()=5` → M=8 takes the MMQ a8
  path → w2 loop at M=8 is latency-bound) → M-gate `428a312ace` + rebuild b2 + boots b2 → c8 +0.09
  → adopt both. 08:40–09:15: docs + re-pin + final gate.
- Marginal rate: +4.65 % prefill (+100.6 t/s, −84.4 ms TTFT@4096, −2.8 s P1) in ~82 min incl.
  investigation of a c8 regression → the best single phase of the night after the 2h corruption
  window; parity crossed for the first time (0.986× → 1.032×).

## 2. Efficiency

- Boots: 4, all informative (b1 control, b1 treatment, b2 control, b2 treatment); 0 failed; 1
  re-attach (warm) used to separate JIT pollution from a real cell. Rebuilds: 2 (b1 = T3 integration;
  b2 = M-gate fix) — both on the critical path.
- L1-first held: the entire 4-lane L1 window used **0 boots**; the first boot came only after T3's
  in-engine op A/B cleared its gate.
- The c8 trap cost exactly one rebuild + one boot pair (~25 min) — the alternative (banking
  `tp8k6` with c8 53.64) would have shipped a +4.1 % c8 regression; worth it.
- Waste: attach `prefill_4k` on the first `tp8k6` boot was JIT-polluted (1544.7/2651.66) — 1 warm
  re-attach (~1.5 min) recovered the clean cell; the fix (warmup_4096 before attach) is now in
  `tp8k6_measure.sh`/`tp8k6_measure.sh` invocation.

## 3. Method — what worked, what nearly bit

**Worked**
- **4 parallel L1 lanes on disjoint GPU pairs, engine-free** (0–1/2–3/4–5/6–7; 1–2 GPUs each):
  4 kernel questions answered in <50 min; `hipcc` scratch prototypes (T3 `w2_probe.cu`, T4
  `cat_q8.cu`) compile in seconds without touching the engine build — **the user's pushback was
  right: kernel validation ≠ e2e; the engine rebuild is not needed for L1**.
- **In-engine op A/B as the gate** (T3): the probe replica was 11 % faster than the engine's op
  (3.516 vs 3.905) — anchoring the projection on the engine op (`ggml_moe_a8` at M=4096) removed the
  optimistic error; the in-engine −56.6 ms/48L predicted the e2e (−81.75 ms S2 incl. T2's −22.2
  nominal → ~104 %) within noise.
- **Same-binary control/treatment pair on the new `.so`** (`tp8k6fo` → `tp8k6f`): the rebuild epoch
  was proven drift-free (control ≡ tp8gdn within ±0.1 %), so the two-flag delta is clean; the
  pre-registered 3-leg rule (ΔS2 ≤ −55, |Δc8| ≤ 0.3, ΔP1 ≤ −1500) decided adoption without a
  post-hoc argument.
- **Pre-registered rule caught the c8 problem**: `|Δc8| ≤ 0.3` was written before the treatment
  data; the b1 treatment failed it (+2.10) → forced the root cause instead of shipping.

**Nearly bit / lessons**
1. **Commit-before-build** (bin_stale): b1 was built from the working tree with `moe.cuh` modified
   at 08:03 and committed at 08:11 → build anchor `30f0771429`, `bin_stale=1`/`csrc_dirty=1` on the
   rows (cosmetic but confusing; content matched — proven by the op A/B). b2 committed
   `428a312ace` *before* the 08:47 build → `bin_stale=0`. **Rule: commit the csrc change first, then
   build.**
2. **M-tier dispatch enumeration**: a "prefill-only" kernel (`ggml_moe_a8`) is also the c8-decode
   path because `_gguf_moe_use_mmq` returns True for `num_tokens >= 5` (`_gguf_moe_mmq_min_tokens()`=5);
   M=8 → MMQ a8 → the w2 loop's grid collapses (~100 programs vs ~1480) → +34.4 µs/layer = +2.1 ms
   c8. **Rule: for any kernel change, list the M tiers that hit the changed dispatch (M≤4 vec / M=5–8
   MMQ a8 / M≥128 loop) and measure c8 and prefill in the same boot pair; a prefill-only claim is
   only true once the c8 cell is verified.**
3. **JIT pollution of first-shape cells**: `_qsa_ft_prefill_kernel` compiles on the first >512-row
   prefill; the gate's prompts are 512/384 tokens (≤512) → the attach `prefill_4k` cell paid +757 ms.
   **Rule: before the attach cells, run one 4096-token prefill warm-up; gate prompts do not warm
   >512-row shapes.** Follow-up: add a >512-row prefill to `qwen_triton_warmup`.
4. **c8 cell routing sensitivity**: the c8 step depends on the routed experts (data-dependent); a
   numerics change that flips decode tokens shifts the c8 cell by ±1–2 ms even with identical
   kernels. Attribution: compare same-binary arms, check op-level bitwise, and don't read a c8 cell
   delta as a kernel effect without it. (b1: c8 +2.08 was real kernel; **round-7 correction:** the
   batch-8 PPL set is stochastic at near-tie tokens even for the same 21-var env (`tp8k6f` vs
   `tp8k7fo`) → the round-6 "set shift = QSA's 3e-5" attribution is **withdrawn**; deterministic
   anchors = prompt_ppl 1.2318803027669676 + batch1 [1.119467, 1.119467] — `notes/38` §13.11.)
5. **The w2 loop probe-baseline trap did not bite this time** (the probe's two-phase replica was
   *faster* than the engine, so the ratio-anchored projection over-promised: −38.4 % probe vs −30.2 %
   in-engine; in-engine op A/B before the rebuild is what made the accounting honest).

## 4. Org / queue

- 4 lanes + 1 board (QM) + lead; every lane had its own `scratch/k6_*` dir and no shared file;
  leases: T3 grabbed dev 2–3 for 2 min while T2 also held 0–1 — the allocator's flock kept them
  exclusive (lanes shift dev sets with availability; QM tracked actual mapping + rocm on leased
  devs); no double-lease.
- Queue handoffs: T3's GO → integration slot (build container `reverent_brattain` 08:41:47–08:48) →
  boots; T4/T2 released for the boot window; doc owners woken only after the `tp8k6f` row was
  accepted (retro-2/3 rule held: no docs edits before the row; the 07:45 re-pin commit and
  `429…`/`84b7a14e75` were the only pre-row docs).
- Docs churn: 1 engine commit + 1 M-gate + 1 Python commit + notes/49 §8.1/§8.2 + 33 §18/§19 +
  29/37/99/38 + notes/50 + retro-4 — one round, one docs pass (no per-agent doc storms this time).
- `--check` pin re-pin: done at 09:10 (`tp8k6f`; self-test 120/120; validated on real rows:
  tp8k6f rc=0; tp8k6fo/tp8gdn/tp8moe/tp8hc/tp8repack/tp8final/tp8k6off fail prefill by design;
  tp8k6 fails c8 band 53.64).

## 5. 立即执行 — 3 rules (exact text; lead applies / already applied)

1. **`notes/38` §13.7 — commit-before-build** *(applied 09:22)*: rebuilds must be made from a clean tree at the commit that will be recorded as the row's `sha`; the build anchor is the build-time HEAD, and a csrc commit landing after the link makes `bin_stale=1` on every row (a provenance artifact that costs a paragraph of explanation per round). If a build must run from a dirty tree, commit immediately and record the anchor mismatch explicitly.
2. **`notes/38` §13.6 — M-tier dispatch enumeration for kernel changes** *(written by reval2 at the round-6 close)*: before adopting a kernel change, enumerate the token tiers that route through the changed dispatch (this stack: MoE M≤4 → `ggml_moe_a8_vec`/fused; M=5–8 → MMQ `ggml_moe_a8` (`_gguf_moe_mmq_min_tokens()`=5); the w2 loop is gated to routed slots ≥ 1280 ⇔ M≥128; dense small-M GEMV ≤ 8) and measure **c8 and prefill in the same same-binary boot pair**. A prefill-only claim is unverified until the c8 cell is shown unchanged.
3. **`notes/38` §13.8 — first-shape JIT warm-up before attach cells** *(applied 09:22)*: any new Triton kernel compiles on its first shape; the gate's prompts (≤512 rows) do not warm >512-row shapes; run one 4096-token warm-up prefill before the attach cells (now in `tp8k6_measure.sh`), and record the cold-JIT cost (~0.76 s for QSA fulltail) as a serving caveat until it is added to `qwen_triton_warmup`.

## 6. What remains (round 7, in notes/50 §5)

w1 expert-loop (−50…−77 ms/48L; the w2 template: bitwise, M-gated) > QSA hand-written HIP (≈121 ms/12L
residual on the narrow 143 ms basis — the −220 ms class only if the 296 ms trace family is replaced
wholesale; Triton hit the critical-path wall at 1.18–1.19×) > HC 8-row/Q8 path (c8: 329 `torch.cat`
calls, 1.56 ms raw → ~−1.5…−2.0 ms c8) > HC epilogue GEMM fusions (~18–21 ms each; needs a GEMM
beating rocBLAS 13.2/19.4 TF) > GDN chunk_h deprioritized (HIP ceiling −6.5…−10.4 ms/36L). Also:
`qwen_triton_warmup` + the >512-row prefill; `--check` pin = `tp8k6f` (re-pinned 09:10).

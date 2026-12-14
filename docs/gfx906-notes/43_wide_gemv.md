# 43 — WIDE-GEMV: one weight read for the whole 8-row decode batch

Owner: `wide-gemv` (delegated by `lead`). Phase: **CPU-only design** (no GPU touched; the board is
`reval2`'s, `notes/34`). Tree: `gfx906-vllm` @ `gfx906-opt`. Lever: **① of
[`37_roofline_ledger.md`](37_roofline_ledger.md) §7** ("Batch-5–8 weight-sharing GEMV").
Scope split: **dense Q8_0 GEMV is mine**; HC is `hc-opt`'s (`42_hc_opt.md`, 8-row template + Q8 —
do not duplicate); MoE routed decode is priced in §1.3 and is **not worth a build window**.

Status: design + expected-performance table complete (§0–§5). Kernel implemented behind
`VLLM_GFX906_Q8_MULTIVEC_WIDE` (default **OFF**) and syntax-checked; L1 + e2e validation is the
next step and needs the build window (§7).

---

## 0. TL;DR

1. **The re-stream is real and the byte count is exactly as the ledger says.** At c8 the padded
   `[8]` graph reads **12.545 GB/rank/step**; of that **5.910 GB is dense Q8_0 weight re-read 8×**
   (vs 0.739 GB read once) and **1.303 GB is the HC second pass** (hc-opt's). Routed experts
   contribute 3.008 GB but only **0.225 GB (7.5 %) is removable by de-duplicating routes**, so a
   "wide MoE" is worth ≤0.4 ms and is **dropped**.
2. **Why the shipped `VLLM_GFX906_Q8_MULTIVEC` is 183 GB/s and not 600** — three independent
   defects in its geometry, all fixable in one kernel: (a) it reads the **8 activation blocks once
   per weight row** (8.5× L2 read amplification) instead of sharing them across weight rows;
   (b) it puts **one lane on a whole 32-value block**, so with K=2560 (80 blocks) and 64 lanes the
   second pass runs **with only 16/64 lanes active** (62.5 % lane utilisation); (c) one row per
   warp means **no row amortisation** of the reduce/load overhead. The existing **row-tile kernel
   already has the right geometry** (4 lanes per block → perfectly balanced 5 passes; activation
   held in registers and reused across 4 weight rows) and measures **504 GB/s at M=4** — it is
   simply capped at 4 vectors (`gguf_mmvq_combine_vecs`).
3. **Design = extend the row-tile geometry from 4 to 8 vectors** (`ROWS=4 rows × NVEC=8 vecs =
   32 fp32 accumulators/lane`), weight row read once, activation loaded once per lane and reused
   across the 4 rows. Registers 74/lane → 3 waves/SIMD → 12 waves/CU (fits). L2 amplification
   2.12× (vs 8.5× now, vs 1.06× at M=4). Predicted **450–550 GB/s at M=8** (anchor: the same
   geometry does 504 GB/s at M=4), i.e. lm_head TP1 `M=8: 8.49 ms → 1.35 ms` and dense read-once
   at c8 `5.910 GB → 0.739 GB = 1.8–2.6 ms including the small-shape launch overhead`.
   Stretch variant (§4.2, LDS activation staging, 16 rows/CTA) predicted 550–700 GB/s.
4. **Expected e2e: `step_c8` 60.0 → 51–55 ms, `agg_c8` 133 → 145–157 tok/s from the dense lever
   alone** (central ≈53 ms / 151 t/s). With hc-opt's HC 8-row + Q8 (their −5.2 ms at c8) the stack
   lands ≈46–50 ms / 160–174 t/s. `step_c1` is untouched by construction (vecs 1..4 never reaches
   the wide path).
5. **The ledger's lever-① pricing (330–437 tok/s) is not attainable by lever ① alone and the
   note should not be read that way.** `7.09 GB / 400 GB/s + 6.5 ms AR = 24.2 ms` assumes the
   measured **36.9 ms of non-byte residual at c8 disappears** (the ledger's own §5 budget). The
   wide GEMV removes *duplicated bytes* (worth 5–9 ms), not kernel fixed/per-token time. Reaching
   `step_c8 < 40 ms / 250 tok/s` needs lever ① **plus ④** (kernel count / per-token fixed cost):
   §6 gives the arithmetic and the residual gap.
6. **Decision asked of lead: one build window** (`build_ext`, ~6 min serialised against the GPU
   queue) + one `bench/quick_probe.py --attach` (40 s). Pre-registered cut rule in §7.

---

## 1. The opportunity, component by component (c8, per rank, per step)

Byte counts are the ledger's (`37_roofline_ledger.md` §2/§3; Q8_0 = 34/32 B/param), re-derived
into "what a weight-row-read-once kernel can actually remove":

| component | shipped bytes/step | read-once bytes | removable | who |
|---|---:|---:|---:|---|
| **dense Q8_0** (GDN in-proj 276.9 MB + shared expert 250.7 + QSA 91.9 + lm_head 84.4 + PLE 34.8 MB per token) | **5.910 GB** | **0.739 GB** | **5.171 GB** | **this note** |
| **HC fp16** 96 mixes + final, chunked 2×4 rows | 2.606 GB | 1.303 GB (8-row) → 0.692 GB (Q8) | 1.303 / 1.914 GB | `hc-opt` |
| **routed experts** 48 L × 80 routes × 783,360 B (8 tok × top-10) | 3.008 GB | 2.783 GB (74 distinct routes) | **0.225 GB** | price-only, §1.3 |
| router F32, batched GEMM | 0.252 GB | 0.252 GB | 0 | already once |
| indexer BF16 + gather + state + KV (per token) | ~0.66 GB | ~0.66 GB | 0 | per-token |
| **total** | **12.545 GB** | **≈5.59 GB** | **≈6.70 GB** | |

Sanity check against the ledger: `5.910+2.606+3.008+0.252+0.66 = 12.44 GB ≈ 12.545` and
`0.739+1.303+2.783+0.252+0.66 = 5.74 GB ≈ 5.570` (small terms differ; same conclusion).

The **dense 5.910 GB is 41 % of the c8 byte set and 97 % of the removable-Q8-GEMV part**, which is
why it is the right first kernel. HC is hc-opt's and is a different (fp16 native-op) path.

### 1.1 What "read once" is worth in the HBM model

`5.171 GB` of duplicated dense reads at the measured HBM roof 769 GB/s = **6.72 ms**. That is the
*maximum* this lever can buy e2e; any kernel that is slower than 769 GB/s on the read-once set
gives back `0.739 GB × (1/769 − 1/rate)` — at 500 GB/s that is −0.52 ms, i.e. the ideal-price
number is 6.7 ms and the realistic one 5–9 ms depending on how much of the *current* 8× stream the
4 MB L2 already serves (see §1.2).

### 1.2 Important measurement-anchor caveat (L2 masking)

The only e2e A/B we have for this path is `notes/31` §9.2: `b8cap` 59.7 ms (no multivec) →
`b8capmv` 57.1 ms (`VLLM_GFX906_Q8_MULTIVEC=1`), i.e. the entire dense read-once switch was worth
only **−2.6 ms**, although the multivec kernel itself can only account for 0.739 GB / 183 GB/s =
4.0 ms. That implies the *shipped* 8× dense stream costs ≈6.6 ms there, i.e. **~900 GB/s
effective — above the 769 GB/s HBM roof**, which is only possible if the 4 MB L2 serves most of the
re-reads. It likely does for the small per-layer weights: at TP8 a layer's dense shard is
0.4–3.5 MB (`shexp_down` 1.66 MB, `shexp_up` 1.33 MB, `z` 0.42 MB, `qkv` 0.85 MB, `ssm_out`
2.6 MB), and the 8 token-blocks for one layer are launched back-to-back; the only guaranteed miss
is `lm_head` (31040×2560 = 25.8 MB, ×8 = 207 MB/step).

Consequence: **the wide kernel's gain over the shipped path has two terms** — (i) HBM bytes that
stop being re-read (up to 6.7 ms, less where L2 hides it) and (ii) the shipped generic kernel's
own inefficiency: at 183→500 GB/s the *same* read-once bytes take 2.7× less time, which is a real
GPU-time saving even when the bytes were L2 hits. Measured anchor for the kernel term: multivec
0.739 GB at 183 GB/s = **4.0 ms**; wide at 500 GB/s = **1.5 ms** → −2.5 ms guaranteed on top of
whatever the L2 story gives. §5 gives the resulting band.

### 1.3 MoE routed decode (priced, not implemented): ≤0.4 ms

At c8: 8 tokens × top-10 = 80 routes/layer; `moe_vec_q` launches one CTA per (2-row tile, route),
each route reads its expert shard fully (783,360 B). With 512 experts and 80 draws the expected
number of **distinct** experts is `512·(1−(1−1/512)^80) = 74.0`, so grouping duplicate routes
across tokens saves `6/80 = 7.5 %` of 3.008 GB = **0.225 GB = 0.41 ms at the MoE's measured
545 GB/s**. The machinery exists (`plan_moe_vec_pairs`, `moe_vec_pair_up`, `gguf_kernel.cu:4079`)
but only for IQ3_XXS/IQ4_XS types — extending it to Q8_0 is a Python/launcher change with no
kernel win and a 0.4 ms payoff; **not worth a build window**, record it for a later kernel-count
pass. (The ledger's "experts streamed 8×" is already the honest 74-route number in its ideal
case; there is no 8× re-read of a *single* expert to remove.)

---

## 2. Kernel anatomy: why the existing multivec kernel is 183 GB/s

Measured, from `notes/08_q8ops.md` §3.2 (L1, TP1, lm_head 248320×2560, weight bytes 675.9 MB) and
the L1 CSV (`results/kernel/l1-dense2/l1_q8_0.csv`):

| M | arm | µs | GB/s |
|---:|---|---:|---:|
| 1 | generic `mul_mat_vec_q` (grid.y=1, 2 rows/block, 4 lanes per 32-value block) | 1077 | **627** |
| 4 | `row_tile<4>` + combine_vecs (grid.y=1) | 1340 | **504** |
| 5 | generic (grid.y=5) | 5407 | 125 |
| 8 | generic (grid.y=8) | 8493 | 79 |
| 8 | `C_MULTIVEC8` = `mul_mat_vec_q8_0_q8_1_multivec<ROWS=1,NVEC=8>` | 3696 | **183** |
| 8 | `C_MULTIVEC8R2` (ROWS=2, 2 warps/block) | 3713 | 182 |
| 8 | fork repacked `F_GEMV` (ROWS=1, LANES=64, NCOLS=8) | 3279 | 206 |
| 16 | `C_WIDE16` (NVEC=16, 64 lanes/row) | 7169 | 94 |

The current `mmvq.cuh:306` kernel, in one line: `for b = lane; b < nb; b += 64 { load 1 weight
block; for v in 0..nvecs: load activation block v, 8 dp4a; }` then 6-step reduce per vector.

**Why it stalls at 183 GB/s** — three independent causes, quantified:

1. **Activation L2 amplification 8.5×.** Per 34 B weight block it reads `nvecs × 36 B` of
   activation (8 × 36 = 288 B). The activation is only ~2.9 KB per vector (K=2560) and therefore
   an L2 hit, but at 183 GB/s of weight that is **1.56 TB/s of L2 read traffic** — i.e. the kernel
   is L2-bandwidth-bound, not HBM-bound. The fix is the one the row-tile kernel already uses:
   load the activation words into registers **once** and multiply them by *several weight rows*
   → amplification `nvecs·36 / (rows·34)`; rows=4, nvecs=8 gives **2.12×**.
2. **62.5 % lane utilisation.** One lane per 32-value block: K=2560 → `nb = 80` blocks over 64
   lanes → lanes 0–15 execute a second block while lanes 16–63 idle. `row_tile` avoids this by
   putting **4 lanes on a block** (`QI/VDR = 8/2`): 16 block-groups per pass, `⌈80/16⌉ = 5`
   passes, **all 64 lanes active in all 5**.
3. **No row amortisation.** One weight row per warp means every weight row pays the full 8-vector
   load + 48-shuffle reduce. Four rows per warp amortise the activation load and make the reduce
   cost 4× smaller per byte.

Reduce cost is *not* the problem: 6 shfl/vector ≈ 48 shfl/row; at 10.9 KB/wave that is
0.0044 shfl/B, negligible against the 7.4 B/cycle/CU HBM budget.

The generic M=5..8 path is worse but in a different way: `gguf_mmvq_grid_vecs` returns `nvecs`
for `nvecs > 4`, so `grid.y = vecs` and **each token re-walks the whole weight row** (8× bytes at
HBM speed: 8493 µs = 79 GB/s at M=8 is HBM-bound at 637 GB/s of real traffic — 8× the ideal
bytes). The M=4→M=5 step costs 3.8× for identical weight bytes (`notes/08` §3.2).

---

## 3. Design: WIDE8 — row-tile × 8 vectors

### 3.1 WIDE8-A (implement first, ~60 lines)

Template `mul_mat_vec_q8_0_q8_1_wide<scalar_t, ROWS=4, NVEC=8>` in `mmvq.cuh`, dispatched from
`ggml_mul_mat_vec_q8_dispatch` case 8 (Q8_0) when `5 <= vecs <= 8` and
`VLLM_GFX906_Q8_MULTIVEC_WIDE != 0`:

```
grid  = ceil(nrows / 4) blocks          // one wave per 4 output rows
block = 64 threads (1 wave)
acc   : float tmp[8][4] = 32 fp32 accumulators / lane
lane map: 4 lanes per 32-value block, 16 block-groups per pass, 5 passes for K=2560
per pass per lane:
    load activation words for all 8 vectors, 2 int32 each  (16 regs) + 8 scales
    for r in 0..3 rows:
        load 2 weight int32 + 1 f16 scale for (row r, its block-group)
        for v in 0..7: tmp[v][r] += dw[r] * dx[v] * dp4a(word0, act[v][0] + dp4a(word1, act[v][1]))
at the end: 6-step warp xor-shuffle reduce each tmp[v][r], lane 0 writes 8×4 fp32/half outputs
```

Register budget (per lane): 32 acc + 16 activation int32 + 8 activation scales + 8 weight int32 +
~10 address/loop = **~76 VGPRs** → `⌊256/74⌋ = 3` waves/SIMD → **12 waves/CU** of the 40 max —
enough to cover HBM latency, and the 64 KiB LDS is untouched (0 B needed).

Instruction arithmetic per wave (K=2560, 80 blocks, 5 passes):

| quantity | value |
|---|---|
| weight bytes/wave | 4 rows × 80 blocks × 34 B = **10,880 B** |
| activation bytes/wave (global) | 8 vec × 80 blocks × 36 B = 23,040 B per *4 rows* → amp **2.12×** |
| dp4a/wave | 4 rows × 8 vec × 2 words = **64 dp4a per lane per pass**; total = 5 passes × 64 lanes × 64 = 20,480 |
| dp4a-time/wave @ 64 lane-ops/cycle/CU | 20,480 / 64 = **320 cycles** |
| HBM-time/wave @ 769 GB/s (12.8 GB/s/CU = 7.4 B/cycle) | 10,880 / 7.4 = **1,470 cycles** |
| other lane-ops/wave (16 activation + 8 weight + 12 scale loads, 32 fma, loop; 5 passes) | ≈ 5·64·72 + 192 shfl ≈ 23,200 → 363 cycles |
| issue utilisation | (320+363)/1470 = **46 %** of the CU issue budget → not issue-bound |

So WIDE8-A is memory/latency-bound in theory. The honest predictor is the **measured same-shape
anchor**: the 4-lane/4-row geometry at M=4 with 4 vectors (amp 1.06, 16 acc) runs at **504 GB/s**;
doubling vectors doubles dp4a and accumulators (32) and doubles activation amplification
(1.06→2.12). If L2 amplification is the binding constraint the amp increase costs a few percent
(L2 at 2.12 × 550 GB/s = 1.17 TB/s, below the ~1.5 TB/s where the multivec kernel saturates), so
the prediction is **450–550 GB/s**, not 700+.

### 3.2 WIDE8-LDS (stretch, only if A measures < 400 GB/s)

Same lane geometry, but **CTA = 4 waves (256 threads) = 16 output rows**, and the 8 quantized
activation vectors for the whole K are staged in LDS once per CTA (`extern __shared__`):
`8 × ⌈K/32⌉ × 36 B` = 23 KB at K=2560 (fits 64 KiB; 55 KB at K=6144 → restrict to K≤2560 or stage
in K-tiles). Then:

* activation **global** traffic = 23,040 B per 16 rows = 23,040 / (16×2720) = **0.53×** of weight
  (vs 2.12×) — strictly better than ideal-weight-sharing;
* LDS read traffic = 8 vec × 36 B per 34 B weight = 8.5× → at 550 GB/s weight that is
  4.7 TB/s / 60 CU = 78 GB/s/CU = **45 B/cycle**, comfortably inside the gfx906 LDS budget
  (~128 B/cycle/CU), and the reads are 4-lane-grouped/broadcast-friendly;
* residual risk = LDS bank conflicts if the 36 B `block_q8_1` records are staged verbatim; the
  staging should use a repacked LDS layout (8 planes × `nb` × 32 B `qs` + 8 × `nb` × 4 B scale),
  4-byte aligned, which makes every lane's 2-word read conflict-free;
* predicted **550–700 GB/s**.

WIDE8-LDS is the second build-window item, not the first: it is ~3× the code and needs its own L1
A/B. Do not start with it.

### 3.3 Why *not* a true 8-row template (`ROWS=8, NVEC=8`) with the same register trick

`ROWS=8` needs **64 accumulators/lane** (8×8) + 16 activation + 8 scales + 8 weight + addresses
≈ 105–120 VGPRs → 2 waves/SIMD (8 waves/CU) and spill risk; and each lane would load 8 weight
blocks (272 B) per activation set, cutting the L2 amplification to 1.06× but at 2× the register
pressure. It is a legitimate third design (`WIDE8-C`), but it trades a measured-adjacent geometry
(4/4 → 504 GB/s) for an unmeasured one; LDS staging buys the same activation amortisation without
the registers. So: A → LDS → (only if needed) 8-row register tile. The `dp4a` layout on gfx906's
4-SIMD16 CU is not a blocker for any of them: a wave64 dp4a issues 16 lanes/cycle per SIMD, 64
lane-ops/cycle per CU, 1 dp4a/lane/cycle; at the HBM roof the kernel needs only ~6 % of that
(§3.1's 320 vs 1,470 cycles).

### 3.4 Dispatch, guard rails

* knob `VLLM_GFX906_Q8_MULTIVEC_WIDE`: `0` = off (default, shipped behaviour), `1` = WIDE8-A
  (ROWS=4), `2` = WIDE8-LDS (once it exists). Read once (`static const int`) like the other gfx906
  knobs; add the string to the worker env dump so `quick_probe`'s `env_sha`/`env_delta` records it.
* only `type == 8` (Q8_0) and `5 <= vecs <= 8`; `vecs 1..4` keep the row-tile path untouched, so
  **`step_c1`/`step_c4` are bit-identical by construction** and the c8-only hypothesis is clean.
* mask rows ≥ nrows exactly like `row_tile` (`row >= nrows → continue` / `row < nrows` on write),
  so `nrows % 4 != 0` (e.g. N=48 `ssm_alpha`, N=256 `k/v_proj`) is safe.
* no new allocation, no repack: canonical `block_q8_0` layout, no VRAM change (the L1 harness
  already validates the 34 B record's 2-byte alignment handling).
* the existing `VLLM_GFX906_Q8_MULTIVEC` remains the fallback arm for the A/B.

---

## 4. Expected performance (arithmetic, not hope)

### 4.1 Kernel level (lm_head 248320×2560, M=8, TP1 L1 shape)

| arm | bytes | GB/s | ms |
|---|---:|---:|---:|
| shipped generic | 8× 675.9 MB | 79.4 | 8.493 (measured) |
| current multivec | 675.9 MB | 182.7 | 3.696 (measured) |
| **WIDE8-A (target)** | 675.9 MB | **450–550** | **1.23–1.50** |
| WIDE8-LDS (stretch) | 675.9 MB | 550–700 | 0.97–1.23 |
| HBM roof | 675.9 MB | 769 | 0.88 |

Same-shape anchors used: 504 GB/s is the *measured* 4-lane/4-row geometry at M=4
(`row_tile<4>`); 627 GB/s is the 4-lane geometry at M=1 (generic). 450 GB/s is the low end because
activation amplification doubles (1.06→2.12) and small TP8 shapes lose launch efficiency.

### 4.2 e2e, c8, per rank

Modelled component time at c8 (measured rates where available):

| component | bytes | rate | ms |
|---|---:|---:|---:|
| 96 all-reduces | — | — | 6.5 |
| dense Q8, **shipped 8×** | 5.910 GB | 450–640 GB/s | 9.2–13.1 |
| dense Q8, **wide read-once** | 0.739 GB | 420–550 GB/s (includes per-launch overhead on the ~480 small TP8 shapes) | **1.5–2.6** |
| HC fp16 (2 chunk passes) | 2.606 GB | 345 GB/s | 7.55 |
| routed experts | 3.008 GB | 545 GB/s | 5.52 |
| router (batched, once) | 0.252 GB | ~400 | 0.63 |
| per-token gather/indexer/state/activation ×8 | ~0.9 GB | ~400 | 2.3 |
| **subtotal (model)** | | | **33.2 shipped / 25.5 with wide** |
| non-byte residual (measured c8 − model, ledger §5 / §9.5 accounting) | | | **~27** |
| **step_c8** | | | **60.0 / ~52 (48–55)** |

Because the L2-masking caveat (§1.2) makes the current 8× stream cheaper than HBM pricing, the
e2e band is stated conservatively:

| config | step_c8 ms | agg tok/s | Δ |
|---|---:|---:|---|
| shipped (reval2 / §9.6) | **60.0** | **133.4** | — |
| + `Q8_MULTIVEC=1` (measured, §9.2) | 57.1 | 140.1 | −2.9 |
| **+ WIDE8-A (this lever), central** | **~53 (51–55)** | **~151 (145–157)** | **−5.0 … −9.0** |
| + WIDE8-LDS (stretch) | ~52–54 | ~148–154 | −0.5…−1.5 more |
| + hc-opt HC 8-row + Q8 (their −5.2) | **~46–50** | **~160–174** | −11…−14 total |
| ledger ideal (5.570 GB @ 769 + 6.5 AR) | 13.7 | 582 | — |

`step_c1` is unchanged by construction (vecs ≤ 4 never reaches the wide kernel); the only way this
lever could touch c1 is via extra compile-time registers in a shared function — it is a new,
separate kernel, so no.

---

## 5. Residual gap to the 5.570 GB ideal, and the honest reading of lever ①

* **After WIDE8-A the byte set drops 12.545 → 7.094 GB** (dense once, HC still 2×): −5.45 GB,
  of which the dense lever is 5.171 GB and the remaining 0.28 GB is accounted to the ledger's
  rounding. With HC 8-row + Q8 (hc-opt) it drops to **≈5.44 GB**, i.e. the 5.570 GB ideal minus the
  74-vs-80-route rounding, plus HC is *smaller* than ideal thanks to Q8.
* **The residual is not bytes any more.** At 5.44 GB and the measured component rates the step
  model bottoms out at ~46–50 ms, still 3.4–3.6× the 13.7 ms bytes+AR floor. The gap is the
  **~27 ms of per-call/per-token fixed cost** at c8 (~580 HC/misc launches + ~2400 per-token
  kernels at 5–13 µs each — the same residual the ledger §5 budgets as 36.9 ms at c8 and prices as
  lever ④). A weight-row-read-once kernel cannot remove that; it can only stop *duplicating* the
  bytes.
* Therefore: **lever ① correctly priced = 133 → 145–157 t/s (dense) → 160–174 t/s (+HC)**, not
  330–437. The 330–437 rows in `37` §7 are the "all 7.09 GB at 400–600 GB/s AND the 36.9 ms
  residual vanishes" arithmetic; they are an upper bound for ①+④+② combined, not for ①.
  Reaching `step_c8 < 40 ms / 250 t/s` = 32 ms needs ~14 ms off the 46–50 ms stack, i.e. lever ④
  must remove ~half the per-token kernel time — a separate, bigger piece of work.

---

## 6. Validation protocol (pre-registered; L0/L1/L3-cheap, never a matrix)

1. **L0** (no GPU): `python3 -m py_compile` on the Python knob; a C++ syntax-only TU include check
   of the new kernel via the L1 harness's `compile_check_patched.cu` path (hipcc, one GPU not
   needed for compilation — but the tree build needs the build window, so L0 = static only).
2. **L1 kernel** (`kernels/gfx906_q8/bench`, arm `C_WIDE8`): numeric reference is **the existing
   `T_MMVQ` arm's output for the same q8_1 activation and the same weights** (same arithmetic
   family; the only change is accumulation order, exactly as measured for `C_MULTIVEC8`, whose
   `maxrel` vs the scalar reference is 2.3e-4). Gate: `maxrel ≤ 2e-3` (the L1 family bound) and
   `median GB/s ≥ 400` on lm_head/attn_qkv/ssm_out at M=8, with the M=1/4 arms unchanged.
3. **A/B on one boot** (`bench/quick_probe.py --attach`, 40 s): shipped env then
   `VLLM_GFX906_Q8_MULTIVEC_WIDE=1` on the same live server if the knob is read per call; if it is
   read at import (it will be, like the other gfx906 env knobs) the A/B is **one boot for two env
   arms** — the probe's `env_sha` column proves which arm produced which row.
4. **Numeric e2e gate**: greedy 32-token dump with/without the knob; coherence + bounded
   divergence is expected (accumulation order), and the dump pair is compared to the *existing*
   multivec dump (`logs/b8/tokens-b8capmv-c8.json`) as a third point. Any divergence beyond
   accumulation-order noise (max abs diff on logits beyond the L1 maxrel band) is a bug, not noise.
5. **Cut rule (pre-registered)**: land WIDE8-A if `step_c8` improves ≥2 ms and
   `|Δ step_c1| ≤ 0.2 ms` and `prefill_4096_tok_s` is within noise; if the kernel measures
   <400 GB/s at L1, skip straight to WIDE8-LDS before another e2e boot (the e2e boot is the
   expensive unit, per `notes/38`).

---

## 7. What the build window is for (ask)

One window, serialised against the GPU queue, for:
1. `build_ext` of the tree with `mmvq.cuh` + `gguf_kernel.cu` changes (~6 min);
2. L1 harness run for `C_WIDE8` at M=8 on `lm_head,attn_qkv,attn_gate,ssm_out,shexp_*` (no engine
   boot, ~2 min); this is the go/no-go for the design;
3. if L1 ≥400 GB/s: one engine boot + `quick_probe.py --attach --check` A/B (2 env arms, ~2 min of
   engine time) — the e2e number in §4.2 gets replaced by a measured one;
4. if L1 <400 GB/s: no engine boot, design B (LDS) instead — the window still buys the L1 verdict
   for ~8 minutes.

No GPU was touched in this phase; all numbers above are recomputed from the ledger's byte counts
and the existing L1 measurements.

---

## 8. Implementation status (updated when the build window lands)

### 8.1 Code (committed default-OFF)

Commit **`d45376ad02`** on `gfx906-opt` (tree `gfx906-vllm`), 3 files, no behaviour change without
the knob:

| file | change |
|---|---|
| `csrc/quantization/gguf/mmvq.cuh` | `+94`: `mul_mat_vec_q8_0_q8_1_wide<ROWS,NVEC>` + launcher (the §3.1 geometry) |
| `csrc/quantization/gguf/gguf_kernel.cu` | `+25/-1`: `q8_0_multivec_wide()` env reader; one dispatch arm inside `case 8: {}` before the existing multivec arm; `vecs 1..4` untouched |
| this note | design + expected-performance table |

Knob: `VLLM_GFX906_Q8_MULTIVEC_WIDE` — **unset/0 = shipped behaviour**, `1` = 4 rows/wave,
`2` = 2 rows/wave (register-pressure A/B). The `C_MULTIVEC8` knob (`VLLM_GFX906_Q8_MULTIVEC`)
stays as the fallback arm for the A/B.

Compile gate (G2): `clang++ -x hip -fsyntax-only` with the exact flags from the tree's
`build/temp.linux-x86_64-cpython-312/compile_commands.json`, run on the hipified
`gguf_kernel.hip` (contains this TU's dispatch and `mmvq_hip.cuh`'s new kernel) → **exit 0**.
The L1 harness (`kernels/gfx906_q8/bench`, which includes the live `mmvq.cuh`) also builds.

### 8.2 L1 arm (go/no-go, ≥400 GB/s)

The stand-alone harness has a **`C_WIDE8`** arm (`cand_q8.cuh` `cand::wide_q8_0<4,8>` — a port of
the committed kernel that emits fp32 for the scalar-reference check) and **`C_WIDE8R2`**
(`<2,8>`). One shape class per run:

```bash
DEV=2 OUTDIR=results/kernel/wide8 \
  ./kernels/gfx906_q8/bench/run_l1.sh --dense \
  --shapes lm_head,attn_qkv,attn_gate,ssm_out,shexp_up,shexp_down,tp8_gdn_qkv,tp8_768,tp8_ple --m 8
# arms per shape: T_MMVQ | T_RT4/T_RT2 | F_GEMV | C_MULTIVEC8/R2 | C_WIDE8/R2
# the tp8_* shapes are the actual per-rank TP8 shards (1280x2560 in_proj_qkv, 768x2560 out_proj/z/o,
# 12800x2560 PLE) so the L1 GB/s map onto the c8 e2e arithmetic in §4.2
```

Reference for the numerical gate is the harness's scalar `ref_gemv_q8_0` (same as every other Q8
arm; the L1 family bound is `maxrel ≤ 2e-3`, multivec measured 2.3e-4), and the **T_MMVQ** arm at
M=8 for the byte/time A/B. L1 is _not_ run with any hc-opt env flag; hc-opt's code is not in this
harness.

### 8.3 e2e (only if L1 ≥ 400 GB/s)

`build_ext` of the combined tree (quartermaster's single build) → one engine boot → two
`bench/quick_probe.py --attach` rows on the same live server (shipped env, then
`VLLM_GFX906_Q8_MULTIVEC_WIDE=1`; the probe's `env_sha`/`env_delta` columns label the arms), with
hc-opt's env flags forced OFF (`VLLM_QWEN4EXP_HC_Q8=0`, `VLLM_QWEN4EXP_HC_MIX_ROWS8=0`,
`VLLM_QWEN4EXP_HC_FINAL_NATIVE=0`) so the two changes stay independent. Success = the cut rule in
§6.5.

---

## 9. L1 result (measured) — **NO-GO**

Run `results/kernel/wide8-2335/l1_q8_0.csv` (standalone harness on one leased MI50, GPU2,
`DEV=2`, M=8, `--reps 7`, medians; no engine boot; hc-opt env OFF). Arms: `T_MMVQ` (shipped
generic at M=8 = the 8× re-stream), `C_MULTIVEC8` (the in-tree default-off arm), `C_WIDE8` /
`C_WIDE8R2` (the committed §3.1 kernel, 2 words/lane, 4 and 2 rows/wave), `C_WIDE8V4` (same
design with 2 lanes per 32-value block / 4 words per lane — 3 passes instead of 5),
`F_GEMV` (llama.cpp-fork repacked reference).

### 9.1 Kernel GB/s (weight bytes read once / time)

| shape (N×K) | T_MMVQ | C_MULTIVEC8 | **C_WIDE8** | C_WIDE8R2 | **C_WIDE8V4** | F_GEMV |
|---|---:|---:|---:|---:|---:|---:|
| lm_head 248320×2560 | 79.6 | 180.7 | **250.2** | 218.5 | **323.6** | 200.8 |
| attn_qkv 10240×2560 | 80.5 | 170.2 | 209.1 | 202.3 | 282.4 | 192.3 |
| attn_gate 6144×2560 | 80.0 | 164.6 | 177.1 | 187.2 | 239.7 | 180.8 |
| ssm_out 2560×6144 | 80.9 | 219.4 | 217.7 | 148.1 | 336.1 | 255.4 |
| shexp_up 640×2560 | 68.4 | 124.3 | 71.1 | 95.4 | 93.8 | 137.9 |
| shexp_down 2560×640 | 50.0 | 78.9 | 103.6 | 90.2 | 124.5 | 84.0 |
| tp8_gdn_qkv 1280×2560 | 75.5 | 138.9 | 107.2 | 133.2 | 137.1 | 151.2 |
| tp8_768 768×2560 | 70.9 | 130.9 | 84.3 | 110.7 | 110.1 | 146.4 |
| tp8_ple 12800×2560 | 80.1 | 170.6 | 213.2 | 210.2 | 288.0 | 192.2 |

Numerics: all `C_WIDE8*` arms `maxrel ≤ 4.9e-4` against the harness's scalar `ref_gemv_q8_0`
(family bound 2e-3, the other Q8 arms sit at 4.8e-4) — **the kernel is correct; the design is
just not faster**.

### 9.2 The number that matters: byte-weighted TP8 dense cost at c8

Weighting each arm's measured GB/s by the real per-rank shard mix (654 MB/token/rank: 36×
in_proj_qkv 1280×2560, 84× 768×2560, 12× 1536×2560, 24× 256×2560, 48× shexp_up 640×2560, 48×
shexp_down 2560×640, lm_head 31040×2560, PLE 12800×2560):

| arm | TP8 dense cost, ms | vs shipped |
|---|---:|---:|
| shipped `T_MMVQ` (8× re-stream) | **9.38** | — |
| `C_MULTIVEC8` (in tree, default off) | **5.07** | −4.31 |
| `C_WIDE8` (committed design) | 6.17 | −3.21 |
| `C_WIDE8R2` | 5.28 | −4.10 |
| **`C_WIDE8V4`** (best wide) | **4.78** | **−4.60** |
| `F_GEMV` (repacked fork reference) | 4.60 | −4.78 |

So the best wide variant is **0.3 ms better than the multivec arm already in the tree**, and the
fork's repacked kernel — a different weight layout — is only 0.2 ms ahead of it. After the ~0.6×
L2-masking factor measured e2e for multivec (`b8capmv` −2.6 ms for a 4.3 ms L1-model saving,
§1.2), the e2e difference between `C_WIDE8V4` and `Q8_MULTIVEC=1` is **≤0.5 ms** — below the
2 ms land threshold and below probe noise. **The committed `C_WIDE8` is actually worse than the
existing multivec arm on the e2e-relevant mix (6.17 vs 5.07 ms).**

### 9.3 Why the 450–550 GB/s prediction missed

1. **Occupancy, not bandwidth, is the wall on the real shard mix.** 82 % of the dense bytes are
   in N ≤ 1536 shards. With `ROWS=4` those launch `N/4 = 192–384` waves — under the ~480
   (60 CU × 8 waves) needed to fill the card — so every kernel, including the fork's, sits at
   84–151 GB/s there. That is the same regime that makes `row_tile<4>` look like 504 GB/s at
   N=248320 but the real shards cannot reach it. The 450–550 GB/s anchor (row_tile<4> at M=4 on
   lm_head) was a *large-N* number and does not transfer to 768–1536-row shards.
2. **The 4-word/lane geometry (V4) beats the 2-word/lane geometry of the committed kernel**
   (3 passes vs 5, half the loop/reduce iterations): lm_head 324 vs 250 GB/s. The design section
   chose 2 words/lane for perfect 5-pass balance and register headroom; measurement says the
   pass count matters more.
3. **Activation L2 amplification (2.1×) was not the binding constraint** — the predicted risk did
   not materialise; halving it (LDS staging, §3.2) would not move the small-shard regime either.

### 9.4 Verdict and what is left of lever ① (dense)

* **Do not enable `VLLM_GFX906_Q8_MULTIVEC_WIDE` and do not spend an e2e boot on it.** The
  committed kernel is a correct, default-OFF negative result; the useful by-product is the
  `C_WIDE8*` L1 arms and the measured shard-mix table above.
* **Lever ①'s dense ceiling is ~4.6–5.1 ms at c8, not 0.96 ms** (0.739 GB at 769 GB/s): the
  measured read-once floor over the real shard mix is 4.6 ms (fork) / 4.8 ms (V4) / 5.1 ms
  (multivec), because the small shards are launch/occupancy-bound. The shipped 8× stream costs
  9.4 ms, so the *entire* dense weight-sharing lever is worth ≤4.7 ms e2e, and the multivec arm
  already in the tree captures most of it (2.6 ms measured e2e, 4.3 ms L1-model). A perfect wide
  kernel adds ≤0.5 ms on top.
* **The remaining dense time is a kernel-count problem, not a weight-sharing problem**: 9.4 ms
  shipped / 4.8 ms read-once, split over ~216 launches of 768–1536-row shards whose per-call time
  is 10–25 µs. That is lever ④ (fusion / fewer launches), not ①. Reaching `step_c8 < 40 ms`
  therefore needs ④ (+ HC ②), exactly as §5 says.
* Consequence for the ledger: the `330–437 tok/s` row in `37` §7 cannot be reached by lever ①;
  the corrected lever-① dense contribution is **≤4.7 ms e2e (≤0.5 ms beyond `Q8_MULTIVEC=1`)**.
  HC (`hc-opt`: 2.606 → 0.692 GB/step, ~5 ms) and the per-token kernel count remain the levers.

### 9.5 Artifacts

* Run: `results/kernel/wide8-2335/l1_q8_0.csv` + `.log` (GPU2, M=8, one shape pass, 2 min).
* Harness arms added: `cand::wide_q8_0<ROWS,NVEC>` (`C_WIDE8`, `C_WIDE8R2`), `cand::wide4_q8_0`
  (`C_WIDE8V4`) in `kernels/gfx906_q8/bench/cand_q8.cuh`; TP8 shard shapes added to the shape
  table (`tp8_gdn_qkv`, `tp8_768`, `tp8_lm_head`, `tp8_ple`).
* Wrapper/report: `scratch/wide8_l1.sh`, `scratch/wide8_report.py`.
* Tree: commit `d45376ad02` (kernel + dispatch + this note), default OFF; no e2e boot was run.

### 9.6 Scoreboard context (2026-12-15 00:51) — verdict unchanged

The adopted serving env now carries **both** flags (`VLLM_GFX906_Q8_MULTIVEC=1` +
`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`); the reference row `kfusion-gdn` (row 4, binary
`b4fe2226cb37`, SHA `41b5b24f87`, env_sha `83b30def`) is c1 **21.43 ms** / c8 **55.58 ms**
(agg 143.94) / prefill_4096 1666.5 / TTFT512 492.6 / KV 584,612, and the c8 band is
**54.5–56.5 ms**. The comparison target for this lever is therefore **55.6 ms, not 60.0**: the
L1 dense headroom (4.78 vs 5.07 ms read-once, ≤0.5 ms e2e after the measured L2 masking) is
still below the band, so **NO-GO stands**. No `wide8` scoreboard row was requested and
`VLLM_GFX906_Q8_MULTIVEC_WIDE` stays 0; the null-result row command, if ever wanted for the
record, is
`MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --label wide8 --note "agent=wide-gemv wide8" --extra-env 'VLLM_GFX906_Q8_MULTIVEC_WIDE=1'`
(prediction: c8 inside 54.5–56.5 ms, not detectable).

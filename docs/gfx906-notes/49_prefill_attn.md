# 49 — QSA sparse prefill attention: spill-bound at 20 % issue efficiency, and a 1.99× narrow-tile launch fix

Owner: `prefill-attn` (delegated by `lead`). Date: **2026-12-15**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt`; base `c6dd65fa47` (docs) / engine `a154805d8d`, `.so` `b4fe2226cb37`.
Probes: `scratch/qsa_prefill_l1.py` (L1, 1 GPU), `scratch/qsa_prefill_compile.py`
(CPU-only Triton compile + static analysis), `scratch/qsa_diag.py` (bring-up).
Results: `results/kernel/qsa/prefill-l1-20261215-0151.csv`, `…-0154-2.csv`,
`…-0156-3.csv` (+ `.log`), `results/kernel/qsa/prefill-compile-20261215.json`.

**Question.** `_qsa_sparse_paged_gqa_splitk_kernel` is the largest single kernel in the
4096-token prefill: **12 calls × 24.65 ms = 295.8 ms = 12.1 %** of the honest 2444 ms
device time (notes/35 §6, notes/33 §9). It was quoted at "~0.5 TF/GPU, 1–2 % of peak"
with "up to ~280 ms headroom". Why does it take 24.65 ms, and how much of that is a
launch-config / register-allocation problem recoverable without a new kernel?

---

## 0. TL;DR

1. **The "0.52 TF / 12.9 GFLOP/layer" figure was wrong by 2× (PV dot dropped); the real
   shape is 19.34 GFLOP/rank/layer useful (25.8 all-pairs; 25.8 GFLOP/rank is the
   correct per-rank number — the 206 GFLOP/layer is the TP1 total across 8 ranks).**
   At the P4 TP8 shape each rank has **3 Q heads and 1 KV head** (`q=[4096,3,256]`,
   group_size=3), top_k=2048 of a 2051-wide index (compress=4), main-KV page size 448.
   24.65 ms → **0.78 TF useful / 1.08 TF padded** = **3–4 % of the 26.4 TF fp16 roof**
   (headroom ~3–4×, not ~30×). Logical K/V gather is 6.64 GB/rank/layer = 270 GB/s;
   the unique K/V is only 4.19 MB, so it is not HBM-bound.
2. **Mechanism: the prefill shape falls into the generic gfx906 launch arm, and the
   wide 64-column fp16 dot spills** → 256 VGPR + **952 B scratch**, 32 KB LDS, 4
   wavefronts/CU, and a **2510-instruction tile loop per warp**, of which only 512 are
   `v_dot2_f32_f16` — **268 are spill reloads** and **282 are `s_waitcnt`**. 509M
   wave-instructions/layer = 4.92 ms at 100 % issue; measured 24.65 ms = **20 % issue
   efficiency**. The `gfx906` narrow-tile rule covers `group_size == 8` and `12` only;
   **TP8's `group_size == 3` (and TP4's `6`) are not covered**.
3. **L1 probe (exact shape, 9 arms)**: `block_n=16, num_warps=1` +
   `amdgpu-sched-strategy=iterative-ilp` runs **11.92 ms/layer (1.62 TF, 557 GB/s) vs
   23.94 ms (0.81 TF) = 1.99× / −47.8 %** (second run 23.43 → 11.93 = 1.96×). Spill
   reloads 474 → 0; loop instructions 2510 → 1117; issue efficiency 20 % → 37 %.
   `block_n=32, num_warps=2` is second at 15.11 ms (−37 %). **Split-K, 4-warp tiles,
   `TRANSPOSE_PV` and `num_stages=2/3` all lose.** Numerics vs the current kernel:
   max abs 2.4e-4 (fp16 output ULP scale), mean abs ≤1.5e-6; the current kernel's own
   error vs an fp32 reference is 4.0e-4.
4. **Implemented, default-OFF**: `VLLM_GFX906_QSA_PREFILL_NARROW=1` in
   `vllm/models/qwen4_exp/amd/ops/qsa.py` — shape-based helper
   `_qsa_prefill_narrow_tile(base_programs, group_size, block_m)` returning
   `(16, 1)` for the 4-row tile (TP8, group_size 3) and `(16, 2)` for the 8-row tile
   (TP4, group_size 6), only for `base_programs > 512`; + `iterative-ilp`. The existing
   `gs=8/12` rules (TP1/TP2) are untouched, decode (`base_programs ≤ 8`) is untouched.
   Python-only, no rebuild. CPU-only L0 test `tests/gfx906/test_qsa_prefill_narrow_dispatch.py`.
5. **E2E, measured in the combined prefill boot `hc-mmq`** (flag folded with HC
   prefill layout + FLA chunk_h + MMQ arm; §6.1): prefill_4096 **1666.5 → 2017.1 t/s,
   TTFT@4096 2457.8 → 2030.6 ms = −427.2 ms (−17.4 %, +350.6 t/s)**; the 1800 t/s
   acceptance is cleared by the combined arm. **QSA's own share is −141…−149 ms
   (5.8–6.1 % of the prefill) by L1 and additive-with-L1**: HC −124 (A/B) + QSA
   −141…−149 (L1) + FLA −125 (A/B) = −390…−398 ms predicted vs −427 ms measured
   (29–37 ms better than the sum → no masking). QSA alone was not booted separately;
   its L1 implies ~1765–1775 t/s alone, i.e. the 1800 target is a combined-lever
   target, not a QSA-launch-config one: the launch-config ceiling is **1.99×**
   (295.8 → ~143 ms; the remaining ~100–190 ms needs a new kernel, §7).
   **Final adopted bundle `tp8final`** (the FINAL_ENV ships `VLLM_GFX906_QSA_PREFILL_NARROW=1`;
   §6.2): prefill_4096 **2004.7 t/s / TTFT@4096 2043.2 ms** vs fixed control
   `iso-revert` 1668.3 t/s / 2455.2 ms = **−412.0 ms (−16.8 %, +336.4 t/s)**;
   TTFT@512 491.3 → 462.0 ms (−29.3 ms); c1 21.484 → 17.867, c8 56.642 → 52.195 (the
   decode deltas are GDN out_proj + SMALL_M, not QSA/HC/FLA); batch-8 numerics gate
   GREEN on the fixed binary.
   Decode: the QSA flag is **inert** for `base_programs ≤ 512` (c1/c8 ≤ 8 at TP8,
   T=512 prefill = exactly 512); the combined `hc-mmq` boot's c1 +1.78 ms /
   TTFT@512 +36 ms anomalies were resolved on the fixed binary (the build#2 `.so`
   batch-8 defect, notes/33 §13 / notes/99 §19), not the prefill flags (§6.1, §6.2).
6. **Closed lead — a denser multi-row masked attention kernel; measured negative in
   round 3 (§7.1).** Per-row top-k indices are independent, so the current kernel
   loads a K/V tile for only 3 Q heads. Rows 0–2046 are dense causal; rows 2047–4095
   select 50 % of the ≤1024 compressed groups in 4-token blocks. A `BLOCK_M=16/32`
   kernel sharing one K/V tile across 16/32 rows × 3 heads computes 1.33× the FLOPs
   (8.39M vs 6.30M pairs) at 16–32× less K/V traffic per FLOP; it needs a
   group-bitmask interface and a new flash-attention-style kernel. **Round 3
   implemented and measured it (05:00–06:10, L1 only, exact TP8 shape): 30+ shapes,
   best `rows=10, BN=32, 4 warps, ilp` = 11.16 ms attention + 0.50 ms mask build =
   11.67 ms/layer = 1.02× vs the 11.92 ms narrow baseline — not ≥1.25×, not adopted;
   numerics are within bound and BN=16 is bit-identical to narrow.** The dense kernel
   has 2.2× fewer instructions per query-token but runs at 17 % issue efficiency vs
   the narrow kernel's 36 %, so the CU cost per query-token is identical; the blocker
   is the FMA-dot operand layout (q replicated ~128 VGPR/lane → 1 program/CU at
   4 warps; 7 barriers + 14 full LDS waits per tile), not memory, not the mask build
   and not the gather math. See §7.1 for the full table and the DIAG experiments.

---

## 1. The exact shape, and the FLOP correction

### 1.1 Per-rank geometry at TP8 (from the trace grid + Triton-cache constants)

| item | value | evidence |
|---|---|---|
| kernel calls | 12 (one per QSA layer), 24.37–24.96 ms, mean **24.65** | P4 trace |
| grid / block | `(4096, 1, 1)` / `(128)` = 4096 CTAs, 2 warps | P4 trace `args.grid/block` |
| q | `[4096, 3, 256]` fp16 | 24 Q heads / TP8 = 3; `Qwen4ExpQSAAttention.__init__` |
| kv heads | **1** per rank (2 global, replicated across 4 ranks) | grid dim1 = 1; `num_kv_heads = max(1, 2 // 8)` |
| group_size | **3** (q heads per KV head) | grid dim1=1, dim0=4096; TTIR `GROUP_SIZE=3` |
| top_k / compress / width | 2048 tokens / 4 / **2051** = 2048 + 4 − 1 | TTIR `TOPK=2051`; notes/04 A.5 |
| main-KV page size | **448** tokens (block_table width 586, 585 blocks) | TTIR `PAGE_SIZE=448`, `PAGE_TABLE_WIDTH=586` |
| launch config | `block_n=64, num_warps=2, num_stages=1, num_splits=1`, `BLOCK_M=4`, `NUM_TILES=33` | TTIR + compiled artifact; `_qsa_prefill_narrow_tile` generic arm |
| indexer influence width | 1024 compressed keys at T=4096 → select 512 of them | `_select` / `_expand` in `ops/qsa.py` |

Sparsity pattern in one line: **each query row independently selects 512 of its
visibly-completed 4-token compression groups** (top-k over 4×128 indexer scores) and
appends the 0–3 tokens of its open causal group; rows with ≤512 visible groups
(p ≤ 2046 at T=4096) select everything, so **rows 0–2046 are dense causal, rows
2047–4095 keep 2048 of ~4096 tokens in scattered 4-token blocks** (compressed-key
top-k, expanded).

### 1.2 FLOPs and bytes (per rank, per layer)

* Selected pairs = Σ_p min(p+1, 2051) with the causal bound on the selected width:
  **6,295,552** pairs (vs 8,388,608 = 4096 × 2048 if every row saw the full budget).
* Useful QK+PV FLOPs = pairs × 3 q heads × 256 dim × 2 (MAC) × 2 (QK, PV)
  = **19.34 GFLOP/rank/layer** → **232 GFLOP/rank over 12 layers**.
  All-pairs upper bound: 25.8 GFLOP/rank/layer; TP1 total: 154.7 GFLOP/layer useful.
* Padded-tile FLOPs (the kernel runs `64·⌈min(p+1,2051)/64⌉` columns per row and a
  4-row tile for 3 real heads): 19.93 GFLOP × 4/3 = **26.58 GFLOP equivalent**.
* K/V gather (logical, per layer): Σ_p 64·⌈min(p+1,2051)/64⌉ × 64 tokens × 256 dim × 2 B
  × 2 (K+V) = **6.64 GB/rank/layer**; unique K/V = 4096 × 256 × 2 × 2 = **4.19 MB**.
  Index reads 101,376 tiles × 64 × 4 B = 26 MB. AI = 19.34 GFLOP / 6.64 GB =
  **2.9 FLOP/byte**.

**Correction to notes/33 §9.3 / notes/37:** the old "~12.9 GFLOP/layer ⇒ 0.52 TF"
dropped the PV dot and halved the 25.8 GFLOP/rank upper bound; the "206 GFLOP/layer"
is the TP1 total. **24.65 ms is 0.78 TF useful (1.08 TF padded) = 3.0–4.1 % of the
26.4 TF fp16 roof**, i.e. ~3–4× to the roof, not ~30×. (Flagged to `roofline-model` at
01:43; notes/37 rev 5.3 and notes/33 §9.2/§9.3 corrected with these numbers.)

---

## 2. Where the 24.65 ms goes

### 2.1 The dispatch gap

`qsa_sparse_paged_attention` picks the launch profile from `base_programs =
q.shape[0] * k_cache.shape[2]` = 4096 × 1 = **4096**, which lands in the generic
`else` arm: `block_n, target_splits, partial_warps = 64, 1, 2`. The gfx906 overrides
above it are:

```
group_size == 8  and base_programs >  512          -> block_n = 16                 # "wide single-split dot spills"
group_size == 12 and base_programs >= 32           -> block_n = 16, warps = 4      # "narrow tiles avoid the wide dot's register pressure"
```

At TP1/TP2 group_size is 12 (existing rule), TP4 is **6**, TP8 is **3** — TP4/TP8
fall through. `num_splits` is 1 (`max_useful_splits` 128, `target_splits` 1), so the
"split-K" name is vestigial at prefill: **there is no split-K and no merge kernel in
the P4 trace** (the `_qsa_merge_splitk` calls are decode only).

### 2.2 The compiled artifact

The P4 boot reused the cached Triton entry `~/.triton/cache/JSY5UNO…` (compiled
22:10 Dec 14; TTIR identical to the current source; constants above; `num_warps=2`,
`num_stages=1`, `shared=32768`). A CPU-only recompile of the current source with the
same signature reproduces its stats exactly (`scratch/qsa_prefill_compile.py`,
engine-matching `k_cache/v_cache` pointer specialization — the 3 GB KV pool leaves
`tt.pointer_range` off K/V, whereas a small CPU/GPU tensor in the probe would select
the cheaper 32-bit-address variant, 2124 loop instructions):

| property | engine artifact (base) | `bn16_w1_ilp` (winner) | `bn32_w2` |
|---|---:|---:|---:|
| VGPR / SGPR | **256** / 100 | 239 / — | 256 / — |
| scratch (private segment) | **952 B** | **0 B** | 16 B |
| LDS (`shared`) | 32,768 B | 8,192 B | 16,384 B |
| loop instructions / warp / tile | **2,510** | 1,117 | 1,090 |
| — `v_dot2_f32_f16` | 512 | 256 | 256 |
| — spill reloads (`buffer_load_dword`) | **268** | 0 | 18 |
| — `s_waitcnt` | 282 (+349 total) | 48 | 79 |
| — `ds_read_b128` / `v_perm_b32` / address ops | 65 / 64 / ~700 | 41 / 32 / ~360 | 49 / 32 / ~450 |
| occupancy | 4 wavefronts/CU (2 programs) | 4 wavefronts/CU (4 programs) | 4 wavefronts/CU (2 programs) |

All arms are VGPR-limited to 4 wavefronts/CU (1 per SIMD); the base is **also**
spill-bound: 268 per-lane scratch loads per tile reload the precomputed address /
layout vectors that were spilled at loop entry (offset 0–944; `v_readlane` 122 +
`ds_read` + `v_perm` make up the rest of the non-dot instructions).

### 2.3 Issue-bound arithmetic

* Tile-programs per layer = Σ_p ⌈min(p+1,2051)/64⌉ = 101,376 → **202,752 warp-tiles**.
* 202,752 × 2,510 = **509M wave-instructions**; the machine issues at most
  60 CU × 1.725 GHz × 1 wave64-instr/cycle = **103.5G wave-instr/s** → **4.92 ms
  floor** at 100 % issue.
* Measured 24.65 ms → **20 % issue efficiency**, i.e. the kernel spends ~80 % of its
  time stalled: private-memory spill latency + `s_waitcnt` chains with **one
  wavefront per SIMD** (4/SM) and no software pipelining (`num_stages=1`).
* Not the cause: CTA count (4096 CTAs = 34 waves of 120 resident, plenty), HBM
  bandwidth (270 GB/s logical, unique K/V 4.19 MB), L2 capacity (4 MB ≈ unique K/V),
  the index gather alone, or split-K (there is none).

---

## 3. CPU-only compile sweep: choosing the L1 arms

`scratch/qsa_prefill_compile.py` runs the full Triton pipeline for gfx906 with a fake
driver (no GPU), parses `amdgcn`, and reports the numbers above. `gs` is the
group_size (q heads per rank): 3 = TP8, 6 = TP4, 12 = TP2/TP1.

| arm (block_n, warps) | gs=3: VGPR / spill / loop ins | gs=6: VGPR / spill / loop ins | gs=12: VGPR / spill / loop ins |
|---|---|---|---|
| base generic `64, 2` | 256 / 952 B / 2510 | 256 / 1408 B / 3326 | 256 / 2704 B / 5728 |
| `16, 2` | 255 / 0 B / 681 | 255 / 0 B / 769 | 256 / 536 B / 1342 |
| `16, 4` | 252 / 0 B / 490 | 253 / 0 B / 527 | **253 / 0 B / 613** (existing gs=12 rule) |
| `32, 2` | 256 / 16 B / 1090 | 256 / 532 B / 1694 | 256 / 1376 B / 2586 |
| `16, 1` | 255 / 0 B / 1140 | 256 / 480 B / 1711 | 256 / 1480 B / 2755 |
| `16, 1 + ilp` | **239 / 0 B / 1117** | 256 / 652 B / 1736 | 256 / 1040 B / 2542 |
| `16, 2 + ilp` | 212 / 0 B / 671 | **223 / 0 B / 758** | 256 / 596 B / 1359 |
| `16, 4 + ilp` | 196 / 0 B / 477 | 204 / 0 B / 519 | 222 / 0 B / 606 |
| `32, 2 + ilp` | 256 / 40 B / 1084 | 256 / 588 B / 1696 | 256 / 972 B / 2480 |
| `16, 1 + ns2` | 256 / 484 B / 1241 | 256 / 976 B / 1834 | 256 / 2248 B / 3289 |
| `16, 1 + ns3` | 256 / 556 B / 1294 | 256 / 1124 B / 1903 | 256 / 2516 B / 3347 |
| `16, 1 + TRANSPOSE_PV` | 255 / 0 B / 1118 | 256 / 572 B / 1697 | 256 / 2048 B / 3316 |

Readings:
* **gs=3 (TP8)**: only `16,1` and `32,2` are spill-free at ~1100 loop instructions;
  `16,2` is spill-free with fewer *static* instructions (681) but 2 warps × 2× the
  tiles → 24 % more dynamic instructions, and it measured 24.1 ms (§4). `16,4` and
  `ilp`-scheduled 4-warp variants lower VGPR/instructions but not measured better.
* **gs=6 (TP4)**: `16,2` (with or without ilp) is the spill-free choice: 769/758
  instructions vs the generic 3326 and 0 B vs 1408 B. `32,2` and `16,1` still spill
  (532–480 B) — so the shape-based rule must key the warp count on the tile height
  (`block_m <= 4 → 1 warp`, else 2), not use one config for all group sizes.
* **gs=12 (TP2/TP1)**: the existing `16,4` rule is already the spill-free optimum
  (0 B / 613); no change needed.
* `num_stages` 2/3 is counter-productive (the pipeliner unrolls the loop and spills:
  484–636 B, 437–636 spill ops). `TRANSPOSE_PV` changes nothing for gs=3 and is worse
  for gs=6/12.

---

## 4. L1 probe: the sweep

`scratch/qsa_prefill_l1.py`, one MI50, exact shape (`T=4096`, `q=[4096,3,256]`
fp16, 1 KV head, page 448, 586-wide block table, 585 blocks, `topk=2048`), synthetic
indices built the way the indexer does (dense rows 0–2046; 512 of ≤1024 groups by
top-k over random 4×128 q·k scores, sorted, expanded ×4, plus the 0–3-token open
tail, padded −1), K/V in a >2 GB storage so the same kernel specialization is
selected. CUDA-event timing, 2 warmups + 5 reps, median; run 1 on dev 1, the ilp
sub-sweep on dev 0; board otherwise idle (other agents' probes on other cards).
**Base reproduces the trace**: 23.9 ms vs 24.65 ms traced (+3 % profiler/boot
difference); `fp32 reference` for rows 0, 1, 2047, 2048, 4095 vs base output: max abs
**4.0e-4** → the synthetic index/tail semantics and the kernel call are right.

Run 1 (`results/kernel/qsa/prefill-l1-20261215-0151.csv`, base 23.94):

| arm | block_n | warps | splits | ms/layer | TF useful | GB/s logical | x12 ms | vs base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_bn64_w2 (engine's generic arm) | 64 | 2 | 1 | 23.935 | 0.81 | 277.6 | 287.2 | — |
| **bn16_w1** | 16 | 1 | 1 | **14.544** | 1.33 | 456.8 | 174.5 | −39.2 % |
| **bn32_w2** | 32 | 2 | 1 | 15.113 | 1.28 | 439.6 | 181.4 | −36.9 % |
| bn32_w2_s2 (+ merge) | 32 | 2 | 2 | 15.285 | 1.27 | 434.7 | 183.4 | −36.1 % |
| bn16_w2 | 16 | 2 | 1 | 24.104 | 0.80 | 275.6 | 289.2 | −0.7 % |
| bn16_w2_s2 (+ merge) | 16 | 2 | 2 | 24.181 | 0.80 | 274.8 | 290.2 | −1.0 % |
| bn32_w4 | 32 | 4 | 1 | 26.280 | 0.74 | 252.8 | 315.4 | +9.8 % |
| bn64_w4 | 64 | 4 | 1 | 27.376 | 0.71 | 242.7 | 328.5 | +14.4 % |
| bn16_w4 | 16 | 4 | 1 | 44.972 | 0.43 | 147.7 | 539.7 | +87.9 % |

ilp sub-sweep (`…-0154-2.csv` base 23.714, `…-0156-3.csv` base 23.433; same reps):

| arm | run 2 ms | run 3 ms | TF | GB/s | x12 ms | vs base |
|---|---:|---:|---:|---:|---:|---:|
| base_bn64_w2 | 23.714 | 23.433 | 0.82–0.83 | 280–284 | 281–285 | — |
| bn16_w1 | 14.547 | — | 1.33 | 457 | 174.6 | −38.7 % |
| bn16_w1 + `iterative-ilp` | **11.923** | **11.931** | **1.62** | **557** | **143.1** | **−49.7 % vs same-run base** |
| bn16_w1 + TRANSPOSE_PV | 14.544 | — | 1.33 | 457 | 174.5 | −38.7 % |
| bn32_w2 | 15.116 | — | 1.28 | 440 | 181.4 | −36.3 % |
| bn32_w2 + ilp | — | 15.004 | 1.29 | 443 | 180.1 | −36.0 % |
| bn16_w2 + ilp | — | 23.546 | 0.82 | 282 | 282.6 | −0.5 % |
| bn16_w4 + ilp | — | 44.424 | 0.44 | 150 | 533.1 | +89.6 % |

**Verdict: `block_n=16, num_warps=1` + `amdgpu-sched-strategy=iterative-ilp` wins at
11.92 ms/layer (1.62 TF, 557 GB/s), 1.99× / −47.8 % vs the 23.9 ms base** (1.96× vs
the 23.4 ms base in run 3; base run-to-run spread 23.43–23.94, 2.1 %).
The ilp attribute alone is worth −18 % on top of `bn16_w1` (14.55 → 11.92): it drops
VGPR 255 → 239 and in-loop `s_waitcnt` 74 → 48. `bn32_w2` is a close second at
15.0–15.1 ms; `bn32_w2` + ilp is not better than plain `bn32_w2`.
**Split-K does nothing** (15.11 vs 15.29 at bn32, 24.10 vs 24.18 at bn16 + a merge
launch); 4-warp tiles are worse (one 4-warp program/CU at 253–256 VGPR and a
2.5×-overhead dot at bn16); `num_stages=2/3` and `TRANSPOSE_PV` never help (§3).

### 4.1 Numerics (L0 as part of the same probe, identical inputs)

| arm | max abs vs base | mean abs | max rel (|base| ≥ 1e-3 clamp) |
|---|---:|---:|---:|
| bn16_w2 | 0.0 | 0.0 | 0.0 |
| bn16_w1 / bn16_w1_ilp / bn32_w2 | 2.4e-4 | 1.0e-6 | 4.5e-2 (on |base| ≈ 1e-3 values) |
| bn32_w4 / bn64_w4 / bn16_w4 | 1.2e-4 | 1.5e-6 | 4.2e-2 |
| fp32 reference vs base (5 rows) | 4.0e-4 | — | — |

The attention output is fp16 (values O(0.01–1)); a fp16 ULP at 0.25–1.0 is
1.2e-4–4.9e-4, so the variant-vs-current differences are **at or below the current
kernel's own fp16 rounding error** (4.0e-4 vs fp32) and **below one fp16 ULP of the
output**. The sdpa output is a softmax-weighted sum, so reduction order moves the
last bits; bounded here rather than asserted bit-exact (the bn16_w2 arm happens to be
bit-identical because its warp/column split matches the base's K-order).

---

## 5. Implemented change (default OFF)

`vllm/models/qwen4_exp/amd/ops/qsa.py` (+ `import os`); default-OFF env
`VLLM_GFX906_QSA_PREFILL_NARROW=1`:

```python
def _qsa_prefill_narrow_tile(
    base_programs: int, group_size: int, block_m: int
) -> tuple[int, int] | None:
    """gfx906 prefill narrow tile (block_n, num_warps), or None to keep the profile."""
    if base_programs <= 512 or group_size in (8, 12):
        return None
    return 16, 1 if block_m <= 4 else 2
```

and in `qsa_sparse_paged_attention`, after the `gs=12` rule:

```python
    gfx906_prefill_narrow_ilp = False
    if (on_gfx906() and q.dtype == torch.float16 and not is_fp8 and head_dim == 256
            and os.getenv("VLLM_GFX906_QSA_PREFILL_NARROW", "0") == "1"):
        narrow_tile = _qsa_prefill_narrow_tile(base_programs, group_size, block_m)
        if narrow_tile is not None:
            block_n, partial_warps = narrow_tile
            gfx906_prefill_narrow_ilp = True
```

plus `launch_options["llvm_fn_attrs"] = "amdgpu-sched-strategy=iterative-ilp"` when
the flag is set.

**Shape-based mapping (what each group size gets):**

| config | q/kv heads per rank | group_size | block_m | prefill rule | result |
|---|---|---:|---:|---|---|
| TP8 (shipped) | 3 / 1 | 3 | 4 | **new** (flag ON): `block_n=16, warps=1, ilp` | 23.9 → 11.9 ms L1 |
| TP4 | 6 / 1 | 6 | 8 | **new** (flag ON): `block_n=16, warps=2, ilp` | compile: 1408 B → 0 B spill, 3326 → 758 loop ins (no L1; TP4 is not the shipped config) |
| TP2 / TP1 | 12 / 1 or 24 / 2 | 12 | 16 | existing `gs=12` rule (unchanged): `block_n=16, warps=4` | compile: 0 B spill, 613 ins (already optimal) |
| other (gs=8) | — | 8 | 8 | existing `gs=8` rule (unchanged) | — |

**Not touched:** decode (`base_programs ≤ 8` at TP8/TP4 → helper returns None; the
`base_programs <= 512` band keeps its per-row-count profiles), T=512 prompts at TP8
(`base_programs = 512` exactly → unchanged), the `gs=8/12` paths (helper excludes
them), any C++/Triton kernel/rebuild. The env read is per call, so the flag can be
toggled in-process for the dispatch check.

**L0 test**: `tests/gfx906/test_qsa_prefill_narrow_dispatch.py` (CPU-only) checks the
helper: TP8 prefill `(4096, 3, 4) → (16, 1)`, TP4 `(4096, 6, 8) → (16, 2)`, larger
prefills same, `gs=8/12 → None`, decode/small-prefill `base_programs ∈
{1,2,4,8,32,256,512} → None`. Run:
`CUDA_VISIBLE_DEVICES= /opt/venv/bin/python -m pytest tests/gfx906/test_qsa_prefill_narrow_dispatch.py -q`
(10 passed).

**Dispatch check on GPU** (`scratch/qsa_prefill_l1.py --dispatch-check`; dev 0,
02:15:14–02:15:25, 1 GPU, released, run after the commit `9cad80af02`): calls the
real `qsa_sparse_paged_attention` entry point with the env flag `0` and `1` on the
same inputs (`results/kernel/qsa/prefill-dispatch-20261215-0215.csv`):

| env `VLLM_GFX906_QSA_PREFILL_NARROW` | ms/layer | x12 ms | max abs vs base arm | mean abs |
|---|---:|---:|---:|---:|
| `0` (also the unset/default) | **23.905** | 286.9 | **0.000000** (bit-identical) | 0.0 |
| `1` | **11.962** | 143.5 | 0.000244 | 1.0e-6 |

Same-run direct kernel arms: base 23.911 / `bn16_w1_ilp` 11.917 → the launcher adds
~0.03 ms and the flag selects exactly the narrow+ilp config; `0` is bit-identical to
the pre-change kernel. **Default-off is verified to be the old code path, and the
on-path is verified on the real entry point** (not only the direct kernel call).

---

## 6. E2E: env-ON boot + `quick_probe --attach` (4096-token prefill)

*(filled in after the boot slot; see §6.1)*

**Expected from L1**: the trace kernel is 24.65 ms/layer; L1 says 23.9 → 11.9 ms is
reproducible on the exact shape, so 12 layers should save 12 × ~11.8–12.3 ms =
**−141…−148 ms** → prefill_4096 from 1666.5 t/s (2457.9 ms) to **~1765–1775 t/s**
if QSA ran alone. **Not 1800 t/s alone**: that needs −177 ms from the 2457.9 ms
baseline, i.e. the kernel would have to fall to ~9 ms/layer (2.7×), beyond the
measured launch-config ceiling of 1.99×.

QM folded the flag into one **combined prefill boot** (two-flag base +
`VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` + `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` +
`VLLM_GFX906_QSA_PREFILL_NARROW=1`, grid `[1..8]`), with the HC call-form fix
(moerepack's A/B: −124 ms) and FLA/MMQ arms in the same boot. Attribution is
**additive-with-L1**: HC −124 ms (A/B) + QSA −141…−149 ms (this note's L1) →
predicted prefill ≈ 2060–2185 ms → **~1870–1990 t/s** (range 1830–2000) for the
prefill levers; `c1` unchanged; `c8` = MMQ arm only (QSA and HC rules are
prefill-gated by construction, above). The measured row and the attribution by
construction are recorded in §6.1.

### 6.1 Boot result: combined prefill arm `hc-mmq`

Boot: `qwen38-ab-hc-mmq-8100`, lease `hc-mmq-boot` 02:22:26–02:30+; tree HEAD
`77f688818c`, engine `.so` **`b4fe2226cb37`** (unchanged, `bin_stale=0`,
`csrc_dirty_since_build=0`), `dirty=0`, KV 589,491 tokens; flags
`--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`; env = two-flag base
(`Q8_MULTIVEC=1`, `GDN_GROUPED_MMVQ=1`) + `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` +
`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` + **`VLLM_GFX906_QSA_PREFILL_NARROW=1`** +
`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4` (env_sha `0f74af27`). Control: `kfusion-gdn`
row (18:51+08 boot, `.so` `b4fe2226cb37`, env_sha `83b30def`).

| row (`quick_probe`, attach) | c1 ms | c8 ms | agg c8 t/s | prefill_4096 t/s | TTFT@4096 ms | TTFT@512 ms |
|---|---:|---:|---:|---:|---:|---:|
| control `kfusion-gdn` (boot) | 21.433 | 55.580 | 143.94 | 1666.53 | 2457.80 | 492.57 |
| `hc-mmq` attach #2 (18:26:23 UTC) | 23.201 | 55.903 | 143.11 | 2014.51 | 2033.25 | 526.07 |
| **`hc-mmq` attach #3 (18:28:18 UTC)** | **23.213** | **55.847** | **143.25** | **2017.10** | **2030.64** | 528.90 |
| **Δ (3rd attach − control)** | **+1.78** | +0.27 | −0.69 | **+350.6 (+21.0 %)** | **−427.16 (−17.4 %)** | +36.3 |

(Boot row 18:25:34 is a cold first pass: 908 t/s / 4511 ms — ignore; attach #2/#3
agree within 0.2 %.) `sha` of the row is `77f688818c` (HEAD at boot; the QSA commit
`9cad80af02` is its ancestor, and the QSA flag is in `env_delta`).

**Attribution by construction + additive-with-L1:**
* **QSA flag**: fp16 only, `head_dim=256`, `group_size ∈ {3,6}` (TP8/TP4), and
  `base_programs = q.shape[0] · kv_heads > 512` → **only ≥513-row prefills**. c1 and
  c8 decode grids are ≤ 8 programs; a 512-token prompt at TP8 is exactly 512; the
  existing `gs=8/12` rules are excluded. So QSA's contribution is prefill-only;
  its L1 share is **−141…−149 ms** (12 × 11.8–12.4 ms; 1.99×), and the dispatch
  check (§5) verified env 0 → 23.905 ms bit-identical to the pre-change kernel and
  env 1 → 11.962 ms through the real entry point.
* **Combined prefill**: measured **−427.2 ms**; additive prediction HC (−124, A/B)
  + QSA (−141…−149, L1) + FLA (−125, A/B) = **−390…−398 ms** → measured is
  29–37 ms better than the sum, so there is no masking in this boot (the sum is a
  lower bound on the combined win; the MMQ arm was measured **no-gain** — c8 +0.27
  ms, notes/35 §10 — so the extra 29–37 ms is HC/FLA/QSA being slightly conservative
  or interacting, not the MMQ arm). Prefill_4096 **2017.1 t/s ≥ 1800** → the mission
  acceptance is met by the combined arm; QSA alone would be ~1765–1775 t/s.
  The `hc-mmq` boot's c1 regression was later resolved as the **build#2 `.so`
  batch-8 defect** (notes/33 §13, notes/99 §19), not the prefill flags; the adopted
  config is the final bundle `tp8final`, which keeps `VLLM_GFX906_QSA_PREFILL_NARROW=1`
  (§6.2).
* **Decode is not QSA**: the combined boot's c1 **+1.78 ms**, c8 **+0.27 ms**,
  TTFT@512 **+36.3 ms** cannot come from the QSA flag (`base_programs ≤ 512` → the
  helper returns `None`; c1/c8/T=512 execute the same launch config and the same
  kernel as before). **Resolved on the fixed binary**: the batch-8 decode corruption
  of build#2 `.so` `b4fe2226cb37` (notes/33 §13, notes/99 §19) explained the c1/TTFT
  anomalies of the `hc-mmq` row; the final matrix on `.so ff25938d2c7d` measures c1
  **17.867** / c8 **52.195** vs fixed control 21.484 / 56.642, with the decode
  deltas attributed to GDN `out_proj` (−3.48 c1 / ≈−3.4 c8) and `SMALL_M` (≈−1.05
  c8), not to the prefill-only QSA/HC/FLA flags (notes/37 rev 5.14).
* **Attribution caveat**: QSA was folded into the combined prefill boot (one boot
  instead of two); the −427 ms (§6.1, pre-fix binary) and −412 ms (§6.2, fixed
  binary) prefill deltas are combined HC+QSA+FLA numbers. QSA's −141…−149 ms share
  rests on the L1 + dispatch check + the additive sum being a lower bound on the
  measured delta (measured −427 < predicted −390…−398 in `hc-mmq`; final binary
  −412.0 vs −390…−398 = 14–22 ms better than the sum).

### 6.2 Final matrix row `tp8final` (adopted; the QSA flag is in the shipped env)

Final matrix boot `qwen38-ab-tp8final-8100` on the fixed binary; attach 04:12:17
(+08): HEAD `551bce3909b0`, **`env_sha a9cee315`**, **`.so ff25938d2c7d`** (engine
`d8c175c0f0` + Python `95bee55420`), `dirty=0`, `bin_stale=0`, KV 589,491, capture
`[1..8]`, allreduce `[]`. **FINAL_ENV** = two-flag base (`Q8_MULTIVEC=1`,
`GDN_GROUPED_MMVQ=1`) + `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1` +
`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` + **`VLLM_GFX906_QSA_PREFILL_NARROW=1`** +
`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4` + `VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`, flags
`--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`. Fixed control
`iso-revert` attach (03:16:12; HEAD `60e6e66ce5`, `env_sha 9f208440`, **same
`.so ff25938d2c7d`**): two-flag base + `[1..8]`, no levers, KV 584,168.

| row (fixed binary, attach) | c1 ms | c8 ms | agg c8 t/s | prefill_4096 t/s | TTFT@4096 ms | TTFT@512 ms |
|---|---:|---:|---:|---:|---:|---:|
| control `iso-revert` | 21.484 | 56.642 | 141.238 | 1668.265 | 2455.246 | 491.314 |
| **final bundle `tp8final`** | **17.867** | **52.195** | **153.271** | **2004.677** | **2043.222** | **462.017** |
| **Δ** | **−3.617 (−16.8 %)** | **−4.447 (−7.9 %)** | **+12.03 (+8.5 %)** | **+336.4 (+20.2 %)** | **−412.02 (−16.8 %)** | **−29.3 (−6.0 %)** |

* **Attribution** (notes/37 rev 5.14, notes/33 §14, notes/99 §17–§22):
  prefill/TTFT deltas = **HC_PREFILL + QSA_PREFILL + FLA** (not out_proj/SMALL_M);
  decode deltas = GDN `out_proj` (c1 −3.48, c8 ≈−3.4) + `SMALL_M` (c8 ≈−1.05), with
  the prefill-only QSA/HC/FLA rules inert for decode by construction.
* **QSA consistency**: fixed control 1668.3 → 2004.7 t/s = −412.0 ms; additive
  HC −124 (A/B) + QSA −141…−149 (L1) + FLA −125 (A/B) = −390…−398 ms → measured is
  14–22 ms better than the sum, **no masking**; QSA's share stays **−141…−149 ms
  (5.7–6.1 % of the 2457.8 ms baseline / 5.8–6.1 % of the 2444 ms honest device
  time)**. The pre-fix-binary combined `hc-mmq` row (§6.1) was −427.2 ms / 2017.1
  t/s; the final binary is −412.0 ms / 2004.7 t/s — the ~15 ms difference is the
  fixed binary + HC M-gate (`M ≥ 2048`), with the QSA flag identical in both rows.
* **Numerics**: batch-8 gate **GREEN** on the fixed binary (`logs/tp8final/numerics_gate-final.json`,
  `logs/reval2/numerics-final.json`): prompt_ppl 1.231880, b1 1.1195, b8
  **1.072–1.251** (coherent), 8/8 coherent texts. Post-matrix trace: c1 1,996
  kernels/step, c8 3,003 kernels/step (the reverted csrc arm added +216 at c8),
  c8 kernel block 26.24 ms / 270 GB/s (notes/99 §18, notes/37 rev 5.14).
* **Mission acceptance**: prefill_4096 **2004.7 t/s ≥ 1800** and TTFT@4096
  **2043.2 ms** on the shipped bundle; the QSA flag is part of the adopted
  FINAL_ENV (11-flag final config, `bench/quick_probe.py` defaults = `probe-final`).
  QSA alone would be ~1765–1775 t/s, so the prefill target is cleared by the
  combined HC+QSA+FLA bundle, not by QSA alone.

---

## 7. Closed lead — the remaining headroom is a denser multi-row kernel

The launch-config ceiling is **1.99×** (295.8 → ~143–149 ms; with `block_n=16` the
kernel still runs at 37 % issue efficiency and 1.62 TF = 6 % of the fp16 roof). The
remaining QSA headroom (up to ~100–190 ms of the prefill) is a **kernel-design
limit**, not a dispatch limit:

* **Reuse is fundamentally limited by the per-row top-k.** Each query row has its
  own selected 512 compressed groups (4-token blocks, scattered over 0–4095 at
  T=4096; rows 0–2046 dense causal, rows 2047–4095 50 % of groups). A program that
  serves one row loads a 64-token K/V tile for **3 Q heads** (1 KV head/rank) →
  2.9 FLOP/byte and AI-bound at ~0.8–1.6 TF. Neighbouring rows' selections are
  correlated (same compressed keys scored by different indexer q) but not identical.
* **A multi-row masked kernel is the way to get K/V reuse.** `BLOCK_M=16/32` query
  rows × 3 Q heads share one K/V tile (48/96 query-head rows per load; **16–32× less
  K/V traffic per FLOP**). Because at T=4096 only 50 % of groups are selected by the
  upper half and none of the lower half, iterating over all visible compressed groups
  with a per-(row, group) bitmask computes **8.39M pairs vs 6.30M = 1.33× more
  FLOPs** (25.8 GFLOP/rank/layer), but becomes a standard flash-attention tiling with
  a `BLOCK_M×BLOCK_N` tile: at a realistic 4–8 TF (vs 1.62 now) that is **3.2–6.5
  ms/layer = 39–78 ms/12 layers**, i.e. **+100–190 ms** further prefill headroom
  (−65…−85 % of the kernel). Requirements: the indexer's group selection exposed as
  a bitmask (or a dense per-row mask buffer built by a scatter kernel; `T×1024` bits
  = 512 KB at T=4096), a gfx906 fp16 flash-attention kernel with the 4-select mask,
  and unchanged sparse numerics. **Not attempted tonight** (new kernel + numerics +
  e2e; docs/lead agreement is to record it as the direction).
* **Other launch/tiling variants are measured negatives** (do not re-try): split-K
  (no gain, + merge), 1 warp at 32 cols (15.0 ms; 2 warps at 32 is the only other
  spill-free point, 15.1 ms), 4 warps (27.4–45.0 ms; 1 program/CU at 253–256 VGPR),
  `num_stages=2/3` (spills from loop unrolling), `TRANSPOSE_PV` (no change at gs=3,
  worse at gs=6/12), `llvm_fn_attrs` without narrowing (1052 B spill), and
  `block_n=64` at any warp count.
* **Round 3 (2026-12-15 05:00–06:10) built and measured this multi-row kernel at the
  exact TP8 shape: it does not reach the 1.25× bar — best 1.02×; the direction is
  closed for Triton/gfx906.** Full table, numerics and the mechanism experiments are
  in §7.1.

### 7.1 Round 3 measurement — dense multi-row masked kernel (negative, not adopted)

**Design built** (`scratch/qsa_prefill_multirow.py`, ~330 lines + `scratch/qsa_multirow_compile.py`):
token order is dense, so K/V is the raw causal prefix, not a gather: a 64-token tile
divides `PAGE_SIZE=448` (64 | 448) so each tile is one page → one scalar
`block_table` lookup + one vector add for the whole `[256, BN]` K tile. Interface =
`mask[32, T]` int32 `[T,4096]` group bits; `indices[p, 4*i] // 4` (stride-4 reads,
512 per row) gives the selected complete groups, plus the open tail group;
`rows 0–2046` therefore get `mask == (t <= p)`. Rows are `ROWS ∈ {1,2,4,5,8,10,21}`
× 3 Q heads flattened to `M = next_pow2(3·ROWS)` (M=4/8/16/32/64; M=16/32/64 with
ROWS=5/10/21 give 6.7 %/6.7 %/1.6 % query padding); kernel mask =
`bit(row, t//4) & (t <= p)`; online softmax identical to the narrow kernel (fp16 PV,
fp32 acc, 64-token `scores *= D^-0.5·log2e`); `iterative-ilp`, `num_stages`, and
diagnostic variants measured below. All runs at the exact TP8 shape
(`q=[4096,3,256]`, 1 KV head, group_size=3, top_k 2048, compress 4, width 2051,
page 448, 3 GB K/V pool so K/V get 64-bit addresses), baseline arms re-measured in
every run: old kernel 23.2–24.0 ms/layer, narrow `bn16_w1_ilp` 11.92–11.95 ms/layer.

**L1 results** (ms/layer; `total` = mask build + attention; speedup = 11.92 / total):

| rows × 3 = M | BN | warps | variant | attn ms | total ms | × vs 11.92 |
|---|---|---:|---|---:|---:|---:|
| 10×3→32 | 32 | 4 | + ilp | **11.16** | **11.67** | **1.02×** |
| 10×3→32 | 32 | 4 | — | 11.53 | 11.78 | 1.01× |
| 5×3→16 | 64 | 4 | — | 12.10 | 12.39 | 0.96× |
| 5×3→16 | 16 | 4 | — | 12.22 | 12.38 | 0.96× |
| 21×3→64 | 16 | 4 | — / + ilp | 12.51 | 12.72 | 0.94× |
| 5×3→16 | 16 | 4 | + ilp | 12.52 | 12.63 | 0.94× |
| 10×3→32 | 16 | 2 | — | 12.76 | 13.00 | 0.92× |
| 1×3→4 | 16 | 1 | + ilp (dense single-row) | 13.32 | 13.56 | 0.88× |
| 5×3→16 | 32 | 4 | — | 13.76 | 14.02 | 0.85× |
| 2×3→8 | 16 | 2 | — | 14.17 | 14.43 | 0.83× |
| 1×3→4 | 16 | 1 | — (dense single-row) | 14.32 | 14.52 | 0.82× |
| 10×3→32 | 16 | 4 | — | 14.29 | 14.55 | 0.82× |
| 5×3→16 | 16 | 2 | — | 15.65 | 15.88 | 0.75× |
| 10×3→32 | 16 | 4 | + ilp | 15.93 | 16.15 | 0.74× |
| 8×3→32 | 16 | 4 | — | 16.70 | 16.91 | 0.71× |
| 10×3→32 | 64 | 4 | — | 18.12 | 18.34 | 0.65× |
| 4×3→16 | 16 | 2 | — | 18.88 | 19.01 | 0.63× |
| 10×3→32 | 64 | 8 | — | 20.18 | 20.35 | 0.59× |
| 10×3→32 | 32 | 8 | — | 20.19 | 20.35 | 0.59× |
| 21×3→64 | 64 | 8 | — | 20.38 | 20.61 | 0.58× |
| 2×3→8 | 64 | 2 | — | 20.17 | 20.49 | 0.58× |
| 5×3→16 | 32 | 8 | — | 20.68 | 20.91 | 0.57× |
| 2×3→8 | 32 | 2 | — | 21.08 | 21.33 | 0.56× |
| 2×3→8 | 16 | 1 | — | 22.42 | 22.90 | 0.52× |
| 5×3→16 | 16 | 8 | — | 31.76 | 31.97 | 0.37× |

Also measured negative: `num_stages=2/3` (5,16,4: 12.79/13.16 ms attn; 10,32,4:
18.76/16.79; 5,32,4 s2 21.53; 10,16,4 s2 19.09). Mask build alone: **0.23–0.27
ms/layer** (3.3 ms/12 layers), `[32,4096]` int32 = 512 KB transient; popcount check
`bad=0`, total bits 1,575,424 = expected.

**Numerics: all arms within the note-49 bound — not a correctness risk.**
BN=16 arms (5,16,4 / 10,16,4 / 21,16,4 / 1,16,1 / 2,16,2 / 8,16,4) are **bit-identical
to the narrow kernel** (max abs vs narrow **0.00e+00**; the bitmask dense scan visits
the selected tokens in the same order and groups them in the same 16-token tiles as
the sparse kernel) and max abs 2.44e-4 vs the old kernel, fp32-ref 3.77e-4. BN=32
arms: max abs 1.22e-4 vs old, 2.44e-4 vs narrow, fp32-ref 3.77e-4. BN=64:
6.10e-5 vs old. This also validates the bitmask semantics end-to-end.

**Why it loses — measured, not the 1.33× FLOP overhead alone:**
* **Instruction count vs issue efficiency.** Per M-token (query row × token, heads
  flattened): narrow 1117/4 = **279** wave-instr; (5,16,4) 2080/16 = **130**
  (2.15× fewer) and (10,32,4) 7868/32 = **246**. But per-tile CU cost: narrow
  3120 CU-cycles for 1117 wave-instr = 2.79 cycles/wave-instr (**36 % issue**);
  (5,16,4) 11,900 CU-cycles for 2080 = 5.72 cycles/wave-instr (**17 % issue**).
  CU-cycles per M-token: narrow **48.8**, multirow **46.5** — identical. The 2.2×
  instruction saving is exactly cancelled by 2× worse issue.
* **Mechanism: the gfx906 FMA-dot layout.** In a 4-warp program, `tl.dot` holds the
  A operand (q) replicated per lane (~128 VGPR/lane for 1 output/lane) → 235–256
  VGPR → **1 program/CU at 4 warps** (no phase diversity), and the 4 warps run in
  lockstep through **7 `s_barrier` + 14 `s_waitcnt lgkmcnt(0)` per tile** (QK B
  staging via LDS, P→dot-operand conversion via LDS for PV, softmax reductions),
  plus a 128-deep serial `v_dot2` chain for QK (1 output/lane). The narrow kernel is
  1 warp/program, **0 barriers**, 239 VGPR → **4 independent programs/CU**, so the
  easy address/gather instructions fill the dot/softmax latency of other programs.
* **DIAG experiments rule out memory, the mask word, the block-table load and the
  gather:** DIAG=1 (K/V always page 0, i.e. L2-hot, no `block_table` load) and DIAG=2
  (+ constant mask word, no mask load) on (5,16,4): 12.07 / 12.08 ms vs 12.18 ms
  normal — no change (on 10,16,4: 14.02 vs 14.29; on single-row dense: 13.29 vs
  13.32). Single-row **dense** (1,16,1, 1 warp, 697 instr/tile, 0 barriers) = 13.3 ms
  while narrow (1117 instr/tile) = 11.92 ms: removing **420 instructions/tile** of
  gather/address math saves only ~500 cycles/tile, so the per-tile critical path
  (~2580 cycles: QK chain + PV + softmax reductions) is the floor, not address math.
  Single-row dense also does 1.33× more tiles (526k vs 395k), hence 0.88×.
* **The 1.33× FLOP overhead is inherent to the dense scan** (rows 2047–4095 select
  50 % of groups; a 16-token = 4-group tile is selected by at least one of 5 rows
  with probability 1−0.5²⁰ ≈ 1, so per-tile skipping cannot recover it; avoiding it
  means a per-row list = the narrow kernel). To clear 1.25× (≤9.54 ms) the dense
  kernel needs ≥30 % issue efficiency at ~220M wave-instr — measured 17 % — i.e. it
  would have to beat the narrow kernel's issue efficiency while doing 1.33× the
  FLOPs, and Triton's FMA-dot lowering exposes no lever over the operand layouts or
  the barrier/LDS staging. A **hand-written HIP/asm flash-attention kernel** that
  streams q and K/V through warp-private LDS (or otherwise avoids the cross-warp
  barriers) is the only remaining route: at 4–8 TF on the dense 25.8 GFLOP that is
  3.2–6.5 ms/layer = 39–78 ms/12 layers, still the +100–190 ms headroom on the base.
* **Verdict:** closed as a measured negative; **no engine flag added, no e2e boot,
  tree untouched**. The report stands at `fb8b75fff2` with `tp8repack` canonical;
  the QSA prefill lever remains the adopted narrow tile (11.92 ms/layer, §5–§6).

---

## 8. Artifacts and provenance

* **Probe lane**: `infra/gpu_alloc.sh acquire 1 prefill-attn` → dev 1 01:51:19–01:52:31
  (run 1) and dev 0 01:54:53–01:55:1x / 01:56:07–01:56:1x (ilp sub-sweeps); released
  after each, `rocm-smi` 0 %, no engine overlap. `mtp-retry` then held all 8 GPUs
  (01:57–).
* **P4 trace**: `/tmp/pd/P4_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1797268061719909580.pt.trace.json.gz`
  (`_qsa_sparse_paged_gqa_splitk_kernel`: 12 calls, 24.37–24.96 ms, grid (4096,1,1),
  block (128)); notes/35 §6, notes/33 §9.
* **Triton-cache artifact**: `~/.triton/cache/JSY5UNO…` / `QDOV6LWT…` (num_warps=2,
  shared=32768, TOPK=2051, PAGE_SIZE=448, PAGE_TABLE_WIDTH=586, GROUP_SIZE=3;
  compiled 22:10 Dec 14; reused by the 01:02–01:09 P4 boot — no new splitk entry).
  Constants cross-checked against `scratch/qsa_prefill_compile.py` (which reproduces
  its VGPR/spill/loop stats exactly after the engine-matching pointer specialization).
* **Scripts**: `scratch/qsa_prefill_compile.py` (CPU-only compile/analysis),
  `scratch/qsa_prefill_l1.py` (L1 + dispatch check; run via
  `python -u -c "import sys; sys.path.insert(0,'scratch'); import qsa_prefill_l1 as P; sys.exit(P.main())" --dev N`
  — a `-u` script file run in this bare container segfaults in `torch._dynamo`'s
  `import torchvision → triton` chain, while `-c` / `import vllm` first does not;
  `qsa_prefill_l1.py` first imports vllm before any CUDA tensor), `scratch/qsa_diag.py`.
  **Round 3**: `scratch/qsa_prefill_multirow.py` (bitmask build + dense multi-row
  kernel + probe; same `-c` invocation; `--configs "rows,bn,warps,stages,diag,ilp"`
  with `--dev N`), `scratch/qsa_multirow_compile.py` (CPU-only compile + VGPR/spill/
  loop analysis; same `_BigStorage`/fake-driver specialization).
* **Data**: `results/kernel/qsa/prefill-compile-20261215.json`,
  `prefill-l1-20261215-0151.csv` (+ log), `prefill-l1-20261215-0154-2.csv` (+ log),
  `prefill-l1-20261215-0156-3.csv` (+ log),
  `prefill-dispatch-20261215-0215.csv` (+ log); e2e rows in `results/scoreboard.csv`
  (`kfusion-gdn`, `hc-mmq` → final `iso-revert`, `tp8final`) and
  `logs/ab/server-hc-mmq-8100.log*`, `logs/ab/server-tp8final-8100.log*`,
  `logs/tp8final/`, `logs/reval2/numerics-final.json`.
  **Round 3** (all in `results/kernel/qsa/`): `prefill-multirow-20261215-0514.csv`
  (+log; rows 5/10/21 × BN 32/64 × w4/8), `-0520` (BN=16 sweep),
  `prefill-multirow-diag-20261215-0525.csv` (+log; DIAG + 2-warp),
  `prefill-multirow-20261215-0527.csv` (+log; rows 2/4/8),
  `prefill-multirow-ilp-20261215-0531.csv` (+log; single-row dense + ilp),
  `prefill-multirow-compile-c1/c4/c8/c10.json` (CPU-only compile stats),
  `prefill-multirow-bm5_bn16_w4.amdgcn` (loop: 7 `s_barrier`, 14 `lgkmcnt(0)`,
  41 `ds_read_b128`, 256 `v_dot2`), `prefill-multirow-bm10_bn32_w4.amdgcn`.
  Round-3 probe lane: 1 GPU (dev 0/1), 5 runs 05:14–05:31+08, each ~40–90 s;
  `infra/gpu_alloc.sh acquire 1 prefill-attn-r3 10` → release → `rocm-smi` 0 %;
  board free (no engine containers); no engine boot, no tree edits (scratch only).
* **Code**: commit **`9cad80af02`** on `gfx906-opt` (parent `319ea3b612`): 4 files —
  `vllm/models/qwen4_exp/amd/ops/qsa.py` (`_qsa_prefill_narrow_tile` + env-gated
  branch + ilp; also `not is_int8 and not is_int4` so only fp16 caches take it),
  `tests/gfx906/test_qsa_prefill_narrow_dispatch.py` (new, 10 CPU-only tests pass),
  `.gitignore` (+1 allowlist line), `docs/gfx906-notes/49_prefill_attn.md`
  (+ workspace `notes/49`). `git diff a154805d8d..9cad80af02 -- csrc` empty → the
  QSA change needs **no rebuild** (the `.so` stayed `b4fe2226cb37` through the
  `hc-mmq` boot); the later fixed binary `ff25938d2c7d` (engine `d8c175c0f0`) comes
  from the batch-8 csrc revert, unrelated to QSA. Default OFF
  (`VLLM_GFX906_QSA_PREFILL_NARROW=1` enables; it is in the adopted FINAL_ENV).
  Follow-up docs-only commits add the §5 dispatch check, §6.1 e2e and §6.2 final
  bundle row (`docs/gfx906-notes/49` only): `bb56248d27`, `e49d5de655`,
  `bca89f2361`.
* **Correction broadcast**: `roofline-model` (notes/37 rev 5.3 → 5.6/5.7 with the
  measured combined row), `moerepack` (notes/33 §9.2/§9.3), `profile-decode`
  (notes/35 §10), lead; notes/37's "QSA headroom up to 2×" now reads "1.99×
  launch-config ceiling, ~1.99× achieved on the kernel; QSA-alone e2e not separately
  booted; combined-boot prefill −427 ms with additive attribution".
* **Commits**: `9cad80af02` (code+test+gitignore+note, parent `319ea3b612`),
  `bb56248d27` + `e49d5de655` (docs-only: note 49 §5 dispatch check + §6.1 e2e),
  `bca89f2361` + `5914530fad` (docs-only: §6.2 `tp8final` final bundle row) and the
  round-3 docs-only commit that adds §7.1 (measured multi-row negative; docs only —
  no engine flag, `git diff` touches `docs/gfx906-notes/49` only) on `gfx906-opt`.
  QSA flag in FINAL_ENV: `VLLM_GFX906_QSA_PREFILL_NARROW=1`; the round-3 multi-row
  kernel was **not** added to the engine.

### 8.1 Round-6 T2 — full/tail fp16 prefill kernel (wired into the treatment boot)

Round 6 (07:53–08:16, L1 only) rewrote the *single-row narrow* kernel rather
than the multi-row scan: **`_qsa_ft_prefill_kernel`** in
`vllm/models/qwen4_exp/amd/ops/qsa.py`, env **`VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`**
(default `"0"`; unset ⇒ the previous launch is executed unchanged), Python-only
(no rebuild; `.so` untouched), gate: prefill-only fp16, `group_size ∈ {3,6}`,
`rows > 512`, `splits == 1`, `kv_heads == 1`, `page_size % 16 == 0`, `v_cache`
the `+HEAD_DIM` same-row view of `k_cache`, `query_positions` present.
L1 at the exact TP8 4096 shape, same-process alternating A/B ×6 against the
engine's own narrow tile (`bn16_w1_ilp`, re-measured each run 11.87–11.96):
**10.03–10.10 ms/layer → 1.18–1.19×, Δ −1.85 ms/layer (range −1.79…−1.88),
−22.2 ms/12L (−21.5…−22.5)**; candidate CV 0.15–0.34 % (engine CV 0.10–0.43 %
r1–5; r0 is a 12.8 ms warm-up outlier). Five stacked steps, each measured:
unmasked fp16 K/V loads (11.68 ms, **bitwise identical**) → unmasked
block-table gather (10.74 ms, **bitwise identical**; the masked gathers were
16 per-token `s_and_saveexec`/`s_cbranch_execz` blocks) → full/tail loop split
(10.33; full tiles carry no validity masks/wheres; one masked tail tile) →
shared int64 K/V token base (10.22) → dead page clamps dropped in the full loop
(10.05). Loop 1117 → **735 static instructions**; **239 VGPR, 0 spills, 1 warp,
shared 10240 B → 4 programs/CU** (engine 239 VGPR, 8192 B, 4 programs/CU).
Numerics: full/tail variant **max abs 3.05e-5, mean 2.0e-9** vs the engine
output (not bitwise — fp32 QK-reduction grouping; ~8× inside the 2.4e-4
narrow-vs-old bound); steps 1–2 bitwise identical. The remaining limiter is the
critical path (128-deep QK `v_dot2` chain at 1 output/lane → online softmax →
PV): issue efficiency fell 36 % → 28 % while instructions fell 34 % → time only
16 %; measured negatives: K-split QK 11.53 ms, 2-tile unroll 16.93 (spills),
TRANSPOSE_PV neutral, dense/sparse split 10.44, precomputed int32 offsets 18.76
(layout breaks), page|offset precompute 10.12 incl. 0.10–0.15 ms helper (wash),
int32 offsets 10.39; BN=32/64, 2 warps, `num_stages=2/3` all spill. **1.25×+
would need ≤128 VGPR (8 programs/CU) or a hand-written HIP/asm kernel with
warp-private operand staging.** e2e acceptance was pre-registered in the
treatment boot (`FINAL` 19-var `tp8gdn` env + `VLLM_GFX906_MOE_W2_LOOP=16` +
`VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`; treatment S2 ≤ control S2 − 55 ms adopts
both; projection T3 −56.6 + T2 −22.2 = −78.8 ms → S2 ≈ 1817 ms). Artifacts:
`scratch/k6_qsa/{result.md, integration.md, summary.csv, l1_round1..9.csv,
probe_round1..9.log, probe.py, compile_rw.py, qsa_ft_prefill_kernel.py,
qsa_ft_shared2.py, ...}`; round-6 verdict recorded in notes/99 §19.2.

### 8.2 Round-6 e2e — treatment boots `tp8k6` / `tp8k6f` (T2 + T3), c8 attribution and the JIT caveat

Round 6 ended with two boot rounds: **A** on `.so a721d9e7` (T3's w2 loop ungated,
T2 on `f5582a8af1`), then T3's `428a312ace` ("gate w2 expert-loop to prefill
M>=128 — restore c8 decode") + rebuild to `.so 45e121a9` (08:47), and **B** on
that binary (control + treatment re-boot). T2's commit `f5582a8af1` is unchanged
in both; the QSA flag is prefill-only in both.

**Round A** (control `tp8k6off`: tree `807ee3a83a` = pre-T2 `qsa.py`, 19-var
`tp8gdn` env; treatment `tp8k6`: tree `f5582a8af1`, 21-var = 19-var +
`VLLM_GFX906_MOE_W2_LOOP=16` + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`; same `.so
a721d9e7`; pre-registered rule: treatment S2 ≤ control S2 − 55 ms → adopt both):
* Gate on `tp8k6` (08:35:00): **GREEN**; **prompt_ppl 1.2318803027669676 =
  control to the last digit**; batch1 [1.1195, 1.1195] identical; first-div
  [4×8, 22, 22, 27, 27, 29, 29, 40, 40] healthy; coherence 8/8; batch8 ppl
  [1.179, 1.103, 1.113, 1.088, 1.224, 1.153, 1.14, 1.273] healthy (median 1.1465
  vs 1.1646 control; **set is stochastic — see the batch-8 PPL correction
  below**). QSA's 3.05e-5 kernel delta is invisible at PPL level.
* S2: control [1894.8, 1895.6] = 1895.2 → treatment [1810.2, 1812.5] =
  **1811.35 ms** → **ΔS2 = −83.85 ms (−4.43 %)**; P1: 66,005.15 → 63,187.9 ms
  (−4.27 %). ≤ −55 → adopt both. Additive expectation T3 −56.6 + T2 −22.2 =
  −78.8 → measured 5 ms better; T2's −22.2 ms L1 fully transferred.
* Warm re-attach `tp8k6` (08:39:51): prefill_4096 **2267.8 t/s / TTFT@4096
  1806.1 ms** (control 2162.1 / 1894.4); c1 17.967 vs 17.991 (noise);
  **c8 53.643 vs 51.559 (+2.08 ms, persisted on re-attach)** — **not QSA**
  (fulltail requires rows > 512; c8 rows = 8 → old path; batch1 identical):
  T3's ungated w2 loop at c8.

**Round B** (`428a312ace` w2 gated to prefill M ≥ 128, rebuilt `.so 45e121a9`,
tree clean; control `tp8k6fo` = 19-var, treatment `tp8k6f` = 21-var; both on
`428a312ace`):
* Control `tp8k6fo`: c1 17.971, c8 **51.580** (restored to the pre-w2 51.56),
  prefill_4096 2158.765 (warm), TTFT@4096 1897.382, TTFT@512 438.809,
  S2 [1897.1, 1892.9] = 1895.0, P1 66,035.5. Gate GREEN; prompt_ppl 1.2318803.
* Treatment `tp8k6f`: gate (09:03:50) **GREEN**; prompt_ppl
  **1.2318803027669676 identical to control**; batch1 [1.1195, 1.1195]
  identical; batch8 ppl [1.077, 1.188, 1.052, 1.11, 1.059, 1.064, 1.054, 1.181]
  healthy; first-div [4×10, 22×4, 29, 29] healthy; coherence 8/8.
  Warm attach (09:04:49): **c1 17.942, c8 51.670, prefill_4096 2260.634 t/s,
  TTFT@4096 1811.881 ms, TTFT@512 433.31 ms**; S2 [1813.4, 1813.1] =
  **1813.25 ms**; P1 **63,230.2 ms**.
* **Treatment − control (same binary `45e121a9`, same tree `428a312ace`)**: c1
  **−0.03 ms**; c8 **+0.09 ms** (noise; restored → c8 regression gone); prefill_4096
  **+101.9 t/s (+4.72 %)**, TTFT@4096 **−85.5 ms (−4.51 %)**, TTFT@512
  **−5.5 ms (−1.25 %)**; **ΔS2 = −81.75 ms (−4.31 %)**; P1 −2805 ms (−4.25 %).
  vs `tp8gdn`: c1 −0.09 %, c8 +0.27 % (inside the 50.8–53.0 band), prefill
  +4.67 %, S2 −4.34 %, P1 −4.21 % → **ACCEPTANCE PASS** (S2 1813.3 ≤ 1880 and
  prefill 2260.6 ≥ 2200).
* **T2 e2e share**: with T3 nominal −56.6 ms, combined −81.8…−83.9 ms → T2's
  implied e2e share ≈ **−25…−27 ms** (L1 −22.2 ms; ≥100 % transfer incl.
  3–5 ms interaction/warm effect). QSA numerics: prompt PPL bit-identical to
  control in both rounds; c1/c8/TTFT@512 changes attributable to T3's w2 gate,
  not QSA (QSA inert at rows ≤ 512).
* **Batch-8 PPL correction (round 7)**: the batch-8 gate's decode-PPL *set* is
  **stochastic across runs**, so the round-6 "batch-8 set shift = QSA fulltail
  3.05e-5" attribution is **withdrawn**. Evidence: same 21-var env
  (`VLLM_GFX906_MOE_W2_LOOP=16` + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`), same
  greedy prompt, round-7 treatment `tp8k7fo` batch8 set [1.222, 1.099, 1.062,
  1.071, 1.222, 1.181, 1.103, 1.179] differs from round-6 `tp8k6f`
  [1.077, 1.188, 1.052, 1.11, 1.059, 1.064, 1.054, 1.181], while the
  **deterministic** gate checks are identical in every arm:
  **prompt_ppl 1.2318803027669676** and **batch1 [1.119467, 1.119467]** (both
  are 512-row teacher-forced prefill → narrow path in both control and
  treatment). The QSA fulltail's numeric delta therefore rests on the
  kernel-level **max abs 3.05e-5 vs the narrow tile** (mean 2e-9) plus the
  healthy gate bands — not on any batch-8 set difference. Any earlier text that
  read the batch-8 set shift as a QSA signature is superseded by this note.
* **JIT-pollution caveat (first attach of a fresh process)**: the first
  >512-row prefill in a process pays a one-time Triton compile of
  `_qsa_ft_prefill_kernel` (~757 ms). The gate's teacher-forced prompts are
  512/384 tokens → rows ≤ 512 → narrow path, so the gate does **not** warm the
  fulltail kernel; the first attach's 4096-token prefill cell (`tp8k6` 00:36:01:
  prefill_4096 **1544.7 t/s / TTFT@4096 2651.66 ms** = 1894.4 + 757) is
  JIT-polluted and is **not** a regression. Clean prefill numbers: warm re-attach
  00:39:51 (2267.8 t/s / 1806.1 ms), and the harness now runs a `warmup_4096`
  (4096-token prefill, max_tokens=1) before the attach probe so the
  `prefill_4096` cell is steady: new-binary `tp8k6f` attach 2260.6 t/s /
  1811.9 ms, S2 1813.25 ms, P1 63,230.2 ms. Future rounds: keep that warm-up (or
  use S2/warm attach as the prefill cell) and tag first attach rows with a
  `jit` note.

## 9. Round-7 T-C — hand-written HIP for the QSA sparse prefill (scoping + microbench)

Round 7 (T-C, 09:50–10:30) asked what a hand-written HIP kernel for the QSA
sparse prefill could buy and what the minimal design that beats the Triton
`_qsa_ft_prefill_kernel` (10.03–10.10 ms/layer = T2 fulltail) looks like.
**Scoping + one standalone microbench only — no csrc edit, no rebuild, no
boot, no shared-tree change.** Artifacts: `scratch/k7_qsa_hip/{design.md,
result.md, scoping.md, microbench/, logs/}`.

**The op** (one layer, TP8 4096 prefill): 4096 rows × 3 q heads (M=4 pad) × 16
tokens × 256 dims over **≈396 k tiles/layer** (dense rows ≈132 k, sparse rows
≈264 k); useful QK+PV = 19.5 GFLOP/layer/rank (Triton dots 26.0 GFLOP with the
M=4 pad); 16 KB K+V per tile → 3.1 FLOP/B, 6.3 GB/layer, K/V working set
4.2 MB vs the 4 MB L2. QSA family at T=4096: **sparse attention 121 ms/12L**
(T2 fulltail; 296 ms on the old block_n=64 trace basis) + indexer ≈17 ms/12L +
cache/prepare few ms → **only the attention kernel is worth a HIP kernel**;
more Triton tuning (critical-path wall), the indexer, or splitk/multi-row
(round-3 closure 1.02×) are not.

**H1 prototype (tested, negative)** — 1 warp (64 lanes) per row, one standalone
kernel (`microbench/qsa_micro.cu`, `hipcc -O3 --offload-arch=gfx906`):
(head,token)-per-lane full-256-dim QK dots, 16-lane `shfl_xor` online softmax,
fp16 p in a 48-half LDS scratch, dims-per-lane PV with token-pair `v_dot2`
(`byte_perm` pairs). In-process A/B on the engine's own kernel, alternated ×6,
one clean sample 10:15:05–10:15:15 on dev 0: **full 4096 rows 13.231 ms vs
Triton 10.073 ms = 0.76×**; 512 sparse rows 2.037 vs 2.346 ms = **1.15×**;
64 sparse rows 1.035 vs 0.580 ms = 0.56× (latency). **H1 numerics bug:** HIP
vs Triton max abs 8.03e-2 (Triton vs fp32 ref 4.66e-5) → H1 is **unvalidated**
and must not be wired. ISA audit explains the loss: 61 VGPR / 0 spill / 96 B
LDS, **224 `v_dot2`** (vs Triton 256 — the no-pad win is real), but **80 global
loads/lane/tile** (32 q + 32 k + 16 v) vs Triton's 16, 99 `s_waitcnt`, 30
`ds_bpermute` → **866 instr/tile vs 735**, ~11 % issue, L1/L2-latency-bound
(each lane streams a full 512 B q head and 512 B k row).

**H2 design (recommended, untested — the actual go/no-go target)** — 1 warp per
row, **8 lanes/token, 8 tokens in parallel, 2 rounds**: q resident in VGPRs
(3 × 32 halves = 48 VGPR), K row read 4×`ld128`/lane, V 16×`ld64`/lane →
**24 global loads/tile**; QK 96 `v_dot2` + 36 shfl+add (3-step × 8-lane
reductions), softmax 6 `exp2`/lane with 3-step cross-group reduce, fp16 p to
LDS; PV unchanged token-pair `v_dot2` (96). Budget **~370–400 instr/tile,
~100 VGPR, 0 spill, ~96 B LDS → 8–10 warps/CU**, 150–160 M wave-instr/layer:
**3.7–6.3 ms/layer at 35–50 % issue**; memory floor 16 KB/tile = 6.3 GB/layer
→ **~4 ms if K/V stays in L2**, ~12 ms if it misses to HBM. Expected
**4–6 ms/layer (1.7–2.5× vs 10.05; −48…−72 ms/12L)**; planning band
**4–8 ms/layer**; target ≤7–8 ms/layer (1.25–1.4×) plausible. Variants H2a
(16 lanes/token, q 24 VGPR, ≈470 instr) / H2b (above) / H2c (q in LDS,
2-warp blocks) are in `design.md` §3.

**Verdict: conditional GO** — fund a **round-8 1.5–2 h standalone H2 prototype**
(same harness); **kill > 8.0 ms/layer** (validated numerics ≤ ~1e-3 vs the
engine op), **≤ 6.0 ms → wire** (csrc kernel + `VLLM_GFX906_QSA_PREFILL_HIP`
gate wired like fulltail (fp16, rows>512, splits==1, gs∈{3,6}, default OFF) +
rebuild + boot ≈ +2.5–3 h → **~4–5 h total**); 6–8 ms → judge against the next
prefill item. **Do not wire H1.** Risks: L2 residency (HBM floor ~12 ms),
shuffle/exp2/address overhead pushing instr > 500 → 6–8 ms, numerics (fp16 p +
fp32 acc + dot2 order, expected max abs ~1e-4), integration gate. **Harness
note:** a container restricted to `--gpus 0,1` makes the `triton._C` import
flaky (segfault through `transformers→torchvision→torch._dynamo`); use
`--gpus all --dev 0` (the k6-probe pattern) for in-process Triton probes. Run
validity: the 10:07–10:12 attempts died at Python import **before any kernel
launched** (0 GPU work, no discarded samples); the only measured sample is
10:15:05–10:15:15 on dev 0; leases `qsa-r7`/`qsa-r7e` were released at
10:12:59/10:16:39 with rocm 0 % on 0,1 and no overlap with port-moe's
10:09:30–10:10:03 op A/B.

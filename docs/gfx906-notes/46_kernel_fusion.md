# 46 — KERNEL-FUSION: launch count, waves per launch, and what grouping small Q8_0 shards is worth

Owner: `kernel-fusion` (delegated by `lead`). Phase: **L1 measured on one leased MI50** (PROBE lane,
`kernel-fusion-occ`, GPU1, 23:56–23:58) + static launch inventory from the current tree; **no engine
boot was taken** (the engine chain was queued; see §7). Tree: `gfx906-vllm` @ `gfx906-opt`; notes
commit docs-only. Lever: **④ of [`37_roofline_ledger.md`](37_roofline_ledger.md) §7** (kernel-count
reduction), re-framed by lead 23:47 and by [`43_wide_gemv.md`](43_wide_gemv.md) §9: price candidates
by **waves added / GB/s recovered**, not by `launches × 5.9 µs`.

Status: **complete and adopted.** L1 decision tables measured; implementation (GDN in-proj 4→1
grouped + `row>=128` multivec guard) built into `_C.abi3.so` `b4fe2226cb37…` (engine `a154805d8d`),
correctness-gated PASS 9/9, e2e A/B measured, and **adopted by lead into the shipped config**
(`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`; reference row `kfusion-gdn` 21.433 / 55.580 ms / 143.94 t/s).
**STATUS — FINAL (04:30, build#3 `ff25938d2c7d…`, engine `d8c175c0f0` + Python `95bee55420`).** The
build#2 batch-8 corruption was traced to this note's csrc dispatch arm (shared grouped/sharded MMVQ
dispatch, matrix-major output into vec-major callers, rows 5–8, env-independent; §8); the Python split
fix alone did not cure it, so **`d8c175c0f0` reverts the csrc arm and the `row>=128` guard**, rebuilt
`_C.abi3.so` `ff25938d2c7d2b38…` (`scratch/build_manifest_d8c175c0f0.txt`,
`logs/kfusion_rebuild_d8c175c0f0.log`). Fixed-base outcome (§9): **c1 win retained — 21.97 → 21.48 ms
(−0.49) on the two-flag control `iso-revert`; c8 grouped/guard gains withdrawn (c8 56.74–56.87 →
56.64–56.66 ≈ 0)**. FINAL bundle `tp8final` (fixed base + 11-flag FINAL_ENV): **c1 17.867 / c8 52.195 /
agg 153.27 / prefill 2004.7 / TTFT 462.0, batch-8 numerics gate GREEN** — ④ contributes the c1
−0.49 ms only; the other c8 gains are HC/out_proj/small-M/MoE/AR levers. The build#2 c8 rows in §7 are
**VOID**; the QSA candidate stays retracted (§0 item 7). Artifacts:
`results/kernel/kfusion-occ/occ.log` (waves/occupancy/plans), `results/kernel/kfusion-2345/l1_m1.{csv,log}`
(M=1 shipped-kernel map).

---

## 0. TL;DR — what the decision is

1. **Only one same-activation dense Q8 group exists in the current decode graph: the four GDN
   in-projections** (`in_proj_qkv` 1280×2560, `in_proj_z` 768×2560, `in_proj_b` 6×2560,
   `in_proj_a` 6×2560; all read the same `block_input`, all K=2560). Everything else is already one
   launch per layer (`qkv_proj` 2048 rows is one merged qweight; shared-expert `gate_up` 1280 rows is
   one merged qweight; `out_proj`/`o_proj`/`down_proj` are singletons).
2. **Measured (HIP-graph marginal cost, 5.6 MB HBM-cold working set, 36 layers → per step):**
   * M=1: 4 separate launches **24.71 µs/layer → 10.48 µs/layer grouped = −0.51 ms/step** (c1).
   * M=8: 4 separate multivec launches **88.20 µs/layer → 34.52 µs/layer with a grouped-multivec
     geometry = −1.93 ms/step** (c8). With the *existing* grouped-same-type kernel (which re-streams
     8× at M=8, 62.92 µs/layer) it is still **−0.91 ms/step**.
   * Waves: M=1 `640/384/3/3` blocks (0.67/0.40/0/0 waves of 960) → one `1030`-block launch (1.07 w);
     M=8 `1280/768/6/6` blocks (0.76/0.46/0/0 of 1680) → one `2060`-block launch (1.23 w). Effective
     bandwidth 403→449 GB/s (M=1) and 122→151 GB/s (M=8), **plus** removal of two launch-floor
     kernels whose measured in-graph cost is 3.74 µs (M=1) / 9.50 µs (M=8) for 16 KB of weights.
3. **The 6-row `b`/`a` multivec launches are a bug-shaped cost**: at M=5..8 the multivec arm launches
   `grid=N=6` blocks at 9.50 µs each, where the generic 8×-re-stream arm launches `grid=(3,8)=24`
   blocks at **3.66 µs**. A `row >= 128` guard on the multivec arm is **−0.42 ms/step at c8** for
   ~2 csrc lines (subsumed by the GDN group, which folds b/a into the 2060-row launch).
4. **MoE 144→96 is not worth a build**: waves are already large (w13 `960` blocks = 1920 of 2400
   wavefronts at c1; w2 `12800` blocks at c1), so consolidation raises no waves and saves only 48
   graph nodes ≈ 0.06–0.18 ms. **Drop** (expert de-dup stays dropped per `wide-gemv`'s 0.41 ms).
5. **The "~2000 launches × 5.9 µs" ledger line is stale.** The current-tree static inventory is
   **≈1.2–1.5 k launches at c1 / ≈1.5–1.8 k at c8** (§1), and the smallest real GEMV node measures
   **3.74 µs in-graph**, not the 1.26 µs `fill_` node floor. So the 11.85 ms c1 residual is mostly
   *small-kernel execution/latency* (HC 176–359 GB/s, small dense shards 84–158 GB/s at c8), not
   dispatch. That is consistent with the lead's re-framing: **grouping pays only where it raises
   waves / removes latency-floor launches — here it is the GDN group and the 6-row bug.**
6. **Lever ④ is real but bounded: L1 predicted ≈−0.5 ms c1 / ≈−1.9 ms c8; measured e2e (bundle of
   the default-on `row>=128` guard + the GDN grouped path, old-binary shipped → new-binary adopted
   base, two rows): c1 −0.53…−0.59 ms, c8 −1.06…−1.29 ms, agg +2.8…+3.1 t/s, prefill unchanged
   (§7).** The guard only acts at c8 (L1 −0.42 ms), so the grouped path alone is
   **c1 −0.53…−0.59 ms** (clean isolation; L1 −0.51) and **c8 ≈ −0.64…−0.87 ms** (L1 −1.7…−1.9;
   the 6-row `b`/`a` launches it removes partly overlap other work in the real step). That is
   ≈ −0.55 ms on the 21.99 ms c1 step (≈ 5 % of the 11.85 ms c1 residual) and ≈ −1.2 ms at c8;
   **HC ② (5–6 ms) + AR ③ (6.5 ms) remain the larger terms** — this note must not be read as
   "④ closes the c1 gap". It does **not** deliver `step_c1 22.0→20` or `step_c8 57→<52` alone.
   **Final outcome (04:30, §8–§9):** the **c1 win is retained** — on the fixed base two-flag control
   `iso-revert` c1 = **21.484 ms** vs build#1 21.972–22.020 (**−0.49 ms**, matches L1 −0.51; grouped
   GDN in-proj at M=1 via the pre-existing generic grouped kernel). The **c8 grouped gain and the
   `row>=128` guard are withdrawn**: the csrc arm that carried them corrupted batch-8 decode
   (env-independent; §8) and was reverted in `d8c175c0f0`; fixed-base c8 = 56.64–56.66 ≈ build#1
   (56.74–56.87). FINAL bundle `tp8final` (fixed base, 11-flag FINAL_ENV): **17.867 / 52.195 /
   153.27 t/s / prefill 2004.7 / TTFT 462.0**, batch-8 gate GREEN; ④'s share of the final bundle is
   **c1 −0.49 ms, c8 0** (the remaining −4 ms c8 is HC/out_proj/small-M/MoE/AR). MoE 144→96 dropped;
   the QSA candidate stays retracted (§0 item 7).
7. **The QSA c8 "fused-path fallback" candidate is RETRACTED as framed** (correction from
   `profile-decode`, 00:15; verified against the tree). The native `run_qsa_decode` path is **not
   taken in the shipped config at any batch size**: (i) `qsa.py:769-770` requires
   `VLLM_GFX906_QSA_FUSED_PREPARE != "0"`, but the shipped env sets
   `VLLM_GFX906_QSA_FUSED_PREPARE=0` (`notes/29` §A; `logs/ab/server-b8wt2-8100.log.meta.txt` — the
   eager boot behind `notes/31` §9.5), and (ii) `qsa.py:886-898` additionally requires
   `not torch.cuda.is_current_stream_capturing()`, while the shipped decode is FULL-graph replay.
   The `notes/31` §9.5 `attn_done` delta (3.66 ms at c4 → 6.47 ms at c8) is therefore **4 extra
   token rows through the generic QSA chain, not a native-vs-fallback switch**; the ≤2.8 ms figure
   is not a fallback premium. `profile-decode`'s new c1/c4/c8 per-kernel table will show whether c8
   has any QSA kernel absent at c4/c1. A real "native fused decode" arm is a separate, larger
   change: `VLLM_GFX906_QSA_FUSED_PREPARE=1` at TP8 (the `=0` workaround is a TP4 shape assert,
   `notes/16` §4 — TP8 validity unproven → numeric/PPL gate first), guard relaxation `<=4`→`<=8`,
   and capture-safety for the recorded launch plan (or eager-only, which conflicts with the shipped
   FULL graph). Not a quick launch-count win; needs lead approval as its own phase.

---

## 1. Launch inventory and count — current tree, decode step

Counts are from the code paths that execute at **c1** (`[1]` graph) and **c8** (`[8]` graph, all 8
rows) on TP8. "one qweight" means the layer's shards are packed into a single contiguous `qweight`
by `_create_padded_weight_param` / `_cache_gguf_shards`, so `_get_full_mmvq_shard_weight` returns
the whole matrix and **one** MMVQ launch serves all shards (`gguf.py:1419-1447, 3055-3105,
3415-3460`).

| # | component | launches c1 | launches c8 | basis / note |
|---|---|---:|---:|---|
| 1 | **HC mixes** (3 kernels/mix × 96 mixes + final chain 6) | **294** | **582** | `42_hc_opt.md` §1: `96×3+1+5`; c8 chunked 2×4 rows → `2×288+1+5`. Owned by `hc-opt` |
| 2 | **TP all-reduce** (o_proj/ssm_out + MoE reduce, 2/layer) | **96** | **96** | `notes/30`, `37` §7③. Owned by `ar-fuse` |
| 3 | GDN in-proj: qkv 1280, z 768, b 6, a 6 (4 Q8 GEMV/layer × 36) | **144** | **144** | 4 separate modules; one qweight each. **the group candidate** |
| 4 | GDN out_proj 2560×768 (1 Q8 GEMV × 36) | 36 | 36 | single launch/layer |
| 5 | QSA qkv_proj 2048×2560 (q+gate 1536, k 256, v 256) | 12 | 12 | **already one merged qweight** → 1 launch (was counted as 3 in older notes) |
| 6 | QSA o_proj sigmoid-gate+quant + mmvq (2560×768) | 24 | 24 | `try_gguf_sigmoid_gated_out_proj_mmvq`: 1 quantize kernel + 1 mmvq |
| 7 | QSA indexer `index_qk_proj` 640×2560 **BF16** (replicated) | 12 | 12 | one merged qweight (512 q + 128 k), not Q8 |
| 8 | shared expert `gate_up` 1280×2560 (Q8) | 48 | 48 | **already one merged qweight** → 1 launch |
| 9 | shared expert `silu_and_mul` quantize + `down` 2560×640 (Q8) | 96 | 96 | fused act+down path: 1 quantize + 1 mmvq |
| 10 | shared-expert gate F32 1×2560 + router F32 512×2560 | 96 | 96 | 2 F32 GEMVs/layer (router replicated F32, 5.24 MB/layer) |
| 11 | routed MoE: w13, silu_quant, w2+weighted-reduce (3 × 48) | **144** | **144** | `ggml_moe_a8_vec_silu_q8_weighted_sum_out` chain; waves large → not a wave lever |
| 12 | lm_head 31040×2560 (Q8, row_tile<4> at c1) | 1 | 1 | 84.4 MB |
| 13 | PLE (layer 0): kv_proj 12800×2560 Q8 + ~5 PLE ops | ~6 | ~6 | estimate; layer 0 only |
| 14 | GDN core: combined packed decode (1 op) + RMSNormGated (1) × 36 | 72 | 72 | `causal_conv1d_recurrent_gated_delta_rule_packed_decode` = 1 fused gfx906 op; prefill/other path not used at decode |
| 15 | QSA attention + indexer decode (**generic path at every M in the shipped env**: `QSA_FUSED_PREPARE=0` + not-capturing guard; native `run_qsa_decode` is eager-only and unshipped) | 12×(3–8) | 12×(5–12) | not counted exactly — `profile-decode`'s c1/c4/c8 per-kernel table will name the kernels; if c8's kernel-name set equals c4's, there is no fallback fingerprint |
| 16 | norms / residual adds / activation quantizes / copies / fills | ~60–120 | ~100–180 | not traced; estimate |
| | **counted (1–14)** | **1079** | **1367** | |
| | **including 15–16 (estimate)** | **≈1.2–1.3 k** | **≈1.5–1.8 k** | |

Notes on the count:
* The c1 vs c8 delta of counted launches is only **+288** (HC chunking 294→582); the larger
  `silu_quant`/gather grids and any row-count-dependent QSA indexer work are the rest of the c8
  growth (the QSA native/fused path is not in play at any M in the shipped env — see §0 item 7).
* The old "~2000 launches" (`notes/21`, `notes/30`) predates this tree (pre-graph, pre-merged-qkv).
  The launch *table* must not be priced as `n × 5.9 µs`: measured in-graph costs below run from
  **1.26 µs** (`fill_` node, `profile-decode` graphbench) through **3.74 µs** (smallest real GEMV) to
  **9.5 µs** (6-row multivec) — i.e. per-launch cost is kernel-dependent, and the measured plans are
  the only defensible pricing.

---

## 2. L1 waves / occupancy / per-launch cost (measured)

Tool: `kernels/gfx906_q8/bench/kfusion_bench.cu` (standalone hipcc, no torch, no engine; includes the
live `mmvq.cuh`). Run `DEV=1`, `results/kernel/kfusion-occ/occ.log`, 23:56–23:58, one card, no other
workload. `graph` = marginal per-launch cost in a HIP graph: `(t(24 copies) − t(4 copies))/20`,
events around replay, 7 reps, median. This is the decode step's real per-node cost (~1.26–1.41 µs
`fill_`/`add_` node dispatch + kernel execution). `eager` = the harness's back-to-back event time
(host-limited floor ≈ 4.5 µs; not used for pricing). `occ` = `hipOccupancyMaxActiveBlocksPerMultiprocessor`
on the live kernel; `waves = blocks / (60 × occ)`.

**Occupancy (measured):** generic `mul_mat_vec_q<Q8_0>` (128 thr) **16 blocks/CU → 960 blocks fill**;
`row_tile<4>` (64 thr) **16 → 960**; `multivec<1,8>` (64 thr) **28 → 1680**.

### 2.1 M=1 — engine uses the generic two-rows-per-block kernel for every N < 2048 (row_tile only N≥2048)

| shape | N×K | blocks | waves / fill 960 | graph µs | GB/s (graph) | eager µs |
|---|---|---:|---:|---:|---:|---:|
| GDN `in_proj_qkv` | 1280×2560 | 640 | 0.67 | 8.64 | 403 | 9.83 |
| GDN `in_proj_z` | 768×2560 | 384 | 0.40 | 6.15 | 340 | 6.97 |
| GDN `in_proj_b` (or `a`) | 6×2560 | 3 | 0.00 | **3.74** | 4 (floor) | 4.42 |
| **GDN group** (qkv+z+b+a) | 2060×2560 | 1030 | 1.07 | 12.47 | 449 | 14.42 |
| QSA `qkv_proj` | 2048×2560 | 1024 | 1.07 | 10.92 | 510 | 12.38 |
| GDN `out_proj` / QSA `o_proj` | 2560×768 | 1280 | 1.33 | 5.80 | 360 | 7.32 |
| shared-expert `down` | 2560×640 | 1280 | 1.33 | 6.26 | 278 | 7.23 |

`row_tile<4>` on the same shapes is **not** better at this size (2060: 515 blocks, 0.54 w,
14.46 µs; 2048: 12.12 µs; out_proj 7.88; down 8.62) — it halves blocks and loses the wave.

### 2.2 M=8 — adopted `VLLM_GFX906_Q8_MULTIVEC=1` → `multivec<1,8>` (1 row/block, 64 thr, 28 blocks/CU)

| shape | blocks | waves / fill 1680 | graph µs | GB/s (graph) | eager µs | generic 8×-re-stream graph µs |
|---|---:|---:|---:|---:|---:|---:|
| GDN `in_proj_qkv` 1280×2560 | 1280 | 0.76 | 28.66 | 122 | 30.42 | 41.51 |
| GDN `in_proj_z` 768×2560 | 768 | 0.46 | 15.74 | 133 | 17.48 | 23.51 |
| GDN `in_proj_b` (or `a`) 6×2560 | 6 | 0.00 | **9.50** | 2 (floor) | 10.03 | **3.66** |
| **GDN group** 2060×2560 | 2060 | 1.23 | 37.18 | 151 | 38.52 | 64.30 |
| QSA `qkv_proj` 2048×2560 | 2048 | 1.22 | 35.23 | 158 | 38.28 | 63.78 |
| GDN `out_proj` 2560×768 | 2560 | 1.52 | 21.15 | 99 | 22.21 | 28.19 |
| shared-expert `down` 2560×640 | 2560 | 1.52 | 20.73 | 84 | 21.94 | 27.92 |

Reading: at M=8 the small shards are **latency-bound, not wave-bound**: 1280 blocks at 28 blocks/CU is
76 % of one fill, yet only 122 GB/s; the multivec block's 8-vector reduction chain dominates and
`grid=N` has no more parallelism to offer. More blocks would not help; the 6-row case shows the
opposite failure — **too few blocks** to hide the per-block latency (9.50 vs 3.66 µs for the generic
24-block grid). Note the **L2 caveat**: arms that repeat one ≤3.5 MB matrix stay resident in the
4 MB L2; the plan numbers below use the 5.6 MB GDN in-proj working set and are HBM-cold like the real
step. The 8×-re-stream generic column is also shown because the *existing* grouped-same-type kernel
has exactly that geometry at M=5..8 (`gguf_mmvq_grid_vecs` returns `nvecs`; combine only for 2..4).

---

## 3. Grouped plan — the decision numbers

Plan = the four GDN in-projections, all K=2560, one activation (`block_input`): 1280+768+6+6 = 2060
rows, 5.59 MB of weights. "grouped" = one launch over the 2060-row set (the geometry the in-tree
`mul_mat_vec_q_grouped_same_type` / a grouped-multivec kernel would use). Same harness, same graph.

| plan | M=1 | M=8 |
|---|---:|---:|
| 4 separate launches (shipped: generic at M=1, multivec at M=8) | 24.71 µs/layer (eager 34.53) | 88.20 µs/layer (eager 92.20) |
| 1 grouped launch | **10.48 µs** (eager 12.34) | **34.52 µs** (eager 38.32) |
| saving / layer | **14.23 µs** | **53.68 µs** |
| × 36 GDN layers | **−0.51 ms/step** (c1) | **−1.93 ms/step** (c8) |
| grouped effective GB/s | 535 | 162 |
| alternative: existing grouped-same-type geometry at M=8 (8× re-stream, 62.92 µs/layer) | — | −0.91 ms/step |

Why c8 is larger than c1: the two 6-row launches alone cost 2×9.5 µs of the 88.2 µs (21 %), and the
grouped launch also packs the tail waves (0.76 + 0.46 w → 1.23 w). Why c1 is only 0.5 ms: the generic
shards are already at 340–403 GB/s; the saving is mostly two 3.74 µs launch-floor kernels plus 0.67 w
+ 0.40 w → 1.07 w.

`wide-gemv`'s dense shard mix is slightly off in one place: `out_proj`/`o_proj` are **N=2560, K=768**
(not 768×2560); at M=8 they measure **99 GB/s** (21.15 µs) and `down` 84 GB/s — i.e. the K≤768
shapes are the slowest dense launches, not the N≤1536 ones. That is a kernel-geometry gap
(`WIDE8V4` measured 14.0 µs vs 22.1 µs on `down` in `43` §9.1), owned by the wide-GEMV line, not a
launch-count fusion.

---

## 4. Ranked candidates (waves-first pricing)

| rank | candidate | launches saved | waves change | measured/predicted step saving | verdict |
|---|---|---:|---|---|---|
| **1** | **GDN in-proj 4→1 grouped** (`in_proj_qkv+z+b+a`): existing grouped kernel at M≤4, **grouped-multivec** at M=5..8 | 3/layer × 36 = **108** (both c1/c8) | M=1: 4 launches (0.67+0.40+0+0 w) → 1 launch (1.07 w); M=8: (0.76+0.46+0+0) → 1.23 w; + removes b/a latency floors | **−0.51 ms c1**, **−1.93 ms c8** (L1); −0.91 ms c8 with existing kernel only | **BUILT + ADOPTED**; e2e bundle c1 −0.54 / c8 −1.16…−1.29, cut PASS (§7); grouped-only ≈ −0.54 c1 / −0.75…−0.87 c8 after guard's L1 |
| **2** | **tiny-N multivec guard** (`row >= 128` before the multivec arm at vecs 5..8): b/a use generic 24-block grid | 0 | 6→24 blocks at M=8 | **−0.42 ms c8** (72 × 5.84 µs); subsumed by #1 | **LANDED default-on** in the same build; e2e contributes ≈ −0.4 ms c8 of the old→new bundle (0 c1 by construction) |
| 3 | MoE 144→96 (fuse silu_quant into w13 or w2) | 48 | **none** — w13 = 960 blocks (1920/2400 wavefronts) at c1, w2 = 12800 blocks; c8 ×8 routes | ≤0.06–0.18 ms | **drop** (no wave gain; de-dup already dropped) |
| 4 | "Other dense shards" vertical fusion | — | — | **none exists**: QSA qkv 2048 and shexp gate_up 1280 are already one launch; out/o/down are singletons; no second Q8 matrix shares their activation | drop (not possible) |
| 5 | ~~QSA native decode at c8~~ | — | — | **RETRACTED as framed** (§0 item 7): the native `run_qsa_decode` path is disabled at every M in the shipped env (`VLLM_GFX906_QSA_FUSED_PREPARE=0` + `not is_current_stream_capturing()`); c4→c8 `attn_done` 3.66→6.47 ms is 4 extra rows of the generic chain. A real native-fused arm needs `FUSED_PREPARE=1` @TP8 (TP4-assert workaround, unproven at TP8 → numeric/PPL gate) + `<=8` rows + capture-safe plan = separate lead-approved phase | **dropped as a launch-count candidate**; `profile-decode`'s c1/c4/c8 table settles whether any c8-only QSA kernel exists |
| — | HC 294/582, AR 96 | — | — | `hc-opt` / `ar-fuse` own them; not touched | do not duplicate |

**Measured e2e (adopted):** `step_c1` 21.97–22.02 → **21.433 ms** (−0.54); `step_c8`
56.74–56.87 → **55.580 ms** (−1.16…−1.29); agg 140.1 → **143.94 t/s**;
prefill unchanged; replicate on the profiler boot 21.441/55.676 (§7).

---

## 5. Implementation — default-OFF (committed on `gfx906-kfusion` @ `cd6e175e06`)

**Status: committed, built, measured, adopted.** Engine commit `f81b1bc04b` on `gfx906-opt`
(cherry-pick of `cd6e175e06`, 3 files, +185/−11), folded into the combined `hc-opt` + `ar-fuse`
build (`_C.abi3.so` `b4fe2226cb37…`, engine sources `a154805d8d`). **Gates:** `py_compile` OK;
hipified-TU `clang++ -x hip -fsyntax-only` `SYNTAX_OK`; 1-GPU grouped-vs-separate correctness PASS
9/9 (§7); e2e A/B cut rule PASS; lead adopted `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` into shipped
config. File scope: `csrc/quantization/gguf/gguf_kernel.cu` + the two Python files below — **no
`csrc/rocm/`, no `ops.h`, no `torch_bindings.cpp`**; patch at `scratch/kfusion/0001-*.patch`.

Both pieces are behind a new env flag **`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`**
(unset/0 = shipped behaviour), so a default boot is bit-identical to today.

### 5.1 Python gate (no csrc needed for M≤4; enables the group for all M)

`vllm/model_executor/layers/mamba/gdn_linear_attn.py`, in `GatedDeltaNetAttention`:

* `__init__`: `self._gdn_grouped_mmvq = _env_flag("VLLM_QWEN4EXP_GDN_GROUPED_MMVQ", False) and
  hasattr(self, "in_proj_qkv") and hasattr(self, "in_proj_b") and not hasattr(self, "in_proj_ba")`
  (only the split-projection Qwen4Exp path; `create_in_proj_qkvz=False, create_in_proj_ba=False`).
* `forward`, in the `if hasattr(self, "in_proj_qkv"):` branch, before the four separate calls:

```python
grouped = None
if self._gdn_grouped_mmvq and not torch.compiler.is_compiling():
    from vllm.model_executor.layers.quantization.gguf import (
        try_grouped_gguf_linear_mmvq,
    )
    grouped = try_grouped_gguf_linear_mmvq(
        hidden_states,
        [self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a],
    )
if grouped is not None:
    mixed_qkv, z, b, a = grouped
    ba = None
else:
    ... existing four calls ...
```

`try_grouped_gguf_linear_mmvq` already exists (`gguf.py:1794`) and is used by the Qwen3.5 GDN path
(`qwen3_5.py:571-598`): it caches a plan of the four `qweight`s, quantizes `x` once, and issues one
`ggml_mul_mat_vec_q8_grouped_same_type` launch returning the four outputs. It refuses by itself when
`x.shape[0] > mmvq_max_batch` or a layer is not a plain Q8_0 qweight. **At M=1 the split views are
contiguous** (`torch.is_contiguous()` ignores size-1 dims) so no copy kernel is added; that is why
the M=1 path is zero-csrc.

### 5.2 csrc: grouped-multivec geometry at M=5..8 (needed for the full −1.93 ms at c8)

**File scope (for `quartermaster`'s build serialisation):** `csrc/quantization/gguf/gguf_kernel.cu`
(one new Q8_0 kernel + dispatch arming + the `row >= 128` guard) and the two Python files
`vllm/model_executor/layers/mamba/gdn_linear_attn.py`, `vllm/model_executor/layers/quantization/gguf.py`.
**No `csrc/rocm/` files, no `csrc/ops.h`, no `csrc/torch_bindings.cpp`** — nothing in `hc-opt`'s or
`ar-fuse`'s scope; the new kernel is a `static` function in `gguf_kernel.cu` behind the existing
`ggml_mul_mat_vec_q8_grouped_same_type` op, so there is no binding/TU-list change.

`mul_mat_vec_q_grouped_same_type_cuda` (`gguf_kernel.cu:2147`) always launches the generic
2-rows/block geometry with `grid.y = vecs` for `vecs > 4`, i.e. it re-streams the weight row 8×. Add
next to it a Q8_0-only `mul_mat_vec_q8_0_grouped_multivec<scalar_t, 8>` (≈40 lines): the body of
`mul_mat_vec_q8_0_q8_1_multivec<1,8>` from `mmvq.cuh:306-361` plus the row→matrix pointer selection
of `mul_mat_vec_q_grouped_same_type` (`row >= cum_n` walk over `n0..n7`); `grid = (total_rows, 1)`,
64 threads, 1 row/block. Output: to keep the four outputs **contiguous** without copies at M>1,
write matrix-major segments `[m0: vecs×n0][m1: vecs×n1]…` (base offset `(n0+…+n_{m-1})·vecs`, element
`base_m + vec*n_m + local_row`). Dispatch: in the `case 8` / top of `ggml_mul_mat_vec_q8_grouped_dispatch`
when `vecs >= 5 && vecs <= 8 && col % QK8_0 == 0`. In `try_grouped_gguf_linear_mmvq`, when
`use_same_type_kernel and x.shape[0] > 4`, split the flat output into contiguous `(vecs, n_i)`
segments instead of `torch.split(out, sizes, dim=-1)` (this also fixes the Qwen3.5 grouped path's
M=5..8 re-stream, same code). The b/a tiny-row guard (#2) then falls out of the group for GDN; keep it
as a separate 2-line fallback for any other small-N layer at M=5..8.

### 5.3 Validation ladder (pre-registered)

* L0: `py_compile` the two Python files; `clang++ -x hip -fsyntax-only` on the hipified
  `gguf_kernel.hip` (same compile gate as `43` §8.1).
* L1 (reuse `kfusion_bench`): (a) correct output: compare the 4 split outputs of the grouped launch
  against the 4 separate launches (`maxrel ≤ 2e-3`, family bound; or exact for M=1 since the generic
  kernel is the same code); (b) the plans above should reproduce −0.5 ms c1 / −1.9 ms c8.
* L3-cheap: one `bench/quick_probe.py --attach` env-OFF row (baseline) + one env-ON row on the same
  live server (40 s each), hc-opt/wide-gemv flags forced OFF; expected `step_c1` −0.5 ms, `step_c8`
  −1.9 ms. Cut rule: **≥ −0.4 ms at c8 after the copies are accounted** else revert to the 2-line
  guard only.

---

## 6. What is *not* a lever (so it is not re-litigated)

* **QSA qkv_proj / shared-expert gate_up grouping**: already one launch each — the merged qweight
  path is live (`_get_full_mmvq_shard_weight`). Their M=8 cost (158 / 122 GB/s) is per-kernel
  geometry, not launch count.
* **MoE launch consolidation / de-dup**: no wave gain; 0.06–0.18 ms node-only; de-dup 0.41 ms.
* **`row_tile<4>` for the 768–2060-row shards**: measured *slower* at M=1 (2060: 14.46 vs 12.47 µs,
  halved blocks) — the expanded-block generic kernel is the right one at this size.
* **Wide-GEMV (`C_WIDE8*`)**: `43` §9 already priced ≤0.5 ms over multivec; the only remaining dense
  kernel-geometry gap is K≤768 shapes (`out_proj`/`o_proj`/`down`), where `WIDE8V4` measured 14.0 vs
  22.1 µs on `down` — a wide-GEMV follow-up (≈0.6 ms c8), not a fusion.
* **HC / AR**: other owners; the c1 path to 20 ms runs through them, not through ④.

---

## 7. e2e result (measured), validation, and adoption

> **VOID NOTICE (04:30).** The **build#2 c8 rows in this section are VOID**: that binary's batch-8
> decode was corrupt (§8), which also means the c8 timings in the B/A comparison are not usable.
> The **c1 rows remain valid** (batch-1/prompt numerics clean in every boot) and are confirmed on the
> fixed base in §9 (`iso-revert` 21.484 / 56.642; `tp8final` 17.867 / 52.195). Read §8–§9 for the
> corrected outcome and ④'s final attribution.

**Built and measured.** Build `b4fe2226cb37…` (`_C.abi3.so`, mtime 00:27:57, manifest
`scratch/build_manifest_a154805d8d.txt`), engine sources `a154805d8d`; HEAD at the GDN boot
`41b5b24f87` = `a154805d8d` + 3 docs-only commits (`git diff a154805d8d..41b5b24f87 -- csrc/ vllm/`
empty). Correctness gate (`scratch/kfusion/check_grouped.py`, 1 GPU, 00:30, log
`results/kernel/kfusion-occ/check_grouped.log`): **PASS 9/9** — grouped vs the 4 separate launches
**bit-identical** (`0.00e+00` maxrel) at M=1 (generic grouped, row-major split) and M=8
(grouped-multivec, matrix-major split exactly as `gguf.py`); vs same-math fp32 reference
(Q8_1-quantised x) `2.46e-4 … 6.64e-4` maxrel (gate 2e-3, q8_bench family 4.8e-4); the 6-row
`row>=128` guard case `4.35e-4`; vs unquantised x relL2 `4.1e-3…6.1e-3` (expected activation
quantisation error).

**e2e** (`bench/quick_probe.py`, one boot + 3 cells; TP8, FULL_DECODE_ONLY [1,2,4,8], maxlen 262144;
old-binary rows = old shipped env block + `VLLM_GFX906_Q8_MULTIVEC=1`; new-binary rows add
`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`):

| row | label / env | binary | env_sha | step_c1 ms | step_c8 ms | agg t/s | prefill 4k | TTFT@512 | KV |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| old-binary shipped (3 rows) | `probe-mv` boot / attach, `shardA` attach | `7d9d98feac9d` | `c35804da` | 21.972 / 22.020 / 21.981 | 56.866 / 56.783 / 56.736 | 140.7–141.0 | 1663–1671 | 492.5–495.6 | 584,612 |
| **new-binary adopted base** | **`kfusion-gdn` boot**: old base + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` | **`b4fe2226cb37`** | **`83b30def`** | **21.433** | **55.580** | **143.94** | **1666.5** | 492.6 | 584,612 |
| adopted-base replicate | `pdprof` attach: two-flag adopted base, profiler boot | `b4fe2226cb37` | `847cf64b`* | 21.441 | 55.676 | 143.69 | 1664.4 | 491.1 | 584612 |

GDN-boot provenance: `Model loading took 20.31 GiB` (164.9 s); **no** `Estimated … offload` line;
`GPU KV cache size: 584,612` (2.23×); `Capturing CUDA graphs (FULL): 100%` (4/4); docker env witness
`VLLM_GFX906_Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`; `boot_s=239.6` (page cache
cold-ish; 240 s watchdog held), `probe_s=15.8`. `pdprof` row: `env_sha=847cf64b`, `binary_c=b4fe2226cb37`,
`bin_stale=0`, `capture=[1,2,4,8]`; its `env_delta` is **identical** to the GDN boot (shipped block +
`Q8_MULTIVEC=1` + `QWEN4EXP_GDN_GROUPED_MMVQ=1`) — the env_sha differs only because `flags_delta`
adds `--profiler-config {"profiler":"torch","torch_profiler_dir":"/tmp/pd",...}` (*). HEAD at attach
`f8aaab7400` (docs-only ahead; engine sources still `a154805d8d`). Independent boot, same binary.

**A/B verdict (pre-registered cut: c8 delta ≤ −0.4 ms).**
* **Old-binary shipped → new-binary adopted base** (`7d9d98fe`/`c35804da` → `b4fe2226`/`83b30def`):
  both new-binary rows (`kfusion-gdn` 21.433/55.580, `pdprof` 21.441/55.676) vs the 3
  old rows (c1 21.972 / 22.020 / 21.981; c8 56.866 / 56.783 / 56.736): **c1 −0.53…−0.59 ms**
  (mean 21.99 → 21.433/21.441), **c8 −1.06…−1.29 ms**,
  **agg 140.1→143.94/143.69 t/s (+3.1…+2.8)**, prefill
  unchanged (1666.5/1664.4 vs 1663–1671), TTFT unchanged, KV equal. The bundle is the
  **default-on `row>=128` guard + the GDN grouped path**; the other new engine changes in the binary
  (`hc-opt` dp4a HC, `ar-fuse` push all-reduce) are default-OFF and do not contribute.
* **c1 isolates the grouped path**: the guard only touches `vecs 5..8` (multivec); c1 uses the
  generic/row_tile kernels, so the guard has zero c1 effect by construction (L1 confirmed) →
  **grouped c1 = −0.53…−0.59 ms vs L1 predicted −0.51** — clean.
* **c8 decomposition**: guard L1 = −0.42 ms (6-row b/a at M=8) → grouped c8 ≈
  **−0.64…−0.87 ms** vs L1 predicted −1.7…−1.9. The real step also contains other kernels and cache
  effects, so the 6-row `b`/`a` multivec launches the group removes are partly overlapped; the L1
  plan number (5.6 MB HBM-cold) is an upper bound. The total **−1.06…−1.29 ms is 2.6–3.2× the
  −0.4 ms cut → PASS, keep both**; no revert to the guard-only fallback.
* **Replicate**: `pdprof` attach (two-flag adopted base, independent boot, same env_delta; only the
  profiler flags differ) c1 21.441 / c8 55.676 → **c1 +0.008 / c8 +0.096 vs
  `kfusion-gdn`**; vs old-binary shipped c1 -0.550 / c8 -1.119. Consistent within boot-to-boot
  noise (±0.1 ms c8, ±0.01 ms c1); the adopted base reproduces.
* **Not taken**: a same-binary GDN-off row (`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=0` on `b4fe2226…`; the
  updated `quick_probe.py` exposes `--no-gdn`). QM agreed it is not required: c1 is isolated by
  construction and the c8 grouped delta is bounded by the guard L1; the adopted total is what ships.
* **QSA candidate**: retracted (§0 item 7) — no e2e row; the native fused path is disabled at every M
  in the shipped env.

**Adoption and follow-through.** Lead adopted `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` into the shipped
config (new base = old + `VLLM_GFX906_Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`; reference
row `kfusion-gdn` 21.433 / 55.580 / 143.94 / 1666.5); `quick-probe` pinned `--check` to
it (c8 band 54.5–56.5 ms). Code: engine commit `f81b1bc04b` (this branch's `cd6e175e06`
cherry-picked to `gfx906-opt`) + docs `a4adf1e76f`; L0/L1/e2e gates all green. The `row>=128` guard
is default-on for every M=5..8 launch (a latency fix; arithmetic unchanged — the 6-row check is
bit-identical to the pre-patch path, `4.35e-4` vs the same-math reference). Artifacts: patch
`scratch/kfusion/0001-*.patch`, checklist `scratch/kfusion/GO_CHECKLIST.md`, probe scripts
`check_grouped.py` / `ab_report.py`, boot log `logs/kfusion/gdn_boot_20261215T004644Z.log`,
correctness log `results/kernel/kfusion-occ/check_grouped.log`.

Correction log: 00:15 `profile-decode` — QSA c8-fallback candidate retracted (§0 item 7); no
other number in this note changes. 00:5x — measured e2e added (this section).

Artifacts:
* `results/kernel/kfusion-occ/occ.log` — occupancy + per-shape in-graph/eager cost + plan runs
  (`kernels/gfx906_q8/bench/kfusion_bench.cu`, `./infra/drun.sh --gpus all -- ./kernels/gfx906_q8/bench/kfusion_bench 1`).
* `results/kernel/kfusion-2345/l1_m1.{csv,log}` — shipped-kernel M=1 map from the existing
  `q8_bench` (TP8 shard shapes, `--shapes tp8_gdn_qkv,tp8_768,qk_1536,shexp_up,shexp_down --m 1`).
* `results/kernel/wide8-2335/l1_q8_0.csv` — `wide-gemv` M=8 arms used for the multivec cross-check.
* `notes/37_roofline_ledger.md` §2/§7④, `43_wide_gemv.md` §9, `42_hc_opt.md` §1, `38_cheap_validation.md`.

---

## 8. Batch-8 corruption: corrected root cause, fix, and the mandatory numerics gate

**Symptom.** Build#2 (`_C.abi3.so` `b4fe2226cb37…`, engine `a154805d8d`) produced **garbage batch-8
decode** (batch8 PPL 1.2–92, degenerate texts) with batch-1 and prompt PPL bit-clean; the pre-build#2
`.so` (`7d9d98fe…`) was coherent at c8. Both `[1,2,4,8]` and `[1..8]` capture grids reproduced it, and
it appeared with and without `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ`, so the grid, the flag, and the Python
output split were each ruled out in turn.

**Corrected root cause (build#2 csrc, env-independent).** The new kernel
`mul_mat_vec_q8_0_grouped_multivec` was armed **inside `ggml_mul_mat_vec_q8_grouped_dispatch`**
(`gguf_kernel.cu`), which is shared by two Python-visible ops: `ggml_mul_mat_vec_q8_grouped_same_type`
(the GDN in-proj path) **and `ggml_mul_mat_vec_q8_sharded[_out]`** (used by
`fused_mul_mat_gguf_sharded_mmvq_q8` for collected same-type shard groups in
`GGUFLinearMethod.apply` and the fused silu+down path). The arm had no caller guard, ignored
`dst_stride`/`row_offset`, and wrote **matrix-major** output; the sharded callers expect **vec-major**
`dst[v * dst_stride + row]` at `vecs 5..8`. Every sharded same-type Q8 group at rows 5–8 was therefore
corrupted, independently of the GDN flag and of the Python split. The isolated 1-GPU check did not see
it because it called the full-output grouped op directly (row_offset 0, single group) and never
exercised the sharded dispatch. The Python split fix (`95bee55420`) was necessary but **not
sufficient**: the iso-fix boot (fix active, GDN grouped off at rows>4) stayed corrupt.

**Fix (two commits).**
* `95bee55420` (Python, no rebuild): restored the plain `torch.split(out, split_sizes, dim=-1)` and
  restricted the grouped GDN 4→1 call to **M=1** (verified bit-identical; M=2..8 use the pre-adoption
  separate launches). Kept as the defensive path.
* `d8c175c0f0` (csrc revert, engine): restores `csrc/quantization/gguf/gguf_kernel.cu` to its
  pre-fusion state (`git diff f81b1bc04b^ == 0`) — removes the grouped-multivec kernel + unguarded
  arm **and** the `row>=128` guard. Rebuilt `.so` **`ff25938d2c7d2b38cda3b9ba64badc939e255dfc68…`**
  (131,145,368 B, 03:11:43; `_rocm_C` `6997287e…`), build log
  `logs/kfusion_rebuild_d8c175c0f0.log`, manifest `scratch/build_manifest_d8c175c0f0.txt`; installed
  `vllm-0.1.dev12580+gd8c175c0f`; `strings _C.abi3.so | grep grouped_multivec` = 0. Engine sources at
  build = `d8c175c0f0` (shared HEAD `dc2ee21166` = docs-only ahead); `git diff a154805d8d..HEAD --
  csrc` = this revert only.

**Result after the fixed base (measured, §9).** Every grouped/sharded caller is back to build#1
behaviour and the batch-8 corruption is gone: `iso-revert` gate **GREEN** (`logs/reval2/
numerics_gate-iso-revert.json`, b8 PPL 1.109–1.268, b1 1.168, first divergence 4–49, all coherent) and
`tp8final` gate **GREEN** (`logs/tp8final/numerics_gate-final.json` 03:31:27, b8 PPL 1.072–1.251, b1
1.1195, first divergence 4–61, all coherent). Retained win: **c1 21.484 ms** on the fixed-base
two-flag control vs 21.972–22.020 on build#1 (**−0.49 ms**); NOT retained: the guarded/grouped c8
gains (c8 56.64–56.66 vs build#1 56.74–56.87 ≈ 0). The `tp8final` bundle's c8 52.195 comes from the
other levers, not from ④.

**Mandatory gate from now on (added to the plan).** Any kernel/fusion that changes a shared dispatch
helper must, in the same boot: (1) hit **every Python-visible caller** of that helper in a numerics
test (here: grouped *and* sharded same-type at vecs 5–8, real modules / real ops), (2) batch-8
coherence/PPL vs the batch-1 reference (not only `quick_probe` timing), and (3) keep the old
vec-major `dst_stride` output contract for the shared dispatch. The post-fix 1-GPU script
`scratch/kfusion/check_fixed_base.py` covers (1) for both ops on the fixed `.so` and should run in the
next PROBE gap.

**Lesson for the launch-count lever.** Timing A/B rows in §7 stay as timing evidence only; the c8
grouped claim is withdrawn (VOID) pending the fixed-base numerics + re-measure. The c1 grouped win
(M=1, generic kernel) stands. Credit: `profile-decode`/`reval2` isolated the symptom, `gdn-outproj`/QM
ran the bisect boots, `lead` halted the report; root cause + fix authored by `kernel-fusion`.

---

## 9. Fixed-base measurements (final) and ④'s final attribution

Fixed binary: `_C.abi3.so` `ff25938d2c7d2b38…` (engine `d8c175c0f0` + Python `95bee55420`; manifest
`scratch/build_manifest_d8c175c0f0.txt`, log `logs/kfusion_rebuild_d8c175c0f0.log`). All rows below are
on that binary; FINAL bundle = 11-flag FINAL_ENV + split grid `[1..8]` (notes 29 §Q / 38).

| row | env | step_c1 ms | step_c8 ms | agg t/s | prefill 4k | TTFT@512 | batch-8 gate |
|---|---|---:|---:|---:|---:|---:|---|
| build#1 old binary (shipped) | old env | 21.972–22.020 | 56.736–56.866 | 140.7–141.0 | 1663–1671 | 492.5–495.6 | n/a (pre-gate; coherent) |
| build#2 two-flag adopted (`kfusion-gdn`, `pdprof`) | old + MULTIVEC + GDN | 21.433 / 21.441 | **VOID** (55.580 / 55.676 corrupt) | — | — | — | **corrupt** (b8 PPL 1.7–92; retro-RED) |
| **fixed base, two-flag control (`iso-revert`)** | old + MULTIVEC + GDN (grouped c8 off, guard gone) | **21.478** boot / **21.484** attach | **56.660** / **56.642** | **141.2** | 1665.0 / 1668.3 | — | **GREEN** 03:18 (`logs/reval2/numerics_gate-iso-revert.json`; b8 PPL 1.109–1.268, b1 1.168, first div 4–49) |
| **FINAL bundle (`tp8final`)** | 11-flag FINAL_ENV + split grid `[1..8]` | **17.867** | **52.195** | **153.27** | **2004.7** | **462.0** | **GREEN** 03:31:27 (`logs/tp8final/numerics_gate-final.json`; b8 PPL 1.072–1.251, b1 1.1195, first div 4–61, all coherent) |
| coherent trace re-take (`tp8prof`, note 35 §11) | FINAL; profiler | 17.99 / 19.05 | 50.47 / 51.83 | — | — | — | same binary; c8 50.47 = AR 11.22 + HBM 9.22 + nodes 3.78 + kernel 26.24, 3003 kernels/step |

**④'s final attribution.**
* **c1:** build#1 21.972–22.020 → `iso-revert` 21.484 = **−0.49 ms** (L1 predicted −0.51). That is the
  grouped GDN in-proj 4→1 launch at M=1 (pre-existing generic grouped kernel, row-major, plain split;
  bit-identical to the separate launches). c1 keeps it in both the two-flag control and the FINAL
  bundle. `row>=128` guard has zero c1 effect by construction.
* **c8:** build#1 56.736–56.866 → `iso-revert` 56.642–56.660 = **≈0**. The grouped-multivec c8 path and
  the `row>=128` guard were reverted with `d8c175c0f0`; their build#2 timings (55.580 / 55.676, −1.06…
  −1.29 vs build#1) are **VOID** because that binary's batch-8 decode was corrupt. The FINAL bundle's
  c8 52.195 (vs 56.64 two-flag control, −4.45) and c1 17.867 (vs 21.48, −3.62) come from the other
  adopted levers (hc/out_proj/small-M/MoE/AR; notes 35, 99), not from ④.
* **FINAL vs build#1:** c1 −4.11…−4.15 ms (−18.7 %), c8 −4.54…−4.67 ms (−8.0…−8.2 %), prefill
  +20.2 % (1668 → 2004.7), TTFT −6.2…−6.8 % (492.5–495.6 → 462.0); of the c1 delta ④ contributes
  −0.49 ms (~12 %), and 0 of the c8 delta. (FINAL vs the fixed two-flag control: c1 −16.8 %, c8
  −7.9 %, the numbers quoted in notes 37/99.)
* **If the rows>4 grouped path is ever revived:** the kernel must write the shared vec-major
  `dst[v * dst_stride + row]` contract, the arm must be scoped to a dedicated entry point (not the
  shared grouped/sharded dispatch), and the batch-8 numerics gate (§8) must run in the same boot as
  the timing row. `scratch/kfusion/check_fixed_base.py` (1-GPU, prepared) covers the grouped and
  sharded callers directly; the automatic `--gate auto` on `tp8final` already cleared the end-to-end
  batch-8 gate for the shipped config.
* **Status of ④:** closed. Shipped contribution = **c1 −0.49 ms** (grouped GDN in-proj at M=1);
  c8 contribution = 0; the c8 half of the original −0.5/−1.9 ms plan is withdrawn and documented as
  VOID. Credit: `profile-decode`/`reval2` isolated the corruption, `gdn-outproj`/QM ran the bisect
  boots and rebuild coordination, `lead` halted/re-issued the report; root cause, fix and note 46
  authored by `kernel-fusion`.

---

## 10. Round-8b addendum — c8 glue/norm/small-M census + L1 (T4, `glue8` dev 2,3)

**Question (lead, round 8b):** after HC cats were removed, c8 non-AR budget shows `norm_elem 5.75 ms /
811 calls`; find the removable part, target −2–4 ms c8. Artifacts: `scratch/k8_glue/` (`c8_census.md`,
`result.md`, `l1.csv`, `probe_c8.py`, `grouped_mv.cu`, logs); trace base `logs/tp8final/trace` F8
(`.so ff25938d`, 14 steady steps, 3003 kernels/step); canonical row `tp8k7hc` (`.so bf982021`,
c8 49.889); HEAD at writing `76172037d4` (round-8 MoE w1 two-phase split — no decode trace on it yet).

### 10.1 The 5.75 ms is trace time, not removable glue

- Rebuild of the family from the old c8 trace: `norm_elem` = 1279 calls / 5.759 ms, where **282
  `torch.cat` calls = 1.25 ms are the HC chunk-rejoin cats removed by round-7 `HC_MIX_OUT`** (that fix
  also moved 282 calls out of the count: 1279 − 282 − gemma 47 = **~990 calls**, **~4.4 ms trace** on
  b3; gemma_rms_norm 0.189 sits in `gemm_dense`). The 811-call figure is not reproduced by the trace.
- c8 in-graph marginals (96×GEMV dense mixed graph, 25.1 µs/GEMV; same method as round-6 T4):
  launch-bound glue = **1.3–2.1 µs/call** (quantize 2.04, silu_quant 2.00, copy 1.44, add 1.40,
  scalar_sigmoid_mul 1.34, sigmoid 1.93, mul 1.36, fill 1.28) while the trace reports **4.0–4.1 µs**;
  the two norm kernels are the exception — `gemma_rms_norm` 3.95 µs marginal ≈ 4.01 trace,
  `rms_norm_gated` 3.47 ≈ 4.21 → **real work at 8 rows** (tiny grids).
- Therefore b3 glue ≈ **2.4 ms real** (quantize 0.53, fill 0.19, copy 0.16, add 0.13, silu 0.19,
  norms 0.31, manual elementwise ~0.33, cats 0.19, scalar-sig 0.06, count-sort ~0.12, index/gather/
  reshape/rotary ~0.1, QSA small custom ~0.35 real work), and epilogue-able launch cost is
  **≤ ~0.3–0.5 ms** — cat/fill/copy/AR-staging have no producer epilogue slot. **Norm/glue fusion is
  not the −2–4 ms lever**; epilogue candidates (quantize after `hc_up_gate`/`silu_and_mul_quantize`,
  cat+quantize) were already measured negative/small in round 6 (§9) and the trace headroom is gone.

### 10.2 Where the c8 small-M time actually is (census)

- **QSA attention block** = 12 × 47 kernels, **512 µs/layer → 5.79 ms/step**: big 3.34 ms (splitk 1.70,
  qkv grouped 0.81, mqa 0.60, indexer 0.26, merge 0.10), glue 2.45 ms trace / ~0.9–1.0 ms real
  (torch elementwise chain 20 launches/layer = 1.42 ms trace; gemma norm 4/layer = 0.19; QSA q/k
  store/compress/select/expand/topK/reshape ≈ 0.39). Fusing the elementwise chain: est. −0.4…−0.7 ms
  (QSA lane; overlaps k8_qsa_hip/H2).
- **MoE** ≈ 6.7 ms footprint: `moe_q8_0<true>` w13 3.49 ms (74.3 µs × 46.9), w2 1.26 (26.8; b3
  `MOE_W2_LOOP=16` −30 % → ~0.9), weighted_sum 0.46, routing+glue (topk 0.68, align 0.37, count 0.19,
  fill 0.19, quantize 0.19, silu 0.19, copy 0.19) ≈ 1.8. Real GEMV/weight work; T4-fusable ≤0.2 ms.
- **GDN** 4.38 ms trace / ~3.6 ms real: recurrence 36×110.3 trace (L1 chain 89.3 µs/call fp32 state,
  70.1 fp16) + conv 0.25 + norm 0.12.
- **attention** 2.67 ms: splitk 1.70, mqa 0.60, rest 0.37 (QSA lane).
- HC chunk cats (282 calls / 1.25 ms trace) already gone on b3.

### 10.3 L1 candidates (measured, engine ops, 36-layer graphs; `l1.csv`)

| id | candidate | c8 Δ (L1) | c1/prefill | numerics | status |
|---|---|---:|---|---|---|
| **A** | GDN in-proj 4→1 **scoped grouped-multivec** at rows 5–8 (re-land ④'s kernel correctly) | **−0.987 ms** (71.1→43.6 µs/layer) | unchanged | **bitwise**, 4/4 matrices maxabs 0 | ready; csrc+Python+rebuild |
| **B** | QSA qkv 2048-row sharded same-type group → multivec geometry | **−0.353 ms** (70.35→40.9 µs ×12) | unchanged | bitwise vs multivec | ready; same kernel (vec-major) or 15-line routing |
| **A+B** | one rebuild + pair A/B | **−1.34 ms** | unchanged | bitwise | recommended Stage 2 if a rebuild slot is funded |
| — | shared-q8 Python-only (subset of A) | −0.244 ms | unchanged | bitwise | fallback; below gate |
| **C** | **GDN recurrence T=2..8**: extend DEC_V2 warp-cooperative kernel (currently `tokens == 1` gate, `gfx906_decode_kernels.cu:2867`) | **est. −2.1…−2.7 ms** (+ c2–c7) | unchanged | kernel refactor | **GDN-lane csrc; biggest c8 item found** |
| E | `VLLM_GDN_PACKED_DECODE_THREADS=128` env | −0.15 ms fp32 / −0.02 fp16 | — | same | skip |

**C evidence (cliff is kernel selection, not token scaling):** T=1 DEC_V2 `mtp_v2` **14.07 µs** (11.30
fp16 state); generic packed decode **T=2 89.9, T=4 77.6, T=8 94.6** single-graph (chain 89.3; fp16
70.1) — flat from T=2..8 although grid goes 6→24 blocks, i.e. a fixed latency-bound ~75–90 µs per call
(thread-serial k-loop). Extending the warp-cooperative decomposition to T=2..8 should give c1-like
cost: 36×(89−14) ≈ −2.7 ms c8 (fp32) / −2.1 ms (fp16), plus the c2–c7 ladder win. T=8 single vs 8×T=1
state semantics match at relL2 1.2e-5 (fp32) / 2.0e-6 (fp16).

**A/B re-land recipe (post-mortem §8 applied):** kernel writes matrix-major only from the
grouped-same-type entry point; a vec-major variant with `dst_stride`/`dst_offset` serves sharded
callers; **no arm in the shared grouped/sharded dispatch**. Python: GDN grouped gate
`num_tokens == 1 or num_tokens > 4` (5..8 rows only; prefill >8 unaffected), matrix-major split in
`try_grouped_gguf_linear_mmvq` for the same-type rows 5–8 Q8_0 arm, default-OFF flag, same-boot
batch-8 + c1/c8/prefill A/B. Prototype `scratch/k8_glue/grouped_mv.cu` is bitwise-equal to the 4
separate multivec outputs.

**Status:** T4 round-8b closed as a census + L1 decision package. A+B is measured and ready for one
rebuild+pair (lead's call; just under the −1.5 ms Stage-1 trigger, above the −1.0 ms adoption gate);
C is handed to the GDN lane (or a follow-up T4 csrc task) as the larger c8 lever. No tree/csrc/`.so`
edits were made in round 8b; only `scratch/k8_glue/` (untracked) and this addendum. Lease `glue8`
(dev 2,3) released; rocm 0 % verified.

---

## 11. Round-8b follow-up — C (GDN recurrence T=2..8) + A+B (rows 5–8 grouped multivec): L1, flags, numerics

Funded by lead after §10: C first (bigger), A+B after, one b5 rebuild. Commits (before b5 build):
`064d73d5fa` (C) and `38336d9511` (A+B) on top of `76172037d4` (w1 fix) + docs. All flags default OFF;
treatment = control + the three `=1` flags below.

### 11.1 C — multi-token DEC_V2 warp-cooperative decode for `tokens=2..8`

**Insight:** the c1 DEC_V2 kernel (`fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel`,
grid=(kv_heads, requests)) is not inherently single-token: it already takes `cu_seqlens` /
`num_accepted` / per-request `state_indices`. Launching it with **one independent token per block**
— grid=(kv_heads, tokens), `cu_seqlens=[0..T]`, `num_accepted=[1]*T`, `max_query_len=1`,
`si_req=1`, `si_tok=1` — makes request `r` read/write slot `state_indices[r]` in place, which is
exactly the per-token independence the generic packed kernel already assumes. **Launcher-only; the
kernel is unchanged** (`gfx906_decode_kernels.cu` +78 lines, new guarded block after DEC_V2). Gate
`2 ≤ tokens ≤ 8` + the same DEC_V2 shape/stride checks (`key_dim==value_dim==128`,
`kv_heads % heads == 0`, contiguous packed mixed_qkv/a/b/out, transposed state `stride_v==1`,
`stride_k==128`, `state_indices.stride(0)==1`). T=1 keeps DEC_V2; T>8 keeps generic.
Flag: **`VLLM_GFX906_GDN_DEC_V2_T8=1`** (default OFF, csrc `getenv`; no Python change).

L1 (`scratch/k8_glue/probe_gdn_t8.py`, `probe_gdn_t8.log`; engine generic =
`fused_recurrent_gated_delta_rule_gfx906_packed_decode` current c2..c8 path; 36-call chain in one
HIP graph, fp32 state, `glue8c` dev 2,3):

| tokens | generic µs/layer | DEC_V2-T8 µs/layer | Δ/step @36 layers |
|---:|---:|---:|---:|
| 1 | 8.01 (DEC_V2 already) | 8.54 (not used) | +0.019 ms |
| 2 | 72.06 | **8.60** | **−2.285 ms** |
| 4 | 71.55 | **9.06** | **−2.250 ms** |
| 8 | 90.44 | **11.71** | **−2.834 ms** |

Single-op (non-chain) graphs: generic 77.6/77.3/95.4 µs vs DEC_V2-T8 13.0/13.5/16.1 µs at T=2/4/8.
T=1 sanity: new launcher at T=1 is **bitwise identical** to the engine DEC_V2 path (out + state).

**Numerics vs generic** (same state; 1 step and 8 steps with fresh random inputs per step;
`probe_gdn_t8.log`):

| state | T | 1-step out relL2 / maxabs | 1-step state relL2 / maxabs | 8-step worst out relL2 / maxabs | 8-step worst state relL2 / maxabs |
|---|---:|---|---|---|---|
| fp32 | 2 | 9.03e-7 / 9.5e-7 | 7.3e-9 / 1.2e-7 | 9.8e-6 / 7.6e-6 | 6.6e-9 / 1.2e-7 |
| fp32 | 4 | 3.64e-6 / 3.8e-6 | 1.1e-8 / 1.2e-7 | 1.6e-5 / 7.6e-6 | 1.1e-8 / 1.2e-7 |
| fp32 | 8 | 1.07e-5 / 1.5e-5 | 2.1e-8 / 1.2e-7 | 2.8e-5 / 1.5e-5 | 7.3e-8 / 1.8e-7 |
| fp16 | 2 | 4.14e-6 / 3.8e-6 | 1.7e-6 / 4.9e-4 | 9.5e-5 / 3.1e-5 | 2.0e-6 / 2.4e-4 |
| fp16 | 4 | 2.60e-6 / 3.8e-6 | 3.4e-6 / 9.8e-4 | 4.6e-5 / 3.1e-5 | 3.7e-6 / 4.9e-4 |
| fp16 | 8 | 5.85e-6 / 7.6e-6 | 6.2e-6 / 4.9e-4 | 6.0e-5 / 3.1e-5 | 2.1e-5 / 4.9e-4 |

**Non-bitwise** (float reduction order: generic sums k serially per thread; DEC_V2 sums k across
4 warps/passes, then the delta update in registers) but tiny; fp32-state precision class unchanged.
→ **boot gate must be GREEN** (prompt_ppl healthy, batch-8 healthy, D ≥ 4, coherent; like HC_Q8);
PPL collapse / D fail → reject C. Ladder: c2 −2.29, c4 −2.25, c8 −2.83 ms/step (plus all c5–c7).

`VLLM_GDN_PACKED_DECODE_THREADS=128` (existing env, default 256): only −4.6 % fp32 (−0.15 ms c8) /
−0.9 % fp16 → not used. `VLLM_QWEN4EXP_GDN_KV_STATE` is already default-on (transposed state); not a
lever.

### 11.2 A — GDN in-proj 4→1 grouped multivec at rows 5..8 (bitwise; `VLLM_GFX906_GDN_GROUPED_MV=1`)

Re-lands the reverted §8/§9 kernel **with the scoping fix**: `mul_mat_vec_q8_0_grouped_multivec<
scalar_t, VEC_MAJOR>` (one weight row per 64-lane block, nvecs 5..8 in registers, reads each weight
row once, `get_int_from_int8`/`__dp4a`/`WARP_SIZE`/`VLLM_SHFL_XOR_SYNC` as the multivec kernel) is
armed **only** from the two dedicated entry points, never from the shared grouped/sharded dispatch:
- `ggml_mul_mat_vec_q8_grouped_same_type[_out]` → `VEC_MAJOR=false` (**matrix-major** output
  segments `dst[base*nvecs + v*nmat + local_row]`), gated by `VLLM_GFX906_GDN_GROUPED_MV`;
  Python `try_grouped_gguf_linear_mmvq` splits the flat buffer matrix-major into contiguous
  `[tokens, rows]` views (same flag/`type==8`/`5≤vecs≤8`/`col%512==0` guard), and
  `gdn_linear_attn` extends the grouped gate to `4 < num_tokens <= 8`.
- `ggml_mul_mat_vec_q8_sharded[_out]` same-type group branch → `VEC_MAJOR=true` (**vec-major**
  `dst[v*dst_stride + base + local_row]` with `dst_stride=total_rows`, layout unchanged for the
  caller), gated by `VLLM_GFX906_QSA_QKV_MV` (see B).
L1 (`probe_c8.py` §3–4, real shapes qkv 1280/z 768/b 6/a 6, K=2560, valid Q8_0 weights, 36-layer
chain in one graph): current 4×[quantize+multivec] **71.13 µs/layer (2.389 ms)** → grouped
**43.58 µs/layer (1.401 ms)** = **−0.987 ms/step c8** (−27.4 µs/layer). All 4 outputs **bitwise
equal** to the 4 separate multivec launches (qkv/z/b/a `torch.equal`, maxabs 0) = the current c8
GDN in-proj output. Shared-q8 Python-only (1 quantize + 4 multivec) alone = −0.244 ms (subset).
c1 (vecs=1) unchanged, M=2..4 unchanged, prefill (>8 rows) unchanged.

### 11.3 B — QSA qkv sharded same-type group → multivec geometry (bitwise vs multivec; `VLLM_GFX906_QSA_QKV_MV=1`)

At c8 QSA's 3 same-type Q8_0 qkv shards (2048 rows, K=2560) fall into the generic grouped kernel
(`mul_mat_vec_q_grouped_same_type`, grid.y=vecs re-streams weights): 70.35 µs/call ×12 = 0.813 ms.
The `VEC_MAJOR=true` arm in the sharded same-type group branch replaces it with the multivec
geometry: 2048×2560 rows=8 → **40.93 µs/call = −0.353 ms c8** (12 layers). Output **bitwise equal to
the multivec kernel** (ungrouped sharded geometry; `probe_c8.py` §5: my grouped-mv == multivec, bitwise; generic grouped != multivec); it differs
from the generic grouped kernel it replaces only by float-reduction order (~1e-6 rel) → boot gate
GREEN required (same boot as C); no Python change (vec-major layout preserved). c1 (vecs=1) and
prefill (>8 rows) unchanged.

### 11.4 b5 bundle (pre-registered)

b5 = b4 (`76172037d4`) + C + A+B (+ hc-opt if its commit lands). Control `tp8k8cmvfo` = b5 with
canonical/current env; treatment `tp8k8cmvf` = control + `VLLM_GFX906_GDN_DEC_V2_T8=1` +
`VLLM_GFX906_GDN_GROUPED_MV=1` + `VLLM_GFX906_QSA_QKV_MV=1`. **Pre-reg:** Δc8 ≤ −2.5 ms (expect
−3.5…−4.2; L1 sum C+A+B ≈ −4.17), c1 flat ±0.3 ms, prefill flat ±1 %, gate GREEN, batch-8 healthy;
read c2/c4 ladder if attached. A is bitwise vs current c8; C and B are tiny-order non-bitwise →
gate GREEN is the arbiter (A can stand alone if C/B are rejected). e2e numbers to be appended as §11.5
after the pair.

### 11.5 b5 build, in-engine op A/B, and the b5 pair (`tp8k8df` vs `tp8k8dall`)

**Build.** b5 = b4 + C `064d73d5fa` + A+B `38336d9511` + QSA-HIP `3771e5c6ab` (+ hc-opt `ad93e09ac2`
HC_FAST kernels, default-OFF, + docs). r1 (`9af60d70f2`) failed only in prefill-attn's
`csrc/rocm/qsa_prefill_hip.hip` (19 errors: helpers cut off + wrapper); my two TUs compiled clean in
r1. r2 at clean **`cc5d4abd27`** (fix `cc5d4abd27` + hc-opt) → **BUILD_EXIT=0** 12:35:21,
`logs/k8_build_b5_r2.log`, 0 error lines, `csrc newer than _C`=0, tree clean. Boot tree later
`8f93355758` (Python-only: `qsa.py` copies the HIP result into caller `out`; binary unchanged).
New artifacts: `_C.abi3.so` `b87f2ebbde25…` 131,919,296 B 12:35:18; `_rocm_C.abi3.so`
`08a1f5cf5b5c…` 41,550,768 B 12:33:08; `_C_stable` `c2db22e5…`; `_moe_C` `b3c5c9d7…`; version
`vllm-0.1.dev12702+gcc5d4abd2.rocm714`; backups b4 `ca83e707`/`3d4374b5` + new
`_C.abi3.so.b87f2ebb.bak`/`_rocm_C.abi3.so.08a1f5cf.bak`; records `scratch/k8_glue/b5_post_build.txt`.
Provenance: `nm -C _rocm_C` → `qwen4exp_hc_{up_gate,down}_fast_kernel<8>`; `qsa_prefill_hip` strings 28.

**In-engine op A/B on the built `_C`** (`scratch/k8_glue/op_ab_b5.py`, `opab_{control,treat}_b5.log`,
summary `b5_opab_summary.md`; lease `glue8b` dev 1,2, released, rocm 0%):

| lever | control (flag off) | treatment (`=1`) | Δ/step c8 |
|---|---|---|---:|
| **C** GDN decode T=1 / T=2 / T=4 / T=8 (36-chain, fp32 state) | 8.01 / 71.95 / 72.77 / **89.74 µs/layer** | 8.00 / **8.09** / **8.49** / **11.57 µs/layer** | 0 / **−2.30** / **−2.31** / **−2.81 ms** |
| **A** GDN in-proj 4→1 rows=8 | separate 4×multivec 57.77 µs/layer (generic grouped 67.11) | grouped 37.03 µs/layer; matrix-major split vs separate **bitwise 4/4** | **−0.745 ms** (GEMV part) + 3 quantizes → ≈−0.8…−1.0 |
| **B** QSA qkv 3-shard 2048 rows=8 | sharded 3-shard 66.70 µs/call (generic grouped; bitwise vs single-matrix generic grouped True, vs multivec False) | **36.67 µs/call**; **bitwise vs multivec True** | **−0.360 ms** |

C numerics in-engine T=8 vs control: out relL2 4.25e-7 / maxabs 4.77e-7; state relL2 2.07e-8 /
maxabs 1.19e-7. Op-level c8 total ≈ **−3.9…−4.2 ms/step** (C −2.81 + A −0.75…−0.99 + B −0.36),
matching lead's −3.5…−4.2 pre-reg band.

**Pair (same binary `b87f2ebbde25`, tree `8f93355758`; control `tp8k8df` = 23-var canonical
`tp8k8w1f` env, treatment `tp8k8dall` = control + `VLLM_GFX906_GDN_DEC_V2_T8=1;GDN_GROUPED_MV=1;
QSA_QKV_MV=1;QSA_PREFILL_HIP=1`; `logs/tp8k8dall/compare.out`):**

| metric | control `tp8k8df` | treatment `tp8k8dall` | Δ (same-binary) | vs ref canonical `tp8k8w1f` |
|---|---:|---:|---:|---|
| c1 (ms) | 17.900 | 17.910 | +0.010 (+0.06%) ✓ | 17.910 vs 17.980 = −0.39% |
| **c8 (ms)** | **50.610** | **45.720** | **−4.890 (−9.66%) ✓ decode leg** | 45.720 vs 50.040 = **−4.32 (−8.63%)** |
| agg c8 (tok/s) | 158.1 | 175.0 | +16.9 (+10.7%) | — |
| prefill@4096 (tok/s) | 2373 | 2376 | +0.13% flat ✓ | 2376 vs 2376 = 0.00% |
| TTFT@4096 (ms) | 1726.09 | 1723.91 | −2.18 | — |
| S2 (ms) | 1729.3 | 1726.2 | −3.10 | 1726.2 vs 1728.5 = −0.13% |
| P1 (ms) | 60444.1 | 60490.6 | +46.5 (+0.08%) | +0.00% |
| TTFT@512 (ms) | 432.1 | 430.8 | −1.30 (−0.30%) ✓ | −0.60% |
| batch-8 gate | E-coherence red on first attach (stream 5, ` `×12 / 6-gram×28) → same-boot retry **GREEN** (notes/38 §13.12 probabilistic E; C/D/anchors healthy) | **GREEN** (all checks, first attach; D first-div 4..66, batch8 ppl 1.109–1.299) | — | — |

Row-exact deltas (from the rows; the table above is compare-rounded): c1 +0.004 ms (+0.02 %), TTFT@4096
−1.87 ms, prefill +0.108 %, t512 −1.245 ms. Use the row values for cross-note reconciliation (notes/33 §20.3).

Control vs ref canonical: prefill/s2/p1/t512/c1 all within ±0.6%, **c8 +1.14% drift** (50.610 vs
50.040) — control-only drift; the treatment's c8 gain is robust vs both baselines (−4.89 vs control,
−4.32 vs ref canonical). **Decode leg PASS** (pre-reg ≤ −3.0); c1/TTFT@512 guards PASS; gates GREEN.

**Prefill leg MISS — and its root cause (not a regression, an engagement bug).** ΔTTFT@4096 −2.2 ms,
ΔS2 −3.1 ms vs pre-reg ≤ −40 ms, prefill ±0.13%. The treatment env did contain
`VLLM_GFX906_QSA_PREFILL_HIP=1` (meta `env_delta`, `measure.out` env witness, unknown-env warning),
but `logs/ab/server-tp8k8dall-8100.log` has **no "QSA prefill" line at all** (neither INFO "HIP
kernel active" nor the WARNING fallback that any inner dtype/stride rejection would print): the HIP
branch was never entered because `_gfx906_qsa_hip_op()` returned `None` — `vllm._rocm_C` is not
imported in the engine worker process, and the original gate tested `torch.ops._rocm_C.qsa_prefill_hip`
without importing it (in-engine A/B imported `vllm._rocm_C` explicitly, so it passed there; the
outer `gfx906_prefill_shape` gate was true all along — fulltail itself was active). Fixed
Python-only in `f46c5e5c94` (lazy import of `vllm._rocm_C` + one-time gate diagnostic) and
`a93f11fa4c` (log gate decision: INFO active / WARNING fallback with reasons); **no rebuild, binary
unchanged**. A re-boot of the treatment arm (or QSA-only `tp8k8qhipf`) is needed to measure the
prefill leg with HIP actually engaged; expected from the op A/B: 10.06→5.81 ms/layer at 4096 rows
(≈ −50 ms across 12 QSA layers → TTFT@4096/S2 ≤ −40 ms pre-reg).

**Ladder:** c2/c4 were not attached in this pair (only c1/c8 measured); C's L1 ladder projection is
c2 −2.29, c4 −2.25, c8 −2.83 ms/step. hc-opt's `tp8k8hc6` row is incomplete (`bin=None`, gate not
green — hc-opt/QM lane), not part of T4.

**Status:** C+A+B decode gain **−4.89 ms c8 vs control / −4.32 ms vs canonical**, bitwise-or-1e-7
numerics, c1/prefill guards clean — independently adoptable (`tp8k8cmvf` = control + the 3 flags
reproduces c8 45.72 with prefill flat). QSA-HIP prefill leg held pending the Python-only import fix
and a re-boot; when measured, b5 (binary `b87f2ebbde25`) becomes the new canonical with the 4-flag
env. Scoreboard row after the re-boot / QM decision.

## 12. C (GDN DEC_V2 T=2..8) T=6 HSA fault in `tp8k8cmvf` — audit, root cause, fix (2026-12-15 13:1x–14:0x)

**Incident.** `tp8k8cmvf` (b5 `b87f2ebb`; 26-var = canonical 23-var +
`GDN_DEC_V2_T8=1;GDN_GROUPED_MV=1;QSA_QKV_MV=1`; no QSA_HIP) died in the batch-8 decode gate at 13:11:28
(05:11:28 UTC): 8 streams, 2 finished → 6 running (`num_running_reqs=6`), `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`
/ `Memory access fault by GPU node-*` on all 8 ranks, `VllmWorker-3 died`, `EngineDeadError`. Dead boot, no row;
**C/A/B withheld**: interim canonical = 23-var `tp8k8df`; final b5 canonical = 24-var `tp8k8fast2` (HC adopted; C/A/B withheld; notes/33 §20.3). Same boot: `C batch8 PPL`
returned only 2/16 values `[1.173, 1.151]`, `D [4,4]`, `E 8/8 too short` — those are the crash's symptoms.

**Kernel identification.** HSA/core-dump: `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half, float, int>`,
dispatch header `grid=[1536, 6, 1], workgroup=[256,1,1], group_seg_size=8224`. HSA prints the x grid as
`grid.x*block.x = 6*256`; the actual launch grid is **(kv_heads=6, tokens=6)** = C's `t8_grid(kv_heads, tokens)` at
tokens=6. 8224 B = mtp_v2's LDS exactly (`3*4*128*4` q/k/v + `4*128*4` partial + 32 decay/beta). The other
mtp_v2 launchers are T=1 DEC_V2 `(6,1)` and the spec-only MTP-update `(6,requests)`; spec is off → **C at T=6**.
`tp8k8dall` (same flags + inert QSA_HIP) survived only because its 8 streams finished in lockstep (T=8 only) —
T=5/6/7 never ran there; the op A/B only covered T=1/2/4/8. **T=2..7 paths were untested.**

**A/B bounds audit (reading + arithmetic; not implicated).** A `mul_mat_vec_q8_0_grouped_multivec`
(matrix-major, `dst[base*nvecs + v*nmat + local_row]`): row→matrix `base/nmat` partition covers `total_rows`
(n4..n7=0 chain), dst max = `total_rows*nvecs-1`; weight `local_row*80+b < nmat*80`; q8 x `v*80+b < vecs*80`;
Python split `flat[off:off+n*vecs].view(vecs,n)` sums to `total_rows*vecs`. B (vec-major,
`dst[v*dst_stride + base + local_row]`, `dst_stride=total_rows`, `dst=Y+row_offset`): max
`(vecs-1)*total_rows + total_rows-1`. Both are a different kernel (grid total_rows=2060/2048, block 64) and both
ran at vecs=6/7 in the T=7/T=6 steps without faulting (GDN in-proj runs before the recurrence); the fault line
names mtp_v2. Not implicated; rows 5–8 stay in scope for the later stress.

**C audit (indexing/strides all sound).** Checked against the engine decode path (`_forward_core_decode_non_spec`:
`mixed_qkv` = conv output; `a`,`b` = projection parts; `out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)`;
`state_indices = non_spec_state_indices_tensor[:num_actual_tokens]` = contiguous buffer slice of `block_table[:, 0]`,
valid slots): q/k/v packed offsets (q=0, k=256, v=512 inside the 1280-wide row; q/k/v head mapping `hv/head_ratio`),
`q_t/a_t/b_t/out_t/out_h/state_slot/state_h`, `si_req=si_tok=1` (`source=dst=state_indices[request]`), zero-branch —
in bounds for any T given valid `cu_seqlens=[0..T]`, `na=[1]*T` and valid slots. **No arithmetic OOB at T=6.**

**Root cause = lifetime, not indexing.** The T=2..8 launcher created its per-T `cu_seqlens`/`num_accepted`
device tensors **lazily on the first call for each T** inside the `VLLM_GFX906_GDN_DEC_V2_T8` branch. In the engine
that first call can land **inside a CUDA-graph capture**: `capture_model()` captures FULL decode graphs T=1..8
in order with a **shared global graph pool** (`torch.cuda.graph(graph, pool=self.pool)`,
`current_platform.get_global_graph_pool()`); the only eager calls for a given T are `_warmup_for_capture` / the
profiling capture — whatever those cover. A tensor allocated while capturing lives in the graph pool and its
**memory can be reused by later captures** sharing the pool, while a kernel captured in graph-T keeps the tensor
pointer for replay:
- **T=8 (last captured) survives** — nothing captured after graph-8 reuses its tables; dAll (T=8 only) and cmvf's
  T=8 steps clean.
- **T=2..7 are dangling** — later captures (7, 8) reuse/overwrite their table memory. The first T=6 step in cmvf
  read garbage `cu_seqlens` → `bos`/`num_tokens` garbage → `token` garbage → q/k/v/out/state index far out of
  range → HSA fault. (T=7/5/4/3/2 would fail the same way; only T=8 is safe by capture order.)
- T=1 is safe: DEC_V2's tables are created on the first eager T=1 decode (profile run/early warmup), and the
  T=1 path has never faulted; that `dec_cu_seqlens` pattern is the one that has always worked.
- Nondeterminism explained: `tp8k8dall`'s gate never left T=8; `tp8k8cmvf`'s staggered completions exposed T=6.

**L1 repro (evidence).** `scratch/k8_glue/repro_c_t8.py` (built b5 `_C`, `GDN_DEC_V2_T8=1` only): eager refs
T=2..8; then vLLM-like capture **with eager warmup before each capture**, shared graph-pool handle, order 2..8;
replays 8,7,6,5,4,3,2 → **bitwise vs eager**; 100 random T∈{5..8} replays, 500 alternating 8/7/6/5 replays,
fresh-alloc eager T=5/6/7, padded-NULL `state_indices` → **all clean** — because the eager calls created the
tables in the **default** allocator before capture. `scratch/k8_glue/repro_c_t8b.py` models the capture-only case
(no eager T=2..8 call before capture; tables created inside capture; shared pool; T=1 eager first) to reproduce
the failure — run on a free pair in round 9 (it is the acceptance test for the fix).

**Fix (b7 candidate; `csrc/mamba/gfx906_decode_kernels.cu` only; kernel untouched; T=1/MTP untouched;
`scratch/k8_glue/apply_c_t8_fix.py`, dry-run checked):**
1. `gfx906_dec_v2_t8_tables()` — create **all 9** per-T `[cu, na]` pairs **once at the first decode call of the
   process** (any T; in practice the first eager decode call / profile, before any capture) in the default
   allocator; the T=8 branch uses the shared tables (no lazy creation).
2. Narrow gate: `VLLM_GFX906_GDN_DEC_V2_T8=1` → **tokens == 8 only** (safe; the only T validated clean: dAll +
   cmvf T=8 ≥1000 steps); `=2` → tokens 2..8 (experimental partial batches; round-9 debug/stress); `=0` off.
3. `VLLM_GFX906_GDN_DEC_V2_T8_DEBUG=1` → per-launch dump (first 512 calls): tokens, `cap` (stream capturing flag),
   state_slots/pointers, cu[], na[], si[], strides + one-time MISS diagnostic. Debug only (syncs); zero cost off.
**b7 = b6 (`ba42c70e`; QSA int64 `130a16aefd`) + this fix**, built after the QSA pair/MTP boot. Validation:
(a) L1 `repro_c_t8b.py`: no fault, bitwise/wrong-output check vs `repro_c_t8.py` refs; (b) debug boot with
`=2;DEBUG=1` + staggered 8→7→6→5 streams: debug lines show `cap=0`, sane cu/na/state_indices at first T<8 steps
(and would name the bad value if anything else is wrong); (c) clean pair: control = b7 24-var (C off) vs treatment
`GDN_DEC_V2_T8=1` (+ A/B flags if carried). Pre-reg b7: **c8 Δ ≤ −2.5 ms** (T=8 only; op −2.81 ms), c1/TTFT@512 ±0.3,
prefill ±1 %, gate GREEN; ladder c2–c7 only after T=2..7 is validated. **A/B are independent** (bitwise, no T<8
dependency): can stand alone (`GDN_GROUPED_MV + QSA_QKV_MV`) and could ride in b7 with C at `=1`.

**Status at writing (14:0x):** C/A/B withheld; canonical = b5 24-var `tp8k8fast2`; `tp8k8dall` decode-leg
(−4.89 ms c8 same-binary / −4.32 vs canonical 23-var) recorded as **evidence with fault caveat, NOT adopted**;
`tp8k8cmvf` dead boot (no row); b6 = QSA int64 only (`_C ba42c70e`, `_rocm_C 32862d76`; round-9 QSA pair).

**14:04 correction — persistent-pool reuse REFUTED by probe; root cause OPEN (two candidates).**
`scratch/k8_glue/probe_graph_pool.py` (safe mechanism probe, 2 devs, 4 s, 14:04:20–24, lease `cprobe`
released, rocm 0%): capture g0 with `t_cu=arange(0,7)` / `t_na=ones(6)` **inside** the capture, shared
graph-pool handle; then 4 later captures in the same pool (1M, 1M, 256k, 64k elements) + a small
capture; host-read `t_cu`/`t_na` after each: **`CLOBBERED_cu=False, CLOBBERED_na=False`** — later
captures do **not** reuse/overwrite the referenced capture-allocated tensors (they allocate adjacent:
e.g. g3 `x_ptr` lands right after `t_na`, no overlap). Also: right after capture the tensors are
**zeros** (fills execute at replay, not at capture), and after `g0.replay()` → `cu=[0..6]`,
`na=[1..6]` → captured fills restore correctly. ⇒ **capture-created tables with captured fills are
replay-safe; "T=2..7 dangling because later captures 7/8 reuse the table memory" is wrong as stated.**
(The earlier "root cause certified" wording in this section is retracted.)

**Remaining candidates, in order:**
1. **Profiling throwaway pool.** `profile_cudagraph_memory()` swaps `platform_cls._global_graph_pool`
   and `manager.pool` to a **throwaway** graph pool, captures the **2 largest FULL graphs = T=8 & T=7**
   there (`_capture_descs[FULL]` is sorted `num_tokens` descending → `descs[:2]` = 8, 7), then discards
   those graphs and frees the pool (`_teardown_profiling_state`) **before** the real KV cache is
   allocated and the real capture runs. A table created **during that profiling capture** (i.e. only
   if the profiling warmup does not reach the T=8/T=7 branch) would live in the throwaway pool → freed →
   the real T=8/T=7 graphs keep a dangling pointer. T=8 was healthy (so tables[8] were probably created
   eagerly in the profiling warmup), T=7 untested; a freed region later reused could hit any T.
2. **A T<8-specific engine input anomaly** (state_indices / num_accepted / cu_seqlens / strides / out /
   mixed_qkv at the partial batch) that the L1 repro did not model and the faulting step's debug dump
   would reveal.

**Fix is unchanged** (eager all-9 tables at the first decode call — also covers the profiling case —
+ narrow gate + debug dump). **Decisive test = the b7 debug boot**: `GDN_DEC_V2_T8=2` +
`VLLM_GFX906_GDN_DEC_V2_T8_DEBUG=1`, staggered 8→7→6→5 stream completions: budgeted prints (T=6: 80,
every other T: 4; `cap=1` printed during captures with no D2H; at runtime `cap=0` prints state_slots,
state/out pointers, cu[], na[], si[] and strides); a failing D2H prints `DEBUG_D2H_FAILED` and **skips
the launch** (debug only → the diagnostic is safe instead of faulting). Reading: cu garbage at the
first runtime T=6 step → lifetime/dangling; cu/na/si/strides all sane and it still faults → T<8 input
anomaly; `DEBUG_D2H_FAILED` on cu → unmapped table memory (throwaway/other pool). Root cause status:
**open until that boot**; C/A/B remain withheld; b7 = b6 + fix = round-9.

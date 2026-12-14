# 35 — Where the decode step actually goes: kernel-level breakdown of the shipped TP8 config

Owner: `profile-decode` (delegated by `lead`). Date: **2026-12-15**, Asia/Shanghai.
Tree: `gfx906-vllm` @ `gfx906-opt`; boot provenance in §9.
Every number is measured from a torch-profiler trace, an in-engine probe, or a standalone
microbenchmark on the same 8× MI50 box; nothing is extrapolated without saying so.

**Question.** The adopted shipped configuration (TP8×PP1, Q8_0 Qwen3.8-Flash-Next, FULL
decode cudagraph, env = notes/29 §A + `VLLM_GFX906_Q8_MULTIVEC=1` +
`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`) decodes at **21.43–21.97 ms/step single-stream** and
**55.6–57.5 ms/step at 8 streams**. The per-rank weight-byte floor for one token is
~0.6–1.1 ms, so batch 1 is 20–35× off HBM. Where does the time go: a few big kernels,
thousands of small ones, memory fills, collectives, or host gaps?

---

## 0. TL;DR

1. **The step is fully device-busy and made of ~4–5 comparable blocks — there is no
   single dominant kernel.** At c1 (skew-corrected, §1): **collectives 6.07 ms (26.6 %)**,
   **GEMM/GEMV 7.36 ms (32.2 %, of which 3.78 ms is one fp16 rocblas GDN `out_proj`)**,
   **everything else 7.47 ms (32.7 %)**, attention/indexer 1.62 ms (7.1 %), fills 0.24 ms
   (1.0 %). Measured step: 21.56 ms unprofiled; trace busy 22.83 ms.
2. **It is NOT launch/node bound.** 1996 kernels/step at c1 → 1996 × 1.26 µs =
   **2.51 ms node floor (11 %)**. 811 of the 1996 kernels are norm/elementwise/quantize/
   copy "glue" but take only 3.42 ms (15 %). The rest is kernel execution/latency.
3. **New c1 lever: GDN `out_proj` runs as an fp16 rocblas GEMM at ~35 GB/s** — 36 calls ×
   ~105 µs = **3.78 ms (16.5 % of the c1 step)** and 3.97 ms at c8. The GGUF adapter
   dequantizes `ssm_out` to fp16 for the value-head permutation (the Q8 blocks cannot be
   permuted). Requantizing after the permutation (768 % 32 == 0) or a fast skinny GEMV
   would cut it to ~0.3–0.5 ms → **≈ −3.3…−3.5 ms at both c1 and c8**.
4. **The c8 step is 4–5 families, not one.** c1→c8 deltas (trace, skew-corrected):
   **HC +9.7 ms**, **MoE +7.1 ms**, **collectives +5.4 ms**, other dense GEMM +6.2 ms,
   GDN core +3.6 ms, attention/indexer +1.8 ms, glue +1.9 ms, fills +0.4 ms.
   The two named suspects were checked:
   * **MoE: confirmed a kernel-family switch at 8 rows** — `moe_vec_q` 96×11.4 µs at c1
     → **`moe_q8_0<true>` 48×108.9 µs + `moe_q8_0<false>` 48×48.7 µs** at c8 (c4 still
     vec). The default `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5` lets 8 rows into the grouped
     MMQ prefill path; **`=64`** would force c5–c8 onto the vec path (c1 and 4096-token
     prefill unchanged), expected ≈ **−2…3.5 ms at c8** — one-line arm.
   * **QSA c8 "fused fallback": dead as framed.** Kernel composition is **identical**
     (98 calls, same 8 kernel names) at c1/c4/c8; the native `run_qsa_decode` path is
     disabled in the shipped env (`VLLM_GFX906_QSA_FUSED_PREPARE=0`, plus a
     `not is_current_stream_capturing()` guard) at *all* batch sizes. The one real c8
     QSA regression is the **indexer projection**: `LLGemm1` 6.7 µs (c1) →
     `_small_m_gemv` 13.3 µs (c4) → **`triton_matmul` 112 µs (c8)**, +1.27 ms c8-only.
5. **Collective pricing (trace, skew-corrected): 6.07 / 7.23 / 11.51 ms at c1/c4/c8**
   (26.6 / 20.3 / 19.6 %), vs the in-graph chain L1 floor 3.53 / 4.63 / 7.57 ms.
   99 nccl nodes/step = 96 layer ARs + embedding AR (first node) + PLE AR + logits
   all-gather (last node, `grid=[2,1,1]`, 87/159/278 µs). Steady AR node 46.2 / 56.8 /
   97.2 µs vs L1 36.8 / 48.2 / 78.9 µs → +~10–18 µs/call of peer-arrival skew.
   **No NCCL_ALGO/env win** (§3). The `CUSTOM_AR_PUSH` lever's transfer-only saving is
   bounded by ≈2.2 ms c1 / ≈5.3 ms c8 (up to ~3.1 / ~6.5–7.7 if early-node skew also
   shrinks); the env-ON boot is blocked by a load regression (§8).
6. **Prefill (4096 tokens, P4):** 3519 kernels, kernel-busy **2782 ms** (unprofiled TTFT
   2452.8 ms), of which 560.6 ms is the 99 collectives. **The long collective tail is
   peer-arrival skew, not a big collective**: 68 calls at 0.31–2.8 ms (median 2.24 ms =
   the real 20 MB AR at 9.4 GB/s) + 31 calls at 3.4–34 ms interleaved; the logits
   all-gather is **0.31 ms** (last-token logits only). Replacing all 99 by 2.24 ms gives
   2443.6 ms ≈ unprofiled TTFT 2452.8 ms (0.4 %) → unprofiled prefill is device-busy,
   **true collective share ≈ 222 ms / 9.1 %**, not 20.1 %. Families: expert MoE 630 ms
   (25.8 % corrected; L1 601 ms → +5 % agrees), **rocblas/HC 610 ms (25.0 %; HC alone
   499.8 ms vs L1 335.9 ms → +49 %, unresolved disagreement)**, QSA attention 312.7 ms
   (12.8 %; **`_qsa_sparse_paged_gqa_splitk` 12 × 24.65 ms = 295.8 ms**), GGUF dense
   313.1 ms (12.8 %), AR 222 ms (9.1 %), GDN 213.2 ms (8.7 %), rest ~7 %.
   Fills are 0.7 % (19.1 ms) — as predicted, not a prefill lever.
7. **Ranked fix list** (§8): ① GDN `out_proj` fp16→Q8/fast GEMV ≈ −3.4 ms c1 & c8;
   ② MoE `MIN_TOKENS=64` ≈ −2…3.5 ms c8; ③ custom AR push ≈ −2.2…3.1 ms c1 / −5.3…7.7 ms
   c8 (blocked on load regression); ④ QSA indexer skinny path at 8 rows ≈ −1.1 ms c8;
   ⑤ HC c8 chunking/Q8 ≈ −2…3 ms c8; ⑥ glue fusion ≈ −1–2 ms; ⑦ QSA prefill splitk /
   HC up prefill GEMM are the two prefill candidates to probe next.

---

## 1. Method, provenance and the profiler-skew correction

* **Capture**: torch profiler through vLLM's worker-side profiler, boot arg
  `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/pd",
  "torch_profiler_activities":["CUDA"],"torch_profiler_with_stack":false}'`; one
  `/start_profile` … `/stop_profile` window per cell. CUDA-activity-only (CPU activities
  cost ~0.5–1 ms host per kernel on this stack, notes/16 §0).
* **Cells**: `B1` = 1 request, 512 ids, 16 output tokens; `B4` = 4 simultaneous; `B8` = 8
  simultaneous (pads to the `[8]` graph); `P4` = one 4096-token prompt, 1 output token;
  unprofiled controls `T1`/`T8` (512 ids × 32 out) and `T4` (4096 × 1) in the same boot.
* **Step boundaries**: one FULL cudagraph replay == one decode step; the replay appears as
  a `cuda_runtime` `hipGraphLaunch`. `bench/pd_breakdown.py` anchors steps on those (falls
  back to gap bursts; anchors were found for all traces) and splits kernels
  `[anchor_i, anchor_{i+1})`. `P4` has no graph launches (prefill is eager) and is
  analysed as one whole-trace burst.
* **The profiler skew (important)**: under CUDA-only tracing the 8 rank processes launch
  their graph replays at different times; the **first nccl node of each step** spins
  waiting for the slowest rank. Raw per-step busy at c1 then ranges 22.4–49.3 ms against
  an unprofiled step of 21.56 ms; the first node's raw duration is 73 µs–26.6 ms
  (median 13.3 ms at c1, 17.6 at c4, 13.5 at c8). If the first node is replaced by the
  typical node duration and the difference subtracted, **all 15 c1 steps become
  21.95–23.15 ms** (median 22.83), c4 35.56, c8 58.73 — i.e. the unprofiled step to within
  +2–6 %. The same rank-skew decay inflates the first ~30 AR nodes (c1 75.0 µs vs steady
  46.2 µs; c8 125.2 vs 97.2 µs).
  **All shares below are skew-corrected** (`scratch/pd_adjust.py`); the raw trace's
  52.7 % collective share at c1 is an artifact. Raw per-step tables are in
  `breakdown_B*.txt` / `adjust_B*.txt`.
* **Kernel counts are not affected** by the profiler; durations of non-collective kernels
  appear unaffected (c1 non-collective busy 17.3 ms in the cleanest steps vs
  21.56 − 4.5–5.5 ms AR ≈ 16–17 ms real); the residual +2–6 % is the correction error.
* **GPU busy** is the union of kernel intervals over streams (collectives and compute are
  both on stream 1 in the FULL graph; union == sum).

## 2. HIP graph node cost (the price of every fusion idea)

`scratch/pd_graphbench.py`: one captured HIP graph holding N identical trivial kernels,
replay timed with CUDA events, **clocks sampled from DPM sysfs inside the timing loop**
(the box idles at 930 MHz / 350 MHz; the loaded state is 1725 MHz).

| nodes N | fill_ device | µs/node | add_ device | µs/node |
|---|---:|---:|---:|---:|
| 1 | 11.8 µs | (launch) | 12.5 µs | |
| 16 | 33.0 µs | 2.06 | 35.4 µs | 2.21 |
| 64 | 103.0 µs | 1.61 | 112.8 µs | 1.76 |
| 256 | 384.0 µs | 1.50 | 421.3 µs | 1.65 |
| 1024 | 1301.6 µs | 1.27 | 1456.5 µs | 1.42 |
| 2048 | 2596.0 µs | 1.27 | 2903.3 µs | 1.42 |
| 4096 | 5181.4 µs | 1.26 | 5794.2 µs | 1.41 |

* **1.26 µs/node (fill_) / 1.41 µs/node (add_) at 1725 MHz**, launch intercept 8.9/11.0 µs,
  host replay submission ~6.7 µs, linear to 4096 nodes.
* Published gfx1100/MI350X is 2.75/2.6–2.7 µs/node (notes/39 G1); **MI50 is ~2× cheaper per
  node**. Consequence: 1996 nodes × 1.26 µs = **2.51 ms at c1** (11 %), 2787 × 1.26 µs =
  **3.51 ms at c8** (6 %). The 22 ms / 57 ms steps are **not node-floor bound**; fusing
  1000 kernels can at most save ~1.3 ms of dispatch plus the execution of the removed
  kernels.
* Per-node cost is kernel-dependent: real decode kernels cost 4–110 µs in-graph
  (`quantize_q8_1` 4.1 µs, HC vec kernels 9–27 µs, AR 46–97 µs, GDN packed decode 111 µs,
  `moe_q8_0` 109 µs), so the node floor is a *lower bound* on per-kernel cost, not a
  separate additive term.

## 3. All-reduce environment sweep (is there a free collective win?)

Standalone 8-rank RCCL all-reduce through the same process group, lease-exclusive 8-GPU
window, 200 timed iterations after 20 warmup (`scratch/pd_ar_bench.py`):

| payload | default (Ring) | `NCCL_ALGO=Tree` | `NCCL_PROTO=Simple` | `Tree+Simple` |
|---|---:|---:|---:|---:|
| **5 KB (batch-1 AR)** | **83.84 µs** | 83.52 µs | 137.20 µs | 119.68 µs |
| 10 KB | 84.16 | 121.12 | 136.16 | 120.00 |
| 40 KB (batch-8 AR) | 137.12 | 140.96 | 137.20 | 141.44 |
| 320 KB | 160.40 | 196.80 | 160.80 | 198.32 |
| 10 MB | 939.44 | 1379.68 | 938.72 | 1376.80 |

**Verdict: no env win.** Tree is neutral at 5 KB and costs +44–47 % at ≥10 KB; Simple
costs +64 % at 5 KB. The engine already runs the best of the four. (This is the *eager*
standalone path; in-graph AR is a different regime, §4/§5. The earlier 68 µs / 6.5 ms
figure came from the PyNccl custom communicator; the shipped tree uses the torch PG /
RCCL path, `Using [] all-reduce backends`.)

## 4. Batch-1 decode trace (B1: 1 × 512 ids × 16 out; 1996 kernels/step)

Boot: HEAD `f8aaab7400` (engine code `a154805d8d`), `.so` `b4fe2226cb37`; two-flag adopted
base; `Model loading took 20.31 GiB` ×8, KV 584,612, FULL 2/2→4/4, `Using []`.
Unprofiled controls: **c1 21.56 ms, c8 57.49 ms, 4096-TTFT 2452.8 ms**; quick-probe
attach row on this boot c1 21.441 / c8 55.676 (kfusion-gdn 21.43 / 55.58).

Per-step (skew-corrected; 14 steady steps @ 1996 kernels):

| # | kernels | busy_raw | skew | busy_adj | coll_real | noncol | span | gap_next |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1996 | 44.05 | 21.45 | 22.60 | 5.75 | 16.86 | 46.67 | 46.73 |
| 2 | 1996 | 40.29 | 17.77 | 22.53 | 5.97 | 16.56 | 58.33 | 58.38 |
| 3 | 1996 | 27.11 | 4.02 | 23.10 | 6.09 | 17.01 | 35.26 | 35.31 |
| 4 | 1996 | 22.63 | 0.60 | 22.03 | 4.98 | 17.05 | 25.12 | 25.16 |
| 6 | 1996 | 49.25 | 26.54 | 22.71 | 6.07 | 16.64 | 51.93 | 51.98 |
| 9 | 1996 | 22.85 | 0.03 | 22.83 | 5.30 | 17.52 | 25.37 | 25.42 |
| 12 | 1996 | 22.44 | 0.05 | 22.39 | 5.13 | 17.26 | 25.18 | 25.23 |
| 14 | 1996 | 44.96 | 21.80 | 23.15 | 6.60 | 16.56 | 48.01 | 48.06 |
| **med** | | | | **22.83** | **6.07** | **16.65** | | |

(Full 15-row table in `results/2026-12-14/decode_profile/adjust_B1.txt`.)

**5-way share (skew-corrected median step, 22.83 ms):**

| bucket | ms/step | share | calls/step |
|---|---:|---:|---:|
| collectives | 6.07 | 26.6 % | 99 |
| GEMM/GEMV | 7.36 | 32.2 % | 496 |
| other | 7.47 | 32.7 % | 1174 |
| attention/indexer (incl. GDN 0.69) | 1.62 | 7.1 % | 170 |
| fills | 0.24 | 1.0 % | 57 |

**Fine families (skew-corrected):**

| family | ms/step | share | calls/step | µs/call | what it is |
|---|---:|---:|---:|---:|---|
| gemm_dense | 6.09 | 26.7 % | 352 | 17.3 | Cijk GDN out_proj 3.78 (36×105); mul_mat_vec_q 0.77 (108×7.1); grouped_same_type 0.62 (48×13.0); _hc_gemv 0.50 (98×5.2); row_tile 0.20 (2×102, lm_head + PLE); LLGemm1 0.08 (12) |
| collective | 6.07 | 26.6 % | 99 | 61.3 | 96 layer AR + embedding AR + PLE AR + logits AG (see below) |
| norm_elem | 3.42 | 15.0 % | **811** | 4.2 | quantize_q8_1 0.65 (158×4.1); copyBuffer 0.46 (113×4.0); CUDA-add 0.39 (96×4.1); silu_quant 0.39 (96×4.1); elementwise 0.34 (74); BinaryFunctor 0.24 (60); … |
| hc | 3.18 | 13.9 % | 292 | 10.9 | up_gate<1> 1.18 (96×12.3); down_vec<1> 1.08 (96×11.3); norm 0.90 (94×9.6) |
| moe_expert | 1.27 | 5.6 % | 144 | 8.8 | moe_vec_q 1.09 (96×11.4); weighted_sum 0.19 (48) |
| attention | 0.93 | 4.1 % | 98 | 9.4 | QSA+indexer chain, 8 kernels (see §5) |
| other | 0.84 | 3.7 % | 66 | 12.7 | topkRank 0.76 (48×15.8) |
| gdn | 0.69 | 3.0 % | 72 | 9.7 | mtp_v2 core 0.46 (36×12.8); causal_conv 0.24 (36×6.7) |
| fill | 0.24 | 1.0 % | 57 | 4.2 | FillFunctor<half> 0.20 (49); … |
| ple | 0.03 | 0.1 % | 5 | 6.6 | PLE gate/conv/ngram |

**Top kernels by device time (c1, skew-corrected):** nccl 6.07 ms (99; raw 18.68 incl.
skew) · Cijk GDN out_proj 3.78 (36) · hc_up_gate<1> 1.18 (96) · moe_vec_q 1.09 (96) ·
hc_down_vec<1> 1.08 (96) · hc_norm 0.90 (94) · mul_mat_vec_q 0.77 (108) · topkRank 0.76 (48) ·
quantize_q8_1 0.65 (158) · grouped_same_type 0.62 (48) · _hc_gemv 0.50 (98) · QSA splitk
0.47 (12) · copyBuffer 0.46 (113) · QSA merge 0.10 (12) · … (full list
`adjust_B1.txt`).
**Top by call count:** quantize_q8_1 158 · copyBuffer 113 · mul_mat_vec_q 108 · nccl 99 ·
_hc_gemv 98 · hc_down 96 / hc_up 96 / silu_quant 96 / moe_vec_q 96 / CUDA-add 96 ·
hc_norm 94 · elementwise 74 · BinaryFunctor 60 · fill 49 · topkRank 48 · QSA chain 98.

Kernel-duration histogram (c1): 2–5 µs 1037 calls (4.22 ms); 5–10 µs 371 (2.70); 10–20 µs
433 (5.23); 20–50 µs 74 (3.25); 50–100 µs 38 (2.77); >100 µs 42 (17.31, of which AR ~6).
So the step is a **long chain of small 4–20 µs kernels plus the 99 collectives and 36
~105 µs GDN-out-proj GEMMs** — not thousands of tiny launches, not one big kernel.

**The 99 nccl nodes at c1** (`ncclDevKernel_Generic_4`, all on stream 1):
* 96 layer ARs (`[T,2560]` fp16 = 5 KB at c1, 40 KB at c8) — steady node 46.2 µs median /
  49.8 µs mean;
* **idx 0 = embedding all-reduce** (vocab-parallel embedding; preceded by
  `indexSelectSmallIndex` + `dequantize_block`, before layer 0's first op), 5 KB;
* **PLE AR** at layer 1 (`model.layers.1.ple`; adds to the 10240-wide multi-stream state)
  — one of the early nodes; cannot be tagged by name from the trace;
* **idx 98 = logits all-gather**, `grid=[2,1,1]`, 87.2 / 159.2 / 277.8 µs at c1/c4/c8
  (scales with rows: last-token logits, ~62 KB/rank at c1, ~496 KB at c8).
* no other stable collective; idx 97 median is 44.6 µs (raw max 86.6 is a single step).

**GDN `out_proj` = fp16 rocblas (the c1 surprise).** `_qsa_sparse_paged_gqa_splitk` etc.
aside, the 4th-largest kernel at c1 is `Cijk_Alik_Bljk_HHS_BH_MT64x64x16_SN_…`, 36 calls
× 104–105 µs = **3.78 ms (16.5 % of the step)**, and 3.97 ms at c8 (36×110 µs). It sits
between `rms_norm_gated_gfx906` and the GDN all-reduce, once per GDN layer. Root cause:
the GGUF adapter dequantizes `ssm_out` (`linear_attn.out_proj`) to fp16 so the value heads
can be permuted across TP (`vllm/model_executor/model_loader/gguf_adapters/qwen4_exp.py:
325-344`: "A value head can be narrower than a GGML quant block. Decode this small
projection before permuting columns."). At M=1..8, rocblas's 64-wide tile runs at
~35–38 GB/s (3.93 MB fp16 weight in 105–110 µs); note it is *not* slow at prefill
(0.85 ms/call at M=4096 ≈ 19 TFLOPS, 40.8 ms total).

**Fills at c1**: 57 kernels, 0.24 ms (1.0 %) — `FillFunctor<half>` 49×4.1 µs + 8 others;
no int-fill (`FillFunctor<int>`) at all — the old 268 MB dummy-model fill does not exist
on the real path (confirms moerepack's finding). Fills are not a c1/c8 lever.

## 5. Batch-8 and the c1 → c8 diff (same 48 layers)

B8: 2787 kernels/step; skew-corrected median 58.73 ms (unprofiled control 57.49 ms,
attach row 55.68, kfusion-gdn 55.58 → c8 is a band). B4: 2236 kernels/step,
skew-corrected 35.56 ms, collective 7.23 ms.

**Family deltas c1 → c8 (skew-corrected medians, ms/step):**

| component | c1 | c8 | Δ | what changes |
|---|---:|---:|---:|---|
| collectives | 6.07 | 11.51 | **+5.44** | 96 ARs 5 KB→40 KB: steady node 46.2→97.2 µs; AG 87→278 µs; early nodes 75→125 µs |
| HC (hc + hc_gemv) | 3.68 | 13.41 | **+9.73** | chunked `<4>`: 192×up_gate<4> 4.62 + 192×down_vec<4> 5.11 + 188×norm 1.75; `_hc_gemv`→`_hc_gemv_wide` 0.50→1.91; calls 292→580 |
| MoE (moe_expert + moe_route) | 1.27 | 8.33 | **+7.06** | `moe_vec_q` 96×11.4 µs → **`moe_q8_0<true>` 48×108.9 = 5.23 + `moe_q8_0<false>` 48×48.7 = 2.34** + weighted_sum 0.56 + route 0.38; c4 still vec (96×34.0) |
| dense GEMM other (no Cijk out_proj, no hc_gemv) | 2.17 | 8.28 | **+6.11** | multivec 110×29.0 = 3.19; grouped_multivec 48×38.2 = 1.83; **triton_matmul 12×112.3 = 1.35**; c1's mul_mat_vec_q 108 / grouped 48 → 0 |
| GDN out_proj (Cijk) | 3.78 | 3.97 | +0.19 | unchanged path: 36×105→110 µs |
| GDN core/conv (`gdn`) | 0.69 | 4.26 | **+3.57** | `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2` 36×12.8 µs → `fused_recurrent_gated_delta_rule_gfx906_packed_decode` 36×111 µs (already 4.01 ms at c4 → >1-row switch) |
| attention/indexer (QSA) | 0.93 | 2.75 | +1.82 | same 98 calls & 8 kernels; splitk 12: 39.1→85.2→148.5 µs; mqa_rows 12: 8.1→26.4→50.2; other 6 groups constant ~0.36 ms |
| glue (norm_elem) | 3.42 | 5.32 | +1.90 | 811→1171 calls: CatArrayBatchedCopy 192, count_and_sort_expert_tokens 48, elementwise 147, … |
| fill | 0.24 | 0.62 | +0.38 | 57→152 calls (1.1 % of c8) |
| other / ple | 0.87 | 0.87 | 0 | topkRank 0.76; PLE 0.04 |
| **median step** | **22.83** | **58.73** | **+35.9** | |

**c8 top by device time:** `moe_q8_0<true>` 5.23 · `hc_down_vec<4>` 5.11 · `hc_up_gate<4>`
4.60 · GDN `packed_decode` 4.26 · Cijk GDN out_proj 3.97 · `mul_mat_vec_q8_0_q8_1_multivec`
3.19 (110×29.0) · `moe_q8_0<false>` 2.34 · `_hc_gemv_wide` 1.91 · `grouped_multivec` 1.83
(48×38.2) · `_qsa_sparse_paged_gqa_splitk` 1.78 (12×148.5) · `hc_norm` 1.75 (188×9.3) ·
`triton_matmul` 1.35 (12×112.3) · `moe_weighted_sum` 0.56 · `qsa_mqa_paged_rows` 0.60 ·
`CatArrayBatchedCopy` 1.01 (192×5.3) · `_hc_gemv_wide` … (+ collectives 11.51 outside the
non-collective list).

**The two named c8 suspects, resolved:**
* **MoE kernel switch is real, and it is the MMQ prefill path at 8 rows.** Dispatch:
  `_gguf_moe_use_mmq(type, num_tokens)` uses `VLLM_GGUF_MOE_MMQ_MIN_TOKENS` default **5**
  (`gguf.py:321-325, 1077-1083`); at c4 `num_tokens=4 < 5` → small-row `moe_vec_q`
  (96×34.0 µs = 3.27 ms, up from 1.09 ms at c1 — per-row cost); at c8 `8 ≥ 5` → grouped
  MMQ `moe_q8_0` (`gguf_moe_a8`): w1 48×108.9 + w2 48×48.7 = 7.57 ms + weighted sum.
  c8 MoE total ~8.7 ms vs c1 1.27 ms (**+6.7 ms**). **Arm: `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64`**
  — c1 (1<64) and 4096-token prefill (4096≥64) unchanged; c5–c8 switch to the vec path
  (at 8 rows the vec path should cost ~5–6 ms incl. weighted sum, → **≈ −2…3.5 ms c8**;
  price with `quick_probe --attach` 40 s; the `=64` value is what the held-off
  `MIN_TOKENS` comment suggests and what keeps prefill on MMQ).
* **QSA fused path: no c8 fingerprint.** The `attention` family has the **same 8 kernel
  names and the same 98 calls/step at c1, c4 and c8** — only durations scale with rows:
  `_qsa_sparse_paged_gqa_splitk` 39.1→85.2→148.5 µs, `_qsa_mqa_paged_rows`
  8.1→26.4→50.2 µs; `_qsa_merge_splitk` 8.2/8.4/8.3, `_store_qsa_rows` 4.2/4.1/4.1,
  `_compress_qsa_groups` 4.7, `_qsa_select_ordered_groups` 4.1, `_expand_qsa_indices` 4.1,
  `_build_qsa_metadata` 5.2 are constant. No kernel appears only at c8. Mechanism:
  `qsa.py:769-770` `use_fused_qsa_prepare = getenv("VLLM_GFX906_QSA_FUSED_PREPARE","1") != "0"`
  — the shipped env sets **`VLLM_GFX906_QSA_FUSED_PREPARE=0`**, and the native-path guard
  (`qsa.py:886-898`) additionally requires `num_tokens <= 4` **and
  `not is_current_stream_capturing()`**. So the native `run_qsa_decode` path is disabled
  at all batch sizes in shipped env *and* cannot be captured into a FULL graph even if
  re-enabled; the c4→c8 `attn_done` delta in notes/31 §9.5 was 4 extra rows through the
  generic chain, not a fallback premium (retracted in note 46). **Do not build a ≤4→≤8
  guard arm**; a native-fused arm would need `QSA_FUSED_PREPARE=1` (TP4-era assert
  workaround, unproven at TP8), `<=8`, and capture-safety or eager-only, plus numeric
  gate — a separate phase, not a one-liner.
* **Real QSA c8 regression:** the 12-call indexer projection (`index_qk_proj`, 640×2560
  bf16 replicated): `LLGemm1_kernel` 12×6.7 µs (c1, in gemm_dense 0.08) → `_small_m_gemv`
  12×13.3 µs (c4, 0.16) → **`triton_matmul_kernel` 12×112.3 µs = 1.35 ms (c8)**. From
  `vllm/model_executor/layers/utils.py:679-722`: LLMM1 only for `n == 1`, `_small_m_gemv`
  only for `2 <= n <= 4` → 8 rows falls to `triton_matmul` (64-wide tl.dot tiles, matrix
  cores idle at M=8). Extending the skinny path to n=8 is a small dispatch change;
  expected **≈ −1.1 ms c8**; also seen in the prefill? (no: prefill uses its own path).

**"37.5 ms inefficient kernels" split (c8, from trace non-collective 46.1 ms):**
HC 13.4 (29 %) · dense 10.5 (23 %; Cijk out_proj 3.97 + multivec 3.19 + grouped 1.83 +
triton 1.35 + other) · MoE 8.3 (18 %) · glue 5.3 (12 %) · GDN 4.3 (9 %) · QSA 2.75 (6 %) ·
fill 0.6 (1.3 %) · other ~0.9. It is **4–5 families of 3–13 ms each**, not one.

## 6. 4096-token prefill attribution (P4)

Boot as §4; one request, 4096 ids, 1 output token, `/start_profile` → `/stop_profile`;
**unprofiled TTFT control same boot: 2452.8 ms**. Trace: 3519 kernels, **busy_sum
2782.3 ms, busy_union 2782.2 ms, span 3109.0 ms, occupancy 89.5 %**.

**Collective long tail = peer-arrival skew, not a big collective.** 99 nccl calls,
560.6 ms total:
* **68 calls at 0.31–2.8 ms (median 2.24 ms), total 142.4 ms** — the real 20 MB layer ARs
  (`[4096,2560]` fp16) at 9.4 GB/s effective, consistent with RCCL ~10 GB/s at 10 MB;
* **31 calls at 3.4–34.0 ms, total 418.2 ms** — interleaved per-layer ARs
  (indices 1,6,10,14,18,20,22,26,28,30,36,38,44,46,52,54,58,60,62,66,68,70,74,76,78,82,84,
  86,90,92), each preceded by a normal 39-kernel ≈19 ms compute segment;
* **the logits all-gather is NOT a long call**: last collectives are 2.66 / 2.14 / **0.31 ms**
  (only last-token logits are gathered: ~62 KB/rank). PLE AR is small too.
* Proof this is profiler-induced rank skew: replacing all 99 collectives by 2.24 ms gives
  2782.3 − 560.6 + 99×2.24 = **2443.6 ms ≈ unprofiled TTFT 2452.8 ms (0.4 %)**. So the
  unprofiled prefill is device-busy with no launch gaps; the **true collective share is
  ≈ 222 ms / 9.1 %**, not 20.1 %; the 20.1 % is the artifact. Mechanism: eager prefill
  launches 3500 kernels from 8 host processes; profiler interposition amplifies the host
  launch jitter, and each AR waits for the slowest rank; the skew re-accumulates over the
  next ~19 ms segment. (Under the profiler, +656 ms span and +418 ms AR tail; unprofiled
  TTFT shows none of it.) This supports sched-throughput's piecewise/breakable-graph arm
  (launch jitter → AR skew), and gives **no logits-AG lever**.

**Family table** (`bench/analyze_prefill_profile.py` = moerepack's classifier; my fine
classes via `bench/pd_breakdown.py --whole`; cross-tab in
`scratch/pd_prefill_reconcile.py` → `/tmp/pd/prefill_reconcile.txt`). Trace GPU ms out of
2782.3; "corrected" share = /2444 ms (AR skew removed: non-collective kernels unchanged):

| family (moerepack) | trace ms | raw % | corrected % | my fine classes / kernel names |
|---|---:|---:|---:|---|
| expert moe | 630.1 | 22.6 % | **25.8 %** | moe_expert 547.1 + norm_elem 76.5 (silu_quant 18.3, quantize_q8_1 56.6, count_and_sort…) + moe_route 6.5; `moe_q8_0<true>` 48×7.30 ms = 350.3, `moe_q8_0<false>` 48×3.65 = 175.2, weighted_sum 21.6 |
| rocblas gemm | 610.0 | 21.9 % | **25.0 %** | `MT128x64x16_SN` 97×3.66 = 354.7 (**HC down+inject**) + `MT128x128x32_SN` 96×1.51 = 145.1 (**HC up**) + `MT128x128x16_SE` 48×0.85 = 40.8 (36 GDN out_proj + 12 QSA) + `MT64x64x16_SE` 48×0.96 = 46.3 + `Ailk MT64x64x16` 48×0.48 = 23.1 |
| allreduce/nccl | 560.6 | 20.1 % | **9.1 %** | 99 calls; see above (222 ms true) |
| gguf gemm/gemv | 313.1 | 11.3 % | 12.8 % | `mul_mat_q8_0<false>` 217×1.30 = 283.1 + `<true>` 48×0.62 = 29.7 |
| qsa attention | 312.7 | 11.2 % | 12.8 % | **`_qsa_sparse_paged_gqa_splitk` 12×24.65 = 295.8** + `_qsa_mqa_paged_rows` 12×1.03 + 0.5 |
| gdn chunked | 213.2 | 7.7 % | 8.7 % | `chunk_gated_delta_rule_fwd_kernel_h` 36×4.14 = 149.0; `recompute_w_u` 28.2; `chunk_fwd_kernel_o` 17.5; `merge_16x16_to_64x64_inverse` 5.2; `chunk_scaled_dot_kkt` 4.6; conv/scan 4.8 |
| hc (elementwise) | 94.0 | 3.4 % | 3.8 % | `_hc_combine_norm` 95×0.70 = 66.8; `_hc_gate_mix` 97×0.26 = 25.3 |
| fill/zero | 19.1 | 0.7 % | 0.8 % | `FillFunctor<half>` 470×39 µs = 18.5; `_zero_kv_blocks` 0.19; 517 calls |
| elementwise/copy | 18.6 | 0.7 % | 0.8 % | 683 calls |
| gdn conv/scan | 4.8 | 0.2 % | 0.2 % | |
| ple | 2.9 | 0.1 % | 0.1 % | 6 calls |
| norm / rope / other | 3.3 | 0.1 % | 0.1 % | |
| **sum** | **2782.3** | | **2444** | |

**Reconciliation vs the L1 anchors:**
* **expert MoE: trace 630.1 ms vs L1 601 ms → +4.8 %** (agrees within 5 %; mapping glues
  silu/quant/align into "expert moe" on both sides — my raw moe_expert is 547.1).
* **fills: 19.1 ms vs 15 ms** (0.7–0.8 %): agrees in magnitude; not a lever.
* **HC: trace 499.8 ms vs L1 335.9 ms → +49 %; resolved to one GEMM (with moerepack).**
  Order per HC mix: `_hc_combine_norm` → **Cijk `MT128x64x16_SN`** → `_hc_silu` →
  **Cijk `MT128x128x32_SN`** → `_hc_gate_mix`; `hyperconnection.py::mix/combine_and_mix`
  runs `_hc_project_down(xn)` (down+inject, K=10240, N=336) *before* silu and
  `_hc_project_up(lowrank)` (K=320, N=10240) *after* it. So **down+inject = 3.66 ms/mix
  (7.7 TFLOPS, L1 2.12 ms / 13.3 TF → 1.73× engine-vs-L1 gap)** and **up = 1.51 ms/mix
  (17.8 TF vs L1 1.38 ms / 19.4 TF → close)**. The trace is the engine's real execution;
  the down GEMM is the outlier: different rocBLAS Tensile tile in the engine
  (`MT128x64x16_SN`) vs the tile the L1 row-major `torch.matmul` picked — moerepack's
  hypothesis is the transposed-weight `F.linear(x, W[336,10240])` call form. Reclaimable
  ≈ **147 ms (6.0 % of the prefill)** if the L1 tile/call form is reachable from the
  engine; passed to `hc-opt`. HC total **499.8 ms = 20.4 % of the prefill** stands
  (down+inject 354.7 + up 145.1).
* **dense GGUF: 313.1 ms vs ~240 ms → +30 %**; QSA attention 312.7 ms (not in the L1
  list; dominated by one kernel, 24.65 ms/layer); GDN 213.2 ms.

**Prefill verdict:** the 65 % "unattributed" resolves into **rocblas/HC 25 % (HC 20.4 %)**,
**expert MoE 25.8 %**, **QSA attention 12.8 %**, **GGUF dense 12.8 %**, **AR 9.1 %**,
**GDN 8.7 %**, glue/HC-elem/fill ~5 %. The three >300 ms items are **MoE w1
(`moe_q8_0<true>` 350.3 ms)**, **HC down+inject (354.7 ms)** and **QSA split-k
(`_qsa_sparse_paged_gqa_splitk` 12 × 24.65 = 295.8 ms)**; the top kernel target is QSA
split-k (24.65 ms/layer at ~0.5 TF/GPU, 1–2 % of peak, 12 layers), then the HC down+inject
tile gap (~147 ms). `moerepack` also points kernel-fusion at **QSA splitk + GDN
`chunk_gated_delta_rule_fwd_kernel_h` (149.0 ms / 36 × 4.14 ms)**.

## 7. The ledger: what the step is made of

Skew-corrected trace vs the roofline ledger (`notes/37`, updated `notes/37` rev 3; AR from
this trace; residual = step − AR − (HBM floor + node term)):

| | c1 | c4 | c8 |
|---|---:|---:|---:|
| unprofiled pure step (ms) | 21.95 | 34.53 | 55.58–57.5 |
| **AR, trace skew-corrected (ms)** | **6.07** | **7.23** | **11.51** |
| AR, in-graph chain L1 floor (ms) | 3.53 | 4.63 | 7.57 |
| HBM+node budget term (notes/37) (ms) | 3.60 | 5.28 | 16.31 |
| **residual, inefficient kernels (ms)** | **12.28** | **22.02** | **27.76** |
| trace kernels/step | 1996 | 2236 | 2787 |
| node floor at 1.26 µs/node (ms) | 2.51 | 2.82 | 3.51 |
| glue kernels (`norm_elem`) / share | 811 / 15.0 % | 943 / 11.5 % | 1171 / 9.1 % |

Reading:
* **c1**: ~6.1 ms AR (27 %) + **3.8 ms GDN out_proj fp16** + rest of GEMM ~2.3 ms + HC 3.2
  + glue 3.4 + MoE 1.3 + QSA 0.9 + GDN 0.7 + fill 0.24 + other 0.8 + ~1.7 ms remainder of
  non-collective GEMM. The "12.28 ms residual" is spread over ~9 families; nothing in it
  is launch cost (node floor 2.5 ms, much of which is kernel execution anyway).
* **c8**: AR 11.5 + HC 13.4 + MoE 8.3 + dense 10.5 (incl. out_proj 4.0) + GDN 4.3 + glue
  5.3 + QSA 2.75 + fill 0.6 → the 27.8 ms residual is **HC (≈9.7 of the 35.9 ms c1→c8
  growth), MoE (7.1), dense (6.1), GDN (3.6)** — i.e. four kernel-efficiency problems,
  each a concrete kernel family, plus the AR payload growth (5.4).
* **Not in the step:** fills (1 %), node floor (11 % ceiling, not additive), the QSA fused
  guard, the logits all-gather (0.09 ms c1 / 0.28 ms c8), host gaps (unprofiled kernel-busy
  ≈ step).

## 8. Ranked fix list (expected gain from the trace; arm required where noted)

| # | fix | scope | expected gain | evidence / status |
|---|---|---|---|---|
| ① | **GDN `out_proj`: stop running it as fp16 rocblas.** Fast fp16 row-GEMV (notes/47 L1: 3.78→0.33 ms c1, 3.97→0.57 ms c8); Q8 requant after permutation rejected on numerics (notes/47) | decode c1 **and** c8 (prefill already fine at 0.85 ms/call) | **−3.3…−3.5 ms** → c1 21.9→~18.5 (−16 %), c8 ~55.6→~52 (−6 %); L1 model −3.45/−3.40, **e2e pending** | trace: 36×104–105 µs c1, 36×110 µs c8; attribution confirmed by `gdn-outproj` (notes/47); see §10 |
| ② | **MoE at 8 rows: `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64`** (force c5–c8 onto the small-row vec path; c1 & prefill unchanged) | c8 only (c5–c8) | **predicted −2…3.5 ms; MEASURED: no gain** — combined `hc-mmq` boot c8 55.847 vs control 55.580 (+0.27, within band) | trace: `moe_q8_0` 7.57 ms + route vs `moe_vec_q` 96×34 µs at c4 = 3.27 ms; default min=5 confirmed. The per-route vec path scales ~per-row (c4 34 µs vs c1 11.4 µs), so at 8 rows it lands ≈7–7.5 ms — no better than MMQ. **Estimate retracted**; see §10 |
| ③ | **custom push all-reduce at 8 ranks** (`VLLM_GFX906_CUSTOM_AR_PUSH=1`, ar-fuse) — 2-hop ring → one-shot tree/push | c1 + c8 (+C4) | **−2.2…3.1 ms c1 / −5.3…7.7 ms c8** (transfer-only vs transfer+early-skew) | trace AR 6.07/11.51 vs L1 floor 3.53/7.57; steady node 46/97 µs vs 36.8/78.9. **Blocked on the host-load regression** (flag ON: first weight-load phase 178–185 s vs 30–31 s flag-OFF warm, mechanism open); **no in-graph deadlock observed** — the 00:42 one-rank 99 % GPU spin was the harness import-poisoned RCCL `_refs` all-gather (`import vllm`, notes/45 §7.1), not the push kernel; no AR kernel ever ran in-engine. L1 timing invalid, operator correctness valid, e2e not measured |
| ④ | **QSA indexer projection at 8 rows**: keep `_small_m_gemv`/LLMM1 for n=5..8 instead of `triton_matmul` | c8 only | **≈ −1.1 ms** c8 | trace: 12×112.3 µs triton vs 12×13.3 µs `_small_m_gemv` at c4; dispatch guard in `layers/utils.py:679-722` (`n == 1`, `2 <= n <= 4`) |
| ⑤ | **HC at c8**: (a) a single 8-row `<8>` chunk kernel instead of 2×`<4>` (calls 580→~294); (b) HC-Q8 (hc-opt, default-OFF, L1 −1.9 ms c8) | c8 (a); c1+c8 (b) | (a) ≈ −1.5…2.5 ms c8 (halves 580→~294 calls' dispatch + one chunk of work; execution of 8-row mix may not halve); (b) L1 −0.1 c1 / −1.9 c8, e2e unmeasured | trace HC 13.4 ms c8 (up_gate<4> 4.62 + down_vec<4> 5.11 + norm 1.75 + hc_gemv_wide 1.91); c1 3.68. HC-Q8 needs both weight sets (+0.61 GiB/rank) or mode-keyed dispatch (prefill Q8 1.77× slower) |
| ⑥ | **glue fusion** (811 calls / 3.42 ms c1; 1171 / 5.32 c8): quantize_q8_1 158, copyBuffer 113, CUDA-add 96, silu_quant 96, ⊂ HC/norm/activation pairs | c1 + c8 | ≈ −0.8…1.5 ms c1, ≈ −1.5…2.5 ms c8 (upper bounded by 2.51/3.51 ms node floor + glue time) | trace: 41 % of c1 launches for 15 % of time; each 4.1 µs kernel is mostly dispatch |
| ⑦ | **prefill: fix the HC down+inject call/tile** (`MT128x64x16_SN` 354.7 ms at 7.7 TF vs L1 2.12 ms/mix) and **`_qsa_sparse_paged_gqa_splitk`** (12×24.65 ms = 295.8 ms) | prefill | **measured in `hc-mmq` combined boot: prefill TTFT@4096 2457.8 → 2030.6 ms (−427 ms, +21.0 %)** = HC prefill layout −124 + QSA narrow tile −141…−149 + FLA chunk_h −125 (additive); QSA-alone e2e not separately booted | outcome: notes/49 (QSA spill-bound; narrow tile `block_n=16,num_warps=1` 24.65→11.92 ms/layer L1 = 1.99×), notes/33 HC A/B; see §10 |
| ⑧ | **GDN core multi-row path** (`packed_decode` 36×111 µs c8 vs `mtp_v2` 36×12.8 µs c1; 4.01 ms at c4) | c4–c8 | ≈ −1.5…2 ms c4/c8 if 8 rows reaches c1-like per-row efficiency | trace: 12.8 µs@1 row, 55 µs@4 rows, 111 µs@8 rows; likely chunked 2×4 or per-row scaling — a kernel-efficiency target, not a gain already demonstrated |
| — | **NOT levers:** QSA ≤4→≤8 guard (path off at all M, uncapturable); logits AG (0.09/0.28 ms decode, 0.31 ms prefill); fills (1 %, 0.7 % prefill); NCCL_ALGO/Tree (closed); node count per se (2.5/3.5 ms floor) | | | §2–§6 |

## 9. Artifacts and provenance

* **Engine boot (2026-12-15 01:02–01:09)**: HEAD `f8aaab74008417d4bd75b388dcd058977de028b5`
  (engine code `a154805d8d`), `_C.abi3.so` sha256 `b4fe2226cb378aaf9c7eb32d…`,
  `_rocm_C.abi3.so` `3907faadd49c1e41f228a30c…`; env = notes/29 §A block +
  `VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`;
  flags `--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
  -cc.cudagraph_capture_sizes=[1,2,4,8] --profiler-config {…"torch_profiler_activities":
  ["CUDA"]…}`; port 8100, container `qwen38-ab-pdprof-8100`, 8-GPU lease `pdprof`
  (released 01:09:13, rocm 0 %, 0 containers).
  Guard lines: `Model loading took 20.31 GiB` ×8, no `Estimated … offload`,
  `GPU KV cache size: 584,612 tokens` (2.23×), `Capturing CUDA graphs (FULL): 2/2` then
  `4/4`, `Using [] all-reduce backends`, profiler config accepted
  (`ProfilerConfig(profiler='torch', torch_profiler_activities=['CUDA'],
  torch_profiler_with_stack=False)`), 0 interposition warnings in the log.
* **Profiler dir** `/tmp/pd` → traces `{V1,B1,B4,B8,P4}_*rank{0..7}*.pt.trace.json.gz`
  + `*.profiler_out.txt`. Rank0 copies, client json, breakdown/adjust outputs, provenance:
  `results/2026-12-14/decode_profile/`.
* **Scripts**: `bench/pd_breakdown.py` (anchors, union-busy, families, `--whole`);
  `scratch/pd_adjust.py` (skew correction, nccl index profile);
  `scratch/pd_c1c8_diff.py`, `scratch/pd_qsa_table.py`, `scratch/pd_prefill_reconcile.py`,
  `scratch/pd_report_numbers.py`; `scratch/pd_client.py`, `scratch/pd_run.sh`,
  `scratch/pd_burst.sh`, `scratch/pd_RUNBOOK.md`, `scratch/pd_CHECKLIST.md`;
  microbenchmarks `scratch/pd_graphbench.py`, `scratch/pd_ar_bench.py`.
* **Other raw results**: `results/2026-12-14/decode_profile/graphbench*.json|log`,
  `ar_*.json|txt`, `adjust_B*.txt|json`, `breakdown_B*.txt|json`, `qsa_c1c4c8.txt`,
  `prefill_reconcile.txt`, `B1/B4/B8/P4/T1/T4/T8/V1_client.json`, `boot_provenance.txt`.
* **Not covered by this note** (status after the session, see §10): (i) the
  `VLLM_QWEN4EXP_HC_Q8` / `CUSTOM_AR_PUSH` env-ON e2e rows are owned by their agents;
  (ii) c8 MoE `MIN_TOKENS=64` and prefill HC/QSA arms were subsequently measured in the
  combined `hc-mmq` boot (§10); the QSA indexer n=8 dispatch is still unarmed;
  (iii) a CPU-activity trace (`["CPU","CUDA"]`) was not taken — per-session activities
  cannot be changed through `profiler_kwargs` (torch enums), and the decode graph replay
  launches everything under one `hipGraphLaunch`, so per-op host attribution would need
  a separate boot and would not decompose the graph beyond `busy` vs `span`.


---

## 10. Post-note follow-ups (2026-12-15 02:00–03:00; not part of the trace work)

This note is the trace record for boot HEAD `f8aaab7400` (two-flag base, non-MTP).
Later work by other owners changed some forward-looking statuses; they are recorded here
so the note and `notes/37`/`notes/49`/`notes/45`/`notes/33` agree. Numbers of §4–§6 are
unchanged.

* **① GDN `out_proj` — attribution confirmed, L1 fix measured, e2e pending.**
  `gdn-outproj` (notes/47, draft) independently attributed the 36-call `Cijk…HHS` to
  `linear_attn.out_proj` and L1-tested a fast fp16 row-GEMV: **3.78 → 0.33 ms c1,
  3.97 → 0.57 ms c8** → model **−3.45 / −3.40 ms** → c1 ~17.98 ms, c8 ~52.18 ms;
  e2e gate c1 ≤18.5, c8 ≤52.5. Q8 requant after permutation was rejected on numerics
  (M=8 relL2 26× worse); prefill GDN out_proj stays rocblas fp16 (40.8 ms = 1.7 % of
  prefill). My trace number (3.78/3.97 ms, 36×105/110 µs) stands.
* **② MoE `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` — measured, no gain; prediction retracted.**
  The combined `hc-mmq` boot (sha `77f688818c`, env_sha `0f74af27`; two-flag base +
  `QSA_PREFILL_NARROW=1` + `HC_PREFILL_LAYOUT=1` + `FLA_CHUNK_H_TILE=16x4` +
  `MOE_MMQ_MIN_TOKENS=64`) measured **c8 55.847 ms vs control 55.580 (+0.27 ms, within
  band)**; c1 23.213 (+1.78) is attributed by exclusion to non-QSA combined flags
  (isolation pending; MIN_TOKENS cannot affect c1, 1 < 64). So the −2…3.5 ms c8 estimate
  in §8 is **retracted**: at 8 rows the per-route `moe_vec_q` path scales ~per-row
  (c4 34 µs vs c1 11.4 µs → ~7–7.5 ms at 8 rows) and lands no better than MMQ. 8-row
  MoE is 7.95 ms, so the ceiling for this lever was ≤~2 ms; it is worth ~0.
* **④ QSA indexer n=8 (`triton_matmul` 1.35 ms c8) — still open**; no dispatch change
  landed in the tree as of 03:00. Keep as the cheap c8 arm (extend `_small_m_gemv` to
  n=5..8 in `layers/utils.py:679-722`).
* **⑦ Prefill HC + QSA — both measured in the combined `hc-mmq` boot.** `hc-mmq`:
  **prefill_4096 1666.5 → 2017.1 t/s; TTFT@4096 2457.8 → 2030.6 ms (−427.2 ms, +21.0 %)**.
  Additive attribution: HC prefill layout **−124 ms** A/B (my estimate −147 ms from the
  down+inject tile; same order), QSA narrow tile **−141…−149 ms** e2e (note 49: the
  24.65 ms/layer is spill-bound in the generic gfx906 arm — 256 VGPR + 952 B scratch,
  20 % issue efficiency; TP8 `group_size=3` was not covered by the old narrow rule;
  `block_n=16, num_warps=1` + `iterative-ilp` = 11.92 ms/layer L1 = 1.99×, spills
  474→0), FLA chunk_h −125 ms; measured −427 = 29–37 ms better than the sum → no
  masking. QSA-alone e2e was not separately booted. Combined arm is not adopted as base
  (decode c1 +1.78 attributed by exclusion, isolation pending). So the note's two
  ">300 ms" prefill targets were both real: HC down+inject tile gap (notes/33/49) and
  QSA split-k spill (notes/49).
* **③ push-8 custom AR — e2e NOT measured; blocked on the host-load regression; no
  in-graph deadlock observed.** Two warm retries (02:02, 02:16–02:21; cache confirmed
  196–197 GB) engaged the push path at init but never finished loading: first
  weight-load phase **178–185 s vs 30–31 s** in flag-OFF warm boots (`kfusion-gdn`,
  `pdprof`, `hc-mmq`), 0/8 `Model loading took` at the 5-min cut, second pass stalled.
  No AR runs during weight loading, so the push kernel never launched — the flag itself
  slows the host load, mechanism open. **The 00:42 one-rank 99 % GPU spin was the
  standalone harness's import-poisoned RCCL `_refs` all-gather (96 × ~1.5 s after
  `import vllm`; notes/45 §7.1), not the push kernel**; the push kernel never
  deadlocked in any run, no AR kernel ever ran in-engine, L1 timing is invalid and
  operator correctness valid. **No `['CUSTOM']` node data exists**; the AR budget in
  §4/§7 stays the trace **6.07 / 7.23 / 11.51 ms**; the transfer-only ceiling
  (−2.2 / −5.3 ms) and optimistic ceiling (−3.1 / −6.5…−7.7 ms) remain unmeasured
  potential. **Base caveat**: both retries were on the build#2 `/tmp` base
  `b4fe2226cb37`, never on the fixed final `.so ff25938d2c7d` — the AR push csrc
  stays in the tree/final `.so` (only the grouped-multivec csrc was reverted), so
  push-8 was never tested on the final config; any future retry must be on the
  final config vs `tp8final`. Status: notes/45 §8 (`d01ec75b65`), §0.3/§4
  (`d617fcf30c`).
* **MTP**: notes/41/09 now carry measured MTP results (c1 +43.4 %/+77.6 %, c5–c8 ~−55 %,
  single-stream only). That is a different decode regime; all §4–§7 numbers here are the
  non-MTP shipped base at `f8aaab7400`.


---

## 11. Coherent final-binary re-take (2026-12-15 04:18–04:23; boot `tp8prof`)

The c8 family map of §5 was measured on the **build#2** base (`b4fe2226cb37`), whose
batch-8 decode outputs were corrupt (rows 5–8); notes/37 rev 5.10 voided the c8 timing
column. This section is the **coherent re-take on the fixed binary** (`.so ff25938d2c7d`,
engine `95bee55420`, csrc/build `d8c175c0f0`) with the **final adopted env/flags**
(`VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`, `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`,
`VLLM_GFX906_QSA_PREFILL_NARROW=1`, `VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`,
`VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`, `GDN_GROUPED_MMVQ` M=1-only, `[1..8]` split decode
grid; ENV verbatim from `logs/tp8final/venue_note.md`), taken after the final matrix boot
was down, on a flagged warm boot (`tp8prof`, port 8100, `--profiler-config` CUDA-only,
`torch_profiler_dir=/tmp/pd_final`). Method identical to §1 (`pd_final.sh`: warmup,
unprofiled T1/T8, `/start_profile` F1/F8/F8b, `pd_breakdown` + `pd_adjust` skew correction).

**Boot provenance**: 04:18:07 start → 04:20:27 ready; `/start_profile` GET = **405**; KV
**592,596** (2.26×); `Model loading took 20.31 GiB` ×8 (61.3–61.8 s warm); FULL capture
**2/2 + 8/8**; `Using [] all-reduce`; `Profiler with mode 'torch'` warning; zero offload.
Teardown 04:23:36: container removed, lease `tp8prof` released, `docker ps` empty, 8/8 GPUs
rocm 0 %. Artifacts: `logs/tp8final/trace/` (24 trace gz = F1/F8/F8b × 8 ranks, client
JSONs, `breakdown_*`/`adjust_*`/`analyze_*`/`diff_F1F8.*`/`summary_F1F8.md`/`provenance.txt`).

**Workload**: 128-token prompts (Qwen filler, identical across streams, temperature 0),
16 output tokens for the traces (15 decode steps; 12–13 steady), 32 output for the
unprofiled controls. Trace: **F1 = 1996 kernels/step** (same count as build#2);
**F8 = 3003 kernels/step** (+216 vs 2787 — GDN in-proj ungrouped at M>1).

**Unprofiled controls (same boot/window)**: T1 **17.858 / 18.115** (mean 17.986) ms;
T8 **50.441 / 50.494** (mean **50.468** ms, agg 158.5 tok/s). Matrix cells for reference:
attach `tp8final` c1 17.867 / c8 **52.195** (512-in/128-out); ladder c1 17.89 / c8 **52.97**
(512-in/256-out); churn b8 50.70. **The 1.7–2.5 ms c8 spread between 128-in and 512-in is
prompt/routing-dependent MoE** — see caveat below; c1 does not move (17.86–18.11 ≈ 17.89).

**Trace overview (skew-corrected)**: F1 busy_adj **19.05** ms (AR 5.93, noncol 13.20;
control−busy = −1.06); F8 busy_adj **51.83** ms (F8b 51.96; AR 11.22, noncol 40.50;
gap −1.36). Node floor 2.51 / 3.78 ms (1.26 µs/node).

**Family map — coherent final binary (skew-corrected medians, ms/step):**

| family | c1 ms | c1 share | c1 calls | c8 ms | c8 share | c8 calls | Δ c8−c1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| collective | 5.93 | 31.1 % | 99 | 11.22 | 21.6 % | 99 | +5.29 |
| hc | 3.17 | 16.6 % | 292 | 11.48 | 22.1 % | 580 | +8.31 |
| gemm_dense | **2.71** | 14.2 % | 352 | **9.24** | 17.8 % | 460 | +6.54 |
| norm_elem | 3.39 | 17.8 % | 811 | 5.75 | 11.1 % | 1279 | +2.36 |
| moe_expert | 1.26 | 6.6 % | 144 | **5.28** | 10.2 % | 144 | +4.01 |
| gdn | 0.68 | 3.6 % | 72 | 4.23 | 8.2 % | 72 | +3.54 |
| attention | 0.88 | 4.6 % | 98 | 2.67 | 5.2 % | 98 | +1.79 |
| other | 0.83 | 4.3 % | 66 | 0.77 | 1.5 % | 66 | −0.05 |
| fill | 0.23 | 1.2 % | 57 | 0.62 | 1.2 % | 152 | +0.39 |
| moe_route | 0.00 | 0.0 % | 0 | 0.38 | 0.7 % | 48 | +0.38 |
| ple | 0.03 | 0.2 % | 5 | 0.04 | 0.1 % | 5 | +0.01 |

5-way: c1 = other 7.41 (38.9 %), GEMM/GEMV 3.97 (20.9 %), collectives 5.93 (31.1 %),
attn/indexer 1.57 (8.2 %), fills 0.23; c8 = other 18.42 (35.5 %), GEMM/GEMV 14.52 (28.0 %),
collectives 11.22 (21.6 %), attn/indexer 6.90 (13.3 %), fills 0.62.
Top c8 kernels: `mul_mat_vec_q8_0_q8_1_multivec` 254×20.7 µs = **5.27** (144 extra GDN
in-proj GEMVs); `hc_down_vec<4>` 192×26.7 = 5.13; `hc_up_gate<4>` 192×23.8 = 4.57; FLA GDN
`packed_decode` 73 calls = 4.23 (`void` entry in the top table; family total = gdn);
`moe_q8_0<true>` 48×74.4 = 3.57; `_hc_gemv_wide` **134**×20.1 = 2.69 (98 HC lowrank + **36
GDN out_proj**); `hc_norm` 188×9.3 = 1.75; QSA `splitk` 12×142.0 = 1.70; `moe_q8_0<false>`
48×26.8 = 1.29; `quantize_q8_1` 266×4.0 = 1.07; topkRank 48×14.4 = 0.69; QSA `mqa_rows`
12×50.5 = 0.61.

**What the adopted levers did (vs the build#2 trace map; c1 valid then):**
* **c1: gemm_dense 6.09 → 2.71 (−3.38).** The 36 `Cijk…HHS` GDN `out_proj` calls
  (3.78 ms) are gone; `_hc_gemv_kernel` grew 98 → **134** calls / 0.50 → 0.80 ms = HC
  lowrank 0.50 + GDN out_proj 36 calls ≈ **0.30 ms** (8.4 µs/call). Everything else within
  ±0.05 ms (hc 3.18→3.17, moe 1.27→1.26, gdn 0.69→0.68, attn 0.93→0.88); AR 6.07→5.93.
  Total trace busy 22.83 → 19.05.
* **c8: gemm_dense 12.44 → 9.24 (−3.20).** out_proj 3.97 → ≈0.78 (inside
  `_hc_gemv_wide` 98→134 calls, 1.91→2.69 = HC 1.91 + 36 out_proj ≈0.78 at 21.7 µs/call);
  QSA indexer `triton_matmul` 12×112.3 → `_small_m_gemv` 12×~13 µs (−1.19);
  `grouped_multivec` 48×1.83 gone and `multivec` 110→254 calls / 3.19→5.27 (+2.08) as
  GDN in-proj is ungrouped at M>1; `grouped_same_type` 48→12 calls (0.83); norm_elem
  5.32→5.75 (+0.43; quantize 158→266 calls). Kernels 2787→3003.
* **c8 MoE 7.95 → 5.28 — routing-dependent, not a lever.** Same kernel set
  (`moe_q8_0<true>` 48 + `<false>` 48); per-call 108.9→74.4 and 48.7→26.8 µs. The old B8
  trace had rows 5–8 corrupted → dispersed expert routing; with coherent identical
  128-token prompts all 8 streams decode the same tokens and coalesce onto one expert set
  (10 experts × 8 rows). The matrix 512-prompt c8 cells (52.20–52.97) sit 1.7–2.5 ms above
  the 128-prompt T8 (50.47) — that spread is routing/prompt-dependent MoE (+ possible
  minor context term); a heterogeneous real 8-stream batch should approach the old 7–8 ms
  MoE. So: **50.47 / 5.28 MoE is the homogeneous-128-prompt map; matrix headline c8
  52.195–52.97; the family breakdown of the ~2 ms gap is not in the traced families'
  128→512 delta** (attention +0.08 only) → attributed to MoE routing (unconfirmed by
  direct route counts; trace has no routing data).
* hc 11.50→11.48, gdn 4.26→4.23, attention 2.75→2.67, fill 0.62→0.62 unchanged (the HC
  prefill layout is M-gated ≥2048 rows → no decode effect); AR 11.51→11.22.

**c8 wall/gap arithmetic on the coherent base (notes/37 §8 form; byte set unchanged:**
7.094 GB → 9.22 ms @769; c1 2.766 GB → 3.60 ms):
| term | c1 | c8 |
|---|---:|---:|
| unprofiled step (ms) | 17.99 | 50.47 |
| AR, trace skew-corrected (ms) | 5.93 | 11.22 |
| HBM floor, byte set @769 GB/s (ms) | 3.60 | 9.22 |
| node floor, 1.26 µs × kernels (ms) | 2.51 | 3.78 |
| **kernel block = step − AR − HBM − nodes (ms)** | **5.95** | **26.24** |
| kernel block bandwidth (GB/s) | 465 | 270 |
| trace noncol (busy_adj − AR) (ms) | 13.20 | 40.50 |
| trace noncol − HBM − nodes (ms) | 7.09 | 27.49 |
| trace busy_adj − control (ms) | +1.06 | +1.36 |
Build#2 map: c8 kernel block 32.05 ms / 221 GB/s → **26.24 ms / 270 GB/s (−5.81)**; c1
kernel block 9.17 → 5.95. Versus fixed control `iso-revert` (21.478 / 56.66): −3.49 / −6.19.

* **c1 match to matrix**: T1 17.99 ≈ attach 17.867 / ladder 17.89 (Δ ≤ 0.13 ms, within the
  profiler/run-order band).
* **Caveat**: 50.47 is the 128-token-prompt c8; the matrix c8 headline is 52.195 (attach) /
  52.97 (ladder). Use the matrix rows for throughput claims and this family map for
  "where the time goes" at 128-prompt c8 (MoE 5.28; add ~1.7–2.5 ms to MoE for the
  512-prompt/heterogeneous case).

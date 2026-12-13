# 12 — Gap analysis: llama.cpp `gfx906-opt` catalogue vs the base `ttdxq/gfx906-vllm` @ `gfx906/main`

**Inputs.** (a) `/home/powerfulghost/qwen38-flash-next/llama.cpp` @ `gfx906-opt 9e8fd6141`
(catalogue in [`02_llamacpp_catalogue.md`](02_llamacpp_catalogue.md), numbers in
[`02_measured_baseline.md`](02_measured_baseline.md)); (b) `/home/powerfulghost/dsh_inference_optimize/gfx906-vllm`
@ `origin/gfx906/main` = `2d34adc8c` (12 444 commits), read directly from the working tree.
Analysis only — nothing was built or run, neither tree was modified.

**Headline.** The base is *not* a stock vLLM. It already contains an independently-developed gfx906 kernel set for
exactly this model family (Qwen4Exp = QSA + Gated DeltaNet + Hyper-Connections + 512-expert MoE), including a
**native sparse attention path** (the fork's T11), a **fused gfx906 HC chain** (T3), **fused GDN decode with
elided state gather** (T6+T7), **grouped multi-weight Q8_0 MMVQ** (T1.4), a **q8_1 activation cache** (T1.5),
**push-based PCIe all-reduce** (T2) and a **hand-written gfx906 prefill-attention kernel**. Of the fork's 16
techniques, **11 are already present, 1 is structurally impossible to port (NVIDIA-only files), and the 4 that
remain are Q8_0-weight-layout / MoE-GEMV / top-k / indexer-tile items** — all of them on the *decode* path that the
base has tuned for K-quants, not for Q8_0. That is the whole gap.

One correction to the mission brief: **`csrc/qwen4_exp/hc_up_gate_mix.cu` and `hc_down_silu.cu` are SM100
(Blackwell) kernels**, not the gfx906 HC path — `hc_up_gate_mix.cu:1-30` is tcgen05/TMA/TMEM code and
`hc_up_gate_mix.cu:607` asserts `prop->major == 10`. The gfx906 HC path is `csrc/rocm/skinny_gemms_llmm1.cu:175`
`qwen4exp_hc_mix`, which is *more* fused than the fork's two kernels (see T3 below).

---

## 0. Legend

* **status**: `PRESENT` (mechanism exists and is default-on) · `PARTIAL` (the right idea exists but the specific
  mechanism/shape coverage does not) · `ABSENT` · `N/A` (the llama.cpp problem does not exist in vLLM).
* **basis**: `FORK-MEASURED` = transfers because the mechanism is identical; `ESTIMATE` = first-principles or
  analogy, must be measured. Numbers in `%` are end-to-end for *our* workload unless stated.
* Our workload: #1 single-stream 128k decode, #2 128k prefill, #3 2–4×128k throughput.
  Weights: **Q8_0, 191 GB, 512 experts, top-11, hidden 2560, expert-inter 640, 20 M-row n-gram table, MTP 1**.

---

## 1. Verdict table (all 16 + the two dropped ones)

| ID | Name | ttdxq status | Where it lives in ttdxq | Gap |
|---|---|---|---|---|
| T1.1 | repacked Q8_0 layout + dp4a GEMV/GEMM | **PARTIAL** | `csrc/quantization/gguf/mmvq.cuh:159,168,272`, `gguf_kernel.cu:399,1317,3041`, `vecdotq.cuh:165` (dp4a) | no weight repack at all: canonical `block_q8_0` 34 B stride, scale interleaved per block. No two-plane scale block, no +16 B de-alias. GEMM tile is stock llama.cpp MMQ |
| T1.2 | parallel host repack | **N/A** (nothing to repack) | only `ggml_repack_iq4_xs_to_q8_0` `gguf_kernel.cu:480`, off by default `gguf.py:117` | — |
| T1.3 | fused up/gate GLU dual accumulator | **PARTIAL** | gate/up is one `MergedColumnParallelLinear` → one MMVQ; `VLLM_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN` `gguf.py:78` fuses act+down, not up∥gate | no dual-accumulator variant for the *separate* `q/k/v`-style groups (see T1.4) |
| T1.4 | `q8_multi`: N matvecs, 1 launch | **PRESENT** | `ggml_mul_mat_vec_q8_qkv3` `gguf_kernel.cu:2748` (kernel `:2490`), `..._grouped_same_type` `:2676`; python `gguf.py:1496,1541`; flags `gguf.py:104,106` (grouped=ON, qkv3=OFF) | qkv3 is gated to Q4_K/Q5_K+Q6_K (`gguf.py:1500`), so **Q8_0 triplets never use it** |
| T1.5 | q8_1 activation cache | **PRESENT** | `_quantize_row_q8_1_cached`, `VLLM_GGUF_SHARDED_MMVQ_Q8_CACHE` ON `gguf.py:103`, `VLLM_GGUF_Q8_1_BUFFER_CACHE` `gguf.py:89` | — |
| T1.6 | Q8_0 c=1 shape→mapping ladder | **PARTIAL** | `mul_mat_vec_q8_0_q8_1_row_tile_cuda` `mmvq.cuh:272`, rows-per-**wave** 2/4, gfx906 default 4, only `rows ≥ 2048` (`gguf_kernel.cu:1043,1059,1317`); `VLLM_GGUF_Q8_0_M1_SPECIALIZE` `mmvq.cuh:281` | fork's `<1,1>` = 1 row / 64-thread block, grid = ne01, for **every** ne00>1024. ttdxq has "4 rows per wavefront" (loses the per-row wave independence) and only above 2048 rows |
| T1.7 | MoE down matvec + weighted reduce | **PRESENT** | `ggml_moe_a8` `gguf_kernel.cu:3122`, `moe_vec_q8_0_q8_1_cuda` `:3355` (llama.cpp's moe_vec folds the weighted accumulate) | — |
| T2 | custom PCIe all-reduce | **PRESENT (TP2)** | `csrc/custom_all_reduce.cu:34-46` (`VLLM_CAR_PUSH` default **1**), kernel `custom_all_reduce.cuh:31-67`; gate `custom_all_reduce.py:525` | only `world_size == 2` or `fully_connected`; 4+ PCIe ranks warn+disable (`:279`); 8 MB cap (`:141`); no two-shot |
| T3 | HC chain fusion | **PRESENT (≤4 rows)** | `qwen4exp_hc_mix` `csrc/rocm/skinny_gemms_llmm1.cu:175` (3 kernels for combine+norm+down+silu+up+gate-mix), `torch_bindings.cpp:22`, python `amd/hyperconnection.py:281,325`; Triton fallback `amd/ops/hc.py:126,267` | rows > 4 falls back to 5–6 Triton launches; fp16 only |
| T4 | GCN F32 mat-vec family | **PARTIAL** | `_hc_gemv` Triton CTA-per-row `amd/low_latency_gemm.py:16`; `qwen4_exp_gemv_gfx906` `:65` (GDN out-proj, `ENABLE...` default ON `envs.py:1603`) | no ladder for the router (2560×512) or any thin op outside the two hard-coded shapes; GDN β/α do not exist as separate matvecs (merged `in_proj`) |
| T5 | SIGMOID→MUL→ADD | **N/A** | already inside `hc_norm_kernel`/`hc_up_gate_kernel` (`skinny_gemms_llmm1.cu:90,139`) and Triton `hc_combine_norm` | — |
| T6 | conv step fusion | **PRESENT** | `causal_conv1d_gfx906_decode_update` `csrc/mamba/gfx906_decode_kernels.cu:37`, and `causal_conv1d_recurrent_..._packed_decode` `:3067` fuses conv **into** the GDN kernel | — |
| T7 | GDN state gather elision | **PRESENT** | `fused_sigmoid_gating_delta_rule_gfx906_indexed_decode` `:391` takes `state_indices` directly; conv side takes `conv_state_indices` `:37` | — |
| T8 | wide-router top-k by rank | **ABSENT** | `csrc/moe/topk_softmax_kernels.cu:300,359` (insertion/topk-one-per-thread), `moeTopKFuncs.cuh` (Yuksel), `grouped_topk_kernels.cu` (DeepSeek group mask) | no rank formulation anywhere |
| T9 | elementwise chain fusion | **N/A** | CUDA-graph + torch.compile; the hot chains are already hand-fused (`hc_combine_norm`, `hc_gate_mix`, GDN `sigmoid_gating`) | — |
| T10 | streamed indexer top-k | **PRESENT** | `qsa_select_paged_tokens` chunks rows by `_LOGITS_WORKSPACE_BYTES` `qsa.py:1453`; scoring reads the paged pool cache in place `:213`; `825bd7ab2` skips scoring when all groups fit | — |
| T11 | sparse attention gather | **PRESENT** | `qsa_sparse_paged_attention` `qsa.py:1573` + split-k kernel `:529`, gathers through `logical_indices` (int32, `-1` = dead) with `block_table` mapping; prefill uses the same kernel | — |
| T13 | mixed TP×PP + big-msg AR | **PARTIAL** | TP support in vLLM (`--tensor-parallel-size/--pipeline-parallel-size`); AR side as T2 | nothing to port; it is a deployment/config experiment |
| T14 | indexer pool table read in place | **PRESENT** | the compressed-key cache is paged and read in place (`qsa.py:213`), no gather, no f32 widening | — |
| T15 | indexer decode 1 key / warp | **PARTIAL** | `_qsa_mqa_paged_rows_kernel` `qsa.py:213`, gfx906 profile `(rows, BLOCK_N=32, 4 warps)` at `:1257`; profiles table `_ROWS_KERNEL_PROFILES` | 32 keys per program over 4 warps ≈ 8 keys/warp — exactly the fork's *pre-fix* geometry |
| T16 | per-iteration prompt budget | **N/A** | vLLM *is* the reference (`max_num_batched_tokens`) | — |
| E16.6/E16.3a | retracted experiments | **N/A** | — | — |

---

## 2. Ranked port list

Ranking = (expected value for #1 decode / #2 prefill) ÷ cost, with the evidence quality of the mechanism as a
tiebreak. Every item lists the exact file to modify in *our* tree (`gfx906-vllm`, paths relative to it).

### 1. T1.1-GEMM — Q8_0 tiled GEMM on a repacked, de-aliased two-plane weight layout  ← the prefill win
**Current state (ttdxq).** Q8_0 prefill does not have a repack. The MMQ path is llama.cpp's `mmq.cuh` reading
canonical `block_q8_0` (34 B/block, scale adjacent to payload) via `ggml_mul_mat_q8_0_q8_1_cuda`
(`csrc/quantization/gguf/gguf_kernel.cu:3041`), with dp4a in `vecdotq.cuh:165`. The only "prepack" in the tree is
the *opposite* direction (`repack_iq4_xs_to_q8_0`, `:480`, default off) and the tree carries a measured note that
the repacked q8_0 decode reaches only **300–360 GB/s of effective (original-byte) bandwidth on gfx906** vs 440–600
for native 4-bit (`gguf.py:113-116`) — i.e. their q8_0 kernels are bandwidth-bound, not layout-starved, *at decode*.
**Gap.** Exactly the fork's T1.1: (i) `qs` plane with `qs_stride = ne0 + (16 if ne0%128==0)`; (ii) a separate f16
`d` plane indexed `row*n_blocks+block` so one row's scales are contiguous; (iii) a 64×128×128 dp4a tile with
`BM=64, BN=128, BK=4` sub-blocks, 256 threads, ≈30 KiB LDS, double-buffered LDS staging. The de-alias bump is what
makes the wide GEMM read the 8 HBM channels evenly; the scale plane is what lets a matvec keep 4 rows/lane.
**Expected gain.** `FORK-MEASURED` +34% pp4096 (1092→1468 t/s) and +2.2% tg128 for the Q8_0 step alone. Transfer is
**partial**: the fork's baseline was llama.cpp's generic `mmvf/mmq`, vLLM's is already dp4a+LDS-tiled. Mark
**ESTIMATE +10–25% at pp4096-equivalent, +1–2% decode**; the prefill number is our #2 priority and a 128k prefill
is ~4096-token chunks × 32, so this is the largest absolute second-saver available.
**Cost.** 6–8 d. New HIP: one GEMM kernel + host repack + a `create_weights`/`process_weights_after_loading` pair.
Files: `csrc/quantization/gguf/mmq.cuh` (new `mmq_gemm_q8_0_repacked`), `csrc/quantization/gguf/gguf_kernel.cu`
(new op + dispatch), `vllm/model_executor/layers/quantization/gguf.py` (layout choice + call site ~`:1136`),
new `vllm/model_executor/layers/quantization/gguf_q8_0_repack.py` (host repack, `ThreadPoolExecutor`).
**Risk.** MED. Byte-neutral (same size ±16 B/row) but it doubles *host* staging during load; the fork burned four
commits here (`eec26c546`, `4cde92f81`) on d-plane offsets that "looked clean" while corrupting. Kill-switch is
natural: `VLLM_GGUF_Q8_0_REPACK=0` keeps the canonical layout (the tree already has this pattern for
`VLLM_GGUF_REPACK_IQ4_XS_TO_Q8_0`).
**Cheapest test.** Kernel-level: `M ∈ {512, 2048, 4096}`, `K=2560`, `N ∈ {2560, 10240, 248320}`, i.e.
`bench/` a single `ggml_mul_mat_a8` call vs the new op on the same weights; metric = µs and effective GB/s, plus
`max|Δ|` against `ggml_dequantize`+`x@w.T` (must be `≤ 1e-3` rel). Module-level: one dense `Qwen4Exp` layer's
`gate_up_proj` at 4096 tokens.

### 2. T1.6 + T1.3-MoE — Q8_0 MoE decode GEMV: one wavefront per row, plus a dual-accumulator up∥gate  ← the decode win
**Current state.** `moe_vec_q8_0_q8_1_cuda` (`gguf_kernel.cu:3355`, kernels in `moe_vec.cuh`) — llama.cpp's
`moe_vec`, i.e. the exact kernel the fork *replaced* with `mul_mat_vec_repacked_id1<4,2,2>` and
`<8,4,true,32,true>`. Dense Q8_0 decode has the `row_tile` wave variant (`mmvq.cuh:272`) but only for `rows≥2048`
(so `lm_head` yes, the 2560-row projections no).
**Gap.** (i) a per-row, WPR=1 mapping with grid = rows for `ne00 > 1024`; (ii) 4–8 rows per 64-thread block *only*
where it wins (they measured "five geometries … all within five percent" for the 2–8-token MoE case, so this is
small); (iii) the dual-accumulator epilogue that computes up and gate in one pass over the same activation —
ttdxq merges gate/up into one weight matrix, so this only applies to the MoE expert FFN if we ever split.
**Expected gain.** `FORK-MEASURED` T1.6 +1.3–1.4% (bitwise) + T1.3 +2.4–2.6% on llama.cpp. For us decode is
bandwidth-bound at ~630–750 GB/s physical (derived from `gguf.py:113-116`), so the transferable part is the *tail*
(the 2560-row projections that currently use the 128-row-tile generic kernel), **ESTIMATE +1.5–4% decode**.
**Cost.** 3–5 d HIP. Files: `csrc/quantization/gguf/mmvq.cuh` (extend the row_tile ladder below 2048 rows, add a
`rows_per_wave=1` instantiation), `csrc/quantization/gguf/moe_vec.cuh` (id1 mapping),
dispatch `gguf_kernel.cu:1317-1327` and `:3355`. Env: reuse `VLLM_GGUF_Q8_0_ROW_TILE` (already `0/2/4`).
**Risk.** LOW–MED. The fork's `WPR>1` and grouped variants were the source of two corruption episodes; staying at
`rows_per_wave=1` is bitwise, which is why it is cheap to accept.
**Cheapest test.** Kernel bench of `moe_vec` vs the new mapping at `tokens=1, topk=11, K=2560, N={640,2560}` and
`rows=2560, K∈{2560,640}`, metric = µs/token summed over one MoE layer; gate = bitwise equality of the layer output
(same ids) since `rows_per_wave=1` preserves the partition.

### 3. T4-lite — thin-GEMV shape ladder for the remaining F32/FP16 matvecs
**Current state.** `_hc_gemv` (`amd/low_latency_gemm.py:16`) is already the fork's recipe (CTA per output row,
weight loaded once and dotted with every token row, `BLOCK_K = next_pow2(K)`) but only for
`x.shape[0] ≤ 4` and two hard-coded shapes (`(2560,3072)`, `(2048,4096)`) — and `BLOCK_K = next_pow2(K)` already
wastes 25% of the load at `K=3072` (4096 lanes masked) and would waste 37% at `K=2560`. The HC projections are a
separate, *correctly* shaped pair: `down [336,10240]` and `up [10240,320]` (`skinny_gemms_llmm1.cu:184-187`). The router (2560×512) and GDN β/α have no such path (β/α are not separate matvecs at all:
`in_proj` is one merged GEMM, so the fork's 2560×48 shapes are **N/A** for us).
**Gap.** A shape-keyed ladder `(K, N) → (rows_per_cta, BLOCK_K, warps)` with `BLOCK_K = min(1024, next_pow2(K))`
and masked tail, plus coverage of `K=2560, N=512` (router, if it stays fp32 — verify first: the Qwen4Exp gate goes
through `FusedMoE`'s `GateLinear`, dtype = model dtype, so this may already be fp16 and cheap).
**Expected gain.** `FORK-MEASURED` T4 gave +7.4% e2e *because* llama.cpp's generic `mmvf` was catastrophic
(3.5 ms/token); vLLM's `_hc_gemv` already exists. **ESTIMATE +0.5–2% decode**, mostly from the `BLOCK_K` fix.
**Cost.** 1–2 d, Triton only (no HIP needed). Files: `vllm/models/qwen4_exp/amd/low_latency_gemm.py` (ladder +
`BLOCK_K`), call sites `gguf.py:1084-1110`.
**Risk.** LOW. Kill-switch exists (`VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV=0`, plus `VLLM_QWEN4EXP_NATIVE_HC_MIX=0`).
**Cheapest test.** Kernel: `x[1,10240] @ W[336,10240]ᵀ` (HC down+inject+silu), `x[2,320] @ W[10240,320]ᵀ`
(HC up+gate), `x[1,2560] @ W[512,2560]ᵀ` (router) and `x[1,3072] @ W[2560,3072]ᵀ` (GDN out-proj, the existing fast
path as control); metric = µs and GB/s; gate = fp32-reference `max|Δ| < 2e-3`.

### 4. T15-lite — indexer decode: fewer pool keys per warp
**Current state.** `_qsa_mqa_paged_rows_kernel` (`amd/ops/qsa.py:213`) with the gfx906 profile
`rows_profile = (q.shape[0], 32, 4)` (`:1257`) → `BLOCK_N=32` keys scored by 4 warps ≈ **8 keys/warp**, and the
tile is `[32,128]` fp32 = 32 registers/lane before the reduction. That is the fork's *pre-fix* `K_VECS_PER_WARP=8`
geometry (VGPR 64, 144 B scratch), which cost them 302.8 µs/call on TP2×PP4 and **+10.73% e2e** when fixed to
1 key/warp (VGPR 28, scratch 0).
**Gap.** `BLOCK_N ∈ {4,8}` × `num_warps ∈ {1,2}` as a new profile, and the same change for the tiled prefill scorer
(`_qsa_mqa_paged_kernel`, `:32`) only at long context.
**Expected gain.** `FORK-MEASURED` mechanism (bit-identical register-pressure fix) but our per-call cost is
unknown; 12 QSA layers/token. **ESTIMATE +0.5–3% decode at 128k**, 0 at short context. Cheap enough to measure
first and only then decide.
**Cost.** 0.5–1 d, Triton constexpr only. Files: `vllm/models/qwen4_exp/amd/ops/qsa.py`
(`_ROWS_KERNEL_PROFILES`, `:1251-1258`).
**Risk.** LOW (bit-identical by construction: same reduction order, only the tile shape changes; the fork proved
this). Env kill-switch: add `VLLM_QWEN4EXP_QSA_IDX_BLOCK_N`.
**Cheapest test.** One indexer call at 128k: `rows=1`, `compress_ratio` from config, `columns = 128k/cr`, 4 heads,
128 dim. Metric = µs/call and `n_regs/n_spills` (Triton `n_regs` from the compiled kernel), 12 calls/token
extrapolation. Gate = bitwise equality of the returned `logits`.

### 5. T8 — router top-k by rank instead of insertion
**Current state.** `csrc/moe/topk_softmax_kernels.cu` (`topk_one_per_thread` `:300`, `topkGatingLauncherHelper`
`:724`) + `moeTopKFuncs.cuh` (Yuksel's block top-k). No rank formulation.
**Gap.** Compute `rank(i) = #{j : key_j > key_i or (key_j == key_i and j < i)}` on ordered float bits in one pass
over 512 experts, one block per token, 512 threads (wave = 64 experts), then softmax only over the k winners.
**Expected gain.** `FORK-MEASURED` kernel 0.979 → 0.667 ms/token (−31.9%) and +1.24% e2e at 45 tok/s on the same
512-expert shape. Our token time is longer (128k) so the e2e share is smaller; **ESTIMATE +0.5–1.5% decode**,
higher at short context. Note our top-11 (vs their 10) is fine — the kernel is `n_expert_used`-independent.
**Cost.** 1–2 d. HIP is the honest choice (Triton cannot express the ordered-bits compare against all 512 cheaply
with `tl.sort`), but a second option is a Triton kernel with `BLOCK_E=512` and `tl.sum(key > mine)`. File:
`csrc/moe/topk_softmax_kernels.cu` (new `topk_rank_kernel<512>` behind `VLLM_MOE_TOPK_RANK=1`).
**Risk.** LOW; **non-bitwise** (softmax summation order over the k winners) — the fork's ids stayed stable for the
first token then diverged on near-ties. Accept with a PPL gate, not md5.
**Cheapest test.** Router-only: `x[1..4, 2560] @ W[512,2560]ᵀ` then the two top-k kernels; metric = µs/token for
48 layers, and id-set equality vs reference on 1000 random logits (allow weight drift ≤ 1 ulp).

### 6. T2/T13 — all-reduce beyond TP2, and the TP2×PP4 deployment shape
**Current state.** Push-based one-shot IS the default at TP2 on ROCm (`csrc/custom_all_reduce.cu:34-46`,
`custom_all_reduce.cuh:31-67` — same conclusion as the fork's T2, arrived at independently, with the correct
hardware reasoning: peer *reads* are cached/stale on PCIe, peer *writes* are coherent, so push+local-reduce). But
`should_custom_ar` (`custom_all_reduce.py:525`) only admits `world_size == 2 or fully_connected`, and 4+ PCIe
ranks are explicitly warned off (`:279`); `max_size = 8 MB` (`:141`) with naive chunking.
**Gap.** (a) the two-shot reduce-scatter+all-gather path with a *low* crossover for `nranks ≥ 4` (fork:
`twoshot_min_ne = 8192` elements, F32 on the wire, `HSA_FORCE_FINE_GRAIN_PCIE=1` required for the broadcast variant);
(b) relaxing the 4+ PCIe gate once measured; (c) if we deploy TP2×PP4 (fork: +16.68% pp4096, +4.15% 128k decode vs
PP8), none of this is needed.
**Expected gain.** `FORK-MEASURED` B-48: RCCL 1465 → custom 1776 t/s at pp4096 (+21.2%) and 48.79 → 49.47 (+1.38%)
decode — *vs RCCL*, on the same rig. If we stay at TP2, **0 (already banked)**; if we must use TP4/TP8, **ESTIMATE
+10–20% of the comm fraction**.
**Cost.** 1 d to measure TP2/TP4/TP8 + PP4 (config only) → then 2–4 d for a two-shot kernel if TP>2 wins.
File: `csrc/custom_all_reduce.cuh` (new `cross_device_reduce_2shot`), `custom_all_reduce.py:279,525`.
**Risk.** MED (a comms bug is a hang). Env: `VLLM_CAR_PUSH` already exists as a kill-switch; add
`VLLM_CAR_TWOSHOT_MIN_NE`.
**Cheapest test.** Standalone AR bench on 2/4/8 ranks: sizes `{2 KB, 32 KB, 1 MB, 4 MB, 16 MB}`, metric = µs and
effective GB/s, both against RCCL (`--disable-custom-all-reduce`). No model needed.

### 7. T1.4-ext — widen `qkv3` to Q8_0 triplets
**Current state.** `ggml_mul_mat_vec_q8_qkv3_dispatch` (`gguf_kernel.cu:2565`) is templated over K-quant types only
and the Python gate requires `types[0] ∈ {Q4_K,Q5_K}` + `types[2] == Q6_K` (`gguf.py:1500`). Q8_0 never reaches it.
**Gap.** Add a Q8_0 case (`block_q8_0, QI8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1`) and allow
`qweight_types == [Q8_0]*3`.
**Expected gain.** `FORK-MEASURED` for the family (T1.4 +0.5–1.0%, noise-edge after their liveness fix) —
**ESTIMATE +0.3–0.8% decode**. Cost 0.5 d, risk LOW.
Files: `csrc/quantization/gguf/gguf_kernel.cu:2565-2580`, `vllm/.../gguf.py:1496-1516`.
**Cheapest test.** Has to *fire*: the existing `VLLM_GGUF_LINEAR_PROFILE=1` already counts `sharded_qkv3_mmvq`
hits (`gguf.py:1503`) — extend it to Q8_0 and assert the hit count is 48/token, then time it.

### 8. T3-residue — HC fusion for 5–16 rows
**Current state.** `qwen4exp_hc_mix` is fused for `1 ≤ rows ≤ 4` only (`amd/hyperconnection.py:396-410`); above
that the model runs `grouped_gemma_rmsnorm → down/inject GEMM → hc_silu → up GEMM → hc_gate_mix`
(`amd/ops/hc.py:12,82,126,189,267`) with a separate `hc_combine_norm`.
**Gap.** Widen the HIP path (or add a Triton fused variant) to 8/16 rows for MTP verification and small chunked
prefill. The fork's T3 was measured at ≤16 tokens too.
**Expected gain.** `FORK-MEASURED` +7.29% e2e **but already banked for our decode shape** (rows=1). Residue is
MTP/spec-decode only: **ESTIMATE +0–1%**.
**Cost.** 2–3 d. Files: `csrc/rocm/skinny_gemms_llmm1.cu:175` (add `Tokens ∈ {8,16}` instantiations),
`amd/hyperconnection.py:389`. Risk MED (exact rounding of FP16 stages).

---

## 3. Do NOT port

| ID | Why not |
|---|---|
| **T3** (as such) | Already present and *better* on gfx906: `qwen4exp_hc_mix` covers combine+norm+down+silu+up+gate-mix in 3 launches (`skinny_gemms_llmm1.cu:175`), vs the fork's 2 kernels + 3 matvecs. Also: the files the brief named (`csrc/qwen4_exp/hc_*.cu`) are **SM100-only** (`hc_up_gate_mix.cu:607` asserts `major==10`) — porting them to gfx906 is impossible by construction. Only the >4-row residue is worth anything (rank 8). |
| **T11** | Already the architecture: QSA gathers only the indexer's `token_topk + compress_ratio − 1` selected cells, decode *and* prefill, through `logical_indices` with `-1` dead slots and in-kernel `block_table` mapping (`qsa.py:1573,529,1860`). llama.cpp had to add this because its FA tile scanned the whole window with a `-inf` mask; vLLM never did. There is no dense-over-128k path to fix. |
| **T10, T14** | Both are consequences of llama.cpp's materialised `[n_pool, n_tokens]` f32 score matrix and its `get_rows` pool gather. ttdxq scores the paged compressed cache in place (`qsa.py:213`) with a chunked logits workspace (`:1453`), so there is no 2 GiB/layer buffer and no widening gather. The one transferable idea — size buffers from `n_pool_max`, not the live length — is already in vLLM's `max_model_len`-driven allocation. |
| **T6, T7** | Present: `causal_conv1d_gfx906_decode_update` does state-read/append/write + conv + silu in one kernel (`gfx906_decode_kernels.cu:37`), `fused_sigmoid_gating_delta_rule_gfx906_indexed_decode` reads the state through `state_indices` (`:391`), and `causal_conv1d_recurrent_..._packed_decode` (`:3067`) fuses the conv *into* the GDN kernel — beyond the fork's two-kernel version. |
| **T5** | Already fused inside `qwen4exp_hc_norm_kernel` and `hc_up_gate_kernel` (`skinny_gemms_llmm1.cu:90,139`); the fork itself refuses to call its +1.03% a gain. |
| **T9** | vLLM runs these under CUDA graphs; the fork's own lesson is that launch removal under graph replay is worth ≈0 and the win must be kernel time. Their measured +1.23% came from llama.cpp having no graph-level fusion. The hot chains here are already hand-fused. |
| **T16** | vLLM is the reference implementation (`max_num_batched_tokens` + fair scheduling). Action item only: pin `--max-num-batched-tokens 1024–2048` for the c=4/8 128k throughput runs. |
| **T1.2, T1.5, T1.7** | T1.2 has nothing to parallelise (no repack); T1.5 and T1.7 equivalents already exist (`VLLM_GGUF_SHARDED_MMVQ_Q8_CACHE` ON, `moe_vec` weighted accumulate). |
| **T1.1 as a whole** | Do **not** port the layout for *decode*: their measured 300–360 GB/s "effective" on a 2.09× repacked tensor implies 630–750 GB/s physical, i.e. the q8_0 GEMV is already near-optimal on bandwidth. Only the GEMM half (rank 1) is worth the work. |
| **T4's GDN β/α (2560×48)** | Those shapes do not exist in vLLM: GDN `in_proj` is one merged `MergedColumnParallelLinear`, so β/α come out of a single GEMM. |
| **T13's meta-backend code** | llama.cpp-specific (Meta device, `cpy_tensor`, host staging). Only the *lesson* (TP2×PP4 > PP8; never do a per-row host strided upload for a 512-expert tensor) transfers, and vLLM's loader is already contiguous. |

---

## 4. Their wins we inherit (measure these as *our* baseline, not as ports)

1. **Sparse QSA end-to-end**: selection → gather → split-k, with INT8 (`qsa.py:903`, per-token-head scales) and
   **INT4 per-token-head KV** (`e95e9cc64`), plus `_qsa_cache_word_offsets_kernel` (`:447`) precomputing cache
   offsets so the attention kernel does no 64-bit math. This is the T11+T14+T15 territory, already built.
2. **Hand-written gfx906 dense prefill attention** (`csrc/attention/gfx906_prefill_attn.cu:1-30`): 1.75–2.4× faster
   than their own Triton at 16k/64k/131k on the head-256/GQA-6 shape, fp32 accumulate, pipelined LDS staging.
   Directly relevant to #2.
3. **Fused GDN decode** (conv + delta-rule + indexed state, `gfx906_decode_kernels.cu:37,391,3067`) and a gfx906
   chunked prefill GDN (`chunk_gated_delta_rule_gfx906`, `gdn_linear_attn.py:150`).
4. **Fused HC block** for 1–4 rows (`skinny_gemms_llmm1.cu:90,139,175`) — including the fork's T3 and T5 ideas.
5. **Q8_0 MMVQ family**: dp4a vecdot, `row_tile` wave mapping, `grouped_same_type` (≤8 weights, one launch),
   `qkv3`, output-buffer cache, and the q8_1 activation cache.
6. **MoE infrastructure**: `ggml_moe_a8` + `moe_vec` (weighted reduce) + route grouping (`32b28fcf0`), resident
   expert cache with route-frequency eviction and staging (`gguf_moe_expert_cache.py`) — mandatory for 191 GB on
   8×32 GB.
7. **20 M-row n-gram / PLE table in pinned host memory** with prefetch (`common/ngram_embedding.py:3-6,303`;
   `Qwen4ExpPLEHostMemoryEmbedding`). Without this the table cannot be resident at all.
8. **Push-based PCIe all-reduce at TP2**, default-on with a correct coherence argument
   (`custom_all_reduce.cuh:31-42`), and QuickReduce (`csrc/rocm/quickreduce/`).
9. **QSA decode launch plan** (`csrc/rocm/qsa_decode_plan.h:12`) — a host-side recorded sequence of Triton launches
   with tensor aliasing checks, i.e. graph-like replay of the attention block without capture.
10. **CUDA-graph-safe GGUF expert residency** (`853d8f2e4` "Enable resident GGUF experts in decode graphs").

---

## 5. Regression risks specific to *our* weights

| # | Risk | Evidence | Mitigation |
|---|---|---|---|
| 1 | **Q8_0 is the least-exercised type in their tree.** Their tested models are UD-Q4_K_XL/IQ4_XS; Q8_0 is 5.1% of bytes there and ~100% for us. Several Q8_0-specific switches are default-**off**: `VLLM_GGUF_Q8_0_FAST_MMVQ` (`gguf.py:87`), `VLLM_GGUF_QKV3_MMVQ` (`:106`), `VLLM_GGUF_REPACK_IQ4_XS_TO_Q8_0` (`:117`). | `gguf.py:87-117`, `gguf_kernel.cu:1043` | Treat every Q8_0 default as *unknown*; sweep them. Do not assume `row_tile=4` was tuned for Q8_0 — the env name says Q8_0 but the default was set from K-quant measurements. |
| 2 | **Expert residency thrash at 512 experts × Q8_0.** 191 GB across 8×32 GB leaves ~2–3 GB/card for KV + workspace after experts; their cache grows by route frequency and prefetches per step. | `gguf_moe_expert_cache.py:37,105,170,240` | Measure with the cache off/on and `--gpu-memory-utilization ∈ {0.90,0.94,0.96}`; log hit fraction (`estimate_saved_read_fraction`) before any e2e run. |
| 3 | **top-11 vs their 10.** `_can_group_same_type_mmvq` caps at ≤8 weights and `moe_vec` route grouping assumes distinct routes; 11 routes/token is a slightly different occupancy point. | `gguf.py:1524-1532`, `gguf_kernel.cu:3355` | Nothing structural; just don't trust a 10-expert tuning. |
| 4 | **hidden 2560 / hc 4 / rank 320 are hard-coded** in the fast HC path (`constexpr int HC=4, H=2560, R=320`; `dim=2560`, `336` rows, `10240` columns). Our model matches exactly — good — but any config deviation silently disables it (the Python gate checks `shape[1] != 10240`). | `skinny_gemms_llmm1.cu:57-90,139`, `hyperconnection.py:396-403` | Assert the fast path is hit (`torch.profiler` key `_rocm_C::qwen4exp_hc_mix`, as their own test does at `tests/models/qwen4_exp/test_low_latency_gemm.py:118`). |
| 5 | **fp16 only.** The fused HC/GEMV paths require `torch.float16` (`hyperconnection.py:396`), and `qwen4exp_hc_mix` is `half`-typed. If we run bf16 activations we lose ranks 3 and 8 entirely. | same | Pin `--dtype float16`; verify with the profiler witness. |
| 6 | **INT8/INT4 QSA KV** is tuned for their cache: `fuse_query_rht`, `group_size ∈ {8,12}`, `head_dim == 256`. Our QSA is 24 Q / 2 KV heads → `group_size = 12`, which *is* covered (`qsa.py:1726`) — but 2 KV heads means `base_programs = rows*2`, landing in the `≤ small_profile_limit` band where `block_n=16, splits=64` (`:1693`) — a very different point from their tuned 8-head case. | `qsa.py:1675-1752` | Profile the QSA decode kernel per call at 128k before and after any tile change. |
| 7 | **MTP=1 + `skip_topk` reuse** (`qsa_indexer.py:117,445`) and `qwen4_exp_hc_mix` for 2–4 rows: verify with MTP on, since our MTP config differs from their tested `num_speculative_tokens=2`. | `qsa_indexer.py:445`, `hyperconnection.py:396` | Run the MTP=0 arm as control. |

---

## 6. What this changes in our plan

1. **Stop assuming vLLM is behind.** The base already owns the fork's three biggest measured wins (T3 +7.3%,
   T11 +12–23%, T2 +4.3%) and, for QSA, has a better foundation than llama.cpp had. The vLLM-vs-llama.cpp gap we
   must chase is **not** in the model math; it is in (a) the Q8_0 weight layout for GEMM, (b) MoE-GEMV mapping
   tuning, (c) router top-k, (d) indexer tile.
2. **Prefill (#2) is the highest-value target, not decode.** The only fork number with both a large effect and a
   clean mechanism is pp4096 +34% from the Q8_0 repack+GEMM. A 128k prefill is 32 such chunks.
3. **First experiment to run (cheapest, most informative):** a *no-code* matrix of `VLLM_GGUF_Q8_0_ROW_TILE ∈
   {0,2,4}` × `VLLM_GGUF_Q8_0_FAST_MMVQ ∈ {0,1}` × `VLLM_GGUF_GROUPED_SAME_TYPE_MMVQ ∈ {0,1}` on one decode step
   at 8k and one 4k-token prefill. That tells us in one afternoon whether rank 1/2 have a real denominator.
4. **Do not deploy TP8** without the AR measurement (rank 6); TP2×PP4 is the fork's proven shape on this rig and
   vLLM supports it natively (`--tensor-parallel-size 2 --pipeline-parallel-size 4`).

---

## Appendix A — Paired locations (llama.cpp `gfx906-opt` ↔ `ttdxq/gfx906-vllm` `gfx906/main`)

llama.cpp paths are under `/home/powerfulghost/qwen38-flash-next/llama.cpp`; ttdxq paths under
`/home/powerfulghost/dsh_inference_optimize/gfx906-vllm`.

| ID | llama.cpp (fork) | ttdxq equivalent / nearest |
|---|---|---|
| T1.1 | `ggml/src/ggml-cuda/gfx906-repack/repack-common.cu` (`repack_q8_0_host`, `repack_qs_stride`), `repack-kernels.cuh` (`mul_mat_vec_q8_0_repacked`, `mmq_gemm_repacked_impl`, `rp_mmv_fusion_epilogue`), `mul-mat.cu` | `csrc/quantization/gguf/mmvq.cuh:159` (`mul_mat_vec_q8_0_q8_1_cuda`), `:272` (`…_row_tile_cuda`), `csrc/quantization/gguf/gguf_kernel.cu:399` (`q8_0_q8_1_decode_mmvq_kernel`), `:3041` (MMQ), `csrc/quantization/gguf/vecdotq.cuh:165` (`__dp4a`) — **no repack** |
| T1.3 | `repack-kernels.cuh` `HAS_FUSION` branch, `mul-mat.cu:ggml_cuda_mul_mat_vec_repacked_fused` | `gguf.py:78` `VLLM_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN`, `gguf.py:81,84` (`RMS_GATED`/`SIGMOID_GATED_OUT_PROJ_MMVQ`) |
| T1.4 | `gfx906-repack/mul-mat-multi.cu` (`mul_mat_vec_q8_0_repacked_multi`, `…_u<N>`) | `gguf_kernel.cu:2748` `ggml_mul_mat_vec_q8_qkv3` (kernel `:2490`), `:2676` `…_grouped_same_type`; `gguf.py:1496,1541` |
| T1.5 | `repack-common.cuh:repack_quantize_src1_q8_1`, `ggml-cuda.cu:repack_xq` | `gguf.py:103` `VLLM_GGUF_SHARDED_MMVQ_Q8_CACHE` (ON), `gguf.py:89` `VLLM_GGUF_Q8_1_BUFFER_CACHE` (ON) |
| T1.6 | `mul-mat.cu` Q8_0 case (modes `g/f/o/w`, `GFX906_Q8_SHAPE_MMV`) | `gguf_kernel.cu:1043,1059,1317` + `mmvq.cuh:272` (rows-per-wave 2/4, `rows≥2048`), `mmvq.cuh:281` `VLLM_GGUF_Q8_0_M1_SPECIALIZE` |
| T2 | `ggml/src/ggml-cuda/gfx906-tp-allreduce.cu` (`broadcast`/`two-shot`/`one-shot`, `tp_custom_ar_prepare`) | `csrc/custom_all_reduce.cu:34-46` (`VLLM_CAR_PUSH`=1), `csrc/custom_all_reduce.cuh:31-67` (`cross_device_reduce_1stage_push`), gate `custom_all_reduce.py:279,525` |
| T3 | `gfx906-hc-up-pre.cu` (`hc_up_pre_f32`), `norm.cu` (`hc_post_rms_norm_mul_q8_f32`) | `csrc/rocm/skinny_gemms_llmm1.cu:90` (`qwen4exp_hc_norm_kernel`), `:57` (`qwen4exp_hc_down_vec_kernel`), `:139` (`qwen4exp_hc_up_gate_kernel`), `:175` (`qwen4exp_hc_mix`); Triton `amd/ops/hc.py:126,267`. (`csrc/qwen4_exp/hc_*.cu` are **SM100 only**) |
| T4 | `gfx906-f32.{cu,cuh}` (`gcn_f32_matvec_fewrows/_rows/_nc/_multi`) | `amd/low_latency_gemm.py:16` (`_hc_gemv_kernel`), `:65` (`qwen4_exp_gemv_gfx906`), `envs.py:1603` |
| T5 | `unary.cu:sigmoid_mul_add_kernel` | inside `skinny_gemms_llmm1.cu:90,139` and `amd/ops/hc.py:267` |
| T6 | `ssm-conv.cu:255` (`conv_step_concat_f32`), `:514` (`ggml_cuda_conv_state_gather_elidable`) | `csrc/mamba/gfx906_decode_kernels.cu:37` (`causal_conv1d_gfx906_decode_update_kernel`), `:3067` (`causal_conv1d_recurrent_…_packed_decode`); python `mamba/ops/causal_conv1d.py:136` |
| T7 | `gated_delta_net.cu` (`state_rows`, `state_row_stride`) | `gfx906_decode_kernels.cu:391` (`fused_sigmoid_gating_delta_rule_gfx906_indexed_decode_kernel`), `:504` (MTP variant) |
| T8 | `topk-moe.cu` (`topk_moe_rank_cuda<n_experts>`, `topk_moe_ordered_bits`) | **absent**; nearest `csrc/moe/topk_softmax_kernels.cu:300,359`, `csrc/moe/moeTopKFuncs.cuh` |
| T11 | `fattn-tile.cuh` (`use_sparse` on `flash_attn_tile_load_tile/_iter_KQ`), `fattn.cu` (`ggml_cuda_flash_attn_ext_compact_mask` on HIP) | `vllm/models/qwen4_exp/amd/ops/qsa.py:1573` (`qsa_sparse_paged_attention`), `:529` (`_qsa_sparse_paged_gqa_splitk_kernel`), `:1343` (`expand_qsa_block_indices_cuda`), `:447` (`_qsa_cache_word_offsets_kernel`) |
| T10/T14 | `lightning-indexer.cu`, `src/llama-memory-hybrid-idx.{cpp,h}`, `src/models/qwen4exp.cpp` | `qsa.py:213` (paged in-place scoring), `:1405` (`qsa_select_paged_tokens`), `:1453` (chunked logits workspace) |
| T15 | `lightning-indexer.cu:603-614` (`lidx_decode_keys_per_warp`), `:765-830` | `qsa.py:213` + `:1251-1258` (`_ROWS_KERNEL_PROFILES`, gfx906 `(rows,32,4)`) |
| T16 | `tools/server/server-context.cpp` (`LLAMA_ARG_PROMPT_BUDGET`, `iterate_rot`) | vLLM `max_num_batched_tokens` (config only) |

## Appendix B — Confidence notes

* Every ttdxq `file:line` above was read from the working tree at `2d34adc8c`; the llama.cpp side is cited from
  [`02_llamacpp_catalogue.md`](02_llamacpp_catalogue.md), whose file paths I re-verified exist at `9e8fd6141`
  (`gfx906-repack/`, `gfx906-f32.cu`, `gfx906-tp-allreduce.cu`, `gfx906-hc-up-pre.cu`, `ssm-conv.cu`,
  `topk-moe.cu` all present).
* The two numbers I *derive* rather than quote are marked as such in §2: the 630–750 GB/s physical bandwidth in
  rank 1/2's rationale (from `gguf.py:113-116`'s 300–360 GB/s "effective" on a 2.09×-expanded tensor) and every
  `ESTIMATE` in the gain column.
* No benchmark was run for this note: it is a code-level census. The first measurement suggested (§6.3) needs no
  code change and resolves the denominator for ranks 1 and 2.

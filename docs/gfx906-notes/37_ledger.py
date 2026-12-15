#!/usr/bin/env python3
"""37_ledger.py — the TP8 roofline ledger arithmetic (notes/37_roofline_ledger.md).

CPU-only, stdlib-only. Every byte count is derived from GGUF tensor shapes
(scratch/_dump_q8_tensors.txt) and the TP8 sharding rules documented in notes/37 §App.A.1.
Run: python3 notes/37_ledger.py
"""
Q8 = 34 / 32          # Q8_0 bytes per param
FP16 = 2.0
BF16 = 2.0
HBM = 769e9           # measured read-only HBM roof (notes/01 §9.1)
GB = 1e9
MiB = 2 ** 20


def ms(b):
    return b / HBM * 1e3


# ---- per-rank, per-token bytes at TP8 (batch 1) ---------------------------------
B = {}
B['experts']   = 48 * 10 * (2 * 96 * 2560 + 2560 * 96) * Q8      # 96-col padded shard
B['shexp']     = 48 * (2 * 640 * 2560 + 2560 * 640) * Q8          # replicated at TP8
B['gdn']       = 36 * (1280 * 2560 + 768 * 2560 + 768 * 2560 + 2 * 6 * 2560) * Q8
B['gdn_extra'] = 36 * ((4 * 1280) * 4 + 128 * 4)                 # conv1d + ssm_norm F32
B['qsa']       = 12 * (1536 * 2560 + 2 * 256 * 2560 + 768 * 2560) * Q8
B['indexer_p'] = 12 * 640 * 2560 * BF16                          # replicated
B['hc']        = 48 * 2 * (320 * 10240 + 10240 * 336) * FP16 + 2 * 320 * 10240 * FP16
B['lm_head']   = (248320 // 8) * 2560 * Q8
B['token_embd'] = 2560 / 32 * 34                                 # one gathered Q8 row
B['router']    = 48 * 512 * 2560 * 4                             # F32 replicated
B['ple']       = 12800 * 2560 * Q8                               # layer 0, replicated
B['attn_gather'] = 12 * 2048 * 256 * 2 * 2                       # 2048-token budget, K+V
B['qsa_kv_write'] = 12 * 2 * 256 * 2
B['gdn_state_rw'] = 2 * 36 * (6 * 128 * 128 * 4 + 3 * 1280 * 4)  # read+write fp32
D = 512
B['indexer_cache'] = 3072 * D

NAME = {
    'experts': 'MoE routed experts (48L x top-10, 96-col padded)',
    'shexp': 'MoE shared expert (48L, replicated)',
    'gdn': 'GDN projections (36L)',
    'gdn_extra': 'GDN conv/norm weights (36L)',
    'qsa': 'QSA projections (12L)',
    'indexer_p': 'Indexer qk proj (12L, BF16 repl.)',
    'hc': 'HC mixes (48L+final, fp16 replicated)',
    'lm_head': 'lm_head (vocab-sharded 1/8)',
    'token_embd': 'token_embd (1 row)',
    'router': 'router (48L, F32 replicated)',
    'ple': 'PLE kv_proj (layer 0)',
    'attn_gather': 'QSA sparse-attn gather',
    'qsa_kv_write': 'QSA KV write',
    'gdn_state_rw': 'GDN state read+write',
    'indexer_cache': 'Indexer cache @D=512',
}
ORDER = ['experts', 'shexp', 'gdn', 'gdn_extra', 'qsa', 'indexer_p', 'hc', 'lm_head',
         'token_embd', 'router', 'ple', 'attn_gather', 'qsa_kv_write', 'gdn_state_rw',
         'indexer_cache']

DENSE_KEYS = ['shexp', 'gdn', 'gdn_extra', 'qsa', 'indexer_p', 'hc', 'lm_head',
              'token_embd', 'router', 'ple']
ACT_KEYS = ['attn_gather', 'qsa_kv_write', 'gdn_state_rw', 'indexer_cache']

total = sum(B.values())
print("REV 5.14 FINAL: final bundle tp8final attach row (04:12:17, HEAD 551bce3909b0, env_sha a9cee315,")
print("  .so ff25938d2c7d, KV 589491): c1 17.867 / c8 52.195 / agg 153.271 / prefill_4096 2004.677 /")
print("  TTFT@512 462.017 / TTFT@4096 2043.222; batch-8 numerics GREEN (b8 PPL [1.072..1.251] x2, coh 8/8).")
print("  Fixed control iso-revert attach (03:16:12): c1 21.484 / c8 56.642 / agg 141.238 / prefill 1668.265 /")
print("  TTFT@512 491.314 / TTFT@4096 2455.246; deltas attach-vs-attach: c1 -3.617 (-16.8 %), c8 -4.447 (-7.9 %),")
print("  agg +12.03 (+8.5 %), prefill +336.4 (+20.2 %), TTFT@4096 -412.0 ms.")
print("  Corrupt-base kfusion-gdn (55.58/143.94) RETIRED (+1.08 ms shift); 01:11 trace c8 column is build#2")
print("  timing-only (delta vs fixed control is the robust number); corrupt rows retired; ② closed.")
print("REV 5.15/5.16: coherent tp8prof trace (128-prompt): c1 17.99 = 5.93 AR + 3.60 + 2.51 + 5.95;")
print("  c8 50.47 = 11.22 + 9.22 + 3.78 + 26.24; final AR line 5.93 / 7.23 / 11.22 (c4 unchanged);")
print("  AR 31.1 % / 21.6 % of busy (33/22 % of step) -> largest family at c1, 2nd at c8; matrix")
print("  headline stays 17.867 / 52.195; ceilings re-based on AR 11.22: 433 / 391 / ~355-363;")
print("  note 49 final 5914530fad; fixed-control prefill additive -390..-398 vs -412.0 (no masking).")
print("REV 5.22 FINAL: P1 (tp8repack) 68 137.96 ms / 1923.63 t/s (-2 730.6 ms, -3.85 %, +4.03 % vs")
print("  tp8final 70 887 ms / 1849.0); pp131072 1923.6 vs llama.cpp 1728 = 1.11x (was 1.07x); pp512")
print("  1143 = 1.33x. B = QSA multi-row CLOSED NEGATIVE: best rows=10,BN=32,4w,ilp = 11.16 attn +")
print("  0.50 mask = 11.67 ms/layer = 1.02x vs narrow 11.93 (30+ shapes; issue efficiency 17 % vs 36 %;")
print("  4-warp FMA-dot ~235-256 VGPR -> 1 program/CU; +100-190 ms bound does not materialize; not")
print("  adopted; needs hand-written HIP/asm or a different algorithm; notes/49 s7.1 182dde67dd).")
print("  FINAL PARITY: S2 1957.9 ms (2092.0 t/s) = 0.955x vs 2190; ~55 ms gap, NO remaining config/tile-")
print("  class lever (QSA multi-row closed; pinned-FLA measured away; GDN config ceiling ~-3.3 ms, ~80 ms")
print("  kernel-redesign at 1-3 TF); only MoE two-phase (<=+14 %, untested) left; 0.955x stands unless a")
print("  kernel redesign lands. Canonical tp8repack; closed-lead list; open: none in the ledger.")
print("ROUND 4 (rev 5.24 FINAL): canonical tp8moe = RECOMMENDED+ADOPTED (HC + MoE two-phase; hairline miss waived)")
print("  tp8moe (17-var env; .so _C 66b8fb133cef built from a1b7c9e9da = 8ff8970557 + moe.cuh only;")
print("  boot HEAD e621d34947; env_sha bf1e8d4a; KV 536,707; gate GREEN; attach 06:23:45):")
print("  c1 17.915 (55.8 t/s) / c8 51.633 (154.94 agg) / prefill_4096 2137.908 t/s / 1915.892 ms /")
print("  TTFT@512 438.727 / S2 1914.15 ms (2140.0 t/s) / P1 66 577.8 ms (1969.3 t/s).")
print("  tp8hc (HC only; .so ff25938d, tree 8ff8970557, env_sha a9c70667, attach 06:09:55): c1 17.890,")
print("  c8 52.476, prefill 2118.711, TTFT@512 445.603, TTFT@4096 1933.25, S2 1927.4, P1 67 115.1.")
print("  tp8moe vs tp8hc: +19.2 t/s (+0.91 %), TTFT@4096 -17.36 ms, S2 -13.25 ms, P1 -537.3 ms;")
print("  c1 +0.02, c8 -0.84 = rebuild noise (c8 MoE tiny ~10-20 us, NOT two-phase); vs tp8repack:")
print("  +47.2 t/s (+2.26 %), TTFT -43.3 ms, S2 -43.8 ms, P1 -1560 ms.")
print("  HC combine_norm_fast: L1 -24.9 ms -> e2e S2 -30.5 ms / P1 -1022.9 ms, bit-exact, adopted.")
print("  MoE two-phase op A/B (same binary 66b8fb13, flag 0 vs 1): w1 7592.8 -> 7082.7 us (-6.7 %),")
print("  w2 3983.4 -> 3903.0 (-2.0 %), chain 12462.5 -> 11870.7 (-4.75 %) = -28.4 ms/48L; bitwise")
print("  identical; probe's -19.4 %/-4.5 % / -76 ms projection WITHDRAWN (probe current w1 8.57-8.75")
print("  vs engine 7.59 ms ~13 % slow baseline; L1-baseline lesson: use engine op torch.ops._C).")
print("  FINAL PARITY: S2 1914.15 ms = 2140.0 t/s -> 0.977x; attach 2137.91 = 0.976x (NOT 0.994x/")
print("  1.007x; parity NOT crossed); tp8hc 0.968x; tp8repack 0.955x; gap ~50 ms; P1 1969.3 vs 1728 =")
print("  1.14x; pp512 ~1167 vs 857 = 1.36x; decode c1 55.8 vs 46.2 = 1.21x (tp8final basis unchanged).")
print("  acceptance prefill>=2140 or S2<=1905: hairline miss (2137.91/1914.15), WAIVED by lead 06:35.")
print("  Remaining = kernel redesigns only: GDN chunked ~80 ms at 1-3 TF; QSA hand-written 39-78 ms/12L;")
print("  MoE w2 redesign (per-block latency; w1 ~51 % useful-byte roof 395 GB/s, w2 ~47 % 358 GB/s).\n")
print("ROUND 8 (rev 5.28 FINAL): w1 128+64 fix + HC decode fast + QSA-HIP H2 ADOPTED; canonical b6 tp8k8qhipf; C/A/B withheld")
print("  tp8k8fast2 (24-var = 22-var tp8k7hc env + VLLM_GFX906_MOE_W1_LOOP=192 + VLLM_QWEN4EXP_HC_MIX_FAST=1;")
print("  .so b5 b87f2ebbde25 / 08a1f5cf5b5c 12:33:08; KV 537,151; gate GREEN first attempt):")
print("  c1 17.920 (55.80 t/s) / c8 44.717 / agg 178.903 / prefill_4096 2372.242 t/s (TTFT@4096 1723.9 ms) /")
print("  TTFT@512 431.777 / S2 1728.4 ms (2370 t/s) / P1 60 473.75 ms (2167.4 t/s).")
print("  control tp8k8df (b5 23-var = 22-var + MOE_W1_LOOP=192; HC_MIX_FAST off): 17.903 / 50.609 /")
print("  158.075 / 2373.18 / 432.07 / 1729.3 / 60 444.05; KV identical -> DELTA c8 -5.892 ms (-11.64 %),")
print("  agg +13.18 %, c1 +0.02, prefill -0.04 %, t512 -0.07 %, S2 -0.05 %, P1 +0.05 %.")
print("  w1 fix ADOPTED (MOE_W1_LOOP=192, 128+64 two-phase split; 76172037d4, moe.cuh +173/-5; b4 .so")
print("  ca83e707 131,757,272 B): rows 0..127 existing two-phase + rows 128..191 moe_q8_0_w1_tp64 (K-chunk")
print("  register-prefetch loop, 8 rows/thread, 1 scale/thread, LDS 10.5 KB, 0.75x dot/bytes, bitwise).")
print("  In-forward trace: w1-loop 7.65 vs two-phase 6.85 ms/layer (op 5.82 vs 7.11) -> in-forward latency")
print("  confirmed; 192-row single tile spilled 31.1 ms/layer -> rejected. Op A/B b4: M=4096 6883.3 ->")
print("  5155.1 us/layer (-25.1 %, -83.0 ms/48L), skew64 -24.8 %, M=2048 -24.3 %; gate M>=2048 (M=512 +7 %")
print("  arm gated out; M=8/512/1024 bitwise). E2E b4: tp8k8w1fo 22-var 17.950/49.690/160.988/2261.0/")
print("  434.26/1811.8/63 207.8; tp8k8w1f 23-var 17.980/50.041/159.9/2376.0/1723.9/1728.5/60 489.5 ->")
print("  prefill +5.09 %, TTFT@4096 -87.7 ms, S2 -83.3 ms (-4.60 %), P1 -4.30 %; c8 +0.35 noise; w1")
print("  in-forward ~5.0-5.15 ms/layer -> ~250 ms/48L (was 340).")
print("  HC decode fast ADOPTED (VLLM_QWEN4EXP_HC_MIX_FAST=1, ad93e09ac2; rows==8 single call): norm 8.5 +")
print("  down 31.2 (2-row/CTA half2 chain; was 98.5 spill/55.0) + up 28.9 (2-col/CTA 3-step 8-lane shfl; was")
print("  71.3/55.6) = 68.5 us/mix vs 120; op A/B 117.74 -> 58.58 (-5.68); c8 50.61 -> 44.72 (-5.89 ms), agg")
print("  158.1 -> 178.9 (+13.2 %); c1 bitwise; prefill untouched; zero extra memory; corroborating tp8k8fast")
print("  c8 45.484 (-5.13); rows 1-4 bitwise, rows=8 block_input 9.9e-5 / injection 4.9e-4.")
print("  c8 ceilings re-base: 44.72 = AR 11.22 + hc ~3.8-4.9 + gemm_dense 9.24 + norm 5.75 + moe 5.28 +")
print("  gdn 4.23 + attn 2.67; vs 350-433 -> 2.0-2.4x; agg 178.90 = 1.264x llama (141.5); c8 spread")
print("  44.7-45.5, control 49.69-50.61.")
print("  C/A/B WITHHELD (GDN_DEC_V2_T8, GDN_GROUPED_MV, QSA_QKV_MV): tp8k8dall 27-var c8 45.719 / agg")
print("  174.98 (-4.89 ms, -9.66 %, +10.7 %) decode leg measured; tp8k8cmvf 26-var GPU memory fault:")
print("  fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half,float,int> grid [1536,6] -> HSA")
print("  memory aperture violation -> EngineDeadError -> withheld pending round-9 audit (T=5/6/7 + eng")
print("  geometry + stress + single-flag bisect). C in-engine T=8 89.74->11.57 us/layer (-2.81 ms/step),")
print("  T=2 -2.30, T=4 -2.31; A -0.745; B -0.360; total op -3.9..-4.2 -> e2e -4.89.")
print("  QSA-HIP H2 ADOPTED (PASS; VLLM_GFX906_QSA_PREFILL_HIP=1): H2 5.77 vs 10.08 ms/layer (1.75x);")
print("  in-engine op A/B 10.061 -> 5.812 (1.731x, -4.249 ms/layer, maxabs 4.657e-5); real pooled KV")
print("  1199x448 -> bases 3.5e9 > int32 -> int64 fix 130a16aefd; engine-geom probe H 5.807 vs T 10.029 =")
print("  1.727x, H vs T 1.22e-4, vs ref 7.04e-5. Pair tp8k8qhipf (25-var) vs tp8k8qhipfo (24-var) on b6:")
print("  treatment c1 17.947 / c8 44.911 / agg 178.130 / prefill_4096 2436.795 / TTFT@4096 1680.897 /")
print("  TTFT@512 430.465 / S2 1683.15 (1679.8, 1686.5) / P1 58 762.35 ms (58 717.8, 58 806.9);")
print("  control 17.922 / 45.009 / 177.742 / 2376.481 / 1723.557 / 429.71 / 1727.25 / 60 510.1 ->")
print("  DELTA TTFT@4096 -42.66 ms; prefill +60.31 t/s (+2.54 %); S2 -44.10 ms (-2.55 %); P1 -1 747.75 ms")
print("  (-2.89 %); c1 +0.025; c8 -0.098; t512 +0.75 ms (+0.18 %) -> PASS (pre-reg <= -40 ok; P1 -1.75 s")
print("  ~ 32 x 4096-row calls x 12 layers x -4.2 ms/layer; TTFT@4096 -42.7 ms ~ 85 % of -50 ms op exp).")
print("  b6 _C ba42c70efd 131,919,304 B 13:45:44 / _rocm_C 32862d7634 41,578,432 B 13:43:36; anchor")
print("  c2d3f60a7e; tree at boot 92875c16ce; env_sha b5a6ec11 (25-var = 22-var tp8k7hc + MOE_W1_LOOP=192")
print("  + HC_MIX_FAST=1 + QSA_PREFILL_HIP=1); KV 537,151; gate GREEN first attempt 14:00:14; prompt_ppl")
print("  1.2318803027669676 + batch1 [1.119467,1.119467] bitwise; E coherent; HIP active 8/8 (rows=4096")
print("  k_strides=(2924544,512,256,1)), fallback 0, JIT fulltail warn 0; warm-up 4096 1707.15 ms /")
print("  2399.33 t/s; dirty=0/bin_stale=0/csrc_dirty=0; attach UTC 2026-12-15T06:01:08Z.")
print("  CANONICAL -> 25-var tp8k8qhipf (b6); tp8k8fast2 = b5 24-var stage; b6 control = tp8k8qhipfo;")
print("  QSA 121 -> ~70 ms/12L (10.03 -> 5.81 ms/layer x12).")
print("  PARITY at canonical: prefill 2436.8/2190 = 1.113x; S2 2433.5/2190 = 1.111x; P1 2230.5/1728 =")
print("  1.291x; c1 55.72/46.2 = 1.206x; c8 agg 178.13/141.5 = 1.259x; pp512 1189.4/857 = 1.388x;")
print("  TTFT@4096 1902/1680.90 = 1.132x (like-for-like 1870.3/1680.90 = 1.113x); TTFT@512 ~1.40x.\n")
print("  b5 stage parity: prefill 1.083x, S2 1.082x, P1 1.254x, c1 1.21x, c8 agg 1.264x, pp512 1.38x,")
print("  TTFT@4096 1.10x. MTP c8 closed negative (tp8k8mtp = profile row only: c1/c2 ~74.9/78.2, no")
print("  scoreboard row; mtpwt not run); AR parked (3 hangs; push kernel never ran; CA-IPC init side")
print("  effect). Rules 13.12-13.16 (E-coherence retry; hasattr false-negative; engine-max geometry;")
print("  T-sweep/stress; env witness; E-red freq 2 of 6 clean b5/b6 boots -> round-9 N=20 stress).")
print("  --check pin: c1 17.95 +-2.5 %; c8 43.8-45.6; agg 175.4-182.6; prefill_4096 2437 +-2.0 %")
print("  (2388.3-2485.7; QSA-off rows fail by design); t512 430.5 +-2.5 %. Round-9 queue: b7 = b6 + C T8")
print("  fix = eager all-9 [cu,na] tables at first non-capturing decode call (cudaStreamIsCapturing guard) +")
print("  T8 tables_ready gate + narrow GDN_DEC_V2_T8=1 -> tokens==8 only (=2 -> 2..8 + DEBUG budgeted per-T")
print("  D2H dump; csrc/mamba/gfx906_decode_kernels.cu only, kernel untouched). Root cause OPEN: persistent")
print("  graph-pool reuse REFUTED by probe (46 s12 c969232dcd, CLOBBERED=False; port-moe amended 33/38/51 in")
print("  7fc7157382); candidates: (1) profiling throwaway pool (profile_cudagraph_memory captures T=8/T=7 FULL")
print("  graphs into throwaway pool -> lazily-created per-T tables dangle; T=8 healthy, T=7 untested) or")
print("  (2) T<8-specific engine input anomaly; decisive = b7 debug boot =2;DEBUG=1 + staggered 8->7->6->5.")
print("  Then stress/T-sweep/bisect (expected c8 ~40.4-40.6 / agg ~197 = 1.39x)")
print("  -> E/N=20 b4-vs-b5 stress -> AR bisect -> MTP c1/c2 profile -> HC epilogue/c1 norm -> HC P4")
print("  memory trade -> GDN deprioritized; QSA-HIP DONE.\n")
print("ROUND 7 (rev 5.27 FINAL): canonical tp8k7hc = HC out-param ADOPTED; w1 WITHHELD; AR NOT MEASURED")
print("  tp8k7hc (22-var = 21-var tp8k6f + VLLM_QWEN4EXP_HC_MIX_OUT=1; HC out-param commit 5e73433462;")
print("  csrc ops.h +5 / skinny_gemms_llmm1.cu +51 / torch_bindings.cpp +4; hyperconnection.py +38;")
print("  envs.py +7; default-OFF; bitwise; .so b3 bf98202199a5 131,716,624 B 10:08:37, _rocm_C")
print("  aff1dccc, _C_stable 91d6dec6, _moe_C dcf94f2b; build logs/k7_build.log BUILD_EXIT=0 10:09:14;")
print("  tree at boot b34dc56dd8; env_sha 836f9f04; KV 537,151; gate GREEN 10:48:49; bin_stale=0):")
print("  c1 17.892 (55.9 t/s) / c8 49.889 / agg 160.356 / prefill_4096 2260.342 t/s / TTFT@4096")
print("  1812.115 ms / TTFT@512 432.708; S2 1811.9 ms = 2260.5 t/s; P1 63 184.95 ms = 2074.4 t/s.")
print("  same-binary control tp8k7fo (21 vars, same .so b3, tree 5e73433462, env_sha 56563a5d):")
print("  17.908 / 51.662 / 154.853 / 2257.435 / 1814.449 / S2 1811.95 / P1 63 149.25 (== tp8k6f +-0.5 %,")
print("  no rebuild drift) -> DELTA c8 -1.773 ms (-3.43 %), agg +5.503 (+3.55 %), c1 -0.016, prefill")
print("  +0.13 %, S2 -0.05, P1 +35.7 (noise) -> HC leg PASS.")
print("  HC out-param: removes 3 torch.cat/mix (96 mixes x 13.0 us = -1.25 ms L1); e2e c8 -1.415")
print("  (tp8k7f) / -1.773 (tp8k7hc) = 113-142 % transfer; bitwise; zero-memory (KV +0.08 %, within")
print("  boot spread); c8 agg 160.36 = 1.13x vs llama.cpp (was 1.09x).")
print("  w1 WITHHELD (op-level win reverses in e2e): op-level b3 w1 7105 -> 5799 us/layer M=4096 uniform")
print("  (-18.1 %, -62.7 ms/48L), skew64 6708 -> 5034 (-25.0 %, -80.4), bitwise; 5 routings all")
print("  -18..-25 %; call shape/coverage identical (ncols_x 2560/nrows_x 192/ncols_y 4096/top_k 10/")
print("  tpp 44544; 48 calls/prefill, 0 at M=512/c1/c8); nblocks max uniform 5355-5371; reload 1.5-2x")
print("  not 8x. E2E tp8k7f: prefill -30.75 t/s, TTFT@4096 +25.06 ms, S2 +29.05 ms (+1.60 %),")
print("  P1 +836.55 ms (+1.32 %) WORSE. Hypothesis = in-forward context effect (26 KB un-pipelined")
print("  per-expert-run weight-tile loads lose two-phase register-prefetch latency hiding; forward w1")
print("  overlaps TP8 AR 560 ms/96 calls; op -1.29 ms/layer vs e2e +0.54 -> ~+1.8 ms/layer unaccounted);")
print("  round-8 decisive test = w1 kernel time in-forward trace; fix = K-chunk register prefetch /")
print("  expert-aligned chunks CH12/16; a96adcbbb3 stays default-OFF; no revert/rebuild.")
print("  AR push NOT MEASURED (tp8k7ar 24-var): boot hung at capture; no row. Load witness CLEAN")
print("  (PLE 31-32 s vs 178-185 s eager; loads 164.8-165.3 s cold; push one-shot + Using ['CUSTOM'];")
print("  lazy line once 10:57:30 TP0 after all 8 loads 10:57:26); TP1-7 silent; no capture/KV;")
print("  shm_broadcast 60-s warnings 10:58:29->11:01:29; 420 s timeout; mechanism = lazy 8-rank init")
print("  only TP0 reaches at capture entry -> deadlock. AR NOT ADOPTED; push-8 default-OFF; round-8")
print("  all-rank lockstep init / P2P handle exchange / eager post-load+barrier.")
print("  QSA HIP scoping: H1 13.23 vs Triton 10.07 ms/layer at 4096 rows (0.76x) + numerics bug")
print("  maxabs 8e-2 (512 rows 1.15x) -> negative; ISA 224 vs 256 dot2 (no-pad win real) but 80 global")
print("  loads/lane/tile vs 16 -> 866 vs 735 instr, latency-bound; dominant item = sparse attention")
print("  kernel 121 ms/12L; H2 design (8 lanes/token, q 48 VGPR, 24 loads/tile, ~370-400 instr, ~100")
print("  VGPR -> 8-10 warps/CU): 4-6 ms/layer (1.7-2.5x; -48..-72 ms/12L), band 4-8, kill >8.0 ->")
print("  conditional GO for 1.5-2 h round-8 prototype.")
print("  PARITY: pp4096 2260.342/2190 = 1.032x (S2 2260.5/2190 = 1.032x); P1 2074.4/1728 = 1.20x;")
print("  pp512 1183.25/857 = 1.38x; decode c1 55.9/46.2 = 1.21x; c8 agg 160.36/141.5 = 1.13x (was 1.09x).")
print("  c8 ceilings re-based: step 49.889 -> shares AR 11.22 / HBM 9.22 / nodes 3.78 / kernel 26.24;")
print("  HC cats removed (-1.25) -> aggregate 160.36 vs 350-433 = 2.2-2.7x away; remaining c8 lever =")
print("  AR transport (push-8 unmeasured) + kernel block (hc ~10.2, gemm_dense 9.24, norm 5.75, moe")
print("  5.28, gdn 4.23, attn 2.67) + HBM 9.22 + nodes 3.78.")
print("  CORRECTION: batch-8 PPL set is stochastic across runs -- rev-5.26 'QSA 3e-5 set shift' is")
print("  WITHDRAWN (deterministic checks = prompt_ppl + batch1; both sets healthy).")
print("  RULES: 13.9 op-level win must be confirmed in-e2e (routing/context can reverse sign); 13.10")
print("  deferred-init fixes must be validated at the later phase (lazy AR init). --check re-pinned to")
print("  tp8k7hc (c1 17.892 +-2.5 %, c8 49.2-50.9, agg 157.2-162.6, prefill 2260.342 +-2.5 %, TTFT")
print("  432.708 +-2.5 %). Rows chain tp8final -> tp8repack -> tp8hc -> tp8moe -> tp8gdn -> tp8k6f ->")
print("  tp8k7fo -> tp8k7hc. Round-8 order: QSA HIP H2; w1 in-forward trace/fix; HC 8-row/Q8; AR")
print("  push-8 capture init; HC epilogue; GDN deprioritized. Canonical tp8k7hc.\n")
print("ROUND 6 (rev 5.26 FINAL): canonical tp8k6f = MoE w2 expert-loop + QSA fulltail ADOPTED; PREFILL PARITY CROSSED")
print("  tp8k6f (21-var env = tp8gdn 19 + VLLM_GFX906_MOE_W2_LOOP=16 + VLLM_GFX906_QSA_PREFILL_FULLTAIL=1;")
print("  .so _C 45e121a9 (b2) 131,500,568 B 08:47:51, _rocm_C db821bb4, _C_stable 8ac5b949, _moe_C cc3d65da;")
print("  tree 428a312ace (M-gate <- f5582a8af1 QSA <- 807ee3a83a w2 loop); env_sha 56563a5d; KV 536,707;")
print("  gate GREEN 09:03:50; bin_stale=0; attach: c1 17.942 (55.7 t/s) / c8 51.670 (154.83 agg) /")
print("  prefill_4096 2260.634 t/s / TTFT@4096 1811.881 ms / TTFT@512 433.310; S2 1813.25 ms = 2258.9 t/s;")
print("  P1 63 230.2 ms = 2073.0 t/s.")
print("  same-binary control tp8k6fo (19 vars, same .so b2): 17.971 / 51.580 / 2158.765 / 1897.382 /")
print("  S2 1895.0 / P1 66 035.5 (== tp8gdn +-0.1 %, no rebuild drift) -> DELTA S2 -81.75 ms (-4.31 %),")
print("  P1 -2 805.3 ms (-4.25 %), prefill +4.72 %, c1 -0.03, c8 +0.09 (noise); vs tp8gdn: prefill")
print("  +4.66 % / -84.36 ms, S2 -82.35 ms, P1 -2 779.4 ms.")
print("  T3 w2 expert-loop: one block loads the 128-row w2 tile once, walks CHUNK token blocks (reload on")
print("  expert_ids change; dot loop stops at real 3 K-blocks); op-level b2 M=4096: 3905.4 -> 2726.6")
print("  us/layer = -30.2 % = -56.6 ms/48L, bitwise 29b8c144; M=512 664.5 -> 620.6 (-2.1 ms/48L, bitwise);")
print("  M=8 88.3 -> 88.0 gated off (bitwise 2aeef882); gate ncols_y >= 1280 <=> M>=128; csrc moe.cuh +180")
print("  lines 807ee3a83a.")
print("  T2 QSA fulltail (f5582a8af1, Python-only): _qsa_ft_prefill_kernel (735 vs 1117 instr; 239 VGPR,")
print("  0 spills, 4 prog/CU): 11.87-11.96 -> 10.03-10.10 ms/layer = -22.2 ms/12L (1.18-1.19x); max abs")
print("  3.05e-5 / mean 2e-9 (two unmasked steps bitwise).")
print("  transfer: T3 100 % (op -56.6 + T2 -22.2 = -78.8 sum -> e2e -81.75 S2 / -85.5 prefill = 104-108 %)")
print("  c8 gate: first attempt tp8k6 c8 53.64 (+2.10) = un-gated w2 loop at M=8 (c8 decode takes MMQ")
print("  ggml_moe_a8 since _gguf_moe_mmq_min_tokens()=5; grid ~100 -> +34.4 us/layer) -> fixed by 428a312ace")
print("  gate n_tokens >= 128 -> rebuild .so b2 -> final c8 51.580 -> 51.670 (+0.09 noise), bitwise decode;")
print("  batch8-PPL set shift = QSA 3e-5 near-tie tokens (NOT w2). JIT caveat: first >512-row prefill pays")
print("  ~757 ms one-time Triton compile (S2/P1 warm; warmup tooling queued).")
print("  T1 GDN chunk_h NEGATIVE: 0.557-0.569 ms/layer; two dependent tl.dot chains ~70 % at ~4.1 TF = 15 %")
print("  of fp16 peak; single-tile +0.031 / transposed +0.281 / fp32 +0.51-1.31 ms/layer; two-level scan")
print("  rejected; HIP ceiling -6.5..-10.4 ms/36L -> GDN ~74 ms kernel-redesign-only, deprioritized.")
print("  T4 glue NEGATIVE: in-graph launch marginal 1.96 us (not 4.03-4.09 trace) -> c1 glue ~1.6 ms real;")
print("  best fusion -0.405 ms c8 / 0 c1; best c1 epilogue -0.16 ms -> not funded; >1 ms c8 item = 4-row")
print("  HC-chunk rejoin torch.cat 328.9 calls/1.558 ms -> HC 8-row path; corrects 7-2 '811 x 4.2 us' (~2x).")
print("  PARITY CROSSED: pp4096 2260.6/2190 = 1.032x (1811.9 vs 1870.3 ms = 58.4 ms FASTER); S2 1.031x;")
print("  P1 2073.0/1728 = 1.20x; pp512 1181.6/857 = 1.38x; decode 1.21/1.29/1.42x (tp8final basis).")
print("  vs tp8final: prefill +12.77 %, TTFT@4096 -231.3 ms, S2 -225.75 ms, P1 -7.66 s, c1 +0.4 %, c8 -1.0 %.")
print("  Progression: 0.955x -> 0.968x -> 0.976x -> 0.986x/0.987x -> 1.032x/1.031x. Rows chain tp8final ->")
print("  tp8repack -> tp8hc -> tp8moe -> tp8gdn -> tp8k6f (+ control tp8k6fo; diagnostics tp8k6off/tp8k6).")
print("  Remaining (round 7): MoE w1 expert-loop ~50-77 ms/48L; QSA hand-written HIP ~121 ms/12L; HC 8-row/")
print("  Q8 c8 path; HC epilogue fusions ~18-21 ms; GDN deprioritized; warmup + re-pin quick_probe --check;")
print("  no config/tile lever left.\n")
print("ROUND 5 (rev 5.25 FINAL): canonical tp8gdn = GDN pinned-tile overrides ADOPTED (HC + MoE + GDN)")
print("  tp8gdn (19-var env = tp8moe 17 + VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32 +")
print("  VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4; Python-only commit 07f9ce3d1c, .so 66b8fb13 unchanged")
print("  -- no rebuild drift; env_sha 17f12669; tree 07f9ce3d1c; KV 539,812; dedicated gate GREEN")
print("  07:21:07 (D 4-61); attach auto-gate attempt-1 D-only upper-bound flake (66 vs 64) waived,")
print("  retry GREEN 07:21:53; attach 07:22:52): c1 17.957 / c8 51.532 / agg 155.243 /")
print("  prefill_4096 2160.066 t/s / TTFT@4096 1896.239 ms / TTFT@512 438.257; S2 1895.6 ms =")
print("  2160.8 t/s; P1 66 009.6 ms = 1985.7 t/s.")
print("  vs tp8moe (17.915/51.633/2137.908/1915.892/S2 1914.15/P1 66 577.8): prefill +22.16 t/s")
print("  (+1.04 %), TTFT@4096 -19.65 ms, S2 -18.55 ms (-0.97 %), P1 -568.2 ms (-0.85 %); c1 +0.04 /")
print("  c8 -0.10 flat (prefill-only lever). vs tp8repack: +69.4 t/s (+3.32 %), S2 -62.3 ms, P1 -2128 ms.")
print("  L1 paired A/B x36 GDN layers (notes/33 s17/17.1; raw gdn-r5-20261215-0720): recompute_w_u")
print("  BK=BV=32,w4,s2 -8.27 ms + chunk_o BK=64,BV=64,w4,s2 -3.66 ms = -12.06 ms/prefill, BITWISE")
print("  IDENTICAL (0/3.15M, 0/98k); direct recompute 0.357 -> 0.191 ms/layer; split-N not faster;")
print("  chunk_h 16x4 optimal; kkt/merge/solve optimal; scalar_sigmoid_mul = C++ SigmoidAndMul (not a")
print("  lever); config spaces swept; x48 label corrected to x36 GDN layers.")
print("  mechanism = pinned-tile overrides: recompute BK/BV hardcoded call args (autotuner only")
print("  warps x stages, picks 4 warps) -> env sets BK/BV + pins Config({},w=4,ns=2); chunk_o pinned")
print("  first config BK=32,BV=32,w=2 overridden via _OVERRIDES to 64x64x4; Python-only wy_fast.py +")
print("  gfx906_pin.py; startup witness 'gfx906: FLA pin overrides active'; unset = byte-for-byte.")
print("  L1->e2e transfer band 1.0-1.5x (not a point): GDN 150 %; HC 123 %; MoE 50-60 %.")
print("  reconciliation: rev 5.21/5.24 'GDN config ceiling -3.3 ms / kernel-redesign only' was for")
print("  AUTOTUNER configs; call-arg/tile overrides are a third path -> -12.06 ms L1 / -18.55 ms S2;")
print("  residual ~86 - 12.06 = ~74 ms at 36 layers: chunk_h 22.2 + recompute ~20 + chunk_o ~14 +")
print("  merge 5.2 + kkt 4.6 + scalar 6.3 + ~2 -- still 1-3 TF, kernel-redesign only.")
print("  PARITY both bases: attach 2160.066 vs 2190 = 0.986x (~30 t/s / 1.4 %; 1896.2 vs 1870.3 ms);")
print("  S2 1895.6 vs 4096/2190=1870.3 ms -> 0.987x; vs older 1902 ms yardstick -> 1.003x (6.4 ms")
print("  faster, S2 parity crossed vs that basis); P1 1985.7 vs 1728 = 1.149x; c1 55.7 vs 46.2 = 1.21x;")
print("  pp512 1168 vs 857 = 1.36x. Progression: tp8repack 0.955x -> tp8hc 0.968x -> tp8moe 0.976x ->")
print("  tp8gdn 0.986x attach / 0.987x S2. Rows chain: tp8final -> tp8repack -> tp8hc -> tp8moe -> tp8gdn.")
print("  Remaining: GDN chunk_h/recompute ~74 ms at 1-3 TF; hand-written QSA 39-78 ms/12L; MoE w2/w1")
print("  redesign; HC epilogue fusions ~18-21 ms; NO config/tile lever left. No more boots; phase closes.\n")
print("ROUND 3 (rev 5.19): dense two-plane repack ADOPTED -- tp8repack = FINAL_ENV + Q8_REPACK_MMQ=1")
print("  (gate GREEN; env_sha fc6b76ea; tree 84dc14db80; witness two-plane repacked layout + 64x128 dp4a tile):")
print("  prefill_4096 2090.69 t/s / 1959.16 ms (attach); S2 4096/256 1957.0/1958.8 ms (2093 t/s); TTFT@512 447.91")
print("  c1 17.956 / c8 52.382 / agg 152.7 vs tp8final 17.867 / 52.195 / 153.27 = +0.09/+0.19 ms (noise)")
print("  vs tp8final: prefill +4.3 % / -84.1 ms (attach), S2 -81 ms, TTFT@512 -14.1 ms; decode unchanged")
print("  vs iso-revert: c1 -3.53 / c8 -4.26 ms, prefill +25.3 % / -496 ms; parity 2093/2190 = 0.955x (was 0.92x)")
print("  gap to 1902 ms yardstick: ~55 ms (S2 1957) / ~57 ms (attach 1959.2); old 2453-(147+148+190+88) superseded")
print("  FINAL (rev 5.28): canonical b6 tp8k8qhipf = c1 17.947 (55.72 t/s) / c8 44.911 / agg 178.130 /")
print("  prefill_4096 2436.795 t/s / TTFT@4096 1680.897 ms / TTFT@512 430.465 / S2 1683.15 ms (2433.5 t/s)")
print("  / P1 58 762.35 ms (2230.5 t/s). PARITY: prefill 1.113x, S2 1.111x, P1 1.291x, c1 1.206x, c8 agg")
print("  1.259x, pp512 1.388x, TTFT@4096 1.132x (like-for-like 1.113x), TTFT@512 ~1.40x. Same-binary b6")
print("  control tp8k8qhipfo: 17.922/45.009/177.742/2376.481/1723.557/429.71/1727.25/60 510.1 -> QSA")
print("  delta TTFT@4096 -42.66 ms, prefill +60.31 t/s (+2.54 %), S2 -44.10 ms (-2.55 %), P1 -1 747.75 ms")
print("  (-2.89 %), c1 +0.025, c8 -0.098, t512 +0.75 ms -> PASS. w1 128+64 fix (prefill -83 ms, TTFT@4096")
print("  -87.7 / S2 -83.3 / P1 -4.30 %) + HC decode fast kernels (c8 -5.892 ms, agg +13.18 %) + QSA-HIP H2")
print("  (121 -> ~70 ms/12L; op predicted -50.1 -> e2e -42.66 = 85 %) adopted; b5 stage tp8k8fast2")
print("  (17.920/44.717/178.903/2372.242/1726.64/1728.4/60 473.75); tp8k8df b5 control 17.903/50.609/")
print("  158.075/2373.18/1725.95/1729.3/60 444.05; w1 b4 pair tp8k8w1fo 22-var 17.950/49.690/160.988/")
print("  2261.0/1811.79/1811.8/63 207.8 vs tp8k8w1f 23-var 17.980/50.041/159.9/2376.0/1724.08/1728.5/")
print("  60 489.5; tp8k8dall 27-var c8 45.719/agg 174.98; tp8k8cmvf GPU memory fault (no row) -> round-9")
print("  b7 = b6 + C T8 fix = eager all-9 [cu,na] tables at first non-capturing decode call (capture guard)")
print("  + T8 tables_ready gate + narrow GDN_DEC_V2_T8=1->T=8 only / =2->2..8 + DEBUG budgeted dump; csrc")
print("  gfx906_decode_kernels.cu only. Root cause OPEN: graph-pool reuse REFUTED by probe (46 s12 c969232dcd,")
print("  CLOBBERED=False; 7fc7157382); candidates: profiling throwaway pool (T=8/T=7 captured into throwaway")
print("  pool -> per-T tables dangle; T=8 healthy, T=7 untested) or T<8 input anomaly; decisive = b7 debug")
print("  boot =2;DEBUG=1 + staggered 8->7->6->5. Then stress/T-sweep/bisect -> expected c8 ~40.4-40.6 /")
print("  agg ~197 = 1.39x.")
print("  c8 44.911 = AR 11.22 + hc ~3.8-4.9 + gemm_dense 9.24 + norm 5.75 + moe 5.28 + gdn 4.23 + attn 2.67;")
print("  agg 178.13 = 1.259x llama; c8 vs 350-433 = 2.0-2.4x. MTP c8 closed negative (tp8k8mtp profile row")
print("  only: c1/c2 ~74.9/78.2); AR parked (3 hangs; push kernel never ran). Rules 13.12-13.16; E-red freq")
print("  2 of 6 clean b5/b6 boots -> round-9 N=20 stress. --check pin: c1 17.95 +-2.5 %, c8 43.8-45.6, agg")
print("  175.4-182.6, prefill_4096 2437 +-2.0 % (2388.3-2485.7; QSA-off rows fail by design), t512 430.5")
print("  +-2.5 %. Round-9 queue: b7 C T8 fix -> E/N=20 -> AR bisect -> MTP c1/c2 -> HC epilogue/c1 norm ->")
print("  HC P4 -> GDN deprioritized; QSA-HIP DONE.")
print("  Docs: notes/49 s10; 42 s14; 51 s5.3; 46 s11; 33 s20.2; 38 s13.12-13.16; 29 sR; 99.\n")
print(f"{'component':44s}{'bytes':>15s}{'MiB':>9s}{'ms@769':>8s}{'share':>7s}")
for k in ORDER:
    print(f"{NAME[k]:44s}{int(B[k]):>15,d}{B[k]/MiB:>9.1f}{ms(B[k]):>8.3f}"
          f"{100*B[k]/total:>6.1f}%")
print(f"{'TOTAL batch 1, D=512':44s}{int(total):>15,d}{total/MiB:>9.1f}{ms(total):>8.3f}")
print(f"\naggregate over 8 ranks, batch 1: {8*total/GB:.2f} GB/step")

dense = sum(B[k] for k in DENSE_KEYS)
act = sum(B[k] for k in ACT_KEYS)
experts_b1 = B['experts']

# ---- batch scenarios ------------------------------------------------------------
# shipped c8: dense (except HC, router) re-streamed x8 by the generic MMVQ path,
# HC read twice by the 4-row chunking, router once (batched GEMM), experts x8 routes.
b8_shipped = ((dense - B['hc'] - B['router']) * 8 + B['router']
              + B['hc'] * 2 + experts_b1 * 8 + act * 8)
b8_mv = (dense - B['hc'] - B['router']) + B['router'] + B['hc'] * 2 + experts_b1 * 8 + act * 8
E = 512
distinct = E * (1 - (1 - 1 / E) ** 80)          # ~73.7 distinct experts of 80 routes
b8_ideal = dense + experts_b1 * (distinct / 10) + act * 8
b8_ub = dense + experts_b1 + act * 8
b4 = dense + experts_b1 * 4 + act * 4


def show(label, b, streams):
    print(f"{label:62s}{b/GB:7.3f} GB {ms(b):6.2f} ms  agg {streams/ms(b)*1e3:7.1f} tok/s")


print("\n-- batch 8 --")
show('c8 shipped kernels (dense re-streamed x8, HC x2)', b8_shipped, 8)
show('c8 + Q8_MULTIVEC (dense once, HC still x2)', b8_mv, 8)
show('c8 IDEAL (all weights once, %.0f distinct expert routes, act x8)' % distinct, b8_ideal, 8)
show('c8 upper bound (even experts once - not physical)', b8_ub, 8)
print("\n-- batch 4 / batch 1 --")
show('c4 (rows<=4: weights read once)', b4, 4)
show('c1 ledger', total, 1)

# ---- rev 5: canonical shipped base + FULL-graph trace collectives -------------------
# FINAL bundle tp8final attach row (results/scoreboard.csv; attach 04:12:17, HEAD 551bce3909b0,
# env_sha a9cee315, .so ff25938d2c7d, KV 589491, batch-8 numerics GREEN): c1 17.867, c8 52.195,
# agg 153.271, prefill 2004.677, TTFT@512 462.017, TTFT@4096 2043.222.
# Fixed control iso-revert attach (03:16:12): c1 21.484 (boot 21.478), c8 56.642 (56.66),
# agg 141.238 (141.193), prefill 1668.265 (1664.996), TTFT@512 491.314, TTFT@4096 2455.246.
# Corrupt-base kfusion-gdn row (c8 55.58 / 143.94) RETIRED. c4 = reval2 34.53 (rows 1-4 coherent).
MEAS = {'c1': 17.867, 'c4': 34.53, 'c8': 52.195}
BYTES = {'c1': total, 'c4': b4, 'c8': b8_mv}          # shipped byte sets (§2/§3)
# FULL-graph trace (profile-decode, 01:11; /tmp/pd/adjust_B{1,4,8}.txt): 99 nccl nodes/step
# = 98 ARs + 1 AG = 96 layer ARs + embedding AR (idx 0) + PLE AR (model.layers.1.ple) +
# logits all-gather (idx 98, grid [2,1,1], 87.8/159.5/273.6 us). Skew-corrected collective
# bucket 6.07 / 7.23 / 11.51 ms; steady idx 31-97 = 46.2/56.8/97.2 us, early idx 1-30 =
# 75.0/90.9/125.2 us, all-node 46.6/58.1/97.9 us; idx-0 embedding AR raw = 13.3/17.6/13.5 ms
# (launch skew, removed). Real-step cost; the 23:55 96-AR chain L1 is the transfer-only lower
# bound. Split: trace = floor + skew (2.54/2.60/3.94 ms); a faster collective removes only the
# transfer part (~2.2 ms @c1 / ~5.3 ms @c8); optimistic push (also shortens early-node flag
# propagation) ~3.1 ms @c1 / ~6.5-7.7 ms @c8.
COL_TRACE = {1: 6.07, 4: 7.23, 8: 11.51}
COL_FLOOR = {1: 3.53, 4: 4.63, 8: 7.57}   # 96-AR chain in one graph (ar-fuse L1)
# HIP graph node cost on MI50 = 1.26 us/node (fill_) / 1.41 (add_); inventory ~1.2-1.5 k c1,
# 1.5-1.8 k c8 (notes/46); smallest real GEMV node 3.74 us -> node floor ~2.5-2.8 ms.
NODE = {1: 2.6, 4: 2.6, 8: 2.8}
# FINAL-binary coherent trace (tp8prof, 128-prompt; notes/35 s11, notes/99 s18): AR c1 5.93 /
# c4 7.23 (unchanged; no c4 re-take) / c8 11.22; node floor 2.51 / 2.6 / 3.78 (1996 / 3003
# kernels). Matrix headline stays attach 17.867 / 52.195; trace budget c1 17.99, c8 50.47.
FT = {'ar': {1: 5.93, 4: 7.23, 8: 11.22}, 'node': {1: 2.51, 4: 2.6, 8: 3.78}}

# trace family map (ms, skew-corrected median step; provisional)
TRACE = {
    'c1': {'collective': 6.07, 'gemm_dense': 6.09, 'norm_elem': 3.42, 'hc': 3.18,
           'moe_expert': 1.27, 'attention': 0.93, 'other': 0.84, 'gdn': 0.69,
           'fill': 0.24, 'ple': 0.03},
    'c8': {'collective': 11.51, 'gemm_dense': 12.44, 'hc': 11.50, 'moe_expert': 7.95,
           'norm_elem': 5.32, 'gdn': 4.26, 'attention': 2.75, 'other': 0.83,
           'fill': 0.62, 'moe_route': 0.38, 'ple': 0.04},
}

print("\ncollective ceilings (un-fused chain kept): trace vs transfer-floor")
for lab, b, s_ in (('c1', total, 1), ('c4', b4, 4), ('c8-ideal', b8_ideal, 8),
                   ('c8-multivec', b8_mv, 8)):
    print(f"  {lab:12s} HBM {ms(b):5.2f} | +trace {COL_TRACE[s_]:5.2f} = {ms(b)+COL_TRACE[s_]:5.2f} ms "
          f"-> {s_/(ms(b)+COL_TRACE[s_])*1e3:6.1f} tok/s | +floor {COL_FLOOR[s_]:4.2f} = "
          f"{ms(b)+COL_FLOOR[s_]:5.2f} ms -> {s_/(ms(b)+COL_FLOOR[s_])*1e3:6.1f} tok/s")

print("\npush-8 did NOT land (not viable as-is, no A/B row): potential ceilings only, AR line stays")
print("trace-based (6.07/7.23/11.51 ms; floor 3.53/4.63/7.57):")
print("  transport-only saving ~2.2 ms c1 / ~5.3 ms c8 -> c1 %.0f t/s, c8 %.0f t/s"
      % (1/(3.60+(6.07-2.2))*1e3, 8/(7.24+(11.51-5.3))*1e3))
print("  optimistic (also shortens early-node flag propagation ~3.1 / 6.5-7.7 ms) -> "
      "c1 %.0f t/s, c8 %.0f-%.0f t/s"
      % (1/(3.60+(6.07-3.1))*1e3, 8/(7.24+(11.51-7.7))*1e3, 8/(7.24+(11.51-6.5))*1e3))

print("\ntransport-vs-skew split (trace - transfer floor):")
for s_ in (1, 4, 8):
    print(f"  c{s_}: trace {COL_TRACE[s_]:.2f} = floor {COL_FLOOR[s_]:.2f} + skew "
          f"{COL_TRACE[s_]-COL_FLOOR[s_]:.2f} ms; transport saving ceiling ~"
          f"{99*(36.8-15)/1000:.1f} (c1) / {99*(78.9-25)/1000:.1f} (c8) ms")

print("\nbatch-8 ceilings:")
print("  HBM-only (dense+HC once, 74 routes, act x8): 8/%.2f ms = %.0f tok/s" % (ms(b8_ideal), 8/ms(b8_ideal)*1e3))
print("  + trace collective 11.51 ms:               8/%.2f ms = %.0f tok/s" % (ms(b8_ideal)+11.51, 8/(ms(b8_ideal)+11.51)*1e3))
for pen in (3.6, 4.1):
    print("  + measured dense floor (+%.1f ms) + trace:  8/%.2f ms = %.0f tok/s"
          % (pen, ms(b8_ideal)+pen+11.51, 8/(ms(b8_ideal)+pen+11.51)*1e3))
print("  full weight sharing (not physical):        8/%.2f ms = %.0f tok/s" % (ms(b8_ub), 8/ms(b8_ub)*1e3))

print("\nmeasured vs roofline (decode basis tp8final attach; repack decode +0.09/+0.19 = noise; final-trace AR/nodes):")
for lab, s_ in (('c1', 1), ('c4', 4), ('c8', 8)):
    m, b = MEAS[lab], BYTES[lab]
    resid = m - FT['ar'][s_] - ms(b)
    kern = resid - FT['node'][s_]
    print(f"  {lab}: measured {m:6.3f} ms | bytes {b/GB:5.3f} GB | HBM roof {ms(b):5.2f} | "
          f"collectives {FT['ar'][s_]:5.2f} ({FT['ar'][s_]/m*100:4.1f}%) | nodes {FT['node'][s_]:.2f} | "
          f"residual {resid:5.2f} -> kernel block {kern:5.2f} ms ({b/(kern/1e3)/1e9:.0f} GB/s)")
print(f"  final bundle aggregate c8 = {8/MEAS['c8']*1e3:.2f} tok/s  (control 141.24; corrupt kfusion-gdn 143.94 retired)")
print("  control iso-revert: c1 21.484 / c8 56.642 / agg 141.238; bundle deltas -3.617 / -4.447 ms, +12.03 t/s")
print("  (corrupt-base kfusion-gdn: c1 21.433 valid timing / c8 55.58 / 143.94 retired; c8 +1.08 ms shift)")

print("\ncoherent final-binary trace budget (tp8prof, 128-prompt; notes/35 s11):")
print("  c1: 17.99 = 5.93 AR + 3.60 HBM + 2.51 nodes + 5.95 kernel (465 GB/s); busy_adj 19.05 (+1.06)")
print("  c8: 50.47 = 11.22 AR + 9.22 HBM + 3.78 nodes + 26.24 kernel (270 GB/s); busy_adj 51.83 (+1.36)")
print("  build#2 map: c8 kernel block 32.05 (221 GB/s) -> 26.24 (270 GB/s, -5.81); c1 9.17 -> 5.95")
print("  family c8: hc 11.48 > AR 11.22 > gemm 9.24 > norm 5.75 > moe 5.28 > gdn 4.23 > attn 2.67")
print("  family c1: AR 5.93 > norm 3.39 > hc 3.17 > gemm 2.71 > moe 1.26 > attn 0.88 > gdn 0.68")
print("  attach row (512-prompt): c1 17.867 -> 5.83 (474 GB/s); c8 52.195 -> 27.98 (253 GB/s) on")
print("  final-trace AR/nodes; +1.7 ms vs 128-prompt trace = routing-dependent MoE (moe 5.28 here)")
print("  ceilings re-based on AR 11.22: 433 ideal byte set / 391 shipped dense / ~355-363 dense-floor")
print("  (tables keep 427 / 386 / ~350-360 on build#2 11.51 as conservative; +1.5 %)")
print("  c1 on the final AR line: 1/(3.60 + 5.93) = 105 tok/s (was 103 on 6.07); note 45 47c3075b9f")
print("  skew: 2.40 / 2.60 / 3.65 (was 2.54 / 2.60 / 3.94); transport-only 2.2 / 5.3 unchanged")
print("  prefill: final bundle 2004.68 t/s / TTFT@4096 2043.22 ms vs control 1668.27 / 2455.25")
print("    -> +336.4 t/s (+20.2 %), -412.0 ms; fixed-control additive -390..-398 predicted -> -412.0")
print("    = 14-22 better, no masking; parity 1870 ms needs -173: repack -88 + ~45 % GDN ceiling,")
print("    or ~91 % GDN alone; both ceilings -> 1765 ms -> ~2320 t/s; note 49 final 182dde67dd")

print("\ntrace family map (ms, build#2 historical; sums ~ busy_adj 22.83 / 58.73; c8 column = build#2 timing):")
for lab in ('c1', 'c8'):
    f = TRACE[lab]
    print(f"  {lab}: " + "  ".join(f"{k}={v:.2f}" for k, v in f.items()) + f"  (sum={sum(f.values()):.2f})")
print("  ratios: HC 3.18 vs 1.694 ms roof = 1.9x (c1); routed experts 1.27 vs 0.489 = 2.6x")
print("  36-call fp16 rocBLAS Cijk: 3.78 / 3.77 / 3.97 ms fixed @c1/c4/c8 (attribution pending)")

# ---- measured L1 anchors folded in rev 3 (notes/43 §9, notes/42 §5, hc-opt) ----
print("\nL1 anchors at c8:")
# note 43's dense component = GDN + QSA + shared expert + lm_head + PLE = 0.739 GB/token
DENSE_COMP = sum(B[k] for k in ('shexp', 'gdn', 'gdn_extra', 'qsa', 'lm_head', 'ple'))
print(f"  dense component ({DENSE_COMP/GB:.3f} GB/token): shipped 9.38 -> MULTIVEC 5.07 ms; "
      f"byte roof {ms(DENSE_COMP):.2f} ms; measured read-once floor 4.60-5.10 ms (occupancy-bound)")
print(f"  HC fp16, 2x4-row chunks: 11.837 ms (byte roof {ms(B['hc']*2):.2f} ms, 29 %)")
print("  hc-opt final (notes/42): down 1.98x; chain -0.10 ms M=4 / -1.91 ms c8 -> below gate, default-OFF")
print("  fills: real path ~15 ms = 0.6 % prefill (notes/33 §3.4/§8.4); /tmp/p8d '220 fills' trace retracted")

# ---- prefill: P4 measured ledger (profile-decode; notes/33 §9) + levers ------------------
PREFILL = {'expert_moe': (630, 25.8), 'rocblas_fp16': (610, 25.0), 'qsa_attn': (313, 12.8),
           'q8_dense': (313, 12.8), 'allreduce_honest': (222, 9.1), 'gdn_chunked': (213, 8.7),
           'hc_elementwise': (94, 3.8), 'fill_elem_conv_ple': (49, 2.0)}
print("\nprefill P4 trace (honest device 2444 ms; unprofiled TTFT control 2452.8 ms):")
for k, (m_, sh) in PREFILL.items():
    print(f"  {k:18s}{m_:5.0f} ms {sh:5.1f} %")
print("  QSA sparse splitk 295.8 ms = 12.1 %; 19.34 GFLOP/rank/layer useful (25.8 all-pairs)")
print("    = 0.78 TF useful / 1.08 TF padded per GPU = 3-4 % of 26.4 TF fp16 (prefill-attn)")
print("  QSA launch-config L1: 11.92 ms/layer @1.62 TF/557 GB/s vs 23.9 base = 1.99x (-47.8 %)")
print("    1.99x launch-config ceiling; ~1.99x achieved on the kernel (L1)")
print("    QSA-alone e2e not separately booted; combined-boot prefill -427 ms, additive attribution")
print("    QSA share -141..-149 ms = 5.8-6.1 % (HC -124 A/B + QSA -141..-149 + FLA -125 = -390..-398;")
print("    measured -427 = 29-37 ms better -> no masking; excess = HC/FLA/QSA conservatism/interaction,")
print("    NOT MMQ (MMQ arm measured no-gain, notes/35 §10)")
print("  HC call-form: P4/L1 ceiling -147 ms; moerepack A/B measured -124 ms")
# measured hc-mmq combined row (prefill-attn 02:29; sha 77f688818c, env_sha 0f74af27)
ctrl = {'c1': 21.433, 'c8': 55.580, 'agg': 143.94, 'prefill': 1666.53, 'ttft4096': 2457.80, 'ttft512': 492.57}
comb = {'c1': 23.213, 'c8': 55.847, 'agg': 143.25, 'prefill': 2017.10, 'ttft4096': 2030.64, 'ttft512': 528.90}
print("  combined prefill row hc-mmq MEASURED (prefill VALID; c8 cells VOID): c1 23.213 (+1.78, HC-layout leak, fixed e0098e0562)")
print("    c8 55.847 (+0.27) / agg 143.25 (-0.69) — build#2 corrupt-output timings, VOID")
print(f"    prefill_4096 {comb['prefill']:.1f} t/s (+{comb['prefill']-ctrl['prefill']:.1f}, "
      f"+{100*(comb['prefill']/ctrl['prefill']-1):.1f} %), TTFT@4096 {comb['ttft4096']:.1f} ms "
      f"(-{ctrl['ttft4096']-comb['ttft4096']:.1f} ms), TTFT@512 {comb['ttft512']:.1f} (+{comb['ttft512']-ctrl['ttft512']:.1f})")
print("    decode caveat NOT QSA: QSA flag inert for base_programs <= 512; HC-layout leak (fixed e0098e0562);")
print("    no isolation boot as of 02:35; combined arm not adopted; base stays kfusion-gdn")
anchor = comb['ttft4096']; parity = 4096 / 2190 * 1e3
print(f"  parity with llama.cpp 2190 t/s = {parity:.0f} ms -> need -{anchor-parity:.0f} ms from the anchor: "
      f"repack -88 + ~38 % GDN, or ~84 % GDN alone")
print(f"    +dense repack -88 -> {anchor-88:.0f} ms ({4096/((anchor-88)/1e3):.0f} t/s); "
      f"+GDN -190 +repack -88 -> {anchor-278:.0f} ms ({4096/((anchor-278)/1e3):.0f} t/s, 1.07x)")
print("  push-8: NOT viable as-is (flag slows host load ~6x even warm; no A/B row) - AR line stays")
print("    trace-based; potential ceilings only")
print("  GDN out_proj e2e (final bundle tp8final; ② closed):")
print("    c1 17.867 ms (-3.617, -16.8 %), c8 52.195 ms (-4.447, -7.9 %), agg 153.271 (+12.03, +8.5 %)")
print("      vs fixed control attach 21.484 / 56.642 / 141.238 (boot-vs-boot -3.611 / -4.465 / +12.08)")
print("    attribution: c8 -4.45 = out_proj ~-3.4 (trace-bounded 3.971->0.565; L1 36x99.3->15.7 us")
print("      = -3.01 isolated; in-engine/L1 0.90) + SMALL_M ~-1.05; c1 -3.62 = out_proj -3.48 +")
print("      residual -0.14 (fixed control 21.484 vs old kfusion-gdn 21.433 = +0.05)")
print("    prefill 2004.677 t/s, TTFT@512 462.017, TTFT@4096 2043.222 -> +336.4 t/s (+20.2 %), -412.0 ms;")
print("      prefill/TTFT deltas = HC_PREFILL+QSA_PREFILL+FLA (not out_proj/SMALL_M)")
print("    batch-8 numerics GREEN (b8 PPL [1.072..1.251] x2, coherence 8/8, prompt PPL 1.2318803027669676)")
print("    budget: c1 kernel block 9.21->5.59-5.60 ms (494 GB/s); c8 33.13->~28.7 ms (247 GB/s)")
print("    practical: c1 %.1f t/s, c8 %.1f t/s aggregate; adopt rows 1-8 (notes/47 9af9aa1094)"
      % (1/0.017867, 8/0.052195))
print("    old build#2 rows retired: arm 17.952/52.314 (c8 void), corrupt kfusion-gdn 21.433/55.58/143.94")
print("    coherent tp8prof decomposition (128-prompt; notes/35 s11): c1 -3.49 = out_proj -3.48")
print("      (Cijk 3.78 -> 0.30; _hc_gemv_kernel 98->134); c8 -6.19 = kernel block -5.81:")
print("      out_proj -3.19 (3.97 -> 0.78 in _hc_gemv_wide 98->134), indexer -1.19")
print("      (triton_matmul 12x112.3 us -> _small_m_gemv 12x~13 us), GDN ungroup +2.08")
print("      (grouped_multivec 48x1.83 gone; multivec 110->254), norm_elem +0.43 (quantize")
print("      158->266), MoE routing -2.67 (7.95 -> 5.28), median-basis residual -1.27; then")
print("      AR -0.29, nodes +0.98, - fixed-base shift 1.08 (56.66 vs 55.58) -> -5.81-0.29+0.98-1.08")
print("      = -6.20 ~ -6.19; 55.58-5.81-0.29+0.98 = 50.46; 56.66-6.19 = 50.47")

# ---- TP4 comparison (corrects notes/16) -----------------------------------------
T4 = {
    'experts': 48 * 10 * (2 * 160 * 2560 + 2560 * 160) * Q8,
    'shexp': 48 * (2 * 640 * 2560 + 2560 * 640) * Q8 / 4,
    'gdn': 48 * (1280 * 2560 + 768 * 2560 + 768 * 2560 + 2 * 6 * 2560) * Q8 * 2,
    'qsa': 12 * (1536 * 2560 + 2 * 256 * 2560 + 768 * 2560) * Q8 * 2,
    'indexer': 12 * 640 * 2560 * 2,
    'hc': 48 * 2 * (320 * 10240 + 10240 * 336) * 2 + 2 * 320 * 10240 * 2,
    'lm_head': (248320 // 4) * 2560 * Q8,
    'router': 48 * 512 * 2560 * 4,
    'ple': 12800 * 2560 * Q8 / 4,
    'attn': 12 * 2048 * 256 * 2 * 2,
    'state': 2 * 36 * (12 * 128 * 128 * 4),
    'indexer_cache': 3072 * 512,
}
t4 = sum(T4.values())
print(f"\nTP4 corrected ledger = {t4/MiB:.0f} MiB vs notes/16's 1889.4 MiB "
      f"({100*(t4/MiB)/1889.4-100:+.0f}%)")

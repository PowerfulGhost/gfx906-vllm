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
print("REV 5.11 c8 STATUS: batch-8 corruption FIXED on the reverted build (.so ff25938d2c7d).")
print("  Fixed-base control (iso-revert): c1 21.478, c8 56.66, agg 141.19 (batch-8 coherent).")
print("  Corrupt-base kfusion-gdn (c1 21.433 / c8 55.58 / 143.94) RETIRED; fixed-base c8 = +1.08 ms.")
print("  The 01:11 trace c8 column is still build#2 timing-only; +1.08 ms lands in the c8 kernel")
print("  block (32.05 -> ~33.1 est.); re-trace optional, delta vs fixed control is the robust number.")
print("  Arm expected: c1 ~17.95-18.0, c8 ~53.3-53.4, agg ~149-150 (pending fixed-build arm row).")
print("  Final bundle (fixed bin + out_proj rows 1-8 + SMALL_M=8 + prefill flags): batch-8 numerics")
print("  GREEN (b8 PPL [1.072,1.251,1.214,1.18,1.218,1.133,1.15,1.118] x2, coherence 8/8, prompt")
print("  PPL 1.2318803027669676, b1 1.1195 = old arm); rows-5-8 _hc_gemv coherent on correct base.")
print("  EARLY timing (ladder; attach row pending ~04:05-04:10): c1 17.97/17.89 -> 17.93; c8 52.92/52.86 -> 52.89")
print("  vs fixed control 21.478/56.66: c1 -3.55 (-16.5 %), c8 -3.77 (-6.7 %); churn b1..b8")
print("    17.9/24.3/27.5/31.0/41.2/43.6/49.5/50.7 ms; attribution out_proj ~-3.4 + SMALL_M ~-0.37")
print("  agg ~151 expected; kernel block early: c1 5.66 (489 GB/s), c8 29.36 (242 GB/s).\n")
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
# Fixed-base control row iso-revert (results/scoreboard.csv; HEAD 60e6e66ce5, .so ff25938d2c7d,
# env_sha 9f208440, batch-8 coherent): c1 21.478 ms, c8 56.66 ms, agg 141.19 tok/s.
# The corrupt-base kfusion-gdn row (c1 21.433 valid timing; c8 55.58 / 143.94) is RETIRED.
# c4 is not in the row; last measured on reval2 at 34.53 ms (rows 1-4 coherent).
MEAS = {'c1': 21.478, 'c4': 34.53, 'c8': 56.66}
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

print("\nmeasured vs roofline (fixed-base control iso-revert; c4 = reval2; c8 trace = build#2 timing):")
for lab, s_ in (('c1', 1), ('c4', 4), ('c8', 8)):
    m, b = MEAS[lab], BYTES[lab]
    resid = m - COL_TRACE[s_] - ms(b)
    kern = resid - NODE[s_]
    print(f"  {lab}: measured {m:6.3f} ms | bytes {b/GB:5.3f} GB | HBM roof {ms(b):5.2f} | "
          f"collectives {COL_TRACE[s_]:5.2f} ({COL_TRACE[s_]/m*100:4.1f}%) | nodes {NODE[s_]:.1f} | "
          f"residual {resid:5.2f} -> kernel block {kern:5.2f} ms ({b/(kern/1e3)/1e9:.0f} GB/s)")
print(f"  fixed-base control aggregate c8 = {8/MEAS['c8']*1e3:.2f} tok/s")
print("  (corrupt-base kfusion-gdn: c1 21.433 / c8 55.58 / 143.94 retired; c8 +1.08 ms shift)")
print("  arm on fixed build (expected, pending row): c1 ~17.95-18.0, c8 ~53.3-53.4, agg ~149-150")

print("\ntrace family map (ms, provisional; sums ~ busy_adj 22.83 / 58.73; c8 column = build#2 timing):")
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
print("  GDN out_proj e2e: c1 17.952 VALID/banked; c8 re-bank pending fixed-build arm row")
print("    c1 17.952 ms (-3.48, -16.2 %; attach 17.954) — coherent c1 output, banked; fixed build")
print("      expects c1 ~17.95-18.0 (control 21.478; trace -3.48 -> 17.998; same rows-1 path)")
print("    c8 fixed-base control 56.66 (iso-revert; batch-8 coherent) -> arm expected ~53.3-53.4")
print("      (56.66 - 3.27..-3.40; trace-bounded 53.26), agg ~149-150 t/s; pending arm row + gate")
print("    old arm c8 52.314 / agg 152.92 (+9.0) and corrupt 55.580 RETIRED (+1.08 ms shift)")
print("    prefill 1664.6, TTFT 493.5 unchanged; PPL/NLL bit-identical (0.00 % rel); L1 relL2 <=8e-6")
print("    c1->e2e mask 1.01; c1 kernel block 9.17->5.69 (486 GB/s); fixed-base c8 block est. ~33.1")
print("    (arm est. ~29.7-29.9); practical c1 %.1f t/s; c8 ~149-150 agg expected (control 141.19)"
      % (1/0.017952,))
print("    adopt c1, hold c8 (notes/47 acca6ffce1/dc2ee21166); notes/47 §6.6 = fixed-base placeholder")
print("    final bundle: numerics GREEN (b8 PPL [1.072..1.251] x2, coherence 8/8); out_proj rows-5-8")
print("      c8 path e2e-validated; EARLY ladder c1 17.93, c8 52.89 -> -3.55 / -3.77 vs control;")
print("      attribution out_proj ~-3.4 + SMALL_M ~-0.37; attach row pending ~04:05-04:10")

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

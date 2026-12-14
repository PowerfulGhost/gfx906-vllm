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

# ---- rev 4: canonical shipped base + collective line --------------------------------
# In-graph 96-AR chains measured by ar-fuse 2026-12-14 23:55 (notes/45, note 37 §A.4):
#   96 x 5 KB = 3.53 ms (c1), 96 x 20 KB = 4.63 ms (c4), 96 x 40 KB = 7.57 ms (c8).
# rev 4 adds the 97th AR (PLE, layer 0; 5 KB @c1 / 40 KB @c8) and the logits all-gather:
#   PLE AR  +0.04 / +0.05 / +0.08 ms ; logits AG ~0.06 / 0.10 / 0.15 ms
#   -> budget line 3.6 / 4.8 / 7.8 ms (notes/45 §0.1: 97 ARs + 1 AG)
AR96 = {1: 3.53, 4: 4.63, 8: 7.57}
PLE = {1: 0.04, 4: 0.05, 8: 0.08}
AG = {1: 0.06, 4: 0.10, 8: 0.15}
AR = {k: AR96[k] + PLE[k] + AG[k] for k in AR96}
# HIP graph node cost on MI50 = 1.26 us/node (fill_) / 1.41 (add_); inventory ~1.2-1.5 k c1,
# 1.5-1.8 k c8 (notes/46); smallest real GEMV node 3.74 us -> node floor ~2.5-2.8 ms.
NODE = {1: 2.6, 4: 2.6, 8: 2.8}
print("\npractical ceilings with the in-graph collective chain (96 AR + PLE + logits AG):")
for lab, b, s_ in (('c1', total, 1), ('c4', b4, 4), ('c8-ideal', b8_ideal, 8),
                   ('c8-multivec', b8_mv, 8)):
    print(f"  {lab:12s}{ms(b):5.2f}+{AR[s_]:.2f} = {ms(b)+AR[s_]:5.2f} ms -> "
          f"{s_/(ms(b)+AR[s_])*1e3:6.1f} tok/s")

# ---- measured vs roofline (rev 4: canonical kfusion-gdn: c1 21.433 / c8 55.58 / 143.94) ----
# c4 is not in the canonical row; last measured on reval2 at 34.53 (pre-GDN-grouped).
MEAS = {'c1': 21.433, 'c4': 34.53, 'c8': 55.58}
BYTES = {'c1': total, 'c4': b4, 'c8': b8_mv}
print("\nmeasured vs roofline (canonical kfusion-gdn; c4 = reval2):")
for lab, s_ in (('c1', 1), ('c4', 4), ('c8', 8)):
    m, b = MEAS[lab], BYTES[lab]
    resid = m - AR[s_] - ms(b) - NODE[s_]
    print(f"  {lab}: measured {m:6.3f} ms | bytes {b/GB:5.3f} GB | roof {ms(b):5.2f} | "
          f"collectives {AR[s_]:.2f} ({AR[s_]/m*100:4.1f}%) | nodes {NODE[s_]:.1f} | "
          f"kernel residual {resid:5.2f} ms ({b/(resid/1e3)/1e9:.0f} GB/s effective)")
print(f"  canonical aggregate c8 = {8/MEAS['c8']*1e3:.2f} tok/s")

# ---- measured L1 anchors folded in rev 3 (notes/43 §9, notes/42 §5, hc-opt) ----
print("\nL1 anchors at c8 (rev 3):")
# note 43's dense component = GDN + QSA + shared expert + lm_head + PLE = 0.739 GB/token
DENSE_COMP = sum(B[k] for k in ('shexp', 'gdn', 'gdn_extra', 'qsa', 'lm_head', 'ple'))
print(f"  dense component ({DENSE_COMP/GB:.3f} GB/token): shipped 9.38 -> MULTIVEC 5.07 ms; "
      f"byte roof {ms(DENSE_COMP):.2f} ms; measured read-once floor 4.60-5.10 ms (occupancy-bound)")
print(f"  HC fp16, 2x4-row chunks: 11.837 ms (byte roof {ms(B['hc']*2):.2f} ms, 29 %)")
print("  hc-opt final (notes/42): down 1.98x; chain -0.10 ms M=4 / -1.91 ms c8 -> below gate, default-OFF")
print("  fills: real path ~15 ms = 0.6 % prefill (notes/33 §3.4/§8.4); /tmp/p8d '220 fills' trace retracted")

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

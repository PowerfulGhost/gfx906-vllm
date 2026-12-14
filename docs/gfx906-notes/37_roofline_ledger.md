# 37 — The per-component roofline ledger for the shipped TP8 configuration

Owner: `roofline-model` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Scope: **CPU-only analysis**. No GPU was touched (§ `notes/34_gpu_queue.md`: `reval2` owns the
8-card board for the cliff re-validation; `profile-decode` is next in the queue).
Deliverable of the phase: *rank every remaining optimisation by the gap it closes, against the
HBM roof this configuration actually has.*

**Rev 3 — 2026-12-15 00:40.** Folds in the post-draft measurements: `wide-gemv`'s L1 on the real
TP8 shard mix (`notes/43` §9), `hc-opt`'s HC decode/prefill numbers (`notes/42` + lead hand-off),
the shipped `VLLM_GFX906_Q8_MULTIVEC=1`, and the HIP-graph node cost. **Lever ① is restated: the
dense weight-sharing lever is exhausted by MULTIVEC; only the HC 8-row Q8 path remains.** See
Appendix A.5 for the folded table.

**Rev 4 — 2026-12-15 01:20 (final).** Reconciliation pass:
* **Canonical shipped base** is the `kfusion-gdn` row: **c1 21.433 ms, c8 55.58 ms, agg 143.9 tok/s**
  (`Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` adopted; §1, §5, §8 updated from
  21.95/57.1).
* **Lever ① is now CLOSED**: `hc-opt`'s final result is −0.10 ms at M=4 / −1.91 ms at c8 — below
  the land gate, **default-OFF** (`notes/42`); the whole batch-5–8 weight-sharing family is
  closed (dense banked by MULTIVEC, wide kernel no-go, HC Q8 below gate).
* **④ prefill rewritten to the measured ledger** (`notes/33` §8.4b: expert MoE 601 ms = 24.5 %,
  HC fp16 335.9 ms = 13.7 %, Q8 dense ~240 ms = 9.8 %, fills ~15 ms = 0.6 %, residual ~51 %
  pending P4); the wide-token-tile MoE kernel is a measured negative; the dense two-plane repack
  is **available +3.57 % but default-OFF, not in the canonical env**; MoE bandwidth recovery is a
  ~+14 % ceiling never attempted.
* **⑤ fills retracted**: the "220 fills × 0.326 ms = 72 ms" trace is the `/tmp/p8d`
  `qwen4exp-dummy` 2-layer model, not the real 48-layer arch; real-path fills are **~15 ms =
  0.6 %** (`notes/33` §3.4/§8.4).
* **Collectives**: **97** ARs in the graph (96 + 1 PLE AR) + 1 logits all-gather outside →
  budget line **3.6 / 4.8 / 7.8 ms** @c1/c4/c8; `ar-fuse`'s push-8 is **pending** (L1 invalid;
  env-ON boot is the decider, `notes/45` §7/§8).
* **②**: `GDN_GROUPED_MMVQ=1` is the one banked kernel-fusion win (−0.54 ms @c1 / −1.29 ms @c8
  e2e; L1 predicted −0.51/−1.93); grouping is otherwise exhausted (`notes/46`: only one dense
  group exists, MoE 144→96 dropped) — what remains is per-kernel execution efficiency.

Evidence base:
* exact weight bytes from the GGUF headers (`scratch/_dump_q8_tensors.txt`, 1224 tensors,
  175.3 GiB; cross-checked with `scratch/gguf_inventory.json` and the real-payload TP8 check in
  `notes/23` §6);
* HBM read roof **769 GB/s** (measured, `notes/01` §9.1; copy roof 803, add 1317);
* **measured shipped-config latency — canonical row `kfusion-gdn`** (`results/scoreboard.csv`
  row 5, boot 2026-12-15 00:51, build `b4fe2226cb37`, `env_sha=83b30def`: `Q8_MULTIVEC=1` +
  `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`): **c1 21.433 ms · c8 55.580 ms · agg 143.94 tok/s ·
  prefill_4096 1666.5 t/s · TTFT@512 492.6 ms · KV 584,612** (`notes/38`, `notes/29` Annex B,
  `notes/46`);
* earlier ladder (historical, pre-GDN-grouped), `reval2` 2026-12-14 ~22:05 on tree
  `a7bd9ce491`: S1 at concurrency 1..8 = **21.95 / 28.86 / 33.99 / 34.53 / 57.59 / 58.23 / — /
  59.72 ms**; c4 has not been re-measured since and is used as **34.53**;
* depth series from `notes/29` §A.1 (arm B, pre-MULTIVEC): 21.99 / 22.44 / 22.78 / 23.93 ms at
  512 / 4 k / 32 k / 128 k;
* prefill ledger from `moerepack` (`notes/33` §8.4b); HC decode/prefill from `hc-opt`
  (`notes/42`); kernel-fusion / launch inventory from `notes/46`; collective map and push-8
  status from `ar-fuse` (`notes/45`);
* the only per-component decode trace in existence: eager TP8 `VLLM_GFX906_WEDGE_TRACE=1`
  segments at c4, `notes/31` §9.5;
* L1 kernel bandwidths from `notes/08` §3 (Q8 GEMV 468–660 GB/s, HC `up` 176 / `down` 359,
  MoE 531–545 GB/s at TP1 shapes);
* **all-reduce, corrected 2026-12-14 23:55 by `ar-fuse`** (8-GPU in-graph L1, real RCCL TP
  group, `scratch/ar_fuse_l1.py`; data `/tmp/pd/ar_fuse_l1.json` → `results/2026-12-14/`,
  write-up `notes/45_ar_fuse.md`): inside a captured HIP graph a 5 KB all-reduce costs
  **36.8 µs**, not the ~68–89 µs eager/standalone figure. Chains of 96 back-to-back ARs:
  **3.53 ms @c1 (96×5 KB)**, **4.63 ms @c4 (96×20 KB)**, **7.57 ms @c8 (96×40 KB)** —
  `notes/30` §2's "6.5 ms" overstates c1 by ~1.8× and *understates* c8, because 40 KB RCCL is
  disproportionately slow (78.9 µs vs 36.8 µs at 5 KB). See Appendix A.4.

---

## 0. TL;DR — what the ledger says

1. **The shipped per-rank read set is 2.766 GB/token = 2637 MiB, not the 1889 MiB the old TP4
   ledger assumed** (`notes/16` §2). At the 769 GB/s roof that is **3.60 ms/token**, so the
   measured **21.43 ms** canonical step is **6.0× the HBM roof**, not 150×.
2. **HC (hyper-connections) is the largest single component: 1.303 GB = 47 % of all bytes**
   — because at TP8 the HC projections are *replicated in fp16 on every rank*
   (`ReplicatedLinear` / `disable_tp=True`), not Q8 and not TP-sharded. The old ledger counted
   163 MiB for HC; the truth is 1243 MiB. The routed MoE experts are only 13.6 %.
3. **The 21.43 ms step decomposes as ≈ 3.6 ms collectives + 3.6 ms HBM-at-roof + ~2.6 ms
   HIP-graph node floor + ~11.6 ms of inefficient kernels** (the kernel block runs at
   **~186–238 GB/s effective** at c4/c8/c1 — 24–31 % of the read roof; the node cost is measured
   at 1.26–1.41 µs/node on MI50, and the smallest real GEMV node at 3.74 µs). The engine is
   **kernel-execution-bound, not launch-bound**: launch count is ≈1.2–1.5 k, and fusing launches
   can recover only the node floor. (Collectives = **97** ARs: 96 + 1 PLE AR, 3.53 ms @c1 base
   chain from `ar-fuse`'s in-graph L1, §A.4, + logits all-gather outside the graph; c8 = 7.57 ms
   for the 96-chain — *larger* than the old 6.5 ms.)
4. **The batch-5–8 weight-sharing family is closed — all of it.** Dense: `Q8_MULTIVEC=1` is
   shipped (L1 c8 **9.38 → 5.07 ms**, best wide 4.78, fork 4.60; ≤0.5 ms e2e left, 82 % of bytes
   in N ≤ 1536 shards at 192–384 waves). HC: `hc-opt`'s final Q8 chain is **−0.10 ms at M=4 /
   −1.91 ms at c8** (down-proj 1.98×, up-gate geometry-bound) — **below the land gate,
   default-OFF**. The committed wide-token MoE tile is a measured negative (1.11–1.43× slower).
   Shipped today: **c1 21.433 ms, c8 55.58 ms, agg 143.9 tok/s** (`kfusion-gdn`: MULTIVEC +
   `GDN_GROUPED_MMVQ=1`; the GDN group is the one banked kernel-fusion win, −0.54/−1.29 ms).
5. **Honest HBM-only ceiling at batch 8 = 1105 tok/s aggregate** (all dense weights read once,
   74 distinct expert routes, activations ×8), and **540 tok/s** with the current collective
   chain (7.8 ms @c8 incl. PLE AR + logits AG). The *weights-fully-shared* upper bound
   (1948 tok/s) is not physical for top-10 routing. Measured today: **143.9 tok/s at 8 streams**
   (55.58 ms, canonical `kfusion-gdn`), 45.6 at 1.
6. **Ranked levers** (§7, rev 4 — nothing large left, and the report should say so):
   ① **closed** (HC Q8 below gate/default-OFF; dense banked by MULTIVEC; wide kernel negative;
   fp16 ROWS8 slower) ② **per-kernel execution efficiency** — the only multi-ms decode headroom:
   the 11.6 ms (c1) / 35.8 ms (c8) residual block at 84–359 GB/s; grouping is now largely
   exhausted (GDN grouped adopted; MoE dropped; only one dense group exists), so the remaining
   work is kernel geometry (HC up-gate, small shards, MoE at ≥5 rows on the grouped-MMQ path —
   the unshipped `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` is the one cheap test, and the QSA native path
   needs its own phase); a realistic remaining 1–3 ms @c1 gives **50–54 tok/s** ③ **all-reduce**
   3.6 ms @c1 / 7.8 ms @c8 — concat dead, Tree closed; the **push-8 custom AR is pending** (L1
   invalid, env-ON boot is the decider) ④ **prefill**: measured ledger — expert MoE 601 ms
   (24.5 %, wide tile negative), HC fp16 336 ms (13.7 %, stays fp16), dense 240 ms (9.8 %),
   fills 15 ms (0.6 %), **residual ~51 % pending P4**; levers = dense repack **+3.5 % available
   but default-OFF**, P4 residual, MoE bandwidth recovery ≤+14 % not attempted
   ⑤ fills **closed** (0.6 %). The rev-3 "59–62 tok/s" target is **withdrawn** with ①.

---

## 1. Configuration the ledger describes

| field | value |
|---|---|
| model | Qwen3.8-Flash-Next Q8_0 GGUF (Q8_0: 34 B / 32 weights = **1.0625 B/param**) |
| shape | 48 layers = **12 QSA** (full attention) + **36 GDN** (linear attention); hidden 2560; 24 q heads / 2 KV heads × 256; 512 experts top-10; expert FFN 640; shared FFN 640; vocab 248320; HC lowrank 320, 4 injections, hyper-hidden 10240 |
| deployment | **TP8 × PP1**, 8 GPUs, **zero expert offload**, PLE on host; `Model loading took 20.31 GiB`/rank |
| per-rank expert layout | `inter 640/8 = 80` padded to **96** columns per rank (`VLLM_GFX906_MOE_PAD_INTER=1`, `notes/23`): rank r holds checkpoint columns `[96r, 96r+96)`, rank 6 = 64 real, **rank 7 = 0 real** |
| KV / state | QSA: 12 layers × 1 KV head (replica group of 4 ranks) × 256 × (k,v) × 2 B = **12 KiB/token/rank**; GDN recurrent state **14.2 MB/rank/sequence** (fp32, 6 value heads/rank) |
| measured step (**canonical**) | **c1 21.433 ms · c8 55.580 ms · agg 143.94 tok/s** — `results/scoreboard.csv` row `kfusion-gdn` (boot 00:51, build `b4fe2226cb37`, env_sha `83b30def`; prefill_4096 1666.5 t/s, TTFT@512 492.6 ms, KV 584,612). c4 was not in the canonical row; last measured **34.53 ms** (reval2, pre-GDN-grouped). Depth series 21.99→23.93 ms over 512→128 k. History: pre-MULTIVEC c8 60.0 → MULTIVEC 57.1 → GDN-grouped **55.58** (`notes/36`, `notes/38`, `notes/46`) |
| decode kernel set | `VLLM_GFX906_Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` (both adopted 2026-12-15 00:27–00:51); HC remains **fp16** (Q8 default-OFF, below gate), 4-row-chunked above 4 rows; MoE grouped-MMQ crossover at ≥5 rows (`VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5`, **not overridden**); dense two-plane repack **default-OFF, not in the canonical env** |

**Why TP8 ≠ half of TP4 per rank.** TP8 halves the *sharded* tensors (experts, GDN, QSA,
lm_head) but **doubles the replicated ones** relative to the TP4 arithmetic: shared expert ×2,
PCA/HC unchanged-absolute (so ×2 relative), router unchanged-absolute. Net: 2.77 GB/rank/token
at TP8 vs a corrected 3.47 GB/rank/token at TP4 — only **17 % less**, which is exactly why
"8-way sharding doubles the bandwidth" never materialised. (Old note/16 ledger for TP4 was
1889 MiB; the corrected number is 3306 MiB — see §Appendix A.2.)

**The 20.31 GiB/rank cross-check** (this is what pins the sharding assumptions; sums to
20.15 GiB, 0.8 % below the boot line):

| item | GiB/rank | why |
|---|---:|---|
| routed experts, padded 96-col | 17.93 | `notes/23` §3, measured on the real payload |
| HC (48 layers + final), fp16, replicated | 1.213 | `ReplicatedLinear`/`disable_tp=True`, `quant_config=None` → dequantised fp16 |
| shared expert, replicated | 0.233 | `notes/23` §5a (640/8 = 2.5 GGML blocks is not loadable) |
| GDN Q8 sharded | 0.258 | 36 layers |
| QSA Q8 sharded | 0.086 | 12 layers |
| indexer qk proj BF16 replicated | 0.037 | `ReplicatedLinear` |
| lm_head / token_embd, vocab-sharded 1/8 | 0.079 / 0.079 | `ParallelLMHead` / `VocabParallelEmbedding` |
| router F32, replicated | 0.234 | `GateLinear(ReplicatedLinear)`, all 512 logits on every rank |
| norms/conv (F32) | ~0.005 | |
| **total** | **20.15** | boot says **20.31** |

---

## 2. The ledger — one decode token, per rank, TP8, depth 512

"Must read" = bytes the shipped kernels actually stream for one M=1 token at D=512.
`ms@769` = bytes / 769 GB/s. `measured` = the only per-component decomposition that exists,
the **eager c4** wedge-trace segment (`notes/31` §9.5) — it is at c4, so it includes 4 rows of
activation and (a) ~1.66× launch-gap inflation over the graph step and (b) the all-reduces that
fall inside that segment. It is an **upper bound**, not a graph-mode measurement (the graph-mode
kernel profile is `profile-decode`'s queued run).

| # | component | bytes/token/rank | MiB | ms@769 | share | measured (eager c4 segment) | ratio measured/roof |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **HC mixes** (48 L + final; up 320×10240 + down+inject 10240×336, **fp16 replicated**) | 1,302,855,680 | 1242.5 | **1.694** | **47.1 %** | 15.62 (hc_attn 8.06 + hc_mlp 7.56) | **7.2–9.2×** |
| 2 | **MoE routed experts** (48 L × top-10 × 96-col Q8 shard, 192×2560 w13 + 2560×96 w2) | 376,012,800 | 358.6 | **0.489** | 13.6 % | 15.18 (moe.experts_post) | **5.2–7.8×** |
| 3 | **GDN projections** (36 L: in_qkv 1280, z 768, ssm_out 768, alpha/beta 6 rows) | 276,917,760 | 264.1 | 0.360 | 10.0 % | 4.36 (proj_done) + 5.88 (out_proj) + 2.90 (norm) | 16–35× (launch-bound) |
| 4 | **router** (48 L, 512×2560 **F32 replicated**) | 251,658,240 | 240.0 | 0.327 | 9.1 % | inside moe.experts_pre 4.70 | ~9× |
| 5 | **MoE shared expert** (48 L, 640-wide, replicated at TP8) | 250,675,200 | 239.1 | 0.326 | 9.1 % | inside moe_done (not marked) | n/a |
| 6 | **QSA projections** (12 L: q+gate 1536, k 256, v 256, o 768 rows) | 91,914,240 | 87.7 | 0.120 | 3.3 % | inside attn_done 3.66 | ~30× (launch-bound) |
| 7 | **lm_head** (vocab-sharded 1/8) | 84,428,800 | 80.5 | 0.110 | 3.1 % | not marked | n/a |
| 8 | **indexer qk proj** (12 L, **BF16 replicated**) | 39,321,600 | 37.5 | 0.051 | 1.4 % | inside attn_done | n/a |
| 9 | **PLE kv_proj** (layer 0 only, 12800×2560, `disable_tp` → replicated) | 34,816,000 | 33.2 | 0.045 | 1.3 % | ple_done 0.21 | 3.8× |
| 10 | **GDN recurrent state** (36 L, fp32, read+write) | 29,417,472 | 28.1 | 0.038 | 1.1 % | inside out_proj | n/a |
| 11 | **QSA sparse-attn gather** (12 L × 2048-token budget, depth-flat) | 25,165,824 | 24.0 | 0.033 | 0.9 % | inside attn_done | n/a |
| 12 | **indexer cache read @D=512** (3 KB/context-token) | 1,572,864 | 1.5 | 0.002 | 0.1 % | — | — |
| 13 | GDN conv1d + norms (F32) | 755,712 | 0.7 | 0.001 | — | inside segments | — |
| 14 | QSA KV-cache write (12 L, 1 head) | 12,288 | 0.0 | 0.000 | — | — | — |
| 15 | token_embd (1 gathered row) | 2,720 | 0.0 | 0.000 | — | — | — |
| | **TOTAL** | **2,765,527,200** | **2637.4** | **3.596** | 100 % | **eager c4 total 57.1** (graph c4 = 34.5) | **6.0×** (vs canonical graph 21.43 ms @c1; 21.95 gave 6.1×) |

Reading the ratio column: **only components 1 and 2 have a genuine bandwidth gap** (7–9×,
4–8×). Everything from 3 down is small-byte and its huge eager ratio is launch overhead — it
cannot be closed by bandwidth work, only by fewer/better kernels (§7 lever ②). The honest
"furthest from its own roof" ranking is therefore **HC ≫ routed experts > router > shared
expert**, and *not* GDN/QSA despite their scary rows.

**Collective count:** the FULL decode graph contains **97** all-reduces — the 96 above **plus
1 PLE AR at layer 0** (`common/ngram_embedding.py:182`; 5 KB @c1 / 40 KB @c8) — and there is
**1 logits all-gather per step outside the graph** (62 KB/rank in, 496 KB out @c1,
`logits_processor.py:134`; `notes/45` §0.1). The AR line in §5 is therefore the 96-chain plus
~0.04–0.08 ms (PLE) plus ~0.06–0.15 ms (logits AG): **3.6 / 4.8 / 7.8 ms** at c1/c4/c8.

---

## 3. The ledger at batch 8 — what is still bytes, and what is not

At batch 8 vLLM pads every 5–8-stream step to the captured `[8]` graph, so all 8 rows execute.
What changed in the ledger after the 2026-12-14 night:

* **Dense weights are read once** — `VLLM_GFX906_Q8_MULTIVEC=1` is shipped. Measured L1 on the
  real TP8 shard mix (`notes/43` §9.2): pre-MULTIVEC dense **9.38 ms → 5.07 ms**; that set is
  0.739 GB/token (0.96 ms at the byte roof) but **no kernel geometry reaches that roof** — the
  best measured read-once floor over the real shards is **4.60–5.10 ms** (fork 4.60, wide 4.78,
  multivec 5.07) because 82 % of the bytes sit in N ≤ 1536 shards that launch only 192–384
  waves. MULTIVEC is within 0.3–0.5 ms of the best kernel → **dense weight-sharing is exhausted**.
  `GDN_GROUPED_MMVQ=1` (adopted) then took the e2e c8 step **57.1 → 55.58 ms (−1.29 ms)** by
  merging the four GDN in-projections into one grouped launch (L1 predicted −1.93).
* **HC is still read twice** — the fused HC op is templated 1..4 rows, so at c8 it runs as
  2×4-row chunks: **2.606 GB and 582 launches**, measured L1 **11.837 ms = 220 GB/s = 29 % of
  its 3.39 ms roof** (`notes/42`). `hc-opt`'s Q8 fix is **measured below the land gate**
  (−0.10 ms at M=4, −1.91 ms at c8; `notes/42` §0/§10.5) and **default-OFF**; Q8 would cut the
  c8 bytes to **0.692 GB** (4.66× less than the 2-pass fp16 set) and the down projection is
  1.98× faster, but the up-gate is geometry-bound (fp16 25.2 µs vs Q8 33.1/35.7), so the chain
  cannot bank a win. The fp16 8-row template is 1.34× *slower* by register spill → ROWS8 only
  ever with Q8.
* **Routed experts**: 8 tokens × top-10 = **80 routes/layer**, each re-reading its own shard;
  weight sharing does not apply (~74 distinct of 80). At ≥5 rows the MoE *also* switches to the
  grouped-MMQ prefill path (default `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5`, **not overridden** in the
  canonical env), whose 128-row tile is ~6 % row-utilised at 8 rows — the biggest **unmeasured**
  block of the c8 step (§5, §9).
* **router** is one batched GEMM for 8 rows → read once; **attention/gather/state** are per token
  → ×8.

| case | per-rank bytes/step | ms@769 | note |
|---|---:|---:|---|
| **shipped today** (MULTIVEC dense ×1, HC ×2, experts ×8, router ×1) | **7.094 GB** | 9.22 | the shipped byte set |
| pre-MULTIVEC (dense ×8) | 12.545 GB | 16.31 | history, until 23:5x |
| ideal (dense **and** HC once, 74 distinct expert routes, act ×8) | 5.570 GB | 7.24 | needs an 8-row **Q8** HC kernel |
| upper bound if even the sparse experts were "free" (not physical) | 3.159 GB | 4.11 | — |

The byte ledger is a **minority of the c8 step**: 55.58 ms measured vs 9.22 ms byte roof (6.0×).
The two components with measured L1 anchors are dense **5.07 ms** (at the 4.60–5.10 ms read-once
kernel floor) and HC **11.84 ms = 29 %** of its byte roof; they sum to 16.9 ms, so **~38.7 ms of
the c8 step is MoE + attention + node floor + engine**, not dense bytes. The c8 problem is
kernel execution efficiency and the HC 2-pass, not re-streaming.

---

## 4. Attention / indexer growth with depth (it is small, as measured)

Only two terms in the ledger grow with context depth `D`:

| depth D | indexer cache read (3 KB × D × 12 L... = 3072·D B) | + sparse-attn gather (constant) | total depth-term | ms@769 added vs D=512 | measured TPOT (arm B) | Δ measured vs 512 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.57 MB | 25.17 MB | 26.7 MB | — | 21.99 ms | — |
| 4 096 | 12.58 MB | 25.17 MB | 37.8 MB | +0.015 | 22.44 ms | +0.45 |
| 32 768 | 100.7 MB | 25.17 MB | 125.8 MB | +0.129 | 22.78 ms | +0.79 |
| 131 072 | 402.7 MB | 25.17 MB | 427.8 MB | **+0.522** | **23.93 ms** | **+1.94** |
| 262 144 | 805.3 MB | 25.17 MB | 830.5 MB | +1.045 | (not measured) | (≤ +3 expected) |

* The QSA **sparse attention itself is depth-flat**: its 2048-token budget reads the same
  25.2 MB/token at any depth (0.033 ms) — the sparse path is being taken. GDN state is
  recurrent, constant.
* The **indexer is the only depth-scaling term**, and at the 128 k measurement it accounts for
  **0.52 ms of the observed +1.94 ms** at the HBM roof; the other ~1.4 ms is indexer
  scoring/top-k *compute* over D candidates, not bandwidth. This confirms the matrix's headline:
  **the depth-flatness is real and the remaining per-token cost is depth-independent** — the
  ledger adds +0.52 ms of HBM at 128 k against a 24.0 ms measured step (3.60 ms of
  depth-independent batch-1 traffic), i.e. **~2 %** of the step.

---

## 5. Reality check — where the 21.43 ms really goes

| budget line | batch 1 (c1) | batch 4 (c4) | batch 8 (c8) | how measured |
|---|---:|---:|---:|---|
| **measured step** (canonical `kfusion-gdn`) | **21.433** | **34.53**\* | **55.58** | `results/scoreboard.csv`; \*c4 last measured on reval2, pre-GDN-grouped (not in the canonical row) |
| collectives: 97 ARs + logits all-gather | **3.6** | **4.8** | **7.8** | 96-chain 3.53/4.63/7.57 ms (`ar-fuse` L1, §A.4) + PLE AR (+0.04/0.05/0.08) + logits AG (~0.06/0.10/0.15) |
| HBM at roof for the shipped byte set | 3.60 | 5.28 | 9.22 (MULTIVEC set, 7.094 GB) | §2 / §3 |
| HIP-graph node floor | **2.5–2.6** | 2.5–2.6 | **2.8** | 1.26–1.41 µs/node; ≈1.2–1.5 k nodes @c1 / 1.5–1.8 k @c8 (`notes/46`); smallest real GEMV node 3.74 µs |
| **residual = inefficient kernels** | **11.6** | **21.9** | **35.8** | difference |
| implied effective bandwidth of the kernel block | **238 GB/s** | 186 GB/s | **198 GB/s** | bytes / residual |

Consistency checks that make this budget trustworthy:

* The eager c4 trace sums **57.1 ms of marked segments** and the graph c4 step is **34.4 ms**:
  the *difference* (22.7 ms) is eager launch/gap cost, and the c4 residual above (21.9 ms)
  reproduces it to within 4 % independently. Two unrelated measurements, same number.
* The residual is **not** launch overhead: the current-tree inventory is **≈1.2–1.5 k launches
  at c1 / 1.5–1.8 k at c8** (`notes/46` §0.5), the smallest real GEMV node measures **3.74 µs
  in-graph** (not the 1.26 µs `fill_` floor), and the node floor is **2.5–2.8 ms**. The other
  **~11.6 ms @c1 / 35.8 ms @c8** is per-kernel execution: HC at 176–385 GB/s, the 768–1536-row
  dense shards at 84–158 GB/s (192–384 waves), the MoE at ≥5 rows on the grouped-MMQ path, and
  the QSA chain. **"Fuse launches" is bounded by the node floor.**
* The kernel-block effective bandwidth is **~186–238 GB/s at every batch size** — a coherent
  24–31 % of the read roof, which is what the shard-mix L1 explains.
* Measured L1 anchors at c8: dense (MULTIVEC, pre-GDN-grouped) **5.07 ms** vs a 4.60–5.10 ms
  read-once kernel floor (its 0.96 ms byte roof is unreachable — occupancy); HC **11.837 ms =
  29 % of its 3.39 ms byte roof**; GDN grouping −1.29 ms e2e. Dense+HC = 16.9 ms of the
  55.58 ms; **~38.7 ms is MoE + attention + node floor + engine**, the largest open measurement
  gap (P4/profile-decode).

**The one-line diagnosis: at batch 1 the step is 17 % collectives + 17 % HBM + 12 % graph nodes +
54 % kernel execution; at batch 8 it is 14 % collectives + 17 % HBM + 5 % nodes + 64 % kernel
execution (HC's 2-pass and the MoE grouped path the worst offenders).**

---

## 6. What the ledger *rules out*

| candidate | arithmetic from the ledger | verdict |
|---|---|---|
| long-context indexer / QSA | depth term = 0.52 ms HBM at 128 k vs a 24.0 ms measured step | **not a lever** (~2 % of step at 128 k; the +1.94 ms measured growth is 1.4 ms of top-k compute, still ≤9 %) |
| HBM bandwidth in general | roof is 3.60 ms of a 21.43 ms step | **not a lever at batch 1**; *is* a lever at batch ≥5 because re-streaming makes bytes 2.25× |
| expert offload / PCIe streaming | zero offload, all expert bytes in HBM; 376 MB/token | **closed** |
| PLE host table | layer 0 only; 33 MB weights + a few host rows | **closed** |
| bf16 / dtype | fp16 already; bf16 is 1.96× slower | **closed** |
| MoE kernel efficiency at M=1 | 376 MB at 531–545 GB/s = 0.69–0.71 ms; measured segment ≈10 ms at c4 includes 40 routes + AR + launch | **secondary** — worth ≤0.2 ms at c1 |
| single-stream GEMV efficiency | the whole dense Q8 set is 743 MB → 0.97–1.6 ms at 468–660 GB/s | **secondary** (≤0.6 ms) |

---

## 7. Ranked open levers, with arithmetic

Ranking metric: **expected end-to-end gain on the shipped config**, then effort/risk.
"Pure" numbers are graph-mode step time. **Rev 4** folds `hc-opt`'s final result (`notes/42`),
`kernel-fusion`'s adopted GDN grouped MMVQ (`notes/46`, `kfusion-gdn` row), `ar-fuse`'s
collective map (`notes/45`), and `moerepack`'s measured prefill ledger (`notes/33` §8.4b): the
entire **batch-5–8 weight-sharing family is closed**, and the only multi-ms decode headroom left
is **per-kernel execution efficiency** in the residual block — not launch count, not weight bytes.

### ① HC / batch-5–8 weight-sharing family — **CLOSED: measured, below the gate, default-OFF**
The family's last candidate was the HC Q8 chain. `hc-opt`'s final L1 (`notes/42` §0/§10.5):
* Q8 **down** projection halves exactly: **27.9 → 14.1 µs (1.98×)**.
* Q8 **up-gate** is **geometry-bound**, not ALU-bound: fp16 25.2 µs, v1 scalar 33.1, v2 dp4a
  35.7 µs (2560 CTAs × 1 output column). The chain is therefore only **−0.10 ms at M=4** (fails
  the 1.5 ms c1 gate) and **−1.91 ms at a padded width of 8** (just at the c8 gate) → **default-
  OFF, not banked**. Quality is not the obstacle (activation-quant error 3.3–3.5e-4); a fix path
  needs one more build (split down/up + 8-row template, `notes/42` §10.5).
* Q8 HC is **0.692 GB/step at c8** (Q8_0 = 1.0625 B/param incl. pad) vs **2.606 GB** fp16 2-pass —
  the ledger's 1.303→0.652 "halves" was 6 % optimistic; the real reduction is **4.66×**.
* The 8-row template only pays **with Q8** (fp16 ROWS8 is 1.34× slower by register spill), worth
  −0.6…−1.3 ms @c8 on its own (launch-only).
* Independently useful for a future build: the 1.98× down projection and the 8-row template for
  b ≥ 5. **HC prefill stays fp16** (335.9 ms at 60 % of the fp16 roof; Q8 MMQ reroute 595 ms,
  1.77× slower → decode-only).
* The rest of the family is already closed: **dense** → banked by `Q8_MULTIVEC=1` (9.38 → 5.07 ms
  at c8; best wide 4.78 / fork 4.60; ≤0.5 ms e2e left, `notes/43` §9.4); the **wide-token MoE
  tile** → measured negative 1.11–1.43× slower, bitwise identical, no e2e boot (`notes/33` §4).
* **No lever ① remains to budget.** The HC fp16 2-pass at c8 (2.606 GB, 582 launches, 11.84 ms
  = 29 % of its roof) is a known *cost*, not an open lever: its Q8 fix measured below gate.

### ② Per-kernel execution efficiency in the residual block — **the only multi-ms decode headroom left**
The c1 residual after collectives (3.6) and HBM (3.60) is **11.6 ms**; at c8 **35.8 ms**. What
the 00:00 phase settled:
* **Launch count / grouping is largely exhausted** (`notes/46` §0.5): the current tree has
  **≈1.2–1.5 k launches at c1 / 1.5–1.8 k at c8** (not ~2000), and the smallest real GEMV node
  measures **3.74 µs in-graph**, not the 1.26 µs `fill_` floor. Grouping pays **only where it
  raises waves or removes latency-floor launches**: the four same-activation GDN in-projections
  are the **only** dense group left (`qkv`/`gate_up`/`out`/`o`/`down` are already one launch per
  layer); grouping them + the 6-row `b`/`a` guard measured **−0.51 ms @c1 / −1.93 ms @c8** L1 and
  **−0.54 / −1.29 ms e2e** — **adopted** (`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`, `kfusion-gdn`).
  MoE 144→96 was **dropped** (waves already large, 0.06–0.18 ms); expert de-dup dropped
  (0.41 ms).
* **What is left is per-kernel execution at 84–359 GB/s**: HC (176–385 GB/s in isolation; the
  up-gate geometry), the 768–1536-row dense shards (84–151 GB/s at c8, 192–384 waves), the MoE
  at ≥5 rows on the grouped-MMQ path (128-row tile ≈ 6 % row-utilised;
  `VLLM_GGUF_MOE_MMQ_MIN_TOKENS` is **not overridden** in the canonical env — one-line test,
  re-price on the current tree), and the QSA native fused path (retracted as a c8 fallback,
  `notes/46` §0.7; needs its own phase: `QSA_FUSED_PREPARE=1` + guard + capture safety).
* Arithmetic: a 25 % improvement in the dominant kernels → **−3 ms @c1 → 18.4 ms (54 tok/s)**;
  a 50 % c8 improvement → 37.8 ms (212 t/s agg). **No single known fusion is worth >1.5 ms @c1
  any more**; this lever is now a set of medium kernel-efficiency projects, not one switch.

### ③ All-reduce — **3.6 ms @c1 (17 %), 4.8 @c4, 7.8 @c8 (14 %); no lever landed; push-8 pending**
`ar-fuse`'s in-graph L1 (`notes/45` §0.3, §A.4): **97** ARs in the FULL decode graph — the 96
(2 per layer) **plus 1 PLE AR at layer 0** (5 KB @c1 / 40 KB @c8, `common/ngram_embedding.py:182`)
— and **1 logits all-gather per step outside the graph** (62 KB/rank in, 496 KB out @c1,
`logits_processor.py:134`). The 96-chain is 3.53 / 4.63 / 7.57 ms; + PLE AR (+0.04 / +0.05 / +0.08)
+ logits AG (~0.06 / 0.10 / 0.15) → **3.6 / 4.8 / 7.8 ms** on the budget line.
* 96→48 concat: **dead** — attn AR → HC `combine_and_mix` → MoE AR is strictly serial, so the
  payloads are not independent; concatenating would feed the MoE an unreduced attention output
  (different math). `NCCL_ALGO=Tree` closed (83.5 vs 83.8 µs @5 KB; worse ≥10 KB); `Simple`
  137 µs @5 KB.
* **The real candidate is the push-based one-shot custom AR** (`VLLM_GFX906_CUSTOM_AR_PUSH=1`,
  extended from TP2 to 4/6/8 PCIe ranks, default-OFF, `notes/45` §5; 13.2 µs vs 66 µs RCCL eager
  at 10 KiB on the TP2 kernel). **Status: pending** — the push-8 L1 was **invalid** (5 KB eager
  RCCL jumped 95.9 µs → 851 ms after `import vllm`; the in-graph run had a one-rank spin), so
  the **env-ON engine boot is the decider**; `notes/45` §7/§8 are marked pending. Until that
  lands, 3.6 ms @c1 / 7.8 ms @c8 is a floor.

### ④ Prefill — the measured ledger, and the only levers left
**Canonical 4096-token prefill: 2457.8 ms (1666.5 t/s)** (`kfusion-gdn`; llama.cpp 2190 t/s ⇒
the gap is ~586 ms). Measured budget per rank (`notes/33` §8.4b):

| component | ms | share | measurement |
|---|---:|---:|---|
| **expert MoE chain** (w1+w2+silu+reduce+align) | **601** | **24.5 %** | L1 probe at the real TP8 shapes, 12.52 ms/layer × 48; runs at **45–48 % of its byte roof** |
| **HC fp16 replicated GEMMs** (96 mixes) | **335.9** | **13.7 %** | measured: down+inject 13.3 TF + up 19.4 TF = **60 % of the fp16 roofline** (200 ms at 100 %) |
| Q8 dense prefill GEMMs (TP-sharded) | ~240 | 9.8 % | `notes/13` TP1 aggregate 1948 ms / 8, cross-checked by the dense-repack arm (+3.57 % at +37 % kernel gain) |
| fills (`Y.zero_` etc.) | ~15 | 0.6 % | L1, `notes/33` §3.4 |
| **unattributed residual** | **~1260** | **~51 %** | pending **P4** profile: GDN chunked / QSA / collectives / other elementwise / launch |

* **The wide-token-tile MoE kernel is a measured negative** — 1.11–1.43× slower at every M,
  bitwise identical, no e2e boot spent (`notes/33` §4). **Repack is not a prefill lever.**
* **HC prefill stays fp16** — Q8-MMQ reroute is **1.77× slower** (595.2 vs 335.9 ms); the fp16
  pair is already at 60 % of the roofline (≤ ~136 ms kernel headroom even with a perfect kernel),
  plus ~90–105 ms of unmeasured HC elementwise traffic.
* **The dense two-plane repack is available but NOT active**: measured **+3.57 % prefill**
  (S2 TTFT 2454.7 → 2370.0 ms; P1 +3.03 %) as a **default-OFF** arm (`VLLM_GFX906_Q8_REPACK_MMQ=1`)
  — it is **not** in the canonical `MATRIX_ENV`/`env_delta` (`bench/quick_probe.py`,
  `results/scoreboard.csv`). Enabling it is **+~88 ms** of the 586 ms gap (~15 %).
* **MoE bandwidth recovery is a ~+14 % ceiling that was not attempted**: the expert chain at
  45–48 % of the 769 GB/s roof leaves **~350 ms** on the table; the contained experiment is a
  canonical-layout two-phase `load_tiles_q8_0` (PR #21698 shaped, `notes/33` §5/§8.4); `w2`
  (K=96, 349 GB/s) is the worse half.
* **The only measured-large prefill levers are therefore**: (a) enable the dense repack
  (**+3.5 %, +~88 ms**, zero new kernel work), (b) the **P4 residual** (~51 %, the measurement
  itself is the top priority — GDN chunked / QSA / collectives), (c) a possible **MoE bandwidth
  recovery** (≤ +14 %, ~350 ms ceiling, not attempted). (a)+(c) would give ~1930 ms → ~2120 t/s
  (~0.97× llama.cpp); the residual is where the last gap is.

### ⑤ Memory fills — **CLOSED: ~15 ms = 0.6 % of prefill; the "fills dominate" trace is retracted**
The earlier sub-budget here ("220 fills × 0.326 ms = 72 ms = 2.9 %") is **retracted**: it cited
`notes/27` §6's trace as "TP2 real 48-layer arch", but that trace is the `/tmp/p8d`
**`qwen4exp-dummy` model** (2 layers, hidden 256, 4 experts, `--load-format dummy`, TP2,
`max-num-batched-tokens 512`); its 268 MB × 244 `FillFunc<int>` bursts cannot be real-model
buffers, and the **real-model traces on disk (`/tmp/prof`, TP1×PP8, 48-layer config) contain zero
`FillFunc` kernels** (`notes/33` §5).
* **Real-path fills are ~15 ms = 0.6 %** of the 2455 ms prefill step: L1 measurement of the two
  `Y.zero_()` in the MoE op plus static pricing (`notes/33` §3.4/§8.4).
* On decode the in-model fill sites are ≤150 small per-token bookkeeping fills; at most
  ~0.1–0.3 ms. **Not a lever at either stage; do not fund.**

### ⑥ Concurrency plateau / prefill admission — **not a hardware lever; it is ② + scheduler**
* The **4-stream point is expected**: c4 = 34.5 ms vs 5.28 ms byte-roof + 4.8 ms collective =
  10.1 ms. Its gap is ②, not a separate limit. c4 aggregate is already **2.16× llama.cpp**
  (reval2).
* **The c5/c6/c8 plateau is the padding signature** (5/6/7 requests replay the `[8]` graph):
  c8 = **55.58 ms → 143.9 t/s** canonical; c5/c6 were 55.5/56.2 ms with MULTIVEC only. Reading
  the ladder as a hardware limit is wrong; the fix is capture-size/scheduler (`notes/36`).
* The **cold-prefill cell** numbers (`notes/29` §A.4: M4 wall aggregate 2.855 t/s) are a
  **scheduler admission** artefact — one 131 k prefill at a time — worth ~4× on burst workloads
  with staggered arrivals, zero effect on single-stream TTFT or the ladder. `sched-throughput`
  owns it; the ledger only says: it is not bandwidth and must not be ranked against ②–③.

## 8. The honest ceiling

Question: *with weights shared across a batch of 8, what is the maximum aggregate decode
throughput if only HBM bandwidth mattered?*

**Answer: 1105 tok/s aggregate** (per rank: 5.570 GB/step ÷ 769 GB/s = 7.24 ms; 8 tokens /
7.24 ms). That figure already charges the sparse MoE honestly:

| assumption | bytes/step/rank | ms | aggregate tok/s | attainability |
|---|---:|---:|---:|---|
| all dense weights + HC read once, **74 distinct expert routes**, activations ×8 | 5.570 GB | 7.24 | **1105** | **partly unreachable**: the dense term is charged at 0.96 ms but the measured kernel floor is 4.6–5.1 ms (+3.6–4.1 ms/step, `notes/43` §9.4); HC-once needs a Q8 8-row kernel (fp16 spills) |
| + the current 96-AR chain at its in-graph c8 cost (7.57 ms) | 5.570 GB | 14.81 | **540** | the wall of this structure at HBM-only rates; with the measured dense floor (+3.6–4.1 ms) it is ~430–450 |
| + read-once dense only, HC still ×2 (today's byte set), + AR | 7.094 GB | 16.79 | 476 | today's kernel set, byte-roof only |
| weights *fully* shared incl. experts (not physical for top-10) | 3.159 GB | 4.11 | 1948 | not reachable (see below) |
| batch 1 equivalent (the "≈ theoretical" stream rate) | 2.766 GB | 3.60 | 278 | + AR chain = 140 |

So the project's "接近理论上限" target should be stated as: **≈1.1 ktok/s aggregate at batch 8 is
the HBM-only wall; ≈540 tok/s with the current 96-AR chain (≈530 if the PLE AR and logits AG are
charged); ≈430–450 tok/s once the dense term is charged at its *measured* kernel floor
(4.6–5.1 ms) instead of the 0.96 ms byte roof; 143.9 tok/s is where we are** (55.58 ms, canonical
`kfusion-gdn`). The **~3.0× between ~430–450 and 144** is the 35.8 ms kernel block (lever ②; HC's
2-pass and the MoE/SMALL-shard execution are the bulk), the ~14 % collective share that ③ cannot
remove, and the fact that the dense byte-roof term is unreachable (the 1105/540 rows charge
0.96 ms where 4.6–5.1 ms is measured). Note that even a perfect engine cannot reach the 1948
figure, because top-10 routing makes expert reads per-token; any plan quoting 1948 as "the
ceiling" would be wrong.

For reference, the same ledger at **batch 1** says 278 tok/s HBM-only, **~140 tok/s** with the
collective chain (3.60 + 3.6 = 7.2 ms), **45.6 tok/s** measured — a 3.1× gap. With ① closed and
②'s grouping banked, the realistic remaining ② gain (1–3 ms of kernel efficiency) is **50–54
tok/s** (1.1–1.2× llama.cpp's 46.2); the rev-3 "59–62" assumed the HC Q8 win, which measured
below gate. Only a successful push-8 AR or a new kernel-efficiency phase moves it further. At
**batch 4** the arithmetic gives 4.06 GB → 5.28 ms + 4.8 ms collectives = 10.1 ms → **~400 tok/s**
roof vs 116 measured.

---

## 9. Uncertainty, and what to measure next

| claim | confidence | how it could be wrong | how to settle it (needs the board) |
|---|---|---|---|
| per-rank weight bytes (ledger table) | **high** — GGUF headers + sharding code read directly; 20.15 vs 20.31 GiB boot cross-check | a tensor could be replicated that I assumed sharded (or vice versa) by ≤0.3 GiB | one dump of `named_parameters()` shapes per rank, or the profile-decode trace grids |
| HC is fp16-replicated (1.303 GB) | **high** — `ReplicatedLinear`/`disable_tp=True`, `quant_config=None`, required to make 20.15 GiB add up | HC could already be Q8 (then 0.65 GB and the step 0.8 ms faster) | worker-log param dtype/shape (`notes/30` "FP16 HC GEMV"; `notes/42` §7) |
| canonical shipped base = c1 21.433 / c8 55.58 / 143.94 | **high** — `results/scoreboard.csv` row `kfusion-gdn`, env_sha `83b30def`, build `b4fe2226cb37` | band c8 54.5–56.5 ms (`notes/38`); c1 ±10 % | re-run `quick_probe.py --check` |
| dense weight-sharing is exhausted | **high** — `wide-gemv` L1 on the real shard mix: 9.38 → 5.07 ms (MULTIVEC), best wide 4.78, fork 4.60; e2e ≤0.5 ms after masking (`notes/43` §9) | a fused *grouped* GEMV could beat the read-once single-shape floor by raising waves (that is lever ②, not ①) | grouped-GEMV L1 then one e2e boot |
| HC Q8 lever is closed (below gate, default-OFF) | **high** — `hc-opt` measured down 1.98×, up geometry-bound, chain −0.10 ms M=4 / −1.91 ms c8; below the 1.5/2 ms gates (`notes/42` §0/§10.5) | a fix path (split down/up + 8-row template, one more build) could reach −2.5…−4.5 ms; not attempted | `notes/42` §10.5 build + e2e |
| prefill ledger (4096 tok, 2457.8 ms) | **medium-high** — expert 601 (24.5 %), HC 335.9 (13.7 %), dense ~240 (9.8 %), fills ~15 (0.6 %) measured; **residual ~1260 (51 %) unattributed** | residual split unknown: if GDN chunked/collectives are big, the P4 trace changes the ranking of prefill levers | **P4** profile (one 4096-token prefill, all 8 ranks; `bench/analyze_prefill_profile.py`) |
| dense repack is available, +3.57 %, default-OFF | **high** — arm measured (`notes/29` §5.2); flag absent from canonical env (`bench/quick_probe.py`, scoreboard env_sha) | a newer build could have changed the kernel; re-check `VLLM_GFX906_Q8_REPACK_MMQ` default | one `quick_probe` boot with the flag |
| MoE bandwidth recovery ≤ +14 % prefill | **medium** — 601 ms at 45–48 % of roof; the wide tile was negative, a two-phase load is untested | the PR #21698 pattern may not transfer to the MoE kernel | L1 probe of `load_tiles_q8_0` on `w1`/`w2` |
| AR = 3.6 / 4.8 / 7.8 ms incl. PLE AR + logits AG | **medium** — 96-chain in-graph L1 (err=0) + estimated PLE/AG terms; push-8 pending | in-graph chain ≠ real step; push-8 could cut it (env-ON boot pending, L1 invalid) | env-ON push-8 boot; `profile-decode` graph trace |
| the c8 step's ~38.7 ms outside dense+HC | **low** — no per-component c8 trace on the current tree; the MoE at 8 rows and QSA are unmeasured | the MoE grouped path at 8 rows may be 20–30 ms of it (would make the env knob a top lever) | `profile-decode`: kernel table at c8 + one boot with `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` |
| fills = ~15 ms = 0.6 % prefill, closed | **high** — L1 of the two `Y.zero_()` + static pricing; real trace has zero FillFunc | a future kernel might add a large fill | P4 trace counts FillFunc bytes |


---

## Appendix A — arithmetic

### A.1 Exact per-rank byte formulas (Q8_0 = 34/32 B/param)

```
experts   = 48 L × 10 routes × (2·96·2560 + 2560·96) × 34/32        = 376,012,800 B
shexp     = 48 × (2·640·2560 + 2560·640) × 34/32                    = 250,675,200 B
gdn       = 36 × (1280·2560 + 768·2560 + 768·2560 + 2·6·2560) × 34/32 = 276,917,760 B
qsa       = 12 × (1536·2560 + 2·256·2560 + 768·2560) × 34/32        =  91,914,240 B
indexer   = 12 × 640·2560 × 2 (BF16)                                =  39,321,600 B
hc        = 48 × 2 × (320·10240 + 10240·336) × 2 B + 2·320·10240·2 B = 1,302,855,680 B
lm_head   = 248320/8 · 2560 × 34/32                                 =  84,428,800 B
router    = 48 × 512·2560 × 4 B (F32)                               = 251,658,240 B
ple       = 12800·2560 × 34/32 (layer 0)                            =  34,816,000 B
attn      = 12 × 2048 × 256 × 2(K/V) × 2 B + 12·2·256·2 B           =  25,178,112 B
gdn_state = 2 × 36 × (6·128·128·4 + 3·1280·4)                       =  29,417,472 B
indexer_c = 3072 · D  (D=512 → 1,572,864 B)
TOTAL(D=512) = 2,765,527,200 B = 2637.4 MiB = 3.596 ms @ 769 GB/s
```
Sharding evidence: experts padded 96-col (`notes/23` §2/§6, real-payload L0.5 check);
`ReplicatedLinear` HC (`hyperconnection.py:232-262`), shared expert replicated
(`notes/23` §5a), router `GateLinear(ReplicatedLinear)` (`gate_linear.py:26`), indexer
`index_qk_proj = ReplicatedLinear`, PLE `kv_proj` `disable_tp=True`, lm_head
`ParallelLMHead`/token_embd `VocabParallelEmbedding`, QSA `QKVParallelLinear` with
`num_kv_head_replicas = 8/2 = 4` (`notes/18`), o_proj `RowParallelLinear`, GDN
`MergedColumnParallelLinear([2048,2048,6144])`/`ColumnParallelLinear` (`notes/18` §Residual risk).

### A.2 Correction of the `notes/16` ledger (this is why the old ceiling was wrong)

| component | old note/16 (TP4) | corrected TP4 | corrected **TP8 (shipped)** | what was wrong |
|---|---:|---:|---:|---|
| MoE routed experts | 597.7 | 626.7 | 376.0 MB | correct-ish (real top-k is **10**, not 11; TP4 had no pad) |
| GDN projections | 525.9 | 738.4 | 276.9 MB | TP4 should be 2× the TP8 shard |
| HC | 163.0 | **1289.7** | **1302.9 MB** | assumed Q8 **and** TP-sharded; actually **fp16 and replicated** |
| QSA + indexer | 160.8 | 223.1 | 131.2 MB | — |
| lm_head + token_embd | 322.0 | 168.9 | 84.4 MB | token_embd is one **row** at decode, not a full shard |
| router | 60.1 | **251.7** | 251.7 MB | F32 **replicated** on every rank, not sharded |
| shared expert | 59.9 | 62.7 | **250.7 MB** | replicated at TP8 (mid-block shard) |
| PLE | — | 8.7 | 34.8 MB | replicated `kv_proj` |
| attn gather/state/cache | — | 83.4 | 56.2 MB | depth-terms, not in the old ledger |
| **total** | **1889.4** | **3306** | **2637 MiB** | |
| **ms @ 769 GB/s** | 2.83 | 4.70 | **3.60** | |
| old note's ceiling claim | "353 tok/s @TP4", "~150× above roofline" | — | **278 tok/s @batch1, 1105 @batch8** | the 150× figure counted only 0.5 GB/rank |

The old 2.83 ms / 353 tok/s TP4 number understated the true TP4 ledger by **75 %** (3306 vs
1889 MiB), and the "decode is 150× above its roofline" claim rests on ~0.5 GB/rank instead of
the real 2.77 GB/rank: corrected, batch-1 decode is **6.1× above its HBM roof** and **2.2×
above its AR-constrained practical roof**. Still very far from optimal — but the gap is a
*known list of four levers*, not "everything".

### A.4 All-reduce correction (`ar-fuse`, 2026-12-14 23:55)

8-GPU L1 with the real RCCL TP group (`scratch/ar_fuse_l1.py`; raw `/tmp/pd/ar_fuse_l1.json` →
`results/2026-12-14/`; full write-up `notes/45_ar_fuse.md`). Eager/standalone per-call vs
in-graph chain (96 back-to-back ARs = the 48-layer × 2 decode count; fp16 sum exact, err = 0):

| payload | eager p50 | in-graph per-AR | 96-AR chain |
|---|---:|---:|---:|
| 5 KB (c1) | 88.9 µs | **36.8 µs** | **3.53 ms** |
| 10 KB | 84.1 µs | 37.7 µs | — |
| 20 KB (c4) | 95.2 µs | 48.2 µs | 4.63 ms |
| 40 KB (c8) | 136.6 µs | **78.9 µs** | **7.57 ms** |
| 80 KB | 137.4 µs | 80.3 µs | — |
| 10 MB | 941 µs | — | — |

`notes/30` §2's 96×~68 µs = 6.5 ms is the eager/standalone number: it **overstates c1**
(3.53 ms) and **understates c8** (7.57 ms), because 40 KB RCCL is disproportionately slow
(79 µs vs 37 µs at 5 KB). Consequences folded into §§0, 5, 7-④, 8:
* AR share = **16 % @c1**, 13 % @c4, 13 % @c8;
* non-AR/non-HBM residual = **14.8 / 24.6 / 35.8 ms** → implied effective bandwidth
  187 / 165 / 350 GB/s;
* the 96→48 concat idea is **not implementable** (serial through HC `combine_and_mix`);
  hypothetical 48×10 KB = 1.81 ms @c1, 48×80 KB = 3.86 ms @c8;
* `NCCL_ALGO=Tree` = 83.5 vs 83.8 µs @5 KB (neutral), worse ≥10 KB; `Simple` 137 µs @5 KB —
  **closed dead ends, do not re-test**;
* remaining AR levers: multi-stream overlap (≤3.5 ms @c1, untested) or a faster transport
  (none demonstrated).
**Collective count (`ar-fuse`, 00:50).** The FULL decode graph contains **97** all-reduces — the
96-chain **plus 1 PLE AR at layer 0** (5 KB @c1 / 40 KB @c8, `common/ngram_embedding.py:182`) —
and there is **1 logits all-gather per step outside the graph** (62 KB/rank in, 496 KB out @c1,
`logits_processor.py:134`; `notes/45` §0.1). The budget line in §5 is therefore 96-chain
(3.53/4.63/7.57) + PLE AR (+0.04/0.05/0.08) + logits AG (~0.06/0.10/0.15) =
**3.6 / 4.8 / 7.8 ms** at c1/c4/c8; the "AR line is 1–2 % higher than the 96-only L1 chain"
(`ar-fuse` 23:57), negligible at c1 and ~0.5 ms at c8 if the PLE AR is 40 KB.

**Push-8 custom AR — pending (do not quote a number).** `notes/45` §5 extends the TP2 push
one-shot to 4/6/8 PCIe ranks behind `VLLM_GFX906_CUSTOM_AR_PUSH=1` (default OFF; 13.2 µs vs
66 µs RCCL eager at 10 KiB on the TP2 kernel). Its L1 was **invalid** — 5 KB eager RCCL jumped
95.9 µs → 851 ms after `import vllm`, and the in-graph run had a one-rank spin — so the
**env-ON engine boot is the decider**; `notes/45` §7/§8 are marked pending as of 01:00.

Caveat: the in-graph chain is the best available L1; `profile-decode` is being asked to confirm
the AR node time inside the real step trace.

### A.3 Reproduce

```
python3 notes/37_ledger.py          # (the ~90-line stdlib script that produced §2/§3/§8)
```
Inputs are all in-repo: `scratch/_dump_q8_tensors.txt`, `scratch/gguf_inventory.json`,
the measured constants at the top of this note. No GPU needed.

### A.5 Measurements folded in after the first ledger draft (rev 3, 2026-12-15 00:40)

| measurement | value | source |
|---|---|---|
| dense c8, shipped pre-MULTIVEC (8× re-stream) | 9.38 ms | `notes/43` §9.2, L1 on the real TP8 shard mix, commit `23ce1887bf` |
| dense c8 with `Q8_MULTIVEC=1` (**now shipped**) | **5.07 ms** (−4.31) | same |
| best wide kernel / fork-repacked reference | 4.78 / 4.60 ms | same; **e2e gain over MULTIVEC ≤0.5 ms** → do not land |
| read-once dense floor over the real shard mix | 4.6–5.1 ms (not `0.739 GB / 769 GB/s = 0.96 ms`) | `notes/43` §9.4 |
| why the floor is high | 82 % of dense bytes in N ≤ 1536 shards → 192–384 waves vs ~480 needed; measured 84–151 GB/s there | `notes/43` §9.3 |
| HC c8 path | **2.606 GB, 582 launches, 11.837 ms** (220 GB/s, 29 % of its 3.39 ms byte roof) | `notes/42` §5 |
| HC Q8, first (non-dp4a) kernel | c1 **5.678 → 5.252 ms**, c8 **11.837 → 9.933 ms** | `hc-opt` (lead hand-off) |
| HC Q8 dp4a (expected at rev 3) | −2.5 ms @c1 / −4.5 ms @c8 — **not realised**: final chain measured −0.10 ms M=4 / −1.91 ms c8, below gate (rev-4 table) | `hc-opt`; `notes/42` §10.5 |
| HC fp16 8-row template | **1.34× slower** than 2×4-row chunks (register spill) → ROWS8 only with Q8 | `hc-opt` |
| HC prefill | **335.9 ms = 13.7 %** of the 2455 ms step, fp16 at **60 % of roofline**; Q8 reroute **1.77× slower (595 ms)** → HC Q8 is **decode-only** | `hc-opt` |
| HIP graph node cost (MI50) | **1.26 µs/node (`fill_`), 1.41 (`add_`)** → ~2000 nodes = 2.5–2.8 ms floor | `hc-opt` / lead hand-off |
| `NCCL_ALGO=Tree` @5 KB | 83.5 vs 83.8 µs (neutral), worse ≥10 KB → **closed** | `ar-fuse` 00:15 |
| shipped ladder with MULTIVEC (rev 3) | c5/c6/c8 **55.5/56.2/57.1 ms → 140.1 tok/s** (pre: 57.8/58.4/60.0) — **superseded** by rev 4 `kfusion-gdn`: c8 **55.58 ms → 143.94 tok/s** | `notes/36` §1; `notes/38` |
| withdrawn pricing "12.545 → 7.09/5.57 GB → 316–413 t/s" | assumed dense read once **at the byte roof**; the measured read-once floor is 4.6–5.1 ms over the real shards, so the whole dense lever is ≤4.7 ms e2e and ~90 % is banked by MULTIVEC → **removed from lever ①** (kept here as provenance) | this note |

#### Rev 4 (2026-12-15 01:20) — reconciliation pass

| measurement | value | source |
|---|---|---|
| canonical shipped row (`kfusion-gdn`) | **c1 21.433 ms, c8 55.580 ms, agg 143.94 t/s**, prefill_4096 1666.5, TTFT@512 492.6, KV 584,612; env = `Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` | `results/scoreboard.csv` row 5; `notes/38`; `notes/29` Annex B |
| GDN grouped MMVQ win | L1 −0.51 ms c1 / −1.93 ms c8; e2e **−0.54 / −1.29 ms**, agg 140.7→143.94 | `notes/46` §0; `notes/38` |
| grouping levers closed | only one same-activation dense group exists (4 GDN in-proj); MoE 144→96 dropped (0.06–0.18 ms); launch inventory ≈1.2–1.5 k c1 / 1.5–1.8 k c8; smallest real GEMV node 3.74 µs | `notes/46` §0.1/§0.5 |
| `hc-opt` final Q8 chain | down-proj **1.98×** (27.9→14.1 µs); up-gate geometry-bound (fp16 25.2 vs Q8 33.1/35.7 µs); chain **−0.10 ms M=4 / −1.91 ms c8** → below gate, **default-OFF**; Q8 c8 bytes 2.606→**0.692 GB** | `notes/42` §0/§10.5 |
| prefill ledger (2457.8 ms, 4096 tok) | expert MoE **601 ms = 24.5 %**; HC fp16 **335.9 ms = 13.7 %**; Q8 dense ~240 = 9.8 %; fills ~15 = 0.6 %; **residual ~1260 ms ≈ 51 %** pending P4 | `notes/33` §8.4b |
| wide-token-tile MoE kernel | measured negative **1.11–1.43× slower** at every M, bitwise identical, no e2e boot | `notes/33` §4 |
| dense two-plane repack | **+3.57 % prefill** (2454.7→2370.0 ms; P1 +3.03 %), **default-OFF**, `VLLM_GFX906_Q8_REPACK_MMQ` — **not in the canonical env** | `notes/29` §5.2; `bench/quick_probe.py` |
| MoE bandwidth recovery | 601 ms at 45–48 % of roof → **~350 ms / ≤ +14 % prefill** ceiling, **not attempted**; `w2` (K=96) 349 GB/s is the worse half | `notes/33` §6/§8.4 |
| fills | real-path **~15 ms = 0.6 %**; retraction: `/tmp/p8d` "220 fills × 0.326 ms" is the 2-layer dummy (`qwen4exp-dummy`), the real 48-layer trace has zero `FillFunc` | `notes/33` §3.4/§5/§8.4; `notes/27` §6 |
| collectives | **97 ARs** (96 + PLE at layer 0) + **1 logits all-gather** outside → **3.6/4.8/7.8 ms** | `notes/45` §0.1 |
| push-8 custom AR | **pending**; L1 invalid (eager 5 KB RCCL 95.9 µs → 851 ms after `import vllm`; in-graph one-rank spin); env-ON boot decides | `notes/45` §7/§8; lead hand-off 01:00 |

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

Evidence base:
* exact weight bytes from the GGUF headers (`scratch/_dump_q8_tensors.txt`, 1224 tensors,
  175.3 GiB; cross-checked with `scratch/gguf_inventory.json` and the real-payload TP8 check in
  `notes/23` §6);
* HBM read roof **769 GB/s** (measured, `notes/01` §9.1; copy roof 803, add 1317);
* measured shipped-config latencies: **fresh re-validation ladder, `reval2`, 2026-12-14 ~22:05**
  (tree `gfx906-opt` @ `a7bd9ce491`, shipped env + arm-B cudagraph flags) — S1 at concurrency
  1..8: **21.95 / 28.86 / 33.99 / 34.53 / 57.59 / 58.23 / — / 59.72 ms** per step;
* depth series from `notes/29` §A.1 (arm B): 21.99 / 22.44 / 22.78 / 23.93 ms at 512 / 4 k /
  32 k / 128 k;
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
   measured **21.95 ms** step is **6.1× the HBM roof**, not 150×.
2. **HC (hyper-connections) is the largest single component: 1.303 GB = 47 % of all bytes**
   — because at TP8 the HC projections are *replicated in fp16 on every rank*
   (`ReplicatedLinear` / `disable_tp=True`), not Q8 and not TP-sharded. The old ledger counted
   163 MiB for HC; the truth is 1243 MiB. The routed MoE experts are only 13.6 %.
3. **The 22.0 ms step decomposes as ≈ 3.5 ms in-graph all-reduce + 3.6 ms HBM-at-roof +
   ~2.6 ms HIP-graph node floor + ~12.2 ms of inefficient kernels** (the kernel block runs at
   **~184–226 GB/s effective** at c1/c4/c8 — 24–29 % of the read roof; the node cost is measured
   at 1.26–1.41 µs/node on MI50). The engine is **kernel-efficiency-bound, not launch-bound**:
   fusing launches can only recover the ~2.6 ms node floor, the other ~12 ms is waves/occupancy.
   (AR corrected from 6.5 ms to **3.53 ms @c1** by `ar-fuse`'s in-graph L1, §A.4; at c8 it is
   **7.57 ms** — *larger* than the old 6.5 ms.)
4. **The batch-5–8 plateau is no longer a dense-bytes problem.** `VLLM_GFX906_Q8_MULTIVEC=1` is
   now part of the shipped config (`notes/36` §1: c5/c6/c8 **55.5 / 56.2 / 57.1 ms → 140 t/s**,
   from 57.8/58.4/60.0), and `wide-gemv`'s L1 shows the dense component at c8 is **9.38 ms
   shipped → 5.07 ms with MULTIVEC**, against a best-kernel floor of 4.60–4.78 ms — **the dense
   weight-sharing lever is exhausted (≤0.5 ms e2e left)**, because 82 % of dense bytes live in
   N ≤ 1536 shards where 4 rows fill only 192–384 of the ~480 waves the 60 CUs need. What
   remains above 4 rows is the **HC 8-row Q8 path** (2.606 GB, 582 launches, 11.84 ms = 29 % of
   its roof at c8) and kernel occupancy — levers ① and ②.
5. **Honest HBM-only ceiling at batch 8 = 1105 tok/s aggregate** (all dense weights read once,
   74 distinct expert routes, activations ×8), and **540 tok/s** with the current 96-AR chain
   priced at its in-graph cost (7.57 ms @c8). The *weights-fully-shared* upper bound
   (1948 tok/s) is not physical for top-10 routing. Measured today: **140 tok/s at 8 streams**
   (57.1 ms, MULTIVEC shipped), 45.6 at 1.
6. **Ranked levers** (§7, rev 3): ① **HC 8-row Q8 path** — the only surviving piece of the
   batch-5–8 weight-sharing lever: **−2.5 ms @c1 / −4.5 ms @c8** expected (dp4a; first non-dp4a
   kernel already −0.4/−1.9 ms L1), decode-only (Q8 HC prefill is 1.77× slower) ② **kernel
   efficiency: waves/occupancy + grouped GEMM**, not launch fusion (−3…4 ms realistic, ≤−6 ms if
   the 12 ms block halves; launch fusion alone caps at the 2.6 ms node floor) ③ **all-reduce**
   3.53 ms @c1 (7.57 @c8) — **no lever left** (concat dead, Tree closed, only untested overlap)
   ④ MoE-expert prefill repack (1668 → ~2100 t/s at 4 k; HC prefill stays fp16) ⑤ fills (≤2–3 %
   prefill). Levers ①② stack: **≈16–17 ms → 59–62 tok/s** single stream (1.3× llama.cpp's
   46.2); with an AR/attention overlap ~67–75 tok/s.

---

## 1. Configuration the ledger describes

| field | value |
|---|---|
| model | Qwen3.8-Flash-Next Q8_0 GGUF (Q8_0: 34 B / 32 weights = **1.0625 B/param**) |
| shape | 48 layers = **12 QSA** (full attention) + **36 GDN** (linear attention); hidden 2560; 24 q heads / 2 KV heads × 256; 512 experts top-10; expert FFN 640; shared FFN 640; vocab 248320; HC lowrank 320, 4 injections, hyper-hidden 10240 |
| deployment | **TP8 × PP1**, 8 GPUs, **zero expert offload**, PLE on host; `Model loading took 20.31 GiB`/rank |
| per-rank expert layout | `inter 640/8 = 80` padded to **96** columns per rank (`VLLM_GFX906_MOE_PAD_INTER=1`, `notes/23`): rank r holds checkpoint columns `[96r, 96r+96)`, rank 6 = 64 real, **rank 7 = 0 real** |
| KV / state | QSA: 12 layers × 1 KV head (replica group of 4 ranks) × 256 × (k,v) × 2 B = **12 KiB/token/rank**; GDN recurrent state **14.2 MB/rank/sequence** (fp32, 6 value heads/rank) |
| measured step | **21.95 ms @1 stream, 34.53 @4, 57.1 @8 = 140.1 tok/s** (reval2 ladder + the adopted `Q8_MULTIVEC=1`; pre-multivec c8 was 59.7–60.0, `notes/36` §1); depth series 21.99→23.93 ms over 512→128 k |
| decode kernel set | `VLLM_GFX906_Q8_MULTIVEC=1` adopted 2026-12-14 23:5x (8-row dense path read-once); HC remains **fp16** and 4-row-chunked above 4 rows; MoE grouped-MMQ crossover at ≥5 rows (`VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5`) |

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
| | **TOTAL** | **2,765,527,200** | **2637.4** | **3.596** | 100 % | **eager c4 total 57.1** (graph c4 = 34.5) | **6.1×** (vs graph 21.95 ms @c1) |

Reading the ratio column: **only components 1 and 2 have a genuine bandwidth gap** (7–9×,
4–8×). Everything from 3 down is small-byte and its huge eager ratio is launch overhead — it
cannot be closed by bandwidth work, only by removing kernels (§7 lever ④). The honest
"furthest from its own roof" ranking is therefore **HC ≫ routed experts > router > shared
expert**, and *not* GDN/QSA despite their scary rows.

---

## 3. The ledger at batch 8 — what is still bytes, and what is not

At batch 8 vLLM pads every 5–8-stream step to the captured `[8]` graph, so all 8 rows execute.
What changed in the ledger after the 2026-12-14 night:

* **Dense weights are now read once** — `VLLM_GFX906_Q8_MULTIVEC=1` was adopted into the shipped
  config. Measured L1 on the real TP8 shard mix (`notes/43` §9.2): shipped pre-MULTIVEC dense
  **9.38 ms → 5.07 ms**. That set is 0.739 GB/token (0.96 ms at the byte roof) but **no kernel
  geometry reaches that roof**: the best measured read-once floor over the real shards is
  **4.60–5.10 ms** (fork 4.60, wide 4.78, multivec 5.07), because 82 % of the bytes are in
  N ≤ 1536 shards that launch only 192–384 waves. MULTIVEC is **within 0.3–0.5 ms of the best
  kernel floor**, i.e. ≤0.5 ms e2e — **the dense weight-sharing story is finished**, and the
  residual is occupancy (lever ②), not bytes.
* **HC is still read twice.** The fused HC op is templated for 1..4 rows; at c8 it runs as
  2×4-row chunks: **2.606 GB and 582 launches**, measured L1 **11.837 ms = 220 GB/s = 29 % of
  roof** (`notes/42` §5). This is now the single worst-efficiency item in the step and is lever
  ①. (The fp16 8-row template is *slower*, 1.34× by register spill; only a Q8 8-row template
  helps.)
* **Routed experts**: 8 tokens × top-10 = **80 routes/layer**, each re-reading its own shard;
  weight sharing does not apply (~74 distinct of 80). At ≥5 rows the MoE *also* switches to the
  grouped-MMQ prefill path (default `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5`, not overridden in the
  shipped env), whose 128-row tile is ~6 % row-utilised at 8 rows — this is the biggest
  **unmeasured** block of the c8 step (§5, §9).
* **router** is one batched GEMM for 8 rows → read once; **attention/gather/state** are per token
  → ×8.

| case | per-rank bytes/step | ms@769 | note |
|---|---:|---:|---|
| **shipped today** (MULTIVEC dense ×1, HC ×2, experts ×8, router ×1) | **7.094 GB** | 9.22 | the shipped byte set |
| pre-MULTIVEC (dense ×8) | 12.545 GB | 16.31 | history, until 23:5x |
| ideal (dense **and** HC once, 74 distinct expert routes, act ×8) | 5.570 GB | 7.24 | needs an 8-row **Q8** HC kernel |
| upper bound if even the sparse experts were "free" (not physical) | 3.159 GB | 4.11 | — |

The byte ledger is now a **minority of the c8 step**: 57.1 ms measured vs 9.22 ms byte roof
(6.2×). The two components with measured L1 anchors are dense **5.07 ms** (already at the
4.60–5.10 ms read-once kernel floor — its 0.96 ms byte roof is unreachable) and HC **11.84 ms
= 29 % of its 3.39 ms byte roof**; they sum to 16.9 ms, so **~40 ms of the c8 step is MoE +
attention + kernel overhead**, not dense bytes. The c8 problem is kernel efficiency and the HC
2-pass, not re-streaming.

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

## 5. Reality check — where the 21.95 ms really goes

| budget line | batch 1 (c1) | batch 4 (c4) | batch 8 (c8) | how measured |
|---|---:|---:|---:|---|
| **measured step** (shipped, MULTIVEC on) | **21.95** | **34.53** | **57.1** | reval2 + `notes/36` §1 (c8 was 59.72 pre-MULTIVEC) |
| 96 TP all-reduces, **in-graph** | **3.53** | **4.63** | **7.57** | `ar-fuse` L1: 96×5/20/40 KB, 36.8/48.2/78.9 µs per AR (§A.4) |
| HBM at roof for the shipped byte set | 3.60 | 5.28 | 9.22 (MULTIVEC set, 7.094 GB) | §2 / §3 |
| HIP-graph node floor (~2000 nodes) | **2.5–2.8** | 2.5–2.8 | 2.5–2.8 | **1.26 µs/node (`fill_`), 1.41 (`add_`)** on MI50 |
| **residual = inefficient kernels** | **12.2** | **22.0** | **37.5** | difference |
| implied effective bandwidth of the kernel block | **226 GB/s** | 184 GB/s | **189 GB/s** | bytes / residual |

Consistency checks that make this budget trustworthy:

* The eager c4 trace sums **57.1 ms of marked segments** and the graph c4 step is **34.4 ms**:
  the *difference* (22.7 ms) is eager launch/gap cost, and the c4 residual above (22.0 ms)
  reproduces it to within 3 % independently. Two unrelated measurements, same number.
* The residual is **not** launch overhead: HIP graph node cost on MI50 is **1.26–1.41 µs/node**,
  so ~2000 nodes cost only **2.5–2.8 ms**. The other **~12.2 ms @c1** (and 37.5 ms @c8) is
  per-kernel inefficiency. **"Fuse launches" is bounded by the node floor (~2.6 ms)**; the rest
  must come from raising waves/occupancy per kernel.
* The kernel-block effective bandwidth is **~185–226 GB/s at every batch size** — a coherent
  ~25–29 % of the read roof, which is exactly what the shard-mix L1 explains: 82 % of dense bytes
  sit in 768–1536-row shards that launch 192–384 waves (needs ~480) and achieve 84–151 GB/s
  (`notes/43` §9.3), HC runs at 220 GB/s, and the MoE grouped path at ≥5 rows is ~6 % row-utilised.
* Measured L1 anchors at c8: dense (MULTIVEC) **5.07 ms** vs a **4.60–5.10 ms read-once kernel
  floor** (its 0.96 ms byte roof is unreachable — occupancy), HC **11.837 ms = 29 % of its
  3.39 ms byte roof** → 16.9 ms of the 57.1 ms is dense+HC; the remaining **~40 ms is MoE +
  attention + node floor + engine**, the largest open measurement gap.

**The one-line diagnosis: at batch 1 the step is 16 % all-reduce + 16 % HBM + 12 % graph nodes +
56 % inefficient kernels; at batch 8 it is 13 % AR + 16 % HBM + 5 % nodes + 66 % kernel
inefficiency (with HC's 2-pass and the MoE grouped path the worst offenders).**

---

## 6. What the ledger *rules out*

| candidate | arithmetic from the ledger | verdict |
|---|---|---|
| long-context indexer / QSA | depth term = 0.52 ms HBM at 128 k vs a 24.0 ms measured step | **not a lever** (~2 % of step at 128 k; the +1.94 ms measured growth is 1.4 ms of top-k compute, still ≤9 %) |
| HBM bandwidth in general | roof is 3.60 ms of a 21.95 ms step | **not a lever at batch 1**; *is* a lever at batch ≥5 because re-streaming makes bytes 2.25× |
| expert offload / PCIe streaming | zero offload, all expert bytes in HBM; 376 MB/token | **closed** |
| PLE host table | layer 0 only; 33 MB weights + a few host rows | **closed** |
| bf16 / dtype | fp16 already; bf16 is 1.96× slower | **closed** |
| MoE kernel efficiency at M=1 | 376 MB at 531–545 GB/s = 0.69–0.71 ms; measured segment ≈10 ms at c4 includes 40 routes + AR + launch | **secondary** — worth ≤0.2 ms at c1 |
| single-stream GEMV efficiency | the whole dense Q8 set is 743 MB → 0.97–1.6 ms at 468–660 GB/s | **secondary** (≤0.6 ms) |

---

## 7. Ranked open levers, with arithmetic

Ranking metric: **expected end-to-end gain on the shipped config**, then effort/risk.
"Pure" numbers are graph-mode step time. **Rev 3** re-ranks after `wide-gemv` (`notes/43` §9),
`hc-opt` (`notes/42` + lead hand-off) and the adopted `Q8_MULTIVEC=1`: the dense weight-sharing
lever is **banked**, so ① is now only its HC piece.

### ① HC 8-row **Q8** path — the only surviving piece of the batch-5–8 lever
**−2.5 ms @c1 (11 %), −4.5 ms @c8 (8 %)** expected (dp4a kernel); measured-plan floor −1.8…−2.4
(c1) / −3.5…−4.9 (c8) (`notes/42` §5).
* **Dense weight-sharing is exhausted.** `wide-gemv` L1 on the real TP8 shard mix (`notes/43`
  §9.2): shipped pre-MULTIVEC dense at c8 **9.38 ms** → `Q8_MULTIVEC=1` **5.07 ms** (adopted) →
  best wide variant 4.78 → fork-repacked reference 4.60. After the ~0.6× e2e masking measured for
  multivec, the best wide kernel is **≤0.5 ms better e2e — below the 2 ms land threshold**.
  Reason: **82 % of dense bytes are in N ≤ 1536 shards**, and at 4 rows those launch only
  **192–384 waves** against the ~480 (60 CU × 8) needed to fill the card, so *no* geometry
  reaches the byte roof; the residual dense time is kernel-count/occupancy (lever ②).
  *The old "12.545 → 7.09/5.57 GB → 316–413 t/s" pricing is withdrawn*: it assumed the dense
  read once **at the byte roof**, which measures 4.6–5.1 ms over the real shards (not 0.96 ms);
  the whole dense lever is therefore ≤4.7 ms e2e and ~90 % of it is already banked (see §A.5).
* **What remains is HC.** At c8 the HC path is **2.606 GB and 582 launches** (2× 4-row chunks of
  the fp16 336-padded weights). Its byte roof is 3.39 ms; measured L1 is **11.837 ms = 220 GB/s
  = 29 % of roof — the worst efficiency in the step.** Two changes, and order matters:
  * **Q8 (dp4a) weights**: halves the bytes to 1.303 GB/step. The first (non-dp4a) Q8 kernel
    already measured **c1 5.678 → 5.252 ms, c8 11.837 → 9.933 ms**; the dp4a version is expected
    at **−2.5 ms @c1 / −4.5 ms @c8**. This is the largest remaining single-stream lever.
  * **8-row template** (`VLLM_QWEN4EXP_HC_MIX_ROWS8=1`): halves launches 582 → 294 and bytes
    2.606 → 1.303 GB **at c8 only**, worth just **−0.6…−1.3 ms @c8** on its own (launch-only,
    `notes/42` §5(ii)) — and it is **fp16-dead**: the fp16 8-row template is **1.34× slower** than
    two 4-row chunks by register spill. ROWS8 only ever pays **with Q8**.
* **HC Q8 is decode-only.** HC prefill is **335.9 ms = 13.7 %** of the 2455 ms step and already at
  **60 % of the fp16 roofline**; rerouting it to Q8 (`ggml_mul_mat_a8`) is **1.77× slower
  (595 ms)**. So prefill keeps fp16 → **both weight sets resident** (fp16 1.303 + Q8 0.652 GB/rank
  = +0.61 GiB over today's 20.31 GiB) or a mode-keyed dispatch — an open memory question (boot
  leaves ~3.3 GiB, so it fits, but it must be checked against the KV pool).
* **Prerequisites:** rebuild with the Q8 HC kernel + the 8-row template; numerics gate (Q8
  accumulation order changes ids); confirm the c1 win is not masked at ≥5 rows.

### ② Kernel efficiency: wave-fill / occupancy and grouped GEMM — **−3…4 ms, ≤−6 ms if the block halves**
The residual after HBM (3.60) and AR (3.53) is **14.82 ms**. New anchor: HIP graph node cost on
MI50 is **1.26 µs/node (`fill_`), 1.41 µs (`add_`)** → ~2000 nodes = **2.5–2.8 ms node floor**.
So the residual is **~2.6 ms graph replay + ~12.2 ms of inefficient kernels**, not launch cost.
**Launch fusion is bounded by the node floor; the 12 ms must come from waves/occupancy.**
* Where it is: 82 % of dense bytes in 768–1536-row shards (192–384 waves, 84–151 GB/s,
  `notes/43` §9.3); ~216 dense launches of 10–25 µs; HC at 220 GB/s; and the MoE at ≥5 rows on
  the grouped-MMQ path (`VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5` default, **not overridden in the
  shipped env**) whose 128-row tile is ~6 % row-utilised at 8 rows.
* Fixes, in order: **grouped/batched GEMV** merging a layer's 48–96 small-N shards into one
  launch (raises waves *and* cuts nodes); **MoE MMVQ band at ≥5 rows** (one env var, `=64`;
  worth −3.4 ms at c5 when measured pre-cap-widen, `notes/31` §6 — re-price on the current
  tree); HC norm+gemv fusion.
* Arithmetic: halving the 12.2 ms block = **−6 ms → 15.9 ms (63 tok/s)**; a realistic first step
  (−3…4 ms) → **18–19 ms (53–55 tok/s)**. At c8 the same block is **37.5 ms** (dense + HC + MoE +
  attention + nodes), which is why ② also sets the c8 ceiling.

### ③ All-reduce — **3.53 ms @c1 (16 %), 4.63 @c4, 7.57 @c8 (13 %); no lever left**
Per `ar-fuse`'s in-graph L1 (§A.4): 36.8 µs per 5 KB AR in a captured graph, 78.9 µs at 40 KB.
* The 96→48 concat is **dead**: attn AR → HC `combine_and_mix` → MoE AR is strictly serial, so
  both payloads can never be in flight (hypothetical upper bound 1.81 ms @c1, not implementable).
  `NCCL_ALGO=Tree` is a **closed dead end** (83.5 vs 83.8 µs @5 KB; worse ≥10 KB); `Simple` is
  137 µs @5 KB.
* What is left: **multi-stream overlap** (MoE AR on a second stream under the FULL graph; upper
  bound 3.5 ms @c1, untested and capture-risky) or a faster small-payload transport (none
  demonstrated). **Do not budget AR savings**; 16 % @c1 is the floor of this structure.

### ④ MoE-expert prefill repack — **prefill 1668 → ~2100 t/s at 4 k (decode unchanged)**
Measured: pp4096 = 1668 t/s (0.76× llama.cpp's 2190); the dense two-plane repack already gave
**+3.5 %** e2e (`notes/29` §5.2) and is active; the log line says why it is small: it covers
*dense* GEMMs only, while ~74 % of the parameter mass in prefill is the **expert** GEMMs.
Two boundaries: **HC prefill is 335.9 ms = 13.7 %** of the 2455 ms step and already runs at
**60 % of the fp16 roofline** — it stays fp16 (the Q8 reroute is **1.77× slower, 595 ms**), so
HC is not a prefill lever; and the MoE expert GEMM is the only large prefill lever left.
* Arithmetic: prefill 4096 in = 2455 ms TTFT. If expert GEMMs are ~70 % of it and get the same
  ~1.4× the dense repack delivered on its shapes: `2455 × (0.30 + 0.70/1.4) = 1964 ms`
  → **2085 t/s (+25 %)** = 0.95× llama.cpp. If the experts get 1.55×: 2000 t/s → parity.
* This is the only lever that touches prefill; it does **not** help decode (zero-offload
  resident experts already read 531–545 GB/s at M=1).

### ⑤ Memory fills — **≤0 by the current evidence on decode; ≤2–3 % prefill; needs one count**
The old trace (`notes/27` §6, TP2 real 48-layer arch, 512-token request) shows
`FillFunc<int>` `grid=(65536,1,1)` = **268 MiB per fill at 822 GB/s = 0.326 ms**, 1876 calls in
a 19 s window, arranged as 8 bursts of ~220 — i.e. **prefill-side, one burst per 64-token chunk**.
* If ~220 fills per *4096-token* prefill chunk survive at TP8: `220 × 0.326 = 72 ms` of a
  2455 ms prefill = **2.9 %** — real but small.
* On decode the in-model fill sites are ≤150 small per-token bookkeeping fills
  (`notes/27` §6.1: qsa output.zero_, indexer pad slots, model_state) — at most **~0.1–0.3 ms**.
* Verdict: **do not fund this as a decode lever**; have `profile-decode` count `FillFunc` calls
  and bytes in the decode window and in a 4096 prefill before ranking it. The only zero-risk
  action is deleting the two per-layer large fills if the trace shows them (`intermediate_cache3`
  and `core_attn_out.zero_()`).

### ⑥ Concurrency plateau / prefill admission — **not a hardware lever; it is ① + scheduler**
Two different things are conflated in "100 tok/s at 4 streams vs 45.6 at 1":
* The **4-stream plateau itself is expected and healthy**: c4 = 34.5 ms vs 5.28 ms byte-roof +
  4.63 ms in-graph AR = 9.91 ms. Its gap is ②/③, not a separate limit. c4 aggregate is
  already **2.16× llama.cpp**.
* The **cold-prefill cell** numbers (`notes/29` §A.4: M4 wall aggregate 2.855 t/s) are a
  **scheduler admission** artefact — one 131 k prefill at a time — worth ~4× on burst workloads
  with staggered arrivals, zero effect on single-stream TTFT or the ladder. `sched-throughput`
  owns it; the ledger only says: it is not bandwidth and must not be ranked against ②–③.

---

## 8. The honest ceiling

Question: *with weights shared across a batch of 8, what is the maximum aggregate decode
throughput if only HBM bandwidth mattered?*

**Answer: 1105 tok/s aggregate** (per rank: 5.570 GB/step ÷ 769 GB/s = 7.24 ms; 8 tokens /
7.24 ms). That figure already charges the sparse MoE honestly:

| assumption | bytes/step/rank | ms | aggregate tok/s | attainability |
|---|---:|---:|---:|---|
| all dense weights + HC read once, **74 distinct expert routes**, activations ×8 | 5.570 GB | 7.24 | **1105** | **partly unreachable**: the dense term is charged at 0.96 ms but the measured kernel floor is 4.6–5.1 ms (+3.6–4.1 ms/step, `notes/43` §9.4); HC-once needs a Q8 8-row kernel (fp16 spills) |
| + the current 96-AR chain at its in-graph c8 cost (7.57 ms) | 5.570 GB | 14.81 | **540** | the practical wall of this structure |
| + read-once dense only, HC still ×2 (today's byte set), + AR | 7.094 GB | 16.79 | 476 | today's kernel set, byte-roof only |
| weights *fully* shared incl. experts (not physical for top-10) | 3.159 GB | 4.11 | 1948 | not reachable (see below) |
| batch 1 equivalent (the "≈ theoretical" stream rate) | 2.766 GB | 3.60 | 278 | + AR chain = 140 |

So the project's "接近理论上限" target should be stated as: **≈1.1 ktok/s aggregate at batch 8 is
the HBM-only wall; ≈540 tok/s with the current 96-AR chain; and ≈430–450 tok/s once the dense
term is charged at its *measured* kernel floor (4.6–5.1 ms) instead of the 0.96 ms byte roof; 140
tok/s is where we are** (57.1 ms, MULTIVEC shipped). The **3.0–3.2× between ~430 and 140** is
lever ② (the 37.5 ms kernel block), lever ① (HC's 2-pass → Q8), and the ~13 % AR share that ③
cannot remove. Note that even a perfect engine cannot reach the 1948 figure, because top-10
routing makes expert reads per-token; any plan quoting 1948 as "the ceiling" would be wrong.

For reference, the same ledger at **batch 1** says 278 tok/s HBM-only, **140 tok/s** with the
in-graph AR chain (3.60 + 3.53 = 7.13 ms), **45.6 tok/s** measured — a 3.1× gap that ①② close to
**~59–62 tok/s** (1.3× llama.cpp's 46.2), or ~67–75 tok/s if a graph-mode AR/attention overlap
works. At **batch 4** the arithmetic gives 4.06 GB → 5.28 ms + 4.63 ms AR = 9.91 ms → **404 tok/s**
roof vs 116 measured.

---

## 9. Uncertainty, and what to measure next

| claim | confidence | how it could be wrong | how to settle it (needs the board) |
|---|---|---|---|
| per-rank weight bytes (ledger table) | **high** — GGUF headers + sharding code read directly; 20.15 vs 20.31 GiB boot cross-check | a tensor could be replicated that I assumed sharded (or vice versa) by ≤0.3 GiB | one dump of `named_parameters()` shapes per rank, or the profile-decode trace grids |
| HC is fp16-replicated (1.303 GB) | **high** — `ReplicatedLinear`/`disable_tp=True`, `quant_config=None`, required to make 20.15 GiB add up | HC could already be Q8 (then 0.65 GB and the step 0.8 ms faster) | worker-log param dtype/shape (`notes/30` "FP16 HC GEMV" already states fp16) |
| dense weight-sharing is exhausted | **high** — `wide-gemv` L1 on the real shard mix: 9.38 → 5.07 ms (MULTIVEC), best wide 4.78, fork 4.60; e2e ≤0.5 ms after masking (`notes/43` §9) | a fused *grouped* GEMV could beat the read-once single-shape floor by raising waves (that is lever ②, not ①) | grouped-GEMV L1 then one e2e boot |
| HC Q8 dp4a = −2.5 ms @c1 / −4.5 @c8 | **medium** — first non-dp4a kernel already −0.4/−1.9 ms L1; dp4a is an estimate | spill/occupancy at 8 rows could eat it; dual-weight-set VRAM (+0.61 GiB) may not fit with the current KV | `hc-opt`'s dp4a arm L1, then one e2e boot + numerics gate |
| HC prefill must stay fp16 | **high** — 335.9 ms = 13.7 % of prefill at 60 % of fp16 roof; Q8 reroute 1.77× slower (595 ms) | a Q8 store plus an fp16 dequantised copy for prefill would dodge it (+0.61 GiB) | memory budget check + one prefill A/B |
| AR = 3.53 / 4.63 / 7.57 ms (c1/c4/c8) | **medium-high** — 8-GPU in-graph L1, real RCCL TP group, err=0; Tree/Simple closed | in-graph chain ≠ real step (interaction with compute kernels / stream deps) | `profile-decode` graph trace + `VLLM_GFX906_AR_PROBE=1` |
| the c8 step's remaining ~40 ms | **low** — no per-component c8 trace on the current tree; the MoE at 8 rows is unmeasured | the MoE grouped path at 8 rows may be 20–30 ms of it (would make the env knob a top lever) | `profile-decode`: kernel table at c8, and one boot with `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` |
| fill volume on shipped prefill | **low** | could be 0 or 3 % | profile-decode prefill window, count `FillFunc` bytes |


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
| HC Q8 dp4a (expected) | **−2.5 ms @c1 / −4.5 ms @c8** | `hc-opt` |
| HC fp16 8-row template | **1.34× slower** than 2×4-row chunks (register spill) → ROWS8 only with Q8 | `hc-opt` |
| HC prefill | **335.9 ms = 13.7 %** of the 2455 ms step, fp16 at **60 % of roofline**; Q8 reroute **1.77× slower (595 ms)** → HC Q8 is **decode-only** | `hc-opt` |
| HIP graph node cost (MI50) | **1.26 µs/node (`fill_`), 1.41 (`add_`)** → ~2000 nodes = 2.5–2.8 ms floor | `hc-opt` / lead hand-off |
| `NCCL_ALGO=Tree` @5 KB | 83.5 vs 83.8 µs (neutral), worse ≥10 KB → **closed** | `ar-fuse` 00:15 |
| shipped ladder with MULTIVEC | c5/c6/c8 **55.5/56.2/57.1 ms → 140.1 tok/s** (pre: 57.8/58.4/60.0) | `notes/36` §1 |
| withdrawn pricing "12.545 → 7.09/5.57 GB → 316–413 t/s" | assumed dense read once **at the byte roof**; the measured read-once floor is 4.6–5.1 ms over the real shards, so the whole dense lever is ≤4.7 ms e2e and ~90 % is banked by MULTIVEC → **removed from lever ①** (kept here as provenance) | this note |

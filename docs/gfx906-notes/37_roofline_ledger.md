# 37 — The per-component roofline ledger for the shipped TP8 configuration

Owner: `roofline-model` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Scope: **CPU-only analysis**. No GPU was touched (§ `notes/34_gpu_queue.md`: `reval2` owns the
8-card board for the cliff re-validation; `profile-decode` is next in the queue).
Deliverable of the phase: *rank every remaining optimisation by the gap it closes, against the
HBM roof this configuration actually has.*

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
3. **The 22.0 ms step decomposes as ≈ 3.5 ms in-graph all-reduce + 3.6 ms HBM-at-roof + ~14.8 ms
   of kernel fixed cost / low-effective-bandwidth work** (the non-AR, non-roof work runs at
   **~187 GB/s effective** at batch 1, 165 GB/s at c4, ~350 GB/s at c8 — 22–46 % of the read
   roof). The engine is *kernel-count- and latency-bound* at batch 1, and *both byte-count- and
   bandwidth-bound* above 4 rows. (AR corrected from 6.5 ms to **3.53 ms @c1** by `ar-fuse`'s
   in-graph L1, §A.4; at c8 it is **7.57 ms** — *larger* than the old 6.5 ms.)
4. **Batch 5–8 re-streams every dense weight 5–8×** (MMVQ generic path, `vecs>4`): at 8 rows
   the shipped kernels read **12.55 GB/rank/step** where a weight-sharing implementation would
   read 7.09 GB (multivec) or 5.57 GB (ideal). That is why the step is 34.5 ms at 4 streams and
   59.7 ms at 8 — the single biggest throughput lever in the project.
5. **Honest HBM-only ceiling at batch 8 = 1105 tok/s aggregate** (all dense weights read once,
   74 distinct expert routes, activations ×8), and **540 tok/s** with the current 96-AR chain
   priced at its in-graph cost (7.57 ms @c8). The *weights-fully-shared* upper bound
   (1948 tok/s) is not physical for top-10 routing. Measured today: 134 tok/s at 8 streams,
   45.6 at 1.
6. **Ranked levers** (§7, re-ranked after the AR correction): ① batch-5–8 weight-sharing
   kernels (+~125…185 % aggregate at c8, no single-stream effect) ② kernel-count reduction /
   fusions (−2…4 ms, 9–18 % single stream; the non-AR block is now 14.8 ms = 67 % of the step,
   so this is the largest *single-stream* lever) ③ HC fp16→Q8 + fewer HC kernels (−2.5…3 ms,
   11–14 % single stream; −5.2 ms at c8) ④ all-reduce: now only 3.53 ms = 16 % @c1 (7.57 ms =
   12.7 % @c8), and the 96→48 concat idea is **dead** (attn AR and MoE AR are strictly serial
   through HC `combine_and_mix`; upper bound of the idea 1.7 ms @c1) — only multi-stream overlap
   or a faster transport can touch it ⑤ MoE-expert prefill repack (1668 → ~2100 t/s at 4 k,
   prefill only) ⑥ fills (≤2–3 % prefill, needs the pending profile to count).
   Levers ②③ stack: a defensible single-stream target is **≈15–16 ms → 61–65 tok/s**
   (1.3–1.4× llama.cpp's 46.2) without touching the MoE path, or ~67–75 tok/s if a graph-mode
   AR/attention overlap turns out to work.

---

## 1. Configuration the ledger describes

| field | value |
|---|---|
| model | Qwen3.8-Flash-Next Q8_0 GGUF (Q8_0: 34 B / 32 weights = **1.0625 B/param**) |
| shape | 48 layers = **12 QSA** (full attention) + **36 GDN** (linear attention); hidden 2560; 24 q heads / 2 KV heads × 256; 512 experts top-10; expert FFN 640; shared FFN 640; vocab 248320; HC lowrank 320, 4 injections, hyper-hidden 10240 |
| deployment | **TP8 × PP1**, 8 GPUs, **zero expert offload**, PLE on host; `Model loading took 20.31 GiB`/rank |
| per-rank expert layout | `inter 640/8 = 80` padded to **96** columns per rank (`VLLM_GFX906_MOE_PAD_INTER=1`, `notes/23`): rank r holds checkpoint columns `[96r, 96r+96)`, rank 6 = 64 real, **rank 7 = 0 real** |
| KV / state | QSA: 12 layers × 1 KV head (replica group of 4 ranks) × 256 × (k,v) × 2 B = **12 KiB/token/rank**; GDN recurrent state **14.2 MB/rank/sequence** (fp32, 6 value heads/rank) |
| measured step | 21.95 ms @1 stream, 34.53 @4, 59.72 @8 (reval2 ladder); depth series 21.99→23.93 ms over 512→128 k |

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

## 3. The ledger at batch 8 — weights are not free, because the kernels re-stream them

At batch 8 vLLM pads every 5–8-stream step to the captured `[8]` graph, so all 8 rows execute.
What changes:

* dense weights: the decode GEMV family at `vecs 5..8` falls to the **generic `mul_mat_vec_q`**
  path, whose `grid.y = vecs` re-reads the weight row **once per token** (`notes/08` §3.2,
  `notes/31` §9.1 #1). `VLLM_GFX906_Q8_MULTIVEC` fixes the byte count but is off in the shipped
  env, and even when on it only reaches 183 GB/s at M=8 on the L1 shape.
* **HC** is templated 1..4 rows; the >4 path is 4-row token-parallel chunking → HC weights are
  read **twice** per 8-row step (the HC chunking fix removed the dispatch cliff, not the second
  pass). A true 8-row HC kernel would read them once.
* routed experts: 8 tokens × top-10 = **80 routes/layer**, each re-reading its own expert shard.
  Weight sharing does **not** apply to a sparse MoE (only ~74 of 80 routes are distinct).
* router: one batched GEMM for the 8 rows → weights read **once**.
* attention/gather/recurrent state: per token → ×8.

| case | per-rank bytes/step | ms@769 | aggregate tok/s at the roof |
|---|---:|---:|---:|
| **shipped kernels** (dense re-streamed ×8, HC ×2, experts ×8) | **12.545 GB** | 16.31 | 490 |
| + `Q8_MULTIVEC=1` (all dense once, HC still ×2) | 7.094 GB | 9.22 | 867 |
| **ideal weight-sharing** (all dense once incl. HC, 74 distinct expert routes, activations ×8) | **5.570 GB** | **7.24** | **1105** |
| upper bound if even the sparse experts were "free" (not physical) | 3.159 GB | 4.11 | 1948 |

So the batch-8 step's byte count is **2.25× worse than the weight-sharing ideal purely from
re-streaming**, and the measured 59.72 ms is **3.7× above even the shipped-kernel roofline
(16.31 ms)** — i.e. at 8 rows the kernels execute at ~350 GB/s effective, not 769.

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

## 5. Reality check — where the 22.0 ms really goes

| budget line | batch 1 (c1) | batch 4 (c4) | batch 8 (c8) | how measured |
|---|---:|---:|---:|---|
| **measured step** (reval2, shipped) | **21.95** | **34.53** | **59.72** | reval2 ladder |
| 96 TP all-reduces, **in-graph** | **3.53** | **4.63** | **7.57** | `ar-fuse` L1: 96×5/20/40 KB, 36.8/48.2/78.9 µs per AR (§A.4, `notes/45_ar_fuse.md`) |
| HBM at roof for that batch's shipped-kernel byte set | 3.60 | 5.28 (≤4 rows share weights) | 16.31 | this note |
| **residual = kernel fixed cost + low effective bandwidth** | **14.82** | **24.62** | **35.84** | difference |
| implied effective bandwidth of the residual work | **187 GB/s** | 165 GB/s | 350 GB/s | bytes / residual |
| implied kernel fixed cost if ~2000 launches/step and all residual were launch latency | 7.4 µs/launch | — | — | `notes/21` launch count |
| graph-mode speed-up over eager at c4 | — | 57.1 → 34.4 ms (eager launch overhead = 22.7 ms) | — | `notes/31` §9.5 |

Consistency checks that make this budget trustworthy:

* The eager c4 trace sums **57.1 ms of marked segments** and the graph c4 step is **34.4 ms**:
  the *difference* (22.7 ms) is eager launch/gap cost, and the c4 residual budget above
  (24.6 ms) reproduces it to within 8 % independently. Two unrelated measurements, same
  number — the non-AR, non-HBM block is ~23–25 ms at c4, of which ~4 ms is sub-roof GEMV
  bandwidth and the rest is per-kernel cost.
* 2000 kernels × 7.4 µs = 14.8 ms ≈ the entire c1 residual. On gfx906 a minimal kernel is
  ~2–4 µs end-to-end; with dependency chains and the 96 serialised ARs this is the expected
  order, and the per-kernel *bandwidth* of HC (176–385 GB/s) shows part of the block is
  sub-roof GEMV rather than launch.
* The per-kernel bandwidths measured in isolation (§L1) — HC 176–385, arbitrary Q8 GEMV
  468–660, MoE 531–545 GB/s — bracket the implied 165–350 GB/s of the whole step.

**The one-line diagnosis: at batch 1 the step is 16 % all-reduce + 16 % HBM + 67 % kernel
count/latency; at batch 8 it is 13 % AR + 27 % HBM + 60 % kernel inefficiency caused by
re-streaming.** Both are attacked by the same levers (fewer, wider, weight-sharing kernels),
which is why the ranking below is stable.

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
"Pure" numbers are step-time in graph mode (no eager launch cost).

### ① Batch-5–8 weight-sharing GEMV + a true 8-row HC kernel — **+125…185 % aggregate, 0 at ≤4 streams**
Now: 8-row step reads **12.545 GB/rank** because dense weights are re-streamed 8× and HC 2×.
* Read-once dense (a working multivec/row-tile at ≥400 GB/s) + once-per-step HC:
  bytes **12.545 → 7.09 GB (multivec as-is) → 5.57 GB (ideal)**.
* Time at a realistic 400 GB/s (between today's ~350 and the 769 roof), with the in-graph AR
  cost at c8 (7.57 ms): `7.09 GB / 0.4 TB/s + 7.57 = 25.3 ms` → **8 / 25.3 ms = 316 tok/s**
  vs **134 today** (+136 %). At a tuned 600 GB/s: `11.8 + 7.57 = 19.4 ms → 413 tok/s`
  (+208 %). Ideal byte set (5.57 GB) at 400 GB/s: `13.9 + 7.57 = 21.5 ms → 372 tok/s`.
* Delta accounting from the ladder: c4 = 34.5 ms → c8 = 59.7 ms is **+25.2 ms for 4 extra rows**
  with *identical* weight bytes. The 4-row trend extrapolated (+2.8 ms/row) is 45.6 ms; the
  measured residual above it is ~14 ms and is pure re-streaming.
* Why the existing `MULTIVEC=1` only bought 2.6 ms (`notes/31` §9.3): measured 183 GB/s at M=8
  (reduction-overhead-bound, only 64 lanes/row). The lever is *kernel work*, not the switch.
* **Prerequisites:** keep `_mmvq_safe_batch` cap ≥ the graph width (landed), land an 8-row HC
  template, then tune multivec rows/lane. Verify numerics (accumulation order changes ids —
  gate on the coherence A/B already prepared).

### ② HC: fp16 → Q8 and fewer HC kernels — **−2.5…3 ms single stream (11–14 %), −5…6 ms at c8**
HC is 1.303 GB/rank/token (47 % of the ledger) and measured in isolation at 176–385 GB/s.
* Q8_0 halves the bytes: 1.303 → 0.652 GB. At the same effective bandwidth that is
  **1.694 → 0.847 ms at the roof**; realistic at ~250 GB/s: **5.2 → 2.6 ms**, i.e. **−2.6 ms**
  → 21.95 → **19.4 ms (51.6 tok/s, +13 %)**. At c8 it is worth **−5.2 ms** (the 2× chunking
  doubles the gain).
* There is already a switch for half of it (`VLLM_QWEN4EXP_GGUF_HC_UP_QUANT` covers `up` only);
  extending it to `down+inject` covers 100 %.
* Rejected alternative: TP-sharding HC (8× fewer bytes, 163 MB like the old ledger assumed).
  It needs one extra 2560-wide all-reduce per mix = 96 extra ARs/layer-set ≈ **+3.5 ms of
  in-graph transport at c1** (36.8 µs each) / **+7.6 ms at c8** (40 KB, 78.9 µs each) to save
  ~1.3 ms of HBM — strictly negative. Quantise, do not shard.
* Free extra: the 336-column pad (12 all-zero columns × 96 mixes) is **23.6 MB/step (0.9 %)** of
  HC traffic; a compact 324 column layout removes it.

### ③ Kernel-count reduction (fusions) — **−2…4 ms single stream (9–18 %); the largest c1 lever after ①**
The c1 residual is **14.82 ms for ~2000 launches ≈ 7.4 µs/launch** (upper bound; part of it is
sub-roof GEMV bandwidth). Removing 1000 launches at a conservative 3 µs effective =
**−3 ms → 18.9 ms (52.9 tok/s, +16 %)**; if the block really is launch-dominated (7.4 µs) the
same 1000 launches are worth up to **−7 ms**. Concrete targets, in launch order:
* HC 3-kernel chain × 97 mixes = **291 launches** → 1 kernel per mix (−194);
* GDN in-projections: 4 GEMVs/layer × 36 = **144** → 1 fused multi-weight GEMV (−108);
* MoE 3-kernel chain × 48 = **144** → 2 (−48);
* residual/RMSNorm/AR epilogues (~50/layer ⇒ ~2400 candidate launches, of which ~500–900 are
  below the "worth fusing" size).
Note ① and ③ overlap on HC; do not double count. ③ is the *independent* part (norms,
residuals, GDN in-proj, MoE chain).

### ④ All-reduce: **3.53 ms @c1 (16 % of the step), 4.63 @c4, 7.57 @c8 (13 %)** — and *not* a top lever
Corrected by `ar-fuse`'s in-graph L1 (`notes/45_ar_fuse.md`, §A.4). Two 2560-wide fp16
(5 KB @c1) ARs per layer; the per-AR cost is payload-dependent, not constant:
36.8 µs @5 KB → 48.2 µs @20 KB → **78.9 µs @40 KB**.
* **The 96→48 concat idea is dead.** The attn AR (o_proj/ssm_out) and the MoE AR are strictly
  serial through the HC `combine_and_mix`: the MoE's input is the HC-mixed *attn output*, so
  both payloads cannot be in flight at once. The upper bound of the idea, had it been legal:
  48×10 KB = 1.81 ms @c1 (saves 1.72 ms) and 48×80 KB = 3.86 ms @c8 (saves 3.7 ms) — and it is
  not implementable. `NCCL_ALGO=Tree` is neutral at 5 KB and worse at ≥10 KB; `Simple` is
  137 µs @5 KB — dead ends.
* **What is left:** (a) **multi-stream overlap** — run the MoE AR on a second stream while the
  next layer's HC/attention prep runs, captured under FULL graph; upper bound 3.5 ms @c1
  (16 %), untested and graph-capture-risky; (b) a faster 8-rank small-payload transport
  (measured P2P 27–28 GB/s, RCCL 22 GB/s busbw; PyNccl/RCCL/custom paths all ~60–70 µs
  standalone, `notes/23` §8.2) — no demonstrated win exists. **Do not budget AR savings**;
  the 16 % @c1 is a floor of the current collective structure unless (a) works.

### ⑤ MoE-expert prefill repack — **prefill 1668 → ~2100 t/s at 4 k (decode unchanged)**
Measured: pp4096 = 1668 t/s (0.76× llama.cpp's 2190); the dense two-plane repack already gave
**+3.5 %** e2e (`notes/29` §5.2) and is active; the log line says why it is small: it covers
*dense* GEMMs only, while ~74 % of the parameter mass in prefill is the **expert** GEMMs.
* Arithmetic: prefill 4096 in = 2455 ms TTFT. If expert GEMMs are ~70 % of it and get the same
  ~1.4× the dense repack delivered on its shapes: `2455 × (0.30 + 0.70/1.4) = 1964 ms`
  → **2085 t/s (+25 %)** = 0.95× llama.cpp. If the experts get 1.55×: 2000 t/s → parity.
* This is the only lever that touches prefill; it does **not** help decode (zero-offload
  resident experts already read 531–545 GB/s at M=1).

### ⑥ Memory fills — **≤0 by the current evidence on decode; ≤2–3 % prefill; needs one count**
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

### ⑦ Concurrency plateau / prefill admission — **not a hardware lever; it is ① + scheduler**
Two different things are conflated in "100 tok/s at 4 streams vs 45.6 at 1":
* The **4-stream plateau itself is expected and healthy**: c4 = 34.5 ms vs 5.28 ms byte-roof +
  4.63 ms in-graph AR = 9.91 ms. Its gap is ①/②/③, not a separate limit. c4 aggregate is
  already **2.16× llama.cpp**.
* The **cold-prefill cell** numbers (`notes/29` §A.4: M4 wall aggregate 2.855 t/s) are a
  **scheduler admission** artefact — one 131 k prefill at a time — worth ~4× on burst workloads
  with staggered arrivals, zero effect on single-stream TTFT or the ladder. `sched-throughput`
  owns it; the ledger only says: it is not bandwidth and must not be ranked against ①–④.

---

## 8. The honest ceiling

Question: *with weights shared across a batch of 8, what is the maximum aggregate decode
throughput if only HBM bandwidth mattered?*

**Answer: 1105 tok/s aggregate** (per rank: 5.570 GB/step ÷ 769 GB/s = 7.24 ms; 8 tokens /
7.24 ms). That figure already charges the sparse MoE honestly:

| assumption | bytes/step/rank | ms | aggregate tok/s |
|---|---:|---:|---:|
| all dense weights + HC read once, **74 distinct expert routes** (sparse MoE, not "shared"), activations ×8 | 5.570 GB | 7.24 | **1105** |
| + the current 96-AR chain at its in-graph c8 cost (7.57 ms) | 5.570 GB | 14.81 | **540** |
| + read-once dense only via multivec, HC still ×2, + AR | 7.094 GB | 16.79 | 476 |
| weights *fully* shared incl. experts (not physical for top-10) | 3.159 GB | 4.11 | 1948 |
| batch 1 equivalent (the "≈ theoretical" stream rate) | 2.766 GB | 3.60 | 278 |

So the project's "接近理论上限" target should be stated as: **≈1.1 ktok/s aggregate at batch 8 is
the physical wall; ≈540 tok/s is the wall given the current 96-AR chain; 134 tok/s is where we
are.** The 4.0× between 540 and 134 is ①+②+③ (bytes and kernel efficiency) plus the ~13 % AR
share that ④ cannot remove. Note that even a perfect engine cannot reach the 1948 figure,
because top-10 routing makes expert reads per-token; any plan quoting 1948 as "the ceiling"
would be wrong.

For reference, the same ledger at **batch 1** says 278 tok/s HBM-only, **140 tok/s** with the
in-graph AR chain (3.60 + 3.53 = 7.13 ms), **45.6 tok/s** measured — a 3.1× gap that ②③ close
to a ~61–65 tok/s single-stream target (1.3–1.4× llama.cpp), with a possible ~67–75 tok/s if a
graph-mode AR/attention overlap works. At **batch 4** the same arithmetic gives 4.06 GB →
5.28 ms + 4.63 ms AR = 9.91 ms → **404 tok/s** roof vs 116 measured.

---

## 9. Uncertainty, and what to measure next

| claim | confidence | how it could be wrong | how to settle it (needs the board) |
|---|---|---|---|
| per-rank weight bytes (ledger table) | **high** — GGUF headers + sharding code read directly; 20.15 vs 20.31 GiB boot cross-check | a tensor could be replicated that I assumed sharded (or vice versa) by ≤0.3 GiB | one `VLLM_GFX906_AR_PROBE`-style dump of `named_parameters()` shapes per rank, or the profile-decode trace grids |
| HC is fp16-replicated (1.303 GB) | **high** — `ReplicatedLinear`/`disable_tp=True`, `quant_config=None`, and it is required to make 20.15 GiB add up | HC could be Q8 (then 0.65 GB and the step would be 0.8 ms faster) | one line in the worker log: HC param dtype/shape (or `notes/30` "FP16 HC GEMV" already states fp16) |
| per-component measured ms | **low** — only the eager c4 wedge trace exists, launch-polluted | graph-mode device time per component may differ by ±50 % | **`profile-decode` queued run**: one inspectable trace of the shipped graph step |
| AR = 3.53 ms @c1 / 4.63 @c4 / 7.57 @c8 | **medium-high** — 8-GPU in-graph L1 with the real RCCL TP group (`ar-fuse`, 96-AR chains, err=0) | in-graph *chain* ≠ the real step: interaction with compute kernels / stream dependencies could add or hide latency | `profile-decode` graph trace + `VLLM_GFX906_AR_PROBE=1` per-call host/device; confirm the AR node time in the real step |
| batch-8 re-stream multiplier | **high** — `grid.y = vecs` in `gguf_mmvq_grid_vecs`, verified by L1 2.1–2.7× | HC chunk count or MMQ fallback could add another pass | profile-decode kernel-count table at c8 |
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
* `NCCL_ALGO=Tree` neutral @5 KB / worse ≥10 KB, `Simple` 137 µs @5 KB — dead ends;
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

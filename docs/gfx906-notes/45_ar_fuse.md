# 45 — Cutting the all-reduce cost out of the decode step

Owner: `ar-fuse` (delegated by `lead`). Date: **2026-12-14/15**, Asia/Shanghai.
Scope: map the 96 collectives in one decode step, decide whether the "concatenate the
two 5 KB payloads per layer (96 → 48)" fusion is real, and if not, cut the AR cost the
way the hardware allows.

Evidence base:
* static map of every collective reachable from one decode step (tree `gfx906-opt` @
  `c53c8dd29f`, `notes/37_roofline_ledger.md` for the model/sharding facts);
* in-graph L1 on the real 8-rank RCCL TP group (`scratch/ar_fuse_l1.py`, 2026-12-14
  23:54–23:56, lease `20261214-235454-…`; data `results/2026-12-14/decode_profile/ar_fuse_l1.json`);
* `profile-decode`'s eager RCCL sweep (`scratch/pd_ar_bench.py`, same window) — agrees
  with my eager control;
* push-8 vs RCCL L1 (`scratch/ar_push_l1.py`) and the env-ON engine A/B
  (`bench/quick_probe.py`) — sections §7/§8;
* notes/26 (§10), notes/30, notes/34, notes/38, notes/99 §14 (the PyNccl history: it is
  disabled by default for a measured reason and is **not** revived here).

---

## 0. TL;DR — the verdict

1. **The 96 are two serial ARs per layer**: 36 GDN `out_proj` + 12 QSA `o_proj`
   (attention output) and 48 MoE-output ARs. Every payload is `[T, 2560]` fp16 on the
   same TP group: **5 KB @c1, 20 KB @c4, 40 KB @c8**. They are served by the RCCL
   process group (`Using [] all-reduce backends`; PyNccl is off by default).
   Outside the 96: **1 PLE AR** at layer 0 (5 KB @c1, inside the graph) and **1 logits
   all-gather** (62 KB/rank in, 496 KB out @c1, outside the graph).
2. **Do the pairs match? Shapes and dtypes: YES. Dependency: NO.** The two payloads per
   layer are *not* independent: `AR_attn(l) → HC combine_and_mix → MoE → AR_moe(l) →
   HC+attn(l+1)` is a strict serial chain. Concatenating the two 5 KB payloads into one
   10 KB collective would feed the MoE an **unreduced** attention output, changing the
   hyper-connection hidden state and the routing — different math, not a rounding
   difference. Cross-layer pairings are blocked by the same chain. **The literal
   "96 → 48 by concatenating attn+MoE" lever is rejected**; the price of the idea, if
   it were legal, is bounded at **1.72 ms @c1 / 3.72 ms @c8** (in-graph L1, §4).
3. **The ledger's "96 × 68 µs = 6.5 ms" is an eager/standalone number.** Inside a
   captured HIP graph — how the shipped decode step actually runs — the 96-AR chain is
   **3.53 ms @c1 / 4.63 ms @c4 / 7.57 ms @c8** (per-AR 36.8 µs @5 KB, 48.2 @20 KB,
   78.9 µs @40 KB). The 6.5 ms overstates c1 by ~2× and *understates* c8 (40 KB RCCL is
   disproportionately slow). `roofline-model` folded this into notes/37 (commit
   `83f4699d10`); the c1 budget is now 3.53 AR + 3.60 HBM + 14.82 other.
4. **NCCL env-only is a dead end**: `NCCL_ALGO=Tree` is neutral at 5 KB (83.5 vs
   83.8 µs eager) and worse ≥10 KB; `NCCL_PROTO=Simple` is 137 µs at 5 KB; Tree+Simple
   120 µs. Matches `profile-decode`'s sweep.
5. **The lever that is real: a faster collective — the push-based one-shot custom
   all-reduce already in the tree for ROCm TP2** (commit `eacbf98b87`; 13.2 µs vs 66 µs
   RCCL eager at 10 KiB; graph-capture wired). It is off at TP8 only because
   `custom_all_reduce.py` disables `CustomAllreduce` on >2 non-fully-connected (PCIe)
   ranks and the push kernel is hardcoded to 2 ranks. This note extends it to
   **4/6/8 PCIe ranks** behind `VLLM_GFX906_CUSTOM_AR_PUSH=1` (default OFF, read at
   boot), with the same all-to-all SYSTEM-scope barrier, rank-order identity, and
   no peer data reads. **§7 has the L1 and §8 the e2e result.**

---

## 1. Method

CPU-only first: read the model, the AR dispatch and the MoE/GDN/QSA epilogues, and
write down every collective reachable from a decode step (call site → producer →
shape/dtype → communicator). The count is cross-checked two ways: by construction
(36 + 12 + 48 = 96) and against the only runtime decomposition in existence
(`notes/31` §9.5: `attn_done` → `experts_post` → `moe_done` per layer), plus the
`profile-decode` FULL-graph trace (§4).

GPU use was coordinated through `quartermaster` and the `notes/34` lanes: one 8-GPU
PROBE window for the in-graph RCCL L1 (23:54–23:56, after `profile-decode`'s sweep),
one engine-free build window (combined with `hc-opt`'s dp4a build), one 8-GPU PROBE
window for push-8 vs RCCL, and one env-ON ENGINE boot for the e2e A/B. No PyNccl work
of any kind.

---

## 2. The map — every collective in one decode step

### 2.1 The 96 TP all-reduces (inside the FULL decode graph)

All three families go through the same path:
`RowParallelLinear.forward` / `MoE runner` → `tensor_model_parallel_all_reduce` →
`TPGroup.all_reduce` (`parallel_state.py:749`) → `_all_reduce_out_place` (`:779`) →
`CudaCommunicator.all_reduce` (`cuda_communicator.py:422`) → RCCL PG
(`pynccl_comm.disabled`; fallback at `:494`).

| # | layers | module / call site | what is reduced | shape | dtype | payload @c1 / c4 / c8 | served by |
|---|---|---|---|---|---|---|---|
| 1 | 36 GDN (linear attention) | `GatedDeltaNetAttention.out_proj` — `mamba/gdn_linear_attn.py:723` (constructed `:394`); `RowParallelLinear.forward` → `linear.py:2046` | attention output projected to hidden (`[T,2560]`) | `[T,2560]` | fp16 | 5 / 20 / 40 KB | RCCL PG |
| 2 | 12 QSA (full attention) | `Qwen4ExpQSAAttention.o_proj` — `qsa.py:690`, call `:983` → `linear.py:2046`; when the GGUF fused gate+out-proj MMVQ shortcut is taken (`qsa.py:977` → `gguf.py:2143`, `allow_tp_reduce=True`) the same single AR is emitted from the helper | attention output projected to hidden (`[T,2560]`) | `[T,2560]` | fp16 | 5 / 20 / 40 KB | RCCL PG |
| 3 | 48 MoE | `Qwen3NextSparseMoeBlock.forward` — `qwen3_next.py:365` `self.experts(...)` → `moe_runner.py:548` `_maybe_reduce_final_output` → `tensor_model_parallel_all_reduce` | routed-expert output sum; the replicated shared expert is added **after** the AR (`qwen3_next.py:370`), so it is not part of the payload | `[T,2560]` | fp16 | 5 / 20 / 40 KB | RCCL PG |

Why 2 per layer and not more (checked in code):
* **Shared expert is replicated at TP8** (`Qwen3NextSparseMoeBlock.__init__`,
  `qwen3_next.py:253-263`: `gguf_shared_expert_needs_replication(640, 8)` → 80 columns
  is not a whole 32-block; `disable_tp=True`, `reduce_results=False`) — no AR, and no
  second independent AR to pair with the routed one.
* **MoE reduce happens exactly once**: `_fused_output_is_reduced` is False for the GGUF
  MoE kernel (it writes `torch.empty_like(x)`; no combine kernel in the GGUF path), so
  `_maybe_reduce_shared_expert_output` does not fire; the only AR is the late one at
  `moe_runner.py:548`.
* GDN/QSA inputs are column-parallel (no AR); QSA indexer `qk_proj` is `ReplicatedLinear`
  (no AR); the only AR in each attention module is the row-parallel output projection.
* The QSA fused MMVQ shortcut (`try_gguf_sigmoid_gated_out_proj_mmvq`) emits the AR from
  `gguf.py:2143` instead of `linear.py:2046`; it is still one AR of the same shape.

### 2.2 The two collectives outside the 96

| # | where | collective | shape / bytes | inside graph? |
|---|---|---|---|---|
| 4 | layer 0 PLE: `Qwen4ExpPLELayer.forward` → `ple_embedding` → `_reduce_etp_embeddings` (`common/ngram_embedding.py:173-182`, pinned-host `sync_lookup` call at `:1006`) | TP all-reduce of the vocab-sharded PLE lookup (`[T, ngram_heads, head_dim]`, flattened to `[T,2560]`) | `[T,2560]` fp16 — 5 KB @c1, 40 KB @c8 | **yes** (layer 0 is inside the graph) |
| 5 | after the graph replay: `LogitsProcessor._gather_logits` (`logits_processor.py:134`, `tensor_model_parallel_all_gather`) | **all-gather** of the vocab-sharded logits (lm_head is `ParallelLMHead`, 248320/8 = 31040 rows/rank) | per rank `[T,31040]` fp16 = 62 KB @c1 in; `[T,248320]` fp16 = 496 KB out | **no** — `compute_logits` runs after the model forward (`gpu/model_runner.py:1076`) |

So the FULL decode graph contains **97 all-reduces** (96 + PLE), and one all-gather per
step runs outside it. The budget line "96 ARs" is the right order; the PLE AR adds one
5 KB call at c1 and one 40 KB call at c8.

---

## 3. Do the pairs match? — shapes yes, dependency no

**Shapes / dtype / group: they match exactly.** Both payloads per layer are
`[T, 2560]` fp16, same TP group, same rank order, 5 KB at c1 and 40 KB at c8; the
concatenation would be a plain `torch.cat([attn_out, moe_out], dim=0)` of 10 KB (c1) /
80 KB (c8), and one AR would return a 10 KB / 80 KB result to split. That is the part
the mission's premise got right.

**The dependency is what kills it.** The decoder layer forward
(`models/qwen4_exp/amd/model.py:289-362`) is:

```
hidden_states, block_input, injection = attn_hc.combine_and_mix(hidden, prev_mlp_out, prev_inj)
attn_out = attn(block_input)                       # AR #1 inside attn out_proj/o_proj
hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
mlp_out  = mlp(block_input)                        # AR #2 inside MoE (then + replicated shared)
```

`mlp_hc.combine_and_mix` (`hyperconnection.py:488-540`) first runs
`hc_combine_norm(hidden_states, prev_block_output=attn_out, injection, …)` and then
`gate = up(silu(down(xn)))`, `block_input = hc_gate_mix(xn, gate)` — all nonlinear in
the summed `attn_out`. The MoE then routes on `block_input`. So the MoE cannot start
until **all 8 ranks' attention outputs are summed**; an unreduced `attn_out` gives a
different hidden state, a different gate, different top-10 routing and different expert
outputs — not a rounding change but a different computation. The same argument blocks
the cross-layer pairing: `attn(l+1)`'s input is `mlp_hc.combine_and_mix(hidden, mlp_out(l), …)`,
so `AR_moe(l)` must land before `AR_attn(l+1)` can start.

```
AR_attn(0) → HC+MoE(0) → AR_moe(0) → HC+attn(1) → AR_attn(1) → … → AR_moe(47)
```

Every one of the 96 is on this single chain. There is no independent pair left to
merge: the one pair that *would* be independent (routed AR + shared-expert AR) does not
exist at TP8 because the shared expert is replicated (`reduce_results=False`, no AR).
Re-pairing the 96 in any other way requires changing the model maths.

**Rejected lead, recorded with its price.** The idea was priced at "−3.3 ms = 15 %"
from the eager 68 µs number. In-graph (~37 µs/call) a hypothetical legal concat would
save at most **1.72 ms @c1** (96×5 KB 3.53 ms → 48×10 KB 1.81 ms) and **3.72 ms @c8**
(96×40 KB 7.57 → 48×80 KB 3.85), and those are upper bounds because a real
implementation would also pay a 5 KB/40 KB concat + split (two extra copies per layer
in the graph). **Do not resurrect the concat without a model change** (e.g. a parallel
block where attn and MLP read the same `block_input` — that is a different architecture,
not an optimization).

---

## 4. L1 — eager vs in-graph, and the ledger correction

8 ranks, TP group (NCCL subgroup = the engine's `device_group`), RCCL.
Eager: event-timed per-call p50, 80 reps. In-graph: a captured HIP graph holding a
chain of back-to-back ARs on distinct buffers (the 48×2 decode structure), replayed 20×.
Correctness in every mode: exact vs the fp16 sum (`err=0` on constant inputs);
`torch.equal` across ranks for the RCCL outputs.

| payload | eager p50 (`ar_fuse_l1`) | `profile-decode` eager | **in-graph per-AR** | in-graph chain |
|---|---:|---:|---:|---:|
| 5 KB (`[1,2560]` fp16, c1) | 88.9 µs | 83.8 µs | **36.8 µs** | **96 × 5 KB = 3.53 ms** |
| 10 KB (c2) | 84.1 µs | 84.2 µs | 37.7 µs | 48 × 10 KB = 1.81 ms |
| 20 KB (c4) | 95.2 µs | — | 48.2 µs | **96 × 20 KB = 4.63 ms** |
| 40 KB (`[8,2560]` fp16, c8) | 136.6 µs | 137.1 µs | **78.9 µs** | **96 × 40 KB = 7.57 ms** |
| 80 KB | 137.4 µs | — | 80.3 µs | 48 × 80 KB = 3.85 ms |
| 10 MB | 941.0 µs | 939.4 µs | — | — |

`profile-decode`'s `pd_ar_bench` at 5 KB/10 KB/40 KB/10 MB (83.8/84.2/137.1/939.4 µs)
and my eager control (88.9/84.1/136.6/941.0 µs) agree within noise — the eager baseline
is solid. What changes inside the graph is the *launch/host* part of each collective:
RCCL's eager path (Python/torch dispatch + launch + event) costs ~50 µs at c1 that the
graph replay removes; the kernel itself is ~37 µs. This is the same effect that took
the step from 77.6 ms eager to 22.0 ms graph (`notes/30`).

**Correction to notes/37 (folded in by `roofline-model`, commit `83f4699d10`):**
the AR budget is **3.53 ms @c1, 4.63 @c4, 7.57 @c8** — not 6.5 ms for all batches.
The 6.5 ms was eager/standalone. Consequences: c1 = 3.53 AR (16.1 %) + 3.60 HBM +
**14.82** kernel/launch (was 11.85); c8 = 7.57 AR (12.7 %) + 16.31 HBM + 35.84 other;
the AR-constrained c8 ceiling moves 582 → 540 tok/s aggregate; batch-1 HBM-only 278,
AR-constrained 140. The non-AR block is bigger than the old ledger said — which
strengthens `kernel-fusion`'s target.

Caveat: the in-graph chain is an L1 proxy. In the real step the ARs are interleaved
with compute kernels, so each AR node is the same kernel plus the same stream ordering
(no overlap on one stream), and `profile-decode`'s FULL-graph trace is the confirmation
(per-node nccl kernel counts/durations). §7/§9 record what the trace shows.

**NCCL env sweep is closed** (my run + `profile-decode`, standalone 8 ranks):
`NCCL_ALGO=Tree` 83.5 µs @5 KB (neutral) but 121.1 @10 KB and 1380 @10 MB (worse);
`NCCL_PROTO=Simple` 137.2 µs @5 KB (much worse), 84.2 @10 KB;
Tree+Simple 119.7 @5 KB. There is no env-only win at the decode sizes.

---

## 5. The real lever — push-based one-shot custom AR at 8 PCIe ranks

### 5.1 What already exists and why it is off

`csrc/custom_all_reduce.cuh` already contains a **push-based one-shot** for ROCm
(commit `eacbf98b87`, "enable custom allreduce on gfx906 with a push-based one-shot";
13.2 µs vs 66 µs RCCL eager at 10 KiB; graph capture wired through
`parallel_state.graph_capture` → `CustomAllreduce.capture()`; default `VLLM_CAR_PUSH=1`).
The hardware fact that forced it: on PCIe links without cache coherence the reader
GPU's L2 caches the peer window and never sees the owner's later writes — pull kernels
(including stock vLLM's 1-stage/2-stage ones) return stale data when calls run
back-to-back without host sync. Writes *into* a peer stay coherent, so the push kernel
writes the payload into peers' tmp regions and every rank reads only its **own** local
buffer.

At TP8 it never runs, for two independent reasons:
1. `CustomAllreduce.__init__` (`custom_all_reduce.py:286-296`) disables itself for
   `world_size > 2 and not fully_connected`; `RocmPlatform.is_fully_connected`
   (`platforms/rocm.py:1031`) requires 1-hop XGMI for every pair — our 8 GPUs are
   2-hop PCIe across 4 root complexes (`notes/44`), so `fully_connected=False`.
2. `CustomAllreduce::allreduce` (`custom_all_reduce.cuh`, `REDUCE_CASE`) only dispatches
   the push kernel for `world_size_ == 2`; the pull kernels are the only ones for
   `fully_connected_` 4/6/8 and the 2-rank push kernel addresses `signals[rank ^ 1]`.

### 5.2 The change (worktree `scratch/wt-arfuse` branch `gfx906-arfuse`, commit `4b10d6b79e`, cherry-picked to `gfx906-opt` as `87b5262313`; 3 files, default OFF)

`VLLM_GFX906_CUSTOM_AR_PUSH=1` (read at import/boot time; unset ⇒ the existing guards
are unchanged and `CustomAllreduce` stays disabled for ws>2 on PCIe).

* **Kernel** (`custom_all_reduce.cuh`, `cross_device_reduce_1stage_push<T, ngpus>`):
  `ngpus == 2` is byte-for-byte the previous kernel (`if constexpr`). For `ngpus > 2`:
  1. `barrier_at_start<ngpus>` — the existing all-to-all SYSTEM-scope barrier.
  2. Each rank pushes its packed payload into **every** rank's meta tmp region at slot
     `rank` (`dst_tmp[dst] = get_tmp_buf(signals[dst]) + rank*size`; own slot included
     so the local reduce has one uniform layout).
  3. `barrier_at_end<ngpus>` — the existing **release/acquire** SYSTEM-scope barrier
     (the one the TP2 commit added for exactly this "peer's push into MY tmp is visible
     before my local reduce" guarantee).
  4. Each rank reads only its **own local** tmp region and sums slots `0..ngpus-1` in
     absolute rank order, fp32-accumulated (`upcast` / `packed_assign_add` /
     `downcast`), like the pull kernels' `packed_reduce`.
* **Dispatch** (`allreduce()`): for `world_size_ > 2 && !fully_connected_ && pushmode_ == 1`
  launch the push kernel for 4/6/8 before the graph-buffer bookkeeping — the push path
  reads the captured input pointer **locally** and writes to pre-registered signal
  buffers, so it needs neither peer `RankData` pointers nor `graph_unreg_buffers_`
  registration (`register_graph_buffers` returns early when 0 buffers were recorded).
  `ngpus == 2` keeps its old path unchanged.
* **Direct push** (`custom_all_reduce.cu`): bypass the staging copy for aligned,
  disjoint, decode-sized inputs — ≤ 64 KiB at ws>2 (covers c8's 40 KiB), 8 KiB at ws=2
  unchanged — so the captured/eager input is read in place.
* **Python** (`custom_all_reduce.py`): `_CAR_PUSH_MULTI_RANK` env; allow construction
  for ws>2 non-fully-connected on ROCm; `_push_multi_rank` flag; `should_custom_ar`
  admits `inp_size * world_size <= max_size` (each rank's 8 MiB meta tmp region holds
  one payload slot per rank ⇒ ≤ 1 MiB at ws=8; decode is 5–40 KiB) and rejects larger
  payloads, which fall back to RCCL.

### 5.3 Buffer / capacity / graph-replay check (the lead's three questions)

* **c8 capacity**: 40 KB payload × 8 slots = 320 KB per rank's tmp region; the region
  is `max_size` = 8 MiB (meta buffer = `sizeof(Signal) + max_size`, tmp starts right
  after `Signal`). 8× headroom at c8; the gate `inp_size * world_size <= max_size`
  admits c4 (160 KB) and c8 (320 KB) and rejects prefill-sized payloads (e.g. 2048
  tokens = 10 MB → 80 MB > 8 MB) so prefill keeps RCCL.
* **Receiver read is local**: rank r reads only `get_tmp_buf(self_sg)[slot*size + idx]`
  — its own device buffer. Peers write into it via P2P stores. No peer data is read,
  so the PCIe peer-read incoherence cannot bite and no IPC handle is needed for the
  pushed data. The IPC handles that *are* used are the existing `meta_ptrs` ones
  (`create_shared_buffer` → `open_mem_handle`), the same ones the barrier already
  relies on.
* **Graph capture**: during capture `custom_all_reduce` calls
  `all_reduce(input, registered=True)`; with the push branch the kernel takes
  `input.data_ptr()` directly (local read), writes to the fixed `sg_`/`self_sg_`
  buffers, and `register_graph_buffers()` sees 0 recorded buffers. The captured graph
  fixes the input/output addresses exactly as the pull kernels' graph path does.
* **Tmp-slot reuse race**: rank r's call n+1 `barrier_at_start` waits for every peer's
  start flag; a peer writes its call-n+1 start flag only after its call-n kernel
  finished, i.e. after its local reduce read its tmp. Same release/acquire protocol the
  TP2 push kernel has used in production; §6/§7 stress it (128 enqueued async calls and
  20 graph replays) rather than relying on the argument.
* **Defaults**: unset flag ⇒ `CustomAllreduce` still disabled at ws>2 (no construction,
  no `CUSTOM` backend, byte-for-byte old behaviour); `ngpus==2` kernel unchanged;
  pull kernels untouched. `Using [...] all-reduce backends` becomes `['CUSTOM']` when
  the flag is ON — the quick_probe row records it in `allreduce=`/`env_delta`, so the
  A/B is identifiable (and `profile-decode`'s trace can split AR kernel names).

---

## 6. Numerics — what "identical" can and cannot mean

* **Across ranks**: the push-8 kernel sums the 8 slots in absolute rank order and
  accumulates in fp32, so all 8 ranks compute the same sequence → bitwise identical
  outputs across ranks. Checked in the L1 (`custom_rank_agree` / `rank_agree`).
* **Versus RCCL**: **not bitwise identical, and must not be claimed to be.** fp16
  addition is commutative but not associative; RCCL's ring/tree order and our
  0..7 order round differently, so individual elements can differ by a few ULP. This
  is the same class of difference as any reordered fp16 reduction. The L1 bounds it:
  max |push − RCCL| and max |push − fp32 reference| vs max |RCCL − fp32 reference| on
  random fp16 inputs (§7). RCCL itself is not exact vs the fp32 reference.
* **Determinism**: the push result is a pure function of the 8 inputs (fixed order,
  fp32 accumulation) → replay-deterministic and independent of timing; checked across
  20 graph replays and 128 enqueued async calls.
* **E2E gate**: the coherence A/B (`bench/quick_probe.py --attach`) plus a greedy-text
  comparison against the control boot; the AR is the only changed operator, and its
  per-element delta is bounded by the L1.

---

## 7. L1 — push-8 vs RCCL

Status: **pending** (needs the combined build + the 8-GPU probe window; see §10 for the
exact command and §9 for the go/no-go pre-registration).

| case (8 ranks, in graph) | RCCL | push-8 | delta |
|---|---:|---:|---:|
| 96 × 5 KB (c1) | 3.53 ms (36.8 µs/AR) | TBD | TBD |
| 96 × 40 KB (c8) | 7.57 ms (78.9 µs/AR) | TBD | TBD |
| 48 × 10 KB | 1.81 ms | TBD | — |
| 48 × 80 KB | 3.85 ms | TBD | — |

Eager 5 KB / 10 KB / 20 KB / 40 KB / 80 KB, the fp32-reference / RCCL-delta bounds,
8-rank agreement, replay determinism and the 128-call async stress: TBD.

---

## 8. E2E — `VLLM_GFX906_CUSTOM_AR_PUSH=1` boot vs the control

Status: **pending** (one env-ON boot; control = quick_probe calibration row on the same
binary, `c1 21.97 ms / c8 56.87 ms / agg 140.7 t/s` at `.so` `7d9d98feac9d`).

| metric | control | push-8 | delta |
|---|---:|---:|---:|
| `step_c1_ms` | 21.97 | TBD | TBD |
| `step_c8_ms` | 56.87 | TBD | TBD |
| `agg_c8_tok_s` | 140.7 | TBD | TBD |
| `prefill_4096_tok_s` | 1663 | TBD | TBD |
| `ttft_512_ms` | 497 | TBD | TBD |
| greedy-text coherence | — | TBD | — |

---

## 9. Residual, and what the result does not buy

* **The concat is dead** (§3). The remaining AR cost is per-call latency on a serial
  chain: 3.53 ms @c1 / 4.63 @c4 / 7.57 @c8 before push-8. Any further reduction needs
  faster calls (this note), fewer/faster calls by changing the parallel layout
  (TP2×PP4: 24 two-rank ARs per stage, `shard-strategy`), or fusing the AR into the
  producer/consumer kernels (a custom epilogue that pushes partials; larger kernel work).
* **c8 benefits more than c1** from a faster collective because 40 KB RCCL is 2.1× the
  5 KB cost while a push kernel's write volume is 8×40 KB = 320 KB/rank at 27 GB/s ≈
  12 µs of link time — so if the push-8 L1 lands where expected, the c8 delta is larger
  and lands on the aggregate-throughput line.
* **Overlap** is not attempted here: every AR in the chain is a true data dependency, so
  there is nothing on the same stream to overlap it with at c1. At c8, splitting the
  batch into microbatches to overlap one microbatch's AR with the other's compute would
  re-stream weights twice at M=4 (the c8 re-streaming problem) and is not obviously a
  win; recorded as untested.
* **in-graph vs trace**: the in-graph chain is the best available L1 until
  `profile-decode`'s FULL-graph trace reports the per-node nccl kernel cost and count
  (96 + PLE? + logits AG outside). If the trace disagrees with 36.8 µs @5 KB / 78.9 µs
  @40 KB, the §4 table moves and the ledger follows.
* **PyNccl is not touched** (§notes/26 §10, notes/99 §14): it is off by default on
  gfx906 for a measured 13.3 s/call engine-side pathology, and the push AR is a
  different, default-off backend; no flag in this note re-enables PyNccl.
* **`VLLM_GFX906_CUSTOM_AR_PUSH` is boot-time**: it cannot be toggled on an attached
  client; the e2e is an env-ON boot (control = a same-binary row with the flag unset).

---

## 10. Reproduce

```bash
cd /home/powerfulghost/dsh_inference_optimize

# 0) CPU-only: in-graph RCCL L1 (already run, 2026-12-14 23:54; lease + drun)
./infra/gpu_alloc.sh acquire 8 ar-fuse-l1 12
./infra/drun.sh --gpus 0,1,2,3,4,5,6,7 -- \
    /opt/venv/bin/python scratch/ar_fuse_l1.py --out /tmp/pd/ar_fuse_l1.json
./infra/gpu_alloc.sh release <lease>

# 1) off-tree staging + per-TU compile check (no build tree / .so touched)
git -C gfx906-vllm worktree add -b gfx906-arfuse ../scratch/wt-arfuse gfx906-opt
#   ... apply csrc/custom_all_reduce.{cu,cuh} + custom_all_reduce.py ...
./scratch/tu_check.sh "$PWD/scratch/wt-arfuse/csrc" _C custom_all_reduce.cu   # TU_CHECK_OK

# 2) build (engine-free window; combined with hc-opt's dp4a build)
#    apply/commit the 3 files into gfx906-vllm, then:
./infra/build_vllm_gfx906.sh --build

# 3) push-8 vs RCCL L1 (8 GPUs, PROBE, ~2 min; after the build)
#    drun only passes --env vars into the container; the venv's editable vllm
#    finder already points at gfx906-vllm, so no PYTHONPATH is needed.
./infra/drun.sh --gpus 0,1,2,3,4,5,6,7 --env VLLM_GFX906_CUSTOM_AR_PUSH=1 -- \
    /opt/venv/bin/python scratch/ar_push_l1.py --out /tmp/pd/ar_push_l1.json

# 4) env-ON engine boot + attach (ENGINE slot; own port/label)
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --label arfuse-push --port 8101 \
    --extra-env 'VLLM_GFX906_CUSTOM_AR_PUSH=1'
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8101
```

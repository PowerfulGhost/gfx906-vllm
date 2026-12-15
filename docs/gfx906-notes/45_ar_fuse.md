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
* push-8 correctness + failed timing attempt (`scratch/ar_push_l1.py`,
  `scratch/ar_push_quick.py`, `scratch/ar_push_l1b.py`, `/tmp/pd/ar_poison_probe.py`,
  2026-12-15 00:32–00:46) and the env-ON engine boot attempt (`bench/quick_probe.py`,
  label `arfuse-push`, 00:52–01:03; log `logs/ab/server-arfuse-push-8100.log`) —
  sections §7/§8; the boot evidence is compared with `kfusion-gdn` and `pdprof`
  (`logs/ab/server-kfusion-gdn-8100.log`, `logs/ab/pdprof-8100.log`);
* notes/26 (§10), notes/30, notes/34, notes/38, notes/99 §14 (the PyNccl history: it is
  disabled by default for a measured reason and is **not** revived here).

**Status of the lever:** the 96→48 concat is dead (§3); the ledger correction (§4,
trace-adjusted) stands; the push-8 change is built, default-OFF, and its **L1 timing and
e2e were not obtained tonight** (§7/§8: invalid harness; two env-ON boots, neither
reached a forward pass). No AR kernel was launched in-engine; the change must not be
read as validated *or* as refuted — but the e2e is **not viable as-is**: enabling the
flag slows the host weight-load phase ~6× even on a warm page cache (§8), and that
interaction is unexplained. On the **final config** (`tp8final`, `.so ff25938d2c7d`,
`profile-decode`'s coherent re-take, notes/35 §11) the AR line was re-measured on the
same 99 nodes: **5.93 ms @c1 (31.1 % of busy) / 11.22 ms @c8 (21.6 %)** — the AR cost
barely moved while the kernel block fell; AR is now the largest family at c1 and
second at c8. **c4 is not re-taken**: the build#2 batch-8 corruption touched rows 5–8
only, so the B4 (4-row) trace was coherent; the c4 AR line stays **7.23 ms** — final
AR line = **5.93 / 7.23 / 11.22 ms @c1/c4/c8**. The push-8 e2e was never tested on that binary (the load regression was
seen on the two-flag build `b4fe2226cb37`). **§11 (round 7) diagnoses the
host-load slowdown from CPU-only evidence and lands a Python-only lazy push init
(`e6369740d8`). The `tp8k7ar` boot **validated the load half** (PLE 31–32 s vs
178–185 s eager; all 8 loads 164.8–165.3 s cold; init after the loads) but hung after
the deferred init (§11.7). Round 8 (`9979984559`: lockstep `force_ready()` after
`load_model()`, `broadcast_object_list` IPC exchange, per-rank markers) **fixed the
init** (8/8 lockstep lines, 48/48 markers, §11.9) but the engine still hung after init.
Round 8b (`31fc68e03c`: push only ≤128 KiB + first-AR markers) showed the **push kernel
never ran** (all 21 MB profile ARs → RCCL; 0 `CUSTOM`), the init completed on all 8
ranks, the first four RCCL ARs completed, then the profile forward hung after AR #4
(§11.10) — the **CA IPC setup itself** is implicated, not the kernel. **AR parked for
round 8: NOT MEASURED, not adopted; push-8 stays built/default-OFF; no faster/slower
claim; round-9 bisect plan in §11.10.**

---

## 0. TL;DR — the verdict

1. **The 96 are two serial ARs per layer**: 36 GDN `out_proj` + 12 QSA `o_proj`
   (attention output) and 48 MoE-output ARs. Every payload is `[T, 2560]` fp16 on the
   same TP group: **5 KB @c1, 20 KB @c4, 40 KB @c8**. They are served by the RCCL
   process group (`Using [] all-reduce backends`; PyNccl is off by default).
   Outside the 96: **1 embedding AR** at the start of the forward (vocab-sharded
   `token_embd`, 5 KB @c1, trace idx 0), **1 PLE AR** at layer 1 (5 KB @c1; the PLE is
   `model.layers.1.ple` — the ledger's "layer 0" is 1-based), and **1 logits all-gather**
   at the end (last collective of the step, trace idx 98: 62 KB/rank in / 496 KB out
   @c1). That is **98 all-reduces + 1 all-gather = 99 nccl nodes/step**, exactly what
   `profile-decode`'s FULL-graph trace counts.
2. **Do the pairs match? Shapes and dtypes: YES. Dependency: NO.** The two payloads per
   layer are *not* independent: `AR_attn(l) → HC combine_and_mix → MoE → AR_moe(l) →
   HC+attn(l+1)` is a strict serial chain. Concatenating the two 5 KB payloads into one
   10 KB collective would feed the MoE an **unreduced** attention output, changing the
   hyper-connection hidden state and the routing — different math, not a rounding
   difference. Cross-layer pairings are blocked by the same chain. **The literal
   "96 → 48 by concatenating attn+MoE" lever is rejected**; the price of the idea, if
   it were legal, is bounded at **1.72 ms @c1 / 3.72 ms @c8** (in-graph L1, §4).
3. **The AR budget, in three numbers each.** Eager/standalone: 6.5–8 ms (68–84 µs per
   5 KB call). Back-to-back in one captured graph (**pure-transfer floor**, no compute
   between ARs): **36.8 µs @5 KB, 48.2 @20 KB, 78.9 @40 KB → 3.53 / 4.63 / 7.57 ms**
   (23:55 L1; `roofline-model` folded this into notes/37 as `83f4699d10`). **Real step
   (FULL-graph trace, `profile-decode`, 01:08–01:12): 99 nccl nodes, collective =
   6.07 ms @c1 (26.6 %), 7.23 @c4 (20.3 %), 11.51 @c8 (19.6 %)** — the real step pays
   ~10–19 µs/call of peer-arrival/compute skew on top of the transfer floor, plus an
   inflated first ~25–30 nodes. So the original "6.5 ms" was close at c1 and
   *understated* c8; the chain L1 is the floor. Budget with trace AR and the
   **shipped MULTIVEC dense set at c8** (7.094 GB → 9.22 ms, not the pre-MULTIVEC
   12.545 GB → 16.31 ms): c1 21.43 = 6.07 AR + 3.60 HBM + 2.6 node + **9.17** kernel;
   c4 34.53 = 7.23 + 5.28 + 2.6 + **19.42**; c8 55.58 = 11.51 + 9.22 + 2.8 + **32.05**
   (residual after AR+HBM: 11.76 / 22.02 / **34.85**). AR-constrained ceilings: c1
   **103 tok/s**; c8 **427 tok/s** aggregate on the ideal byte set (386 on the shipped
   MULTIVEC dense set). The collective line splits into transport (2.2 ms @c1 / 5.3
   @c8; what a faster kernel can remove) and peer-arrival/skew (2.5 / 3.9 ms; a
   separate lever — stream ordering / replay alignment — not transport). **Final
   config re-take** (04:18–04:23, `tp8prof`, `.so ff25938d2c7d`, notes/35 §11):
   unprofiled step 17.99 / 50.47 (matrix c8 52.195); **AR = 5.93 / 11.22 ms on the same
   99 nodes**; final kernel block 5.95 / 26.24 ms → **AR is 31.1 % of busy at c1 and
   21.6 % at c8** (≈33 % / 22 % of the unprofiled step) — the AR cost barely moved
   (6.07→5.93, 11.51→11.22); the share rose because everything else got faster.
   AR-constrained c8 ceilings re-based on 11.22: **433** ideal / **391** shipped dense /
   ~355–363 dense-floor (was 427 / 386 / ~350–360; +1.5 %, notes/37 rev 5.16).
   **c4 does not change: 7.23 ms** (the batch-8 corruption touched rows 5–8 only, so
   the B4 4-row trace was coherent on build#2; no c4 re-take) → final AR line
   **5.93 / 7.23 / 11.22 ms @c1/c4/c8**.
4. **NCCL env-only is a dead end**: `NCCL_ALGO=Tree` is neutral at 5 KB (83.5 vs
   83.8 µs eager) and worse ≥10 KB; `NCCL_PROTO=Simple` is 137 µs at 5 KB; Tree+Simple
   120 µs. Matches `profile-decode`'s sweep.
5. **The lever that is real is a faster collective, not fewer collectives**: the
   push-based one-shot custom all-reduce already in the tree for ROCm TP2 (commit
   `eacbf98b87`; 13.2 µs vs 66 µs RCCL eager at 10 KiB; graph-capture wired). It was
   off at TP8 only because `custom_all_reduce.py` disables `CustomAllreduce` on >2
   non-fully-connected (PCIe) ranks and the push kernel is hardcoded to 2 ranks. This
   note extends it to **4/6/8 PCIe ranks** behind `VLLM_GFX906_CUSTOM_AR_PUSH=1`
   (default OFF, read at boot; commit `87b5262313`; present in the final `.so`
   `ff25938d2c7d` as well as the two-flag build `b4fe2226cb37`): same all-to-all
   SYSTEM-scope barrier, every rank pushes into every
   rank's tmp slot, rank-order fp32-accumulate + one fp16 rounding, no peer data reads,
   no graph-buffer IPC. **§5 is the design; §6 the numeric bound.**
6. **Outcome of the measurement attempts: neither the push-8 per-call timing nor the
   e2e was obtained; the change stays default-OFF and the e2e is not viable as-is.**
   * **L1 timing is INVALID** (§7): in a standalone spawned process `import vllm…`
     degrades the RCCL group 10–10,000× (5 KB AR: 87.5 µs before → 1.48 s after;
     push-8 242–247 ms), independent of the flag and of import order. The 23:55 RCCL
     L1 (§4) did not import vllm and is valid. **Correctness** from the poisoned runs
     is valid and good: push-8 is bit-identical to the deterministic rank-order
     fp32-accumulate reference (`torch.equal`), all 8 ranks are bit-identical, and it
     differs from RCCL by ≤1 fp16 ULP (1322/2560 elems @5 KB; `max|push−ref|` 3.39e-3,
     `max|push−RCCL|` 7.81e-3).
   * **E2E is NOT MEASURED** (§8): two env-ON boots, neither reached a forward pass —
     **no AR kernel ran in-engine; this is not evidence about the AR kernel itself.**
     The first (00:53–01:03) was aborted in a cold-cache load. The second (02:16–02:21)
     ran on a **verified warm page cache** (`Cached` 196–197 GB throughout; prewarm
     131 s immediately before) and still did not load: the first load phase took
     178–185 s vs **30–31 s** in the three warm flag-OFF boots in the same window
     (`kfusion-gdn`, `pdprof`, and `hc-mmq` on the same HEAD/split grid, whose full
     load took 54–78 s); at the 5-min health cut 1812/6224 warnings, 0/8
     `Model loading took`, no capture, no KV. **The earlier "cold cache, not the AR
     flag" attribution is retracted**: cold cache and the flag both slow the load, and
     the flag's slowdown persists on a warm cache. The mechanism is unidentified
     (the only in-engine delta before load is `CustomAllreduce.__init__`: 8/16 MB
     buffers + 8 IPC opens, no threads, no kernels); the e2e needs that interaction
     diagnosed before another boot is worth a slot. No retry tonight; AR is the lowest
     priority lever (notes/37 §7).

---

## 1. Method

CPU-only first: read the model, the AR dispatch and the MoE/GDN/QSA epilogues, and
write down every collective reachable from a decode step (call site → producer →
shape/dtype → communicator). The count is cross-checked two ways: by construction
(36 + 12 + 48 = 96) and against the only runtime decomposition in existence
(`notes/31` §9.5: `attn_done` → `experts_post` → `moe_done` per layer), plus the
`profile-decode` FULL-graph trace (§4), whose **99-node census** (96 layer ARs +
embedding AR + PLE AR + logits AG) corrected an earlier 97-node draft of this map.

GPU use was coordinated through `quartermaster` and the `notes/34` lanes: one 8-GPU
PROBE window for the in-graph RCCL L1 (23:54–23:56, after `profile-decode`'s sweep —
**valid**, §4), one engine-free build window (combined with `hc-opt`'s dp4a build and
`kernel-fusion`'s GDN grouped kernels), two 8-GPU PROBE attempts at the push-8 L1
(00:32–00:46 — **invalid harness**, §7), and two env-ON ENGINE boot attempts
(00:53–01:03 aborted in a cold-cache load; 02:16–02:21 aborted on a **warm** cache
because the flag itself slows the host weight load — both **NOT MEASURED**, §8). No
PyNccl work of any kind.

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

### 2.2 The three collectives outside the 96 — 98 ARs + 1 AG = 99 nccl nodes/step

The first version of this map had 97 (96 + PLE) and missed the embedding AR.
`profile-decode`'s trace node census (`/tmp/pd/adjust_B{1,4,8}.txt`) corrected the
count to **99 = 96 layer ARs + 1 embedding AR + 1 PLE AR + 1 logits all-gather**, and
placed PLE at **layer 1**, not layer 0 (`model.layers.1.ple` in the boot log; the
ledger's "layer 0 only" is the 1-based layer number, off by one for a 0-based index).
That census is how the static map below was verified.

| # | where | collective | shape / bytes | position in step |
|---|---|---|---|---|
| 4 | token embedding, before layer 0: `VocabParallelEmbedding.forward` (`vocab_parallel_embedding.py:596` `tensor_model_parallel_all_reduce`; `token_embd` is vocab-sharded across TP, each token's row is owned by one rank) | TP all-reduce of the partial embedding rows → full `[T,2560]` | `[T,2560]` fp16 — 5 KB @c1, 40 KB @c8 | **first collective of the step** (trace idx 0; the node that absorbs the 13–18 ms graph-launch skew) |
| 5 | layer 1 PLE: `Qwen4ExpPLELayer.forward` → `ple_embedding` → `_reduce_etp_embeddings` (`common/ngram_embedding.py:173-182`, pinned-host `sync_lookup` call at `:1006`) | TP all-reduce of the vocab-sharded PLE lookup (`[T, ngram_heads, head_dim]`, flattened to `[T,2560]`) | `[T,2560]` fp16 — 5 KB @c1, 40 KB @c8 | inside the layer-1 block (trace: one of nodes 1–96; untagged) |
| 6 | `LogitsProcessor._gather_logits` (`logits_processor.py:134`, `tensor_model_parallel_all_gather`; after the model forward, `gpu/model_runner.py:1076`) | **all-gather** of the vocab-sharded logits (lm_head `ParallelLMHead`, 248320/8 = 31040 rows/rank; only the last token per request) | per rank `[T,31040]` fp16 = 62 KB @c1 / 496 KB @c8 in; out `[T,248320]` = 496 KB / 3.97 MB | **last collective of the step** (trace idx 98, grid `[2,1,1]`; medians 87.2 / 159.2 / 277.8 µs @c1/c4/c8) |

So one decode step has **98 all-reduces** (96 layer + embedding + PLE) and **one
all-gather**; the trace counts 99 nccl nodes, of which the last is the all-gather.
The embedding AR and PLE AR are each 5 KB @c1 / 40 KB @c8 — the same payload as the
layer ARs — so "96 ARs" is the right order, but the step actually spends on 98 ARs.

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

**Correction to notes/37 — in two steps.** First (my 23:55 chain L1, folded by
`roofline-model` as `83f4699d10`): the eager 6.5 ms is not the in-graph cost; the
back-to-back chain is **3.53 ms @c1, 4.63 @c4, 7.57 @c8**. Then `profile-decode`'s
FULL-graph trace (`/tmp/pd/adjust_B{1,4,8}.txt` + `.json`, 01:08–01:12; pdprof boot,
two-flag base, flag OFF) showed what the **real step** spends: **99 nccl nodes/step;
collective = 6.07 ms @c1 (26.6 % of busy_adj 22.83 ms), 7.23 ms @c4 (20.3 %),
11.51 ms @c8 (19.6 %)** — skew-corrected (the first node's 17–19 ms graph-launch skew
is removed; `scratch/pd_adjust.py`). `profile-decode`'s per-index medians across
steady steps: **steady nodes idx 31–97 (67 nodes): 46.2 / 56.8 / 97.2 µs @c1/c4/c8**
(mean 49.8 / 57.4 / 97.5); **early nodes idx 1–30 (30 nodes): 75.0 / 90.9 / 125.2 µs
median** (mean 81.5 / 143.4 / 184.3 — c1 is only ~+29 µs over steady, c4/c8 carry
heavier tails with multi-ms residual skew on nodes 1–2 in some steps); **idx 0 is the
embedding AR carrying the rank-launch skew** (median 13.3 / 17.6 / 13.5 ms; min 72.6 /
85.0 / 3451 µs). Earlier text here said "first ~25–30 nodes 80–160 µs"; that was
single-step outliers — the medians above are `profile-decode`'s.

So the two measurements answer different questions:
* **chain L1 = pure-transfer floor**: no compute between ARs, so no peer-arrival wait;
  36.8 / 48.2 / 78.9 µs per AR. This is what a faster transfer can save.
* **trace = what the real step pays on rank 0**: transfer + ~10–19 µs/call of
  peer-arrival/compute skew + the early-node inflation. `profile-decode`'s 99 nodes:
  **96 layer ARs + embedding AR (idx 0) + PLE AR (layer 1) + logits all-gather (idx 98,
  grid `[2,1,1]`)**, i.e. 98 ARs + 1 AG (§2.2).
* **Use the trace for the step budget** (profiled busy_adj 22.83 vs unprofiled 21.56 at
  c1 ⇒ a few % of profiler overhead; read 6.07/11.51 as ±5–6 %). With the two-flag
  shipped base and the **shipped MULTIVEC dense set at c8** (7.094 GB → 9.22 ms;
  the pre-MULTIVEC set was 12.545 GB → 16.31 ms):
  c1 21.43 = 6.07 AR + 3.60 HBM + 2.6 node floor + **9.17** kernel;
  c4 34.53 = 7.23 + 5.28 + 2.6 + **19.42**;
  c8 55.58 = 11.51 + 9.22 + 2.8 + **32.05**;
  residual after AR+HBM = **11.76 / 22.02 / 34.85**. (On the pre-MULTIVEC byte set the
  c8 residual would be 27.76; the shipped config is MULTIVEC, so quote 34.85.)
  AR-constrained ceilings: c1 1/(3.60+6.07) = **103 tok/s**; c8 8/(7.24+11.51) = **427
  tok/s** aggregate on the ideal byte set (386 on the shipped MULTIVEC dense set). The
  original "6.5 ms for every batch" was close at c1 and understated c8; the chain-based
  540 tok/s @c8 was too optimistic. This matches `roofline-model`'s notes/37 rev 5
  (`b2baee5755` + `3b1abbba68`, 01:20).
* **Lever split — transport vs skew.** The difference between the trace and the floor
  is peer-arrival wait, not transfer: **at c1 6.07 − 3.53 = ~2.5 ms of waiting; at c8
  11.51 − 7.57 = ~3.9 ms** (each includes the 2 extra post-model collectives, ~0.18 ms
  @c1 / ~0.37 ms @c8, so the pure wait is ~2.3 / ~3.6 ms; the early-step inflation is
  part of it). So:
  - **a faster transport can save ~2.2 ms @c1 / ~5.3 ms @c8** (`99 × (36.8 → ~15)` and
    `99 × (78.9 → ~25)`) — the **conservative transfer-only** bound; the arrival wait
    is not removed by a faster kernel;
  - **a one-shot push may also recover part of the early-node premium** (it shortens
    per-hop flag propagation): early nodes are +29 µs × 30 ≈ 0.9 ms @c1 and
    +30–80 µs × 30 ≈ 1–2.4 ms @c8 over steady per `profile-decode`, so the optimistic
    ceiling with early-node recovery is **~3.1 ms @c1 / ~6.5–7.7 ms @c8**; the peer
    *compute/launch* skew itself does not go away;
  - **the arrival wait is a separate lever** (~2.5 ms @c1 / ~3.9 ms @c8): ranks reach
    each AR at different times and the early arriver spins. At decode the early nodes
    (idx 1–30) are inflated after the 13–18 ms launch skew at idx 0; at prefill the
    long tail is the same effect, larger (P4: 99 collectives = 68 at 0.31–2.8 ms,
    median 2.24 ms = the 20 MB ARs at 9.4 GB/s, + 31 at 3.4–34 ms of peer-arrival skew,
    interleaved not late). If the skew dominates, the cheapest fix may be **stream
    ordering / replay alignment** (or removing the graph-launch skew), not transport —
    a future reader should not spend a day on transport alone.
  - A hypothetical concat would save ~48 × 46.6 ≈ 2.2 ms @c1 / 48 × 97.9 ≈ 4.7 ms @c8
    (still dead, §3).

`notes/37` §5/§8 should take the trace AR line (I flagged this to `roofline-model` and
`profile-decode`; the 3.53/4.63/7.57 table above stays as the transfer floor).

**Final-config re-take (notes/35 §11, 04:18–04:23, boot `tp8prof`; `.so ff25938d2c7d`;
final env/flags; 128-token prompts):** on the same 99 nodes the AR line is **5.93 ms
@c1 (31.1 % of busy_adj 19.05 ms) / 11.22 ms @c8 (21.6 % of 51.83 ms)** — the AR cost
barely moved (6.07→5.93, 11.51→11.22) while the kernel block fell 9.17→**5.95** (c1)
and 32.05→**26.24** (c8) through the adopted levers. With unprofiled step 17.99 /
50.47 (matrix c8 52.195; 50.47 is the homogeneous-routing MoE map), the AR share is
**33 % @c1 / 22 % @c8** of the unprofiled step; AR is now the **largest single family
at c1** (collective 5.93 vs norm_elem 3.39, hc 3.17, gemm_dense 2.71) and second at c8
(hc 11.48 > collective 11.22 > gemm_dense 9.24). **c4 is not re-taken: the batch-8
corruption touched rows 5–8 only, so the B4 (4-row) trace was coherent on build#2 and
the c4 AR line stays 7.23 ms** — the final AR line is **5.93 / 7.23 / 11.22 ms
@c1/c4/c8**. The transfer floor (3.53/7.57) and transport-only savings (2.2/5.3) are
unchanged; the
skew component on the final trace is ~2.4 ms @c1 / ~3.65 ms @c8 (5.93−3.53, 11.22−7.57,
minus the 2 extra collectives). **The push-8 e2e was tested only on the two-flag build
`b4fe2226cb37`, never on the final binary** `ff25938d2c7d`; whether the host-load
regression reproduces there is unknown — any future retry must be on the final config
(and on the `tp8final` baseline, not `kfusion-gdn`).

**Ceilings re-based on the final AR line** (notes/37 rev 5.16): c8 AR-constrained
**433 tok/s** on the ideal byte set (`8/(7.24+11.22)`; was 427 on 11.51), **391** on the
shipped MULTIVEC dense set (`8/(9.22+11.22)`; was 386), **~355–363** with the measured
dense floor (was ~350–360); +1.5 %, no conclusion changes, and notes/37's tables keep
the conservative 11.51 figures. c1: 1/(3.60+5.93) = 105 tok/s on the final AR line;
notes/37's tables keep 103 on 6.07.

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

## 7. L1 — push-8 vs RCCL: timing INVALID, correctness valid

**Per-AR timing was not measured**: the standalone harness is invalid once
`import vllm` happens in a worker process. The runs below are evidence, not a result.

### 7.1 What happened (00:32–00:46)

| run | harness | result |
|---|---|---|
| 00:32–00:38 | `scratch/ar_push_l1.py` (eager loop, then in-graph) | eager 5 KB: RCCL **739 ms**, push 245 ms; 10 KB: RCCL 968 ms, push 244 ms; never reached 20 KB; killed at 00:38 |
| 00:40–00:42 | `scratch/ar_push_quick.py` | RCCL 5 KB **before** `import vllm`: **95.9 µs** (normal; matches 23:55's 88.9 µs); after `CustomAllreduce`: **851 ms**; push 5 KB 242 ms, 40 KB 245 ms; the in-graph RCCL arm then sat in its `_refs` all-gathers (96 × ~1.5 s), looking like a one-rank spin at 99 % GPU — that was the poisoned RCCL all-gather, **not** a push-kernel deadlock |
| 00:43 | `/tmp/pd/ar_poison_probe.py` | RCCL 5 KB: pre-import **87.5 µs**; **post-import, before `CustomAllreduce` is constructed: 1.48 s**; post-CA 864 ms; 80 threads |
| 00:44–00:46 | `scratch/ar_push_l1b.py` (`import vllm` at module top, before PG init) | still poisoned: RCCL 1.30 s, push 247 ms |
| CPU-only | `drun --gpus none` | `import vllm…custom_all_reduce` = 1.9 s; 1 thread; **0.00 s CPU over 4 s idle**; no env added → not a busy thread |

The poison is created by the `import vllm` chain in these standalone spawned workers:
any 8-rank collective on the RCCL group becomes 10–10,000× slower, and our push kernel
with it. It is **not** `VLLM_GFX906_CUSTOM_AR_PUSH` (the plain import without the flag
poisons too), not `CustomAllreduce.__init__` (the post-import RCCL measurement precedes
it), and not the push kernel's arithmetic. The engine is not affected: its in-graph
RCCL is 36.8 µs @5 KB (23:55, no vllm import in that harness), and it has booted and
served at ~22 ms with the flag OFF (custom AR active at TP2 in the TP2×PP4 boot). Why
a standalone spawned process is poisoned by importing vllm, and why the engine is not,
is **unresolved**; recorded as open.

### 7.2 Correctness evidence (valid; independent of timing)

From the poisoned runs (random fp16 inputs, 8 ranks; `ref` = fp32 sum of all ranks;
`order_ref` = fp32 accumulate in absolute rank order 0..7 then one fp16 rounding —
exactly the push kernel's arithmetic):

| payload | order-exact vs `order_ref` | 8-rank agreement | max\|push − fp32 ref\| | max\|push − RCCL\| | elems differing (≤1 ULP) | RCCL order-exact |
|---|---:|---:|---:|---:|---:|---:|
| 5 KB (`[1,2560]`, c1) | **True** | **True** | 3.39e-3 | 7.81e-3 | 1322 / 2560 | False |
| 10 KB (c2) | **True** | **True** | 3.88e-3 | 1.17e-2 | 2704 / 5120 | False |
| 40 KB (c8) | not reached (same kernel) | not reached | — | — | — | — |

The push kernel does exactly what it says: rank-order fp32 accumulate, one rounding,
all ranks compute the same bits. RCCL uses a different summation order (ring
rotation), so it is **not** bit-identical to the push result or to `order_ref`; the
max difference is one fp16 ULP at these magnitudes, and both sit the same distance
from the fp32 reference. That is the measured form of the §6 statement.

### 7.3 What a valid L1 needs

* do **not** `import vllm` in the worker: load `_C.abi3.so` directly (or only
  `torch.ops._C_custom_ar.*`), create the two torch process groups, and replicate the
  ~40 lines of `CustomAllreduce` (allocate/IPC-open the 8+16 MB buffers, `init_custom_ar`,
  `register_buffer`, `all_reduce`); or
* take the per-node time from an engine FULL-graph trace (push kernel node vs the
  36.8/78.9 µs RCCL baselines).

Expected scale (to be measured, not claimed): an 8-rank push moves 7 × payload per rank
plus one local read of 8 × payload from uncached tmp memory; at 5 KB that is ~35 KB /
27 GB/s ≈ 1.3 µs of link time and at 40 KB ~280 KB / 27 GB/s ≈ 10 µs, so the cost should
be barrier + launch + local-read latency — the in-tree TP2 push kernel is 13.2 µs at
10 KiB eager, and in-graph RCCL is 36.8 µs @5 KB / 78.9 µs @40 KB. The pre-registered
go/no-go was in-graph c1 per-AR ≤ 25 µs with no rank divergence; **not measured**.

---

## 8. E2E — two env-ON boots: NOT MEASURED; the flag slows the host weight load

**Verdict: e2e NOT MEASURED; the boot is not viable inside the 5-min health budget; AR
stays default-OFF; no retry tonight.** Two env-ON boots were attempted (00:52–01:03,
02:16–02:21). Neither reached a forward pass, so **no AR kernel ever ran in-engine**.
The second boot — on a verified warm page cache — **retracted the earlier
"cold cache, not the AR flag" attribution**: with `VLLM_GFX906_CUSTOM_AR_PUSH=1` the
host weight-load phase runs ~6× slower even when the 175 GiB checkpoint is in page
cache. Cold cache and the flag both slow the load. The mechanism is unidentified.

### 8.1 Retry #2 — warm cache (02:16–02:21), the decisive boot

Setup (verified in the boot witness + log):
* prewarm `cat` of the six shards 02:13:45–02:15:56 (131 s; `Cached` 21.3 → **196.3 GB**);
  `Cached` stayed **196–197 GB** through the load (02:18:32: 197.0; 02:22:46: 196.3) —
  the checkpoint was in page cache, not read from disk;
* tree clean at HEAD **`9cad80af02`** = prefill-attn `qsa.py`+test (default-OFF) →
  hc-opt `319ea3b612` `hyperconnection.py` (default-OFF) → FLA `226718843d` (restored) →
  docs; `git diff a154805d8d..HEAD -- csrc` = **empty**; `_C.abi3.so` `b4fe2226cb37`
  (unchanged); flags = canonical split grid
  `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`, so the req-1 and
  req-8 graphs are the same as `kfusion-gdn`'s (the split grid only adds graphs 3–7);
* env = the two-flag shipped base (`VLLM_GFX906_Q8_MULTIVEC=1;`
  `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`) + `VLLM_GFX906_CUSTOM_AR_PUSH=1`; label
  `arfuse-push`, :8100, TP8; lease `20261215-021606-…-a6c19ab3` (released by QM at cut);
  this was the **two-flag build `b4fe2226cb37`**, not the final `ff25938d2c7d`
  (03:11 rebuild: kernel-fusion grouped-multivec csrc reverted, skinny GEMV changes;
  the AR push csrc is still in the tree and in the final `.so`);
* custom path **engaged at init**: `push-based one-shot on 8 PCIe ranks` 02:17:02 and
  `Using ['CUSTOM'] all-reduce backends … 'tp:0'` 02:17:03 — before load starts at
  02:17:06.

Log timeline (local time; "first/last `Model loading took`" = first/last of the 8
workers; the PLE deferral is the end of the first weight pass):

| boot | flag | cache | load start → PLE deferral (`deferring 6.33 GiB`) | first `Model loading took` | last `Model loading took` |
|---|---|---:|---:|---:|---:|
| `kfusion-gdn` | OFF | partly warm | 00:47:36 → 00:48:07 = **31 s** | 75 s | 164 s |
| `pdprof` | OFF | warm | 01:03:11 → 01:03:41 = **31 s** | 51 s | 130 s |
| `hc-mmq` (same HEAD, same split grid, same window) | OFF | warm | 02:23:18 → 02:23:48 = **30 s** | **54 s** | **78 s** |
| **`arfuse-push`** | **ON** | **warm (`Cached` 196–197 GB)** | **02:17:06 → 02:20:04 = 178 s** (last worker 185 s) | — | — |

At the 5-min health cut (02:21:28): 1812/6224 weight warnings (29 %); the PLE deferral
had completed at 02:20:04–11, but the weight pass after it ran at ~0.2 warnings/s vs
~33/s in `kfusion-gdn`; **0/8** `Model loading took`, no capture, no KV line, no
request; all 8 workers ~200 % CPU (the same as a normal load). Killed by QM; lease
released; `Cached` still 196 GB (no worker had completed, so no checkpoint release —
§8.3).

So the first load phase took **178–185 s with the flag ON vs 30–31 s with it OFF**,
with the checkpoint demonstrably cached — **~6×, not a cold-cache effect**. (QM's cut
note quoted "PLE 74 s vs 31 s"; 74 s was a different anchor — `Loading model from
scratch` → first `deferring 6.33 GiB` is 178 s. Whichever anchor, the first phase is
several× slower and the boot is not loaded at 5 min.) The phase after the deferral was
slow too: +12 warnings in the next 2 min vs ~4,400 in 2 min in the flag-OFF boots.

### 8.2 Boot #1 (00:52–01:03) — cold cache, same profile

Label `arfuse-push` (first attempt 00:52:13 without the GDN flag, killed and relaunched
00:53:41 with both flags; `.so` `b4fe2226cb37`, HEAD `a154805d8d`). Custom engaged
00:54:30–31. No `Model loading took`; PLE phase 173 s; 1,866/6,224 warnings in ~7 min
(4.4/s); `Cached` 127 → 80 GB and `MemFree` 225–310 GB during the load. `kfusion-gdn`
had completed its load at 00:50:20, releasing the checkpoint mappings then (§8.3), so
this boot's first phase read from disk. It looked like a pure cold-cache effect — the
warm-cache retry shows it was not: the same profile appears with the flag ON and the
checkpoint fully cached.

### 8.3 Why the cache drops — and why "prewarm" does not fix the flag

`load_model` calls `release_gguf_checkpoint_mappings()` (`gguf_loader.py:330`) **at the
end of each worker's weight load** — not at shutdown. Each worker `munmap`s the six
shards and `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`s them
(`weight_utils.py:2130-2183`; log: `gfx906: released 6 checkpoint mappings, VmSize
416.7 GB -> 240.7 GB`); the last worker to finish drops the pages, so **the next boot
is cold** unless the previous boot was killed before any worker finished (my aborted
00:53 boot → `pdprof` warm; my aborted 02:16 boot → `hc-mmq` warm) or the shards are
re-warmed. A warm boot's first worker finishes in ~51–75 s and releases; stragglers
still finish (the pages are mapped by them, and the next boot's read is the one that
pays). Confirmed by `Cached`: 196–197 GB during the flag-ON load (no worker finished →
no release), 74.6 GB right after `hc-mmq` finished.

### 8.4 What is and is not known about the slowdown

* **Not** the page cache: `Cached` was 196–197 GB throughout the flag-ON load; the
  flag-OFF control (`hc-mmq`) in the same window, same HEAD, same split grid, same
  warm cache, loaded in 54–78 s.
* **Not** `CustomAllreduce.__init__` time: init logged at 02:17:02–03 and load started
  02:17:06; the slowdown is inside the load. The init itself is two 8/16 MB buffer
  allocations + 8 IPC-handle opens, no threads, no kernels (CPU-only probe: 1 thread,
  0.00 s CPU over 4 s idle).
* **Not** the Python commits: hc-opt and prefill-attn changes are default-OFF and not
  executed during load; `csrc` diff is empty; the `.so` hash is the same as
  `kfusion-gdn`. The FLA `226718843d` commit was present in `hc-mmq` too.
* **Not** an AR call: no all-reduce runs during weight loading (the only runtime
  `all_reduce` in the GGUF path is the QSA out-proj, `gguf.py:2187`), so the push
  kernel was never launched.
* **Mechanism: open.** The flag is read only in `custom_all_reduce.py` and only changes
  `CustomAllreduce.__init__`/`should_custom_ar`; how that makes the *host* weight-load
  phase ~6× slower is not understood. Candidate experiments for a future slot:
  (a) flag ON + `--disable-custom-all-reduce` (if the tree has it) — is the slowdown in
  CA init/presence or in the env read? (b) flag ON with the push gate disabled after
  construction; (c) per-worker H2D throughput vs CPU profile during load; (d) compare
  with TP2 push (which was not exercised in an 8-rank boot). None of this was run
  tonight: the 5-min health budget was spent on the boot itself, and AR is the lowest
  priority lever (notes/37 §7).
* **Verdict unchanged on the kernel**: the operator is order-exact and 8-rank
  identical (§7.2); its per-call timing and its e2e delta are both **unmeasured**.
  No claim for or against the speedup is made.

### 8.5 Retry protocol — only after the load interaction is diagnosed

The §8.4 prewarm-only protocol is **not sufficient** and must not be repeated as-is:
`prewarm → flag-ON boot` was run at 02:13–02:21 and failed with the cache verified
warm. A future retry needs (1) a diagnosis of the load-path slowdown (or a way to make
the load fast with the flag ON), (2) prewarm + `Cached` check, (3) a same-cache
flag-OFF control on the same HEAD, (4) the 5-min from-load-done watchdog, and (5) the
adoption gate: c1 ≤ 20.0 / c8 ≤ 52.0 (two-flag base; `kfusion-gdn` 21.433 / 55.580).

---

## 9. Residual, and what the result does not buy

* **The concat is dead** (§3): the remaining AR cost is per-call latency on a strict
  serial chain. No pairing, cross-layer merge, or reordering of the 96 is legal without
  changing the model maths.
* **The AR baseline: transfer floor 36.8 µs @5 KB / 78.9 µs @40 KB (chain L1);
  real-step collective 6.07 ms @c1 / 7.23 @c4 / 11.51 ms @c8 across 99 nccl nodes
  (two-flag trace, §4) and **5.93 / 7.23 / 11.22 ms @c1/c4/c8** on the final config
  (notes/35 §11; c4 unchanged from B4); budget residual after AR+HBM: 11.76 / 22.02 /
  34.85 on the two-flag base (final base: kernel block 5.95 / 26.24 ms, AR 31.1 % /
  21.6 % of busy).** The collective line splits into **transport ~2.2 ms @c1 / ~5.3 ms
  @c8** (what a faster kernel can remove) and **peer-arrival/skew ~2.5 ms @c1 / ~3.9 ms
  @c8** (what it cannot). The skew is a separate lever (stream ordering / replay
  alignment; early-node inflation after the 17–19 ms graph-launch skew; prefill tail
  per lead's P4 distribution). A faster transport alone therefore caps out at the
  ~2.2/5.3 ms split above, or ~3.1/6.5–7.7 ms if a one-shot push also shortens the
  early-node flag propagation (`profile-decode`'s optimistic ceiling).
* **Push-8 is built, default-OFF, and unmeasured in-engine**: L1 timing invalid (§7),
  e2e not reached in two env-ON boots (§8), both on the two-flag build; the code is
  still in the final `.so` `ff25938d2c7d` (never booted with the flag ON). Correctness
  is good at the operator level (order-exact, 8-rank identical, ≤1 ULP from RCCL). It
  has **not** been shown to be faster or slower in the engine. **The blocker is the
  host load slowdown**: with the flag ON the first weight-load phase is ~6× slower even
  on a warm page cache (178–185 s vs 30–31 s; the flag-OFF `hc-mmq` control loaded in
  54–78 s); the mechanism is unidentified and is the thing to fix before another slot
  is spent. On the final config the AR line is **5.93 / 11.22 ms** (31.1 % / 21.6 % of
  busy; largest family at c1), so a faster collective would be worth relatively more
  than the two-flag budget implied if the load issue can be fixed.
* **c8 is where a faster collective would pay most**: 40 KB RCCL is 78.9 µs vs 36.8 µs
  at 5 KB, while a push kernel's link time is 8 × 40 KB ≈ 10 µs at 27 GB/s — so the c8
  delta should exceed the c1 delta and land on the aggregate-throughput line. Unproven.
* **Overlap** is not attempted: every AR in the chain is a true data dependency, so at
  c1 there is nothing on the same stream to overlap it with. At c8, microbatched
  AR/compute overlap would re-stream weights at M=4 and is not obviously a win; untested.
* **L1 harness poison** (standalone `import vllm` → RCCL 10–10,000× slower) is
  unresolved and harness-specific; the engine is unaffected. A valid L1 should avoid
  importing vllm in the worker (§7.3) or read the engine's graph trace.
* **Operational finding for the whole team**: `UNMAP_CHECKPOINT=1` makes the next boot
  cold: `release_gguf_checkpoint_mappings()` runs at the **end of each worker's weight
  load** (not at shutdown), and the last worker's `posix_fadvise(DONTNEED)` drops the
  shards. So "hot" only happens if the previous boot was killed before any worker
  finished loading, or the shards are re-read (`cat` ~131 s for 188 GB). Pre-warm and
  check `Cached` before any timing-sensitive boot — but note that warm cache alone did
  **not** make the flag-ON boot load (§8.1).
* **PyNccl is not touched** (notes/26 §10, notes/99 §14): it stays off by default on
  gfx906 for a measured 13.3 s/call engine-side pathology; nothing here re-enables it.
* **`VLLM_GFX906_CUSTOM_AR_PUSH` is boot-time** (module import), so an attached client
  cannot toggle it; the e2e is an env-ON boot vs a same-cache env-OFF boot.

---

## 10. Reproduce / artefacts

```bash
cd /home/powerfulghost/dsh_inference_optimize

# 0) valid in-graph RCCL L1 (2026-12-14 23:54; no vllm import; lease + drun)
./infra/gpu_alloc.sh acquire 8 ar-fuse-l1 12
./infra/drun.sh --gpus 0,1,2,3,4,5,6,7 -- \
    /opt/venv/bin/python scratch/ar_fuse_l1.py --out /tmp/pd/ar_fuse_l1.json
./infra/gpu_alloc.sh release <lease>

# 1) off-tree staging + per-TU compile check (no build tree / .so touched)
git -C gfx906-vllm worktree add -b gfx906-arfuse ../scratch/wt-arfuse gfx906-opt
#   ... apply csrc/custom_all_reduce.{cu,cuh} + custom_all_reduce.py ...
./scratch/tu_check.sh "$PWD/scratch/wt-arfuse/csrc" _C custom_all_reduce.cu   # TU_CHECK_OK

# 2) build (engine-free window; combined with hc-opt + kernel-fusion)
#    commit 87b5262313 in gfx906-opt; ./infra/build_vllm_gfx906.sh --build
#    binary: _C.abi3.so b4fe2226cb378aaf9c7eb32d6fdcb4404d23503d8db1099fbcbedc02c310f00a (00:27)

# 3) push-8 L1 (INVALID as written: do NOT import vllm in the worker; see §7.3)
#    scratch/ar_push_l1b.py is the import-at-top variant and was still poisoned.
#    A valid harness must load _C_custom_ar directly or read the engine graph trace.

# 4) env-ON boot — two attempts, both aborted in load (00:53 cold; 02:16 warm, §8).
#    Do NOT repeat as-is: warm cache is not sufficient while the flag is on (§8.4/8.5).
#    Boot used server_restart directly (quick_probe's boot path hard-codes the legacy
#    grid, and mixing legacy+split knobs is a ValueError):
cat /home/powerfulghost/qwen38-flash-next/models/Q8_0/Qwen3.8-Flash-Next-Q8_0-*-of-00006.gguf > /dev/null   # 131 s
grep Cached /proc/meminfo     # 196.3 GB
./infra/gpu_alloc.sh acquire 8 ar-env-on 20
bash bench/server_restart.sh start --label arfuse-push --port 8100 --gpus all \
  --log logs/ab/server-arfuse-push-8100.log \
  --env 'VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1;VLLM_GFX906_CUSTOM_AR_PUSH=1' \
  --flags '--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]' \
  --max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --ready-timeout 240
# --- at 02:21:28 the 5-min health budget expired with 0/8 Model loading took; killed. ---
MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8100        # never reached
python3 scratch/reval2_numerics.py --base-url http://127.0.0.1:8100 --tag arfuse-push --skip-ppl --reps 1   # never reached
python3 scratch/ar_canary_compare.py logs/reval2/numerics-arfuse-push.json  # never reached
bash bench/server_restart.sh stop --label arfuse-push --port 8100
./infra/gpu_alloc.sh release <lease>
```

Artefacts:
* `results/2026-12-14/decode_profile/ar_fuse_l1.json` — the valid in-graph RCCL L1
  (23:55); `ar_push_l1b.json` / `ar_push_l1.log` — the poisoned push run (timings
  invalid, correctness rows valid);
* `logs/tp8final/trace/` + `notes/35` §11 — the coherent final-binary re-take
  (`tp8prof`, `.so ff25938d2c7d`): AR **5.93 / 11.22 ms** @c1/c8 on the same 99 nodes;
  `notes/37` rev 5.14/5.15 for the final budget;
* `logs/ab/server-arfuse-push-8100.log` — the 00:53 attempt, **overwritten by the
  02:16 warm retry** (both aborted in load; custom engaged at 02:17:02–03, PLE
  deferral 02:20:04–11, no `Model loading took`); `logs/ab/server-kfusion-gdn-8100.log`,
  `logs/ab/pdprof-8100.log`, `logs/ab/server-hc-mmq-8100.log` — the flag-OFF controls
  (PLE 30–31 s; full load 54–164 s; `released 6 checkpoint mappings` at the end of
  each worker's load); the `Cached` values were sampled from `/proc/meminfo` (not
  logged);
* backends: `vllm/distributed/device_communicators/custom_all_reduce.py`,
  `csrc/custom_all_reduce.{cuh,cu}`; commit `87b5262313` (worktree `4b10d6b79e`);
* committed copies of the harnesses: `docs/gfx906-notes/45_ar_fuse_l1.py` (valid 23:55
  in-graph RCCL L1), `docs/gfx906-notes/45_ar_push_l1b.py` (push-8 harness; timings
  invalid per §7), `docs/gfx906-notes/45_ar_poison_probe.py` (import-poison
  localisation); scratch originals `scratch/ar_fuse_l1.py`, `scratch/ar_push_l1b.py`,
  `scratch/ar_push_quick.py`, `scratch/ar_poison_probe.py`.

---

## 11. Round 7 — the 6× host-load slowdown with `VLLM_GFX906_CUSTOM_AR_PUSH=1`

CPU-only diagnosis (no GPU, no rebuild), 2026-12-15 09:50–10:30. Scope: why does the
push flag make the **host weight-load phase ~6× slower**, and is there a load-safe
fix? State: HEAD `030101d26e` (clean, fork-equal) + this section's fix commit
`e6369740d8`; `.so` `45e121a97a8c4779…` (round-6 epoch `b2`, still contains the push
csrc); canonical env `tp8k6f` (21 vars, notes/29 §Q).

### 11.1 What the flag actually touches (code audit — the loader is *not* plumbed)

`grep` over the whole tree for `VLLM_GFX906_CUSTOM_AR_PUSH` / `_CAR_PUSH_MULTI_RANK` /
`pushmode_` finds exactly four readers: the Python module constant
(`custom_all_reduce.py:42-44`), the allow-construction gate + log (`:289-294`), the
`_push_multi_rank` decision (`:363-368`) and the `should_custom_ar` size gate
(`:549-553`); in C++, `pushmode_` (`custom_all_reduce.cu:38`) is read from
**`VLLM_CAR_PUSH`** (default 1) and used only in `all_reduce` (`custom_all_reduce.cuh`
`if (world_size_ > 2 && !fully_connected_ && pushmode_ == 1)`). There are **zero hits
in `model_executor/model_loader/`, `weight_utils.py` or `quantization/gguf*`**: the
flag never changes a weight-load branch, and `envs.py` does not know it (the slow boot
logs the cosmetic `Unknown vLLM environment variable detected:
VLLM_GFX906_CUSTOM_AR_PUSH`). Hypothesis (b) "env plumbing reaches the loader" is
**refuted**.

The only engine-start delta is that `CustomAllreduce.__init__` proceeds past the
`ws>2 and not fully_connected` early return and performs (Python, one worker at a
time, before the load):
1. `create_shared_buffer(ops.meta_size() + max_size)` → `hipExtMallocWithFlags(…,
   hipDeviceMallocUncached)` + `cudaMemsetAsync` + **`cudaStreamSynchronize`** +
   `cudaIpcGetMemHandle` + `dist.all_gather_object` + **7 × `cudaIpcOpenMemHandle(…,
   cudaIpcMemLazyEnablePeerAccess)`**;
2. the same for `legacy_buffer_size = max(max_size, max_all_gather,
   max_reduce_scatter)` (second uncached allocation + second 7-peer IPC open);
3. `torch.empty(8 MiB)` `rank_data` on the device;
4. `ops.init_custom_ar` — C++ constructor only (`new CustomAllreduce`, pointer copies,
   `getenv`), **no kernel, no allocation, no synchronisation**;
5. `ops.register_buffer` (host-side fill of `rank_data`); `_init_mnnvl_buffer` is a
   no-op on ROCm (`torch_symm_mem is None or not current_platform.is_cuda()`).

No thread is started, no kernel is launched and no persistent kernel/spin exists on
this path (the push kernel only runs inside `all_reduce`). Hypotheses (c) "spin/
background thread" and (d) "silent other-flag toggle" are **refuted**; the surviving
class is **(a) persistent process/GPU state created by the eager IPC + uncached-buffer
setup**.

### 11.2 Load-phase evidence (boot logs, read back at CPU time)

The 02:16 flag-ON boot (two-flag base + push; `.so b4fe2226cb37`; HEAD `9cad80af02`;
split grid; prewarm `cat` 02:13:45–02:15:56, 131 s, `Cached` 21.3 → **196.3 GB**) vs
three flag-OFF warm boots in the same window (`kfusion-gdn`, `pdprof`, and `hc-mmq`
on the **same HEAD + split grid**, full load 54–78 s):

| phase (log timestamps, local) | `kfusion-gdn` OFF | `pdprof` OFF | `hc-mmq` OFF | **`arfuse-push` ON** |
|---|---:|---:|---:|---:|
| `Loading model from scratch` → PLE module init | +13 s | +13 s | +13 s | **+14 s** |
| → first `Attempted to load weight` | +27 s | +27 s | +27 s | **+41 s** |
| → PLE `deferring 6.33 GiB` (end of first weight pass) | **+31 s** | **+31 s** | **+30 s** | **+178 s** (last worker 185 s) |
| weight warnings before that point | 1672 | — | 1672 | 1670 |
| warning rate in the first pass | 53.9/s | — | 55.7/s | **9.4/s (5.7–5.9× slower)** |
| warning rate after the PLE point | 34.2/s | — | 94.8/s | **2.4/s** |
| `Model loading took`, first / last worker | 75 / 164 s | 51 / 130 s | **54 / 78 s** | **none (0/8)** |

Notes:
* **Same work, slower**: both flag states run 1670–1672 weight loads before the PLE
  point (209/worker) — the flag does not change *what* is loaded, only the rate.
* **Stalls, not a uniform per-call tax**: per-worker gaps between consecutive warnings
  are same-second in the flag-OFF logs, but in the flag-ON log (TP0, n=209 before the
  PLE point) **median 1.0 s, mean 0.64 s, max 20 s** — the host side stalls for
  seconds at a time (weight loading is CPU-side GGUF-mmap → GPU copies; no AR runs
  during it).
* **Not the page cache**: `Cached` was 196.3 GB before the boot and **196–197 GB
  throughout the load** (sampled 02:18:32 / 02:22:46); `MemFree` was 175–310 GB.
* **Not the build/tree**: `hc-mmq` on the same HEAD + same split grid + same warm cache
  loaded in 54–78 s; `csrc` diff vs the flag-OFF build is empty; the Python commits in
  the tree are default-OFF and not executed during load.
* **Cold cache is a separate, real effect**: the 00:53 flag-ON boot had
  `Cached` 127 → 80 GB during load (PLE phase 173 s, 4.4 warnings/s). The 02:16 warm
  boot reproduces the same profile with the cache verified hot — hence the round-6
  retraction ("cold cache, not the flag" was incomplete).
* The flag-ON boot was killed at the 5-min health budget with 1812/6224 warnings,
  0/8 `Model loading took`, no capture, no KV, no request.

### 11.3 Mechanism ranking (what remains)

1. **(a1) Persistent driver state from the eager IPC/uncached setup — prime suspect.**
   The two `hipExtMallocWithFlags(hipDeviceMallocUncached)` allocations and 7-peer
   `cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess)` calls are the only long-lived
   objects the flag creates; on this **non-fully-connected PCIe topology** (4 root
   complexes, 2-hop) the peer-aperture/P2P setup or the uncached mapping could make
   later host-side pinned allocations / `hipMalloc` / H2D copies hit slow paths, which
   would appear exactly as multi-second stalls inside the loader. Not proven, and not
   provable CPU-only.
2. (a2) `cudaStreamSynchronize` at init leaving some queue state — weak (the flag-OFF
   path also synchronises at capture).
3. (a3) `dist.all_gather_object`/cpu-group interaction — weak (flag-OFF boots do host
   collectives at init too; no thread is left behind).
4. Refuted: loader/GGUF plumbing (11.1), spin kernel/thread (11.1), cold cache (11.2),
   build/tree drift (11.2), silent flag collision (only 4 readers).

### 11.4 The load-safe candidate fix (Python-only, committed)

**Commit `e6369740d8`** (on top of `030101d26e`, **not pushed**; one file
`vllm/distributed/device_communicators/custom_all_reduce.py`, +98/−32; no csrc edit,
`.so` unchanged → **no rebuild**): a lazy push init.
* `VLLM_GFX906_CUSTOM_AR_PUSH_LAZY` (default **1**, and only active when the push flag
  is on) defers steps 1–3 of §11.1 to `_ensure_push_ready()`, which is called from
  `capture()` (entry, **before** `torch.cuda.graph` begins and **after** the weight
  load), `register_graph_buffers()`, `should_custom_ar()`, `all_reduce()` and
  `custom_all_gather()`.
* `VLLM_GFX906_CUSTOM_AR_PUSH_LAZY=0` restores the previous eager construction (for an
  A/B if wanted); with the push flag off, the code path is unchanged.
* **Why it is load-safe**: no all-reduce runs during weight loading (the only runtime
  AR in the GGUF path is the QSA out-proj, `gguf.py:2187`, and no forward exists until
  after capture); `close()` is `_ptr`-guarded; `capture()` entry runs outside the CUDA
  graph capture, so the init's `cudaStreamSynchronize`/host collective are legal;
  `_init_mnnvl_buffer` stays on the eager path only (no-op on ROCm anyway).
* **Residual risk (stated plainly)**: the mechanism is unproven, so this may be a
  partial fix. If the load is still slow, the boot is killed at the 5-min budget and
  nothing is lost; if the load returns to the flag-OFF range, the eager IPC/uncached
  setup is confirmed as the cause and the same boot also delivers the AR cells.

### 11.5 The `tp8k7ar` boot recipe (optional 3rd round-7 boot; notes/51 §2)

**Tree/build**: pin **`e6369740d8`** (tree clean at that sha; Python-only, so no
rebuild — `.so 45e121a97a8c4779…` stays; engine diff vs `030101d26e` = the one file).
Reboot env (`FINAL_ENV` = the 21-var `tp8k6f` env, notes/29 §Q line 1185; add exactly
one variable and, for the record, the lazy knob which is the default anyway):

```
VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1;VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1;VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;VLLM_GFX906_QSA_PREFILL_NARROW=1;VLLM_GFX906_FLA_CHUNK_H_TILE=16x4;VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8;VLLM_GFX906_Q8_REPACK_MMQ=1;VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1;VLLM_GFX906_MOE_TWO_PHASE=1;VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32;VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4;VLLM_GFX906_MOE_W2_LOOP=16;VLLM_GFX906_QSA_PREFILL_FULLTAIL=1;VLLM_GFX906_CUSTOM_AR_PUSH=1;VLLM_GFX906_CUSTOM_AR_PUSH_LAZY=1
```
Flags: `FINAL_FLAGS` = `--tensor-parallel-size 8 -cc.mode=none
-cc.cudagraph_mode=FULL_DECODE_ONLY
-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`; label `tp8k7ar`,
:8100, TP8, gate-first → warm-up → attach → S2 → P1 (notes/51 §2 sequence).

**What to read (in this order):**
1. **Load witness** — `Loading model from scratch` → first `deferring 6.33 GiB` should
   return to **~30 s** (control 30–31 s) and all 8 workers should print
   `Model loading took` (control: 54–78 s total). If that is the case the fix worked;
   if the PLE phase is again >120 s, kill at the 5-min budget and report
   "lazy init insufficient" (then the next diagnostic is the `--disable-custom-all-reduce`
   boot: flag ON but CA never constructed — fast load ⇒ CA construction is causal;
   slow load ⇒ something outside CA construction, which would contradict the 4-reader
   audit and should be escalated).
2. **New log line** — `Custom allreduce: push-path buffers initialised on first use
   (VLLM_GFX906_CUSTOM_AR_PUSH_LAZY=1), after the weight load.` (once, at capture).
3. `Custom allreduce: push-based one-shot on 8 PCIe ranks` + `Using ['CUSTOM']` lines.
4. Gate GREEN (notes/51: prompt_ppl `1.2318803027669676`, batch-1 identical, batch-8
   healthy), capture `2/2 + 8/8`, KV line.
5. **AR leg vs the same-binary control `tp8k7fo`** (notes/51 §2): **Δc1 ≤ −2.0 ms
   and/or Δc8 ≤ −4.0 ms**, `|Δprefill| ≤ 1 %`, guards (`|Δc1| ≤ 0.5` unless AR adopted,
   no c8 regression > +0.3). Load witness ≤ ~40 s for the arm.
6. **Per-AR timing — the in-engine `[AR]` probe is NOT usable as-is.** The probe from
   `ce77b2d535` (`vllm/distributed/device_communicators/ar_probe.py` + `ar_timer`
   wrapping in `cuda_communicator.py`; env `VLLM_GFX906_AR_PROBE=1`; prints
   `[AR] n=<i> pid=<pid> dev_id=<gpu> bytes=<n> dtype=<dtype> host=<ms> dev=<ms>
   t=<s>` to **stderr**, i.e. into `logs/ab/server-<label>-<port>.log`) is **not in
   the current tree** (`git merge-base --is-ancestor ce77b2d535 HEAD` = false; no
   `AR_PROBE`/`ar_timer` under `vllm/`). The module object is still retrievable and
   was preserved as `scratch/k7_ar/ar_probe.ce77.py` + `probe_hook.ce77.diff`; but it
   was built for **eager** AR calls: with FULL-graph decode the Python wrapper does
   not execute per replayed AR, so it cannot prove the in-graph saving (it would only
   time vLLM's eager profile/warmup forward; direction-only). **Recommendation: do
   not restore it for `tp8k7ar`** — use (i) the pre-registered clean same-binary
   **cell** delta (notes/51 allows it), and (ii) if per-AR provenance is wanted, one
   small profiler boot on the same env (`scratch/pd_final.sh` pattern; the trace's
   `collective` family *is* the AR line: final-binary baseline 5.93 / 11.22 ms,
   99 nodes, steady 46.2 / 97.2 µs). Only if lead insists: restore the module + one
   hook hunk (Python-only, second tree edit, must be committed and pinned before the
   boot) and set `VLLM_GFX906_AR_PROBE=1`; expect *eager* push-vs-RCCL dev times
   (RCCL eager 84 / 137 µs @5 KB / 40 KB; push should be clearly below) and treat it
   as direction-only.

### 11.6 Artifacts (all CPU-only, under `scratch/k7_ar/`)

`lazy_push_init.patch` (the `030101d26e→e6369740d8` diff), `boot_recipe_tp8k7ar.sh`
(exact env/flags/witness for QM), `analyze_load_phases.py` + `load_phase_evidence.txt`
(the load-phase numbers in §11.2), `analyze_tp8k7ar_boot.py` (load-witness/ordering
reader for the AR boot), `analyze_tp8k7ar_rows.py` (three-way cell deltas:
control/HC-only/HC+AR), `hang_analysis.md` (the §11.7 hang timeline + ranked causes),
`probe_status.md` + `ar_probe.ce77.py` + `probe_hook.ce77.diff` (why the probe is not
recommended and what restoring it would take), `README.md` (index + verdict).

### 11.7 RESULT: `tp8k7ar` boot — load fix VALIDATED, lazy init HANGS before capture

**Verdict: AR leg NOT MEASURED; push-8 stays default-OFF; not adopted this round.**
The `tp8k7ar` boot (24-var = 21-var `tp8k6f` + `HC_MIX_OUT=1` + `CUSTOM_AR_PUSH=1` +
`..._LAZY=1`; tree `b34dc56dd8`; `.so b3 bf98202199a5`; lease/boot owned by QM) was
killed at the 5-min budget: it never served. Full log kept in
`logs/ab/server-tp8k7ar-8100.log*` (timeline table + ranked causes in
`scratch/k7_ar/hang_analysis.md`).

**What worked (the load half of the fix is validated):**
| witness | eager push (02:16 boot) | flag-OFF warm (controls) | **`tp8k7ar` lazy** |
|---|---:|---:|---:|
| `Loading model from scratch` → first PLE `deferring 6.33 GiB` | **178 s** (last worker 185 s) | 30–31 s | **31–32 s** (02:54:41 → 02:55:12/13) |
| all-8 `Model loading took` | none (0/8 at 5 min) | 54–78 s warm / 155–161 s cold | **164.8–165.3 s, all 8 workers** (02:57:26; cold-rate normal) |
| lazy line | absent | n/a | `push-path buffers initialised on first use … after the weight load` at **02:57:30**, i.e. **after all 8 loads** — the deferral worked as designed |
| `push-based one-shot` / `Using ['CUSTOM']` | yes | no | yes, 02:54:40 |

**What failed (hang):** after the lazy line at 02:57:30 there is **no further worker
line**: no `Capturing CUDA graphs`, no `GPU KV cache size`, no `Application startup
complete`, no worker traceback. EngineCore repeats `No available shared memory
broadcast block found in 60 seconds` at 02:58:29 / 02:59:29 / 03:00:29 / 03:01:29 (last
log line 03:01:29 UTC = 11:01:29 local) — the frontend is waiting on a worker set that
never reaches its next lockstep step. Boot killed by QM at the 5-min health budget.

**Important correction to the first read of the log:** the lazy line is printed with
`logger.info_once(..., scope="global")`, and vLLM's `_should_log_with_scope("global")`
returns `is_global_first_rank()` — **only rank 0 prints it even if all 8 ranks ran
`_ensure_push_ready()`**. Because the print happens *after* both host collectives and
`init_custom_ar`/`register_buffer`, TP0's line implies **all ranks participated in and
completed the deferred init** (the two `dist.all_gather_object` calls would not return
otherwise). So the hang is **after the init**, not "only TP0 entered it". (± per-rank
markers are the round-8 diagnostic, see 11.8.)

**Ranked hypotheses for the hang (code + log):**
1. **First-ever in-engine push-kernel execution** (prime). In every previous flag-ON
   boot the load died, so this boot was the **first time the push kernel could run in
   the engine**. If any rank takes a different path for the *same* all-reduce (e.g. one
   rank's `should_custom_ar` gate fails and it falls back to RCCL for that tensor, or
   the eager profile/dummy forward's shapes hit the size gate differently per rank),
   the other ranks spin forever in `barrier_at_end<ngpus>` → exactly this silent,
   no-error, engine-core-heartbeat hang. The L1 harness proved the kernel correct in a
   *standalone* 8-rank group, not under the engine's dummy/profile forward.
2. **Capture-context hazard if the init fires inside a capture**: lazy init runs
   `allocate_shared_buffer_and_handle`, which does `cudaThreadExchangeStreamCaptureMode`
   + `cudaStreamSynchronize`; that is legal at `capture()` entry (before
   `torch.cuda.graph`) but not inside an active capture. The log cannot tell whether
   the 02:57:30 init ran at capture entry or in the eager profile run — if it ran in
   the profile run, this hypothesis drops; either way the **next** step is capture.
3. **Gloo object-collective hazard**: `create_shared_buffer` uses
   `dist.all_gather_object`, which vLLM's own code documents as **incompatible with the
   gloo backend under inference mode** (PyTorch #126032; vLLM avoids it in
   `register_graph_buffers` for exactly this reason). Running it lazily from the first
   forward (inference mode) is unsafe by construction. This may be the *init* half of
   the problem even though TP0's print suggests the collectives returned once — the
   ordering across ranks can differ if ranks enter from different phases (mlock sweep
   ran 02:57:27–28, KV-cache init at 02:57:28, init at 02:57:30).
4. `cudaIpcOpenMemHandle`/`hipExtMalloc` hanging at capture time — possible, no evidence.

**Why the log cannot pin it**: no per-rank markers, no worker stack dump, GPU
utilisation not sampled, and the engine's only signal is the shm-broadcast heartbeat.
The round-8 plan in 11.8 is designed to make the failure self-locating.

### 11.8 Round-8 fix plan (implemented as `9979984559`; result in §11.9)

Ordered, Python-only (no csrc/rebuild), preserving `..._LAZY=0` (eager, old load
slowdown) as the reference arm and keeping the push flag default-OFF. **Implemented
and committed as `9979984559`** (`custom_all_reduce.py` +74/−5, `gpu_worker.py` +27;
P1+P2+P3 below); the `tp8k8ar` boot ran that commit and the result is §11.9.
* **P1 — explicit lockstep ready-up after the load.** Add `force_ready()` to
  `CustomAllreduce` (same body as `_ensure_push_ready`, no lazy trigger) and call it from
  a point that runs on **all ranks, after `GPUWorker.load_model()` returns and before
  KV-cache init / `profile_run` / `capture_model`**, e.g. at the end of
  `vllm/v1/worker/gpu_worker.py::load_model()`:
  ```python
  ca = getattr(get_tp_group().device_communicator, "ca_comm", None)
  if ca is not None:
      dist.barrier()          # all ranks are definitely past the load
      ca.force_ready()        # outside inference mode, outside capture
      dist.barrier()
  ```
  (`get_tp_group().device_communicator.ca_comm` is the accessor already used by
  `vllm/models/deepseek_v41/*`.) This removes both the inference-mode context and the
  per-rank first-use race; capture()/`should_custom_ar` keep the lazy fallback.
* **P2 — replace the object collective in the deferred path.** In `create_shared_buffer`,
  use `dist.broadcast_object_list` per rank (the pattern `register_graph_buffers`
  already uses) or a filesystem handle exchange (`/tmp/…/<prefix>.<rank>` + atomic
  rename + bounded spin) instead of `dist.all_gather_object`. This removes the
  inference-mode/gloo hazard entirely and makes the call order-insensitive.
* **P3 — self-locating instrumentation** behind `VLLM_GFX906_CUSTOM_AR_PUSH_DEBUG=1`:
  plain `logger.info` (not `info_once`) markers per rank: `ensure:start`,
  `meta_alloc_done`, `meta_exchange_done`, `buffer_alloc_done`,
  `buffer_exchange_done`, `init_custom_ar_done`, `register_buffer_done`,
  `capture_enter`, `capture_exit`. One boot then shows the last marker per rank.
* **P4 — if the hang persists after P1/P2**: boot `--enforce-eager` (no graph capture;
  push ARs still run in an eager forward) to separate "first push-kernel execution" from
  "capture"; if eager still hangs, add one-GPU-side `py-spy dump` of a worker (or
  `gdb -p` backtrace) at the hang; if only capture hangs, compare with the L1 standalone
  capture case.
* **Do not** retry the eager (`..._LAZY=0`) arm for timing: it reproduces the 6× load
  slowdown and is not a usable path.
* **Adoption**: none. AR stays built/default-OFF; the load-safe half is proven, the
  hang-safe half is not; no claim that push-8 is faster or slower in-engine.

### 11.9 RESULT: round-8 `tp8k8ar` — lockstep init FIXED, engine still hangs AFTER init

**Verdict: AR leg NOT MEASURED (no row); push-8 stays default-OFF; not adopted; no
faster/slower claim. Canonical stays `tp8k7hc`.** The round-8 boot (tree
`9979984559`, 25-var = 22-var `tp8k7hc` + `CUSTOM_AR_PUSH=1` + `..._PUSH_LAZY=1` +
`..._PUSH_DEBUG=1`; `.so b3 bf98202199a5`; boot created 11:29:05; killed at the 5-min
budget; log `logs/ab/server-tp8k8ar-8100.log*`, read in `scratch/k8_ar/boot_read.txt`).

**What the fix fixed (P1/P2) — the deferred init now completes on all 8 ranks in
lockstep after the load:**
| witness | log fact |
|---|---|
| load witness | `Loading model from scratch` 03:29:55 → PLE `deferring 6.33 GiB` 03:30:25/26 = **30–31 s**; `Model loading took`: TP7 77.5 s @03:31:12, other 7 **155.9–156.4 s** @03:32:31 (cold normal) |
| P1 on all ranks | **8/8** `Custom allreduce: lockstep push-AR init after weight load (rank N of tp group)` at 03:32:32 — all after the last `Model loading took` |
| P3 markers | **48/48** `[push-ar-debug]` markers: every rank 0–7 passed `start → meta_alloc_and_ipc_done → buffer_alloc_and_ipc_done → rank_data_done → init_custom_ar_done → register_buffer_done`, all at 03:32:32–33, **no rank stalled** |
| rank-0 witness | `push-path buffers initialised after the weight load` 03:32:33 |

So the round-7 init-side hazards (gloo `all_gather_object` from a serving-time context,
rank-asymmetric first-use entry, inference-mode/capture-context init) are gone: the
init is now a barrier-ed post-load step that runs on every rank outside inference mode
and outside capture.

**What still fails — the hang moved downstream of the init:**
* 03:32:33: workers log the normal post-load KV-config lines (`Setting attention block
  size…`, `Padding mamba page size…`) and EngineCore logs `Disabling the extensible KV
  cache` + `Using BLNHC KV cache layout` — exactly what normal boots print after load.
* then **nothing**: no `all_gather_into_tensor` FutureWarnings (normal boots emit 8 from
  the first dummy/warmup forward's logits all-gather), no post-init `Free device
  memory`, **no `Capturing CUDA graphs`**, no `GPU KV cache size`, no
  `Application startup complete`; first `shm_broadcast … 60 seconds` 03:33:34, second
  03:34:34 (last log line); killed at the 5-min budget.
* The engine therefore died **between the KV-layout config and the first capture /
  warmup-forward output** — with the **first-ever in-engine push-kernel execution** as
  the leading suspect (it is the only new runtime behaviour after the init; the
  warmup/dummy forward never reached the logits all-gather, so something earlier — most
  plausibly the first push CA all-reduce — blocked). Other candidates: an earlier op of
  the pre-capture handshake (KV-cache config broadcast), or the push path being taken
  by an AR the dummy forward runs before logits.
* Not pinned: no per-rank first-AR markers, no GPU-utilisation sample, no worker stacks.

**Round-8b diagnostics (executed — see §11.10 for the result):**
1. **`--enforce-eager` boot** with the same 25-var env (+ debug): eager serves ⇒
   capture-specific; eager hangs ⇒ eager kernel/barrier in-engine.
2. **First-AR markers** behind `..._PUSH_DEBUG=1`: log in `CustomAllreduce._all_reduce_chunk`
   (or `CudaCommunicator.all_reduce`) `ar:enter bytes=… ranks=…` / `ar:returned`
   before/after the C++ call; plus a per-rank count of the first few CA ARs. If the
   last line is `ar:enter` on all 8 ranks with no `ar:returned` and GPUs are at 100 %,
   the `barrier_at_end<ngpus>` spin is the hang; then compare the first AR's
   `(bytes, rank, _ptr)` across ranks and the `meta_ptrs` order.
3. Sample `rocm-smi --showuse` during the hang (spin vs idle) and, if permitted, a
   `py-spy dump`/`gdb` backtrace of one worker.
4. Keep P1/P2 (`9979984559`): flag-off boots are unaffected (hook no-ops); they fixed
   the init and remain the base for 8b. `..._LAZY=0` stays the eager reference only.
5. If 8b also fails or no slot is available: the AR lever is closed as **built,
   default-OFF, never measured in-engine**; the load-slowdown fix (P1/P2), the
   transfer-vs-skew split (§4) and the trace baseline (5.93/7.23/11.22 ms) are the
   lasting results.

### 11.10 RESULT: round-8b `tp8k8ar2` — small-message gate + first-AR markers: push kernel never ran; hang is after AR #4 in the profile forward; INIT itself implicated

**Verdict: AR parked for round 8 — NOT MEASURED (3 attempts), not adopted; push-8
stays built/default-OFF; no faster/slower claim; canonical stays without AR flags.**
Boot: `tp8k8ar2` (tree `3771e5c6ab` = b4 tree + C/A+B/QSA-HIP; `.so b4 ca83e707`
includes `31fc68e03c` Python gate+markers; 25-var = 22-var `tp8k7hc` + push + lazy +
debug; FINAL_FLAGS; boot 12:13:15 local; killed at ready-timeout 300 at ~12:19; log
`logs/ab/server-tp8k8ar2-8100.log`, read in `scratch/k8_ar/boot_read_k8ar2.txt`).

**What changed in 8b:** (1) small-message gate — `should_custom_ar` push branch also
requires `inp_size <= 128 KiB` (ship design: c1 5 KiB / c8 40 KiB decode; 21 MB
profile/prefill → RCCL); (2) first-AR markers — per rank the first 4 all-reduce calls
log bytes/shape, `-> CUSTOM push launch` vs `-> RCCL fallback`, `returned`, and a
one-shot `torch.cuda.synchronize()` after call 0.

**Marker record (the decisive data):**
| witness | fact |
|---|---|
| load | PLE `deferring` 04:14:37 = **+31 s**; TP7 76.4 s first, other 7 `Model loading took` **158.7–159.1 s** @04:16:45 |
| init | **8/8** lockstep lines @04:16:46; **48/48** `[push-ar-debug]`; rank-0 init line @04:16:47; KV-config lines @04:16:47 |
| AR n=0 | 04:16:49 `enter bytes=20971520 shape=(4096, 2560)` → `-> RCCL fallback`; **`RCCL returned` 04:17:03–05** (first RCCL call **14–16 s**); `sync_done` 04:17:18–19 (~14 s more) |
| AR n=1,2,3 | `(4096,2560)` ×2 and `(4096,16,160)` (16×160 = 2560, PLE-ngram-shaped) — **all 20,971,520 B**; all `-> RCCL fallback` → `RCCL returned` (04:17:22–24, fast) |
| push | **0 `CUSTOM push launch`, 0 `CUSTOM returned`** — the push kernel never executed in any round-7/8/8b attempt |
| hang | after `n=3 RCCL returned` (04:17:23–24): no post-load `Free device memory`, no `JIT kernel warmup`, no `Capturing CUDA graphs`, no KV size, no ready; `shm_broadcast` 04:17:48 and 04:18:48; killed 12:19 |

**Read (with the marker-cap caveat):** with `VLLM_GFX906_AR_DEBUG_CALLS=4` (default),
calls n≥4 are **not logged**, so the last line (`n=3 RCCL returned`) does not prove
the hang is "between AR #4 and #5": the hang is **somewhere after AR #4 in the 4096-token
profile dummy forward** — compute after AR #4 (next: PLE host-staged/ngram section),
a later RCCL AR, or a later small AR that would take push (never observed). What is
certain: the host never reached the post-profile `Free device memory`, and the engine
ring filled 60 s after the KV-config broadcast (workers stuck inside the forward).
The first RCCL call is already abnormal (14–16 s + ~14 s sync vs ~9–10 s for the whole
normal profile run), so RCCL/IPC is disturbed before the hang.

**Conclusion (three attempts, one common factor):** the CA IPC setup
(`hipExtMallocWithFlags(hipDeviceMallocUncached)` buffers + 8× `cudaIpcOpenMemHandle`
peer mappings + `cudaMemsetAsync`/sync + `init_custom_ar` + `register_buffer`) is the
only new side effect; the push kernel never runs. Placements → sites: round 7 (eager
at engine start) = 6× host-load slowdown, never reached a forward; round 8 (lockstep
post-load) = init completes, hang before first capture; round 8b (same + gate +
markers) = init completes, first four 21 MB RCCL ARs complete, hang later in the
profile forward. **The init itself destabilizes the following forward** (peer-mapping /
uncached-alloc interaction with RCCL or host-memory paths; first RCCL call already
4× slow). Not the push kernel, not a rank-asymmetric AR, not inference-mode gloo.

**Round-9 bisect plan (only if AR gets a slot; no more round-8 AR boots):**
1. `VLLM_GFX906_AR_DEBUG_CALLS=120` (env only) + op/segment markers
   (`determine_available_memory` before/after, PLE prefetch, layer boundaries) and
   `rocm-smi --showuse` during the hang → exact AR/op that never completes.
2. Bisect init steps via an env switch (Python-only): alloc-only / alloc+IPC-open /
   +`init_custom_ar` / +`register_buffer`. (`--enforce-eager` does not help the
   profile-run hang — it is already eager — it only matters if capture is the culprit.)
3. Controls: `--disable-custom-all-reduce` + push env (no CA IPC; expect serves);
   `RCCL_P2P_DISABLE=1` (or `NCCL_P2P_DISABLE=1`) + push env (host transport; tests the
   peer-mapping-conflict hypothesis); TP2 control if a slot exists.
4. If the peer IPC opens / uncached allocs are the trigger: fix = move the IPC build
   after the profile run (hook at end of `determine_available_memory`, before capture)
   or drop peer mappings from the push path (kernel-side, round 9+).

### 11.11 Plain verdict for the time box

* **Load-slowdown half: solved for the load, mechanism still not proven.** The eager
  uncached-IPC setup is the only flag side effect; the lazy init restored the normal
  load (PLE 31–32 s vs 178–185 s; all 8 loads 164.8–165.3 s cold) and its log line
  appears exactly once, after all 8 loads. The *mechanism* (why eager IPC setup stalls
  the host load) remains unidentified but is no longer on the critical path.
* **Hang half: init fixed in round 8, hang persists after it.** Round 7's init-side
  failure (gloo object collective / serving-time entry / inference mode) is fixed by
  `9979984559`: the deferred init now runs on all 8 ranks in a barrier-ed post-load
  step and completes (8/8 lockstep lines, 48/48 markers). The engine still hangs after
  that, before any capture/KV/warmup output; the leading suspect is the first-ever
  in-engine push-kernel execution (see §11.9). Not pinned without first-AR markers /
  `--enforce-eager` / stacks.
* **AR verdict: NOT MEASURED, not adopted; push-8 stays built/default-OFF; no claim
  that it is faster or slower in-engine.** Canonical row remains `tp8k7hc` (HC only).
* **Round 8b** (§11.10): small-message gate + first-AR markers → the push kernel was
  **never executed** (all 21 MB profile ARs → RCCL; 0 `CUSTOM push launch`), the init
  completed on all 8 ranks, the first four RCCL ARs completed, then the forward hung
  after AR #4 (marker cap 4/rank; hang somewhere after AR #4, before `Free device
  memory`). Common factor across 3 attempts = the CA IPC setup itself, not the kernel.
  AR parked; round-9 bisect plan in §11.10.
* Artifacts: round-7 evidence + lazy commit `e6369740d8`, round-8 fix `9979984559`,
  round-8b gate+markers `31fc68e03c`; logs `logs/ab/server-tp8k{7ar,8ar,8ar2}-8100.log*`;
  `scratch/k7_ar/` and `scratch/k8_ar/` (patches, boot readers, hang analyses).

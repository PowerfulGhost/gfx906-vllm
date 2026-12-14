# 44 — Shard strategy: TP8 vs TP2×PP4 vs TP4×PP2 on the fixed engine (P2P matrix + A/B/C)

Owner: `shard-strategy` (delegated by `lead`). Date: **2026-12-14/15**, Asia/Shanghai.
Board contract: `notes/34_gpu_queue.md`; every boot/matrix slot coordinated through `quartermaster`
(PROBE = engine-free only for absolute numbers; ENGINE = 8 GPUs exclusive). Measurement unit is
**quick_probe.py** (`notes/38`): one boot → `step_c1_ms`, `step_c8_ms`, `agg_c8_tok_s`,
`prefill_4096_tok_s`, `ttft_512_ms` + provenance. Boot budget: **A = 0 boots (attach on
quick-probe's calibration server), B = 1 boot (+1 only if the FULL-capture arm fails and the
eager fallback is needed), C = 0 boots (forbidden by quartermaster unless B wins, and then only
after lead's decision).** 3-boot/hypothesis cap respected by construction.

Status: **complete (2026-12-15 ~00:40).** Pre-registration and harness were written before any
measurement; the decision rule in §2 is frozen and only *invoked*. Outcome: L1 P2P matrix measured
(§3: topology prices bulk P2P only, +4.5 %, flat at 5 KiB); A control measured on the live TP8
server (0 boots, §4.2); **B = TP2×PP4 failed to boot** — wedged in the GDN Triton kernel warmup
after model load, KV sizing and PP-communicator warmup all succeeded (§4.4). Outcome class
**INVALID** → **TP8 stands** (§5). No C. Total cost: 1 boot of the 3-boot cap.

---

## 1. The topology the engine does not see

`lspci -tv` on this box (captured 2026-12-14 22:56; the P2P probe re-captures it into its run
directory `results/<date>/p2p/<run>/lspci-tv.txt`) shows **4 root complexes, each with one Microchip
PM40052 Switchtec fanout switch and exactly 2 MI50s behind it**:

```
0000:00 (CPU0) 03.1 -> 00.0-[02-09] -- 00.0-[03-09]/[04-06]/[05-06]/[06]  GPU  (BDF 06:00.0)
                                     \- 01.0-[07-09]/[08-09]/[09]        GPU  (BDF 09:00.0)
                 \- 00.1  Microchip PM40052 Switchtec PFX 52xG4 Fanout
0000:40 (CPU1) 01.1 -> ...                                            GPU 45:00.0, 48:00.0
0000:80 (CPU2) 03.1 -> ...                                            GPU 8A:00.0, 8D:00.0
0000:c0 (CPU3) 01.1 -> ...                                            GPU C5:00.0, C8:00.0
```

rocm-smi → HIP index mapping (`rocm-smi --showbus`, same capture):

| HIP idx | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| BDF | 06 | 09 | 45 | 48 | 8A | 8D | C5 | C8 |
| switch | **0** | **0** | **1** | **1** | **2** | **2** | **3** | **3** |

So `switch(i) = i // 2`: **4 same-switch pairs (0-1, 2-3, 4-5, 6-7)** and 24 cross-switch ordered
pairs. `rocm-smi --showtopo` reports a flat 2-hop / weight-40 matrix for every pair — it does not
model the switch layer, so it cannot be used to answer this question; the lspci tree is ground
truth. Note `notes/01` §4.5 (a previous, uncontrolled run) already hints at the split:
GPU0→GPU1 copy 28.45 GB/s vs GPU0→GPU2..7 27.2–27.4 GB/s.

### Why it matters for the shard layout

TP8 puts every layer's all-reduce on a **cross-switch 8-rank ring**; 27/28 ordered pairs are
cross-switch, and `notes/37` lever ③ prices the 96 ARs at ~6.5 ms of the 22.0 ms step. TP2×PP4
would put each **TP group (ranks 0-1, 2-3, 4-5, 6-7) on one switch** (vLLM rank = pp_rank*tp +
tp_rank, and the GPU↔rank assignment is the HIP index order), so every TP all-reduce becomes a
2-rank same-switch collective. PP handoffs (rank 0↔2, 2↔4, 4↔6) remain cross-switch, but they are
1 message per stage per step, not 24 per layer.

**But the L1 matrix (§3) prices that placement:** same-switch is only +4.5 % on bulk (64 MiB) P2P
and **exactly flat at the 5 KiB collective message class** (26.69 vs 26.82 µs). So the switch
layer cannot be the reason a TP8 all-reduce costs ~68 µs; the surviving mechanisms are rank-count
latency (8 → 2 ranks) and the replicated-tensor traffic/compute. §3.2 states this explicitly; the
A/B in §4 is decided on those two, not on topology.

---

## 2. PRE-REGISTERED decision rule (frozen 2026-12-14 ~23:00, before any measurement;
gates (3) added 23:14, both timestamps precede the first data point by design)

**Question.** Does TP2×PP4 replace TP8 as the serving config? Primary axis = c8 aggregate
throughput; secondary = single-stream latency and numerics.

**Inputs (only these).** `bench/quick_probe.py` rows for A (= currently-shipped TP8 control) and B
(= TP2×PP4 + `VLLM_GFX906_PP_WARMUP=1`, zero expert offload, **same env as A in every other
respect**, same `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`
when legal), on the **same committed tree SHA X and the same rebuilt `_C.abi3.so`**, same image
`gfx906-py:v2`, same frozen `max-model-len 262144 / max-num-seqs 8 / max-num-batched-tokens 4096 /
gmu 0.90`.

**Pre-data amendment (23:52, before the A row exists):** the lead adopted the MULTIVEC arm into the
shipped config tonight, so A boots with `VLLM_GFX906_Q8_MULTIVEC=1` (reval2's arm3; quick-probe's
calibration boot `probe-mv`). B therefore mirrors it: the B env is exactly A's env **plus
`VLLM_GFX906_PP_WARMUP=1`**, nothing else. A's c8 step is then expected in the MULTIVEC band
(~57 ms) rather than the pre-adoption ~60 ms; the comparison is still A-vs-B on the same env.

**Outcome classes (mutually exclusive, checked in this order):**

| class | condition | action |
|---|---|---|
| **INVALID** | B never answers / PP communicator deadlock / wedge > 15 min after boot / provenance line missing / A and B provenance differ in something other than (tp,pp,env PP_WARMUP) | record the failure mode; TP8 **stays** (the status quo needs no defence); no re-boot beyond the budget |
| **LOSS** | `agg_c8(B) <= agg_c8(A)` (i.e. B is not faster at all) | close the question: **TP8 stays**; B may never be re-proposed without new evidence |
| **EAGER-ONLY** | B only boots with `--enforce-eager` (FULL decode capture fails) and `agg_c8(B) <= agg_c8(A)` | as LOSS, and record that PP+cudagraph is not viable on this tree |
| **THROUGHPUT-WIN** | `agg_c8(B) > 1.15 × agg_c8(A)` **AND** numerics gate passes **AND** `step_c1(B) <= 1.5 × step_c1(A)` | propose **TP2×PP4 as the throughput serving config** (c≥4), **TP8 kept for low-latency single-stream** (c1). Escalate to lead; do not start C on our own. |
| **THROUGHPUT-ONLY** | `agg_c8(B) > 1.15 × agg_c8(A)` **AND** numerics passes **BUT** `step_c1(B) > 1.5 × step_c1(A)` (or `ttft_512(B) > 2 × A`) | same proposal but explicitly two-config: PP only for the high-concurrency/throughput endpoint, TP8 for interactive single-stream. |
| **MIXED/LOSS** | any 1.15× miss, or numerics fail, or prefill collapse (see below) | TP8 stays; record B's number as the measured cost of PP serialisation |

**Numerics gate (A vs B, run on the live server, same prompts, greedy):**
1. teacher-forced prompt PPL on `bench/prompts/generated/short_512.json` — relative difference vs
   A **≤ 2 %**;
2. c1 greedy canary 128 tokens: first divergence position vs A ≥ 64 **or** token match rate ≥ 95 %
   (cross-layout arithmetic reorders reductions, so *bit-identical* is not required and would be a
   false gate; a degenerate model diverges immediately);
3. **teacher-forced NLL on a fixed continuation (added 23:14, before any data)** — A's 128-token
   greedy canary is re-scored *under B* (teacher-forced prompt_logprobs) and compared with A's own
   NLL of the same sequence; relative difference **≤ 2 %**. This is the layout-insensitive numeric
   check: a cross-layout reduction-order change can flip a near-tie greedy token (which would make
   the c1 token-id gate fail for a numerically fine engine), but it cannot move the NLL of a fixed
   sequence by 2 %;
4. c8 intra-stream consistency: 8 concurrent identical requests produce identical token sequences
   within the batch. **Downgraded to a diagnostic after the A measurement (00:07): the control
   itself fails it** — A's 8 identical greedy streams split into 3 sequences from token ~5 onward
   (all 64 tokens, no errors). Batch-position/chunked-prefill numerics make row-to-row bit identity
   a non-property of this engine, so it cannot discriminate a layout; gates (1) and (3) are the
   real numeric gates. (B never produced data, so this downgrade has no bearing on the decision.)
5. no request error / timeout / empty output.
Any failure ⇒ numerics gate fails ⇒ B is not proposed. The c1 token-id check (2) is reported but
is the *weak* gate for a cross-layout comparison; gate (3) is the strong one.

**Prefill note (reported, not gating the 15 % rule).** Under PP the prefill of a single request
serialises across 4 stages, so `prefill_4096_tok_s` and `ttft_512` are *expected* to be worse
(compute-bound prefill has no pipeline overlap at c1). They are reported as the price of the
layout; they are not allowed to veto a c8 throughput win, but they are the reason the proposal is
two-config rather than a wholesale replacement.

> **Correction (lead, 2026-12-15 07:30, after the user asked about PP microbatch).** The
> "prefill serialises across 4 stages" assumption above is **too pessimistic / only true at
> default settings and short prompts**. This fork *does* have PP prefill microbatching:
> `PPMicrobatchCap` (`vllm/v1/core/sched/pp_utils.py:14`, created `scheduler.py:451`, applied
> `:779`) caps each PP step's token budget at `max(pp_microbatch_min_tokens,
> num_prefill_lookahead, ceil(prefill_backlog / pp_size)) + decode_tokens`, so a prefill backlog
> is split into chunks that fill every stage. `pp_microbatch_min_tokens` defaults to **4096**
> (`vllm/config/scheduler.py:127`; `--pp-microbatch-min-tokens`), requires `pp_size > 1` +
> chunked prefill. Consequences: **(a)** a **4k prompt is NOT split at default** (backlog/4 =
> 1024 < 4096 → cap 4096 → one batch through 4 stages serially → the serialisation prediction
> holds *at default*), but **`--pp-microbatch-min-tokens 1024`** would split it into 4×1024
> pipelined chunks; **(b)** a **long prompt is split automatically** (131k → 4×32768 → the 4
> stages overlap) → "single-request prefill serialises" is wrong as a blanket statement;
> **(c)** decode also pipelines: `max_concurrent_batches = pp_size` ("PP requires PP-size
> concurrent batches to fill the pipeline", `vllm/config/vllm.py:731`) → a request's tokens can
> be in flight across stages (the c1 "ITL ≈ one 12-layer stage tick" prediction was based on
> this). **None of this was measured** — B never booted (GDN warmup wedge), so the "2–4× worse"
> row below is a pre-registered *prediction contingent on default settings*, not a result. A
> retry with `--pp-microbatch-min-tokens 1024` + an env-gated `qwen_triton_warmup` skip (1 boot)
> would be the clean test. If `prefill_4096_tok_s(B) < 0.4 × A`, note it
explicitly as a serving risk.

**What is NOT allowed after seeing data:** moving the 15 %, changing the 1.5× c1 guard, declaring
"approximately equal" without the class table, or re-running B more than the 1-eager-fallback.

### 2b. Predictions (written before any measurement — to be scored, not edited)

| quantity | A TP8 (known) | B TP2×PP4 predicted | basis |
|---|---|---|---|
| per-token per-rank weight traffic | 2.766 GB | **≈1.79 GB (−35 %)** | HC replicated over 8 ranks in A vs 2 ranks × 12-layer residency in B (`notes/37` §2: HC=1.303 GB) |
| c8 aggregate | 133–140 tok/s (step 57–60 ms) | **+15…+55 %** (step 37–50 ms) if c8 is bandwidth-bound: 2.766/1.79=1.55× is the ceiling, fixed per-tick cost the floor | note 37 §3: c8 re-streams weights 5–8×, so bytes dominate |
| c1 step | 22.0 ms | **0.5…1.5×** — pipeline lets one request have up to `max_concurrent_batches=4` tokens in flight, so ITL ≈ one 12-layer stage tick, and a stage reads ~0.65× the bytes of the full 48-layer TP8 step, with 24 two-rank ARs instead of 96 eight-rank ARs | `vllm/config/vllm.py:731`; note 37 §5 decomposition |
| prefill@4k / TTFT@512 | 1668 t/s / 494 ms | **2–4× worse** ~~(single-request prefill serialises across 4 stages; no overlap at c1)~~ — **contingent on defaults**: `PPMicrobatchCap` splits a backlog only when `backlog/pp_size > pp_microbatch_min_tokens` (default 4096) → 4k not split at default, `--pp-microbatch-min-tokens 1024` would pipeline it; long prompts split automatically (see the correction block in §2). **Never measured (B never booted).** | PP semantics + microbatch cap; reported as the price, not a veto (§2) |
| PP+cudagraph | n/a | capture may fail; then B is measured eager (EAGER-ONLY class) | RCCL P2P capture in a HIP graph is the open risk page for this layout |
| P2P matrix | — | same-switch edge small (+3–5 %) at 64 MiB; 5 KiB latency is the number that matters | `notes/01` §4.5 |

If B lands in the LOSS class, the expected cause is precisely that the `-35 %` byte saving is
smaller than the pipeline fill/handoff cost at the concurrency the probe measures — in that case
the number to quote is the measured B/A ratio, and the topology question stays open only for
rank mapping inside TP8 (lever ③).

---

## 3. L1 — pairwise P2P matrix (PROBE lane, engine-free, 8 GPUs just for the copy pairs)

Method: `scratch/sh_peer_matrix.py` — all **56 ordered pairs** of the 8 leased GPUs × four message
sizes: **64 MiB** (bulk bandwidth), 1 MiB, **64 KiB**, and **5 KiB** (the size class of the TP
all-reduce message: 2560 fp16 = 5120 B — the number that actually prices lever ③ and a PP stage
handoff). `dst.copy_(src, non_blocking=True)` = the peer-copy path (hipMemcpyPeer; `notes/01` §4.5
measured 27–28 GB/s here), 3 rounds × {20, 200, 2000, 4000} back-to-back copies, median;
per-copy latency includes host enqueue. 2 s of 64 MiB peer copies are run first to take the box
out of its idle clock state. Switch grouping is computed from the BDF bus byte
(`switch = bus // 0x40`, matching the lspci tree: 06/09→0, 45/48→1, 8A/8D→2, C5/C8→3), with
`rocm-smi --showbus` and `lspci -tv` captured in the same run; HIP↔BDF↔switch mapping is printed
and asserted against `phys//2`. Significance is a Welch z on the per-pair means (4 same-switch vs
24 cross-switch unordered pairs), not a hand-picked percentage; both bandwidth (GB/s) and latency
(us/copy) directions are reported. No engine running; all other probe containers removed;
`rocm-smi` 0 % before the run (quartermaster gate). Solo 8-GPU window, 44 s wall, lease released
and 0 % verified immediately after.

**Prediction (written before the run).** `notes/01` §4.5's uncontrolled run (GPU0→GPU1 28.45 vs
GPU0→GPU2..7 27.2–27.4 GB/s at 256 MiB) suggests a *small* same-switch bandwidth edge (+3–5 %).
A large effect would mean the PM40052 uplink is the bottleneck; a flat matrix would mean per-link
bandwidth is not the topology cost and the 6.5 ms TP8 all-reduce is ring/latency, not switch,
dominated.

**Harness bug found and fixed (kept for the next reader).** The first run
(`results/2026-12-14/p2p/20261214T154722Z/`, **INVALID**) used `torch.cuda.synchronize()` with no
argument, which synchronises only the *current* device (GPU0). For 42 of the 56 ordered pairs the
copy was enqueued on another device's stream, so the timer measured **enqueue latency only** —
it produced 3.1 TB/s for a 64 MiB peer copy, physically impossible on PCIe 4.0 x16 (the lead
caught it from the raw matrix). Fix: `synchronize()` **every** device around each timed block
(helper `sync_all()`), plus the existing 56/56 peer-copy correctness checksums (64 KiB int16
round-trip). The corrected run reproduces the `notes/01` anchor 27–28 GB/s, which is the harness
sanity gate. Both artifacts are kept; only the corrected one is quoted.

### 3.1 Result — corrected run (`results/2026-12-14/p2p/20261214T154952Z/`)

| size | same-switch GB/s (n=8) | cross-switch GB/s (n=48) | same/cross | Δ | z | us/copy same | us/copy cross |
|---|---:|---:|---:|---:|---:|---:|---:|
| **64 MiB** | **28.174** | **26.973** | **1.0446** | **+4.5 %** | **+141.6** | 2381.9 | 2488.0 |
| 1 MiB | 14.153 | 14.416 | 0.9817 | −1.8 % | −10.7 | 74.09 | 72.74 |
| 64 KiB | 2.269 | 2.352 | 0.9646 | −3.5 % | −22.1 | 28.89 | 27.87 |
| **5 KiB** | 0.192 | 0.191 | 1.0048 | +0.5 % | +2.1 | **26.69** | **26.82** |

The four same-switch pairs are individually indistinguishable from each other and identical in
both directions at 64 MiB: `0↔1 28.176/28.176`, `2↔3 28.163/28.170`, `4↔5 28.174/28.181`,
`6↔7 28.179/28.176` GB/s. Cross-switch pairs span 26.90–27.20 GB/s. The +4.5 % is not a GPU0
artifact: excluding GPU0 gives the same ratio (1.0449), and only-GPU0 pairs give 1.0436; the
directional means (→GPU0 27.17, GPU0→ 27.17, other 27.14) show no direction effect.

### 3.2 Verdict — what the topology prices and what it does not

1. **The switch layer is real for bulk transfers: +4.5 % at 64 MiB.** Same-switch pairs are
   measurably faster, exactly as the lspci tree predicts, and it reproduces the historical
   `notes/01` hint. This is the number to quote for anything that moves ≥1 MiB per message.
2. **At the collective/handoff message class it is completely flat.** At **5 KiB** the per-copy
   latency is 26.69 µs (same-switch) vs 26.82 µs (cross-switch), ratio 0.995; at 64 KiB and 1 MiB
   same-switch is even ~2–4 % *slower*. **The TP all-reduce (5120 B) and the PP stage handoff
   (~5 KiB) do not see the switch layer at all.**
3. **Therefore the topology argument for TP2×PP4 does not survive as a bandwidth argument.** The
   measured 6.5 ms TP8 all-reduce cost cannot be attributed to cross-switch links — at the message
   size it uses, the links are identical. What survives for the A/B is:
   (a) **rank-count collective latency** — a 2-rank RCCL all-reduce is 43–59 µs vs 68–80 µs at
   8 ranks (`notes/01` §9.2; a rank-count effect, placement-independent), and TP2×PP4 replaces
   96 eight-rank ARs with 24 two-rank ARs per stage-tick;
   (b) **replicated-tensor traffic/compute** — HC is replicated per rank: 42.2 TFLOP aggregate
   replicated HC work per 4096-token prefill pass at TP8 vs 10.6 TFLOP at TP2×PP4 (4×), and
   −35 % per-token per-rank decode bytes (2.766 → ~1.79 GB); this is a *throughput* argument, not
   a c1-TTFT one (corrected framing, `notes/33` §8.5).
   The A/B below decides on (a) + (b) with PP serialisation as the counterweight.
4. **Pricing for `notes/37` lever ③ (fuse 96 ARs → 48):** unchanged in mechanism, but this matrix
   says the win comes from halving *collective count/latency*, not from avoiding switch crossings;
   do not justify that lever with topology.

---

## 4. L3 — A/B comparison

### 4.1 Provenance and binary identity (both arms on one rebuilt binary)

| field | A (TP8, shipped+MULTIVEC) | B (TP2×PP4, mirror+PP warmup) |
|---|---|---|
| run | attach on quick-probe's calibration server, scoreboard row 3, 00:07:11 | own boot, container `qwen38-ab-shardB-8103`, 00:09:06 |
| tree SHA at boot | `83f4699d10` | `762acb2944` |
| engine-code delta between the two SHAs | — | **empty** (`git diff --stat 83f4699d10 762acb2944 -- . ':(exclude)docs'` = 0 files); both docs-only after the frozen build `c81c19213c` |
| `_C.abi3.so` sha256 / mtime | `7d9d98feac9d…` / 2026-12-14 23:41:22 | same file, same hash (no rebuild between boots) |
| `_rocm_C.abi3.so` sha256 / mtime | `e56579e814b8…` / 2026-12-14 23:38:10 | same |
| `bin_stale` | 0 (scoreboard `binary_c=7d9d98feac9d`) | 0 (verified by hash before boot) |
| env_delta | `VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1` | **A's full string + `VLLM_GFX906_PP_WARMUP=1`**, nothing else |
| flags | `--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]` | `--tensor-parallel-size 2 --pipeline-parallel-size 4 --cpu-offload-gb 0` + the same `-cc.*` block |
| `Model loading took` | 20.31 GiB ×8 ranks | **15.81 GiB (6 ranks) / 16.14–16.16 GiB (PP0 ranks)** — **−4.2…−4.5 GiB/rank** |
| `Estimated … offload` | none (zero expert offload) | none (zero expert offload; `--cpu-offload-gb 0` explicit) |
| `GPU KV cache size` | **584,612 tokens** (2.23× at 262,144) | **3,623,481 tokens** (13.82×) — engine-reported; see caveat §4.4 |
| available KV memory / rank | 7.19 GiB | 11.55 GiB |
| tp / pp | 8 / 1 | 2 / 4 |
| PP stages | — | 4 (`pipeline_parallel_size=4` in the engine config line) |
| `max_concurrent_batches` | 1 | **4** (= `pp_size`, `vllm/config/vllm.py:731`; async scheduling off) |
| PP communicator warmup | n/a | **`gfx906 PP warmup: stage P2P and broadcast communicators materialised` 00:14:40** — `notes/22`'s fix still holds on the current tree |
| cudagraph | `Capturing CUDA graphs (FULL): 4/4`; final `Graph capturing finished in 3 secs, took 0.06 GiB` ×8 | memory-profiling capture `2/2` + `Graph capturing finished in 4–6 secs, took 0.08–0.12 GiB` ×8 — **the final capture after kernel warmup was never reached** |
| all-reduce backends | `Using []` for `tp:0` (RCCL process group) | `Using ['CUSTOM']` for `tp:0` (TP=2 selects the CUSTOM backend; a real A/B difference to note, not shown to matter here) |
| boot result | **ready**, measured | **FAILED TO BOOT — wedged in `qwen_triton_warmup()`** (§4.4) |

### 4.2 Ladder (quick_probe canonical set)

A was measured twice on the same live server: quick-probe's own calibration row and my attach row.
They agree to <0.3 %, so A is a solid control.

| metric | A TP8 (shardA row, 00:07:11) | B TP2×PP4 | B/A |
|---|---:|---:|---:|
| `step_c1_ms` (pure decode, c1) | **21.98** | — (no ready server) | — |
| `step_c8_ms` (pure decode, c8) | **56.74** | — | — |
| `agg_c8_tok_s` (= 8000/step_c8) | **141.0** | — | — |
| `prefill_4096_tok_s` | **1669** | — | — |
| `ttft_512_ms` | **495.6** | — | — |

(quick-probe's independent calibration row on the same server: 21.97 / 56.87 / 140.7 / 1663 / 497.)

**B has no row: it never reached `/v1/models`.** The pre-registered rule's outcome class is
**INVALID** (boot failure), which maps to "TP8 stays" without needing a performance verdict.

### 4.3 Numerics

| check | A | B |
|---|---|---|
| teacher-forced prompt PPL (short_512) | 1.23188 | — |
| c1 greedy canary (128 tok) | 128 ids captured (`logs/44_shard/A.json`) | — |
| teacher-forced NLL on a fixed continuation (A's canary) | 0.16044 nats/tok | — |
| c8 8-stream bit identity | **False** (3 distinct sequences, all 64 tok, no errors) → diagnostic only, §2 gate 4 | — |
| errors/timeouts | none | — |

Because B produced no server, the numerics gate was never exercised. A's own data is kept so a
future retry has a same-tree reference (`logs/44_shard/A.json`, tag `A`).

### 4.4 The failed B boot — evidence, and what it still establishes

Boot timeline (`logs/ab/shardB-8103.log`, boot 00:09:06):

| time | phase | result |
|---|---|---|
| 00:09:15 | startup args: `pipeline_parallel_size=4`, `tensor_parallel_size=2`, `cpu_offload_gb=0.0`, `cudagraph_mode=FULL_DECODE_ONLY`, capture sizes [1,2,4,8] | config accepted |
| 00:09:54 | all-reduce backends: `Using ['CUSTOM']` for `tp:0`, `[]` for `pp:0`/`ep:0` | differs from A's `[]` (TP=2 selects CUSTOM) |
| 00:11:50–00:12:27 | `Model loading took 15.81–16.16 GiB` ×8 | fits with zero expert offload |
| 00:13:5x–00:14:23 | memory-profiling capture: `Graph capturing finished in 4–6 secs, took 0.08–0.12 GiB` ×8 | **cudagraph works under PP** |
| 00:14:29 | `GPU KV cache size: 3,623,481 tokens` (13.82×); available KV 11.55 GiB | KV sized |
| 00:14:30–40 | RCCL 2-rank P2P communicators lazily created (rank 0..7 warnings) then `gfx906 PP warmup: … materialised` | **PP comm warmup works** |
| 00:14:40–49 | `kernel_warmup()`: JIT warmup 0.00 s; all 8 workers log `qwen_triton_warmup.py:408 "Warming up Qwen GDN Triton kernels"`; last per-worker lines are `_ll_router_common.py:28 cuteDSL … disabled` | start |
| 00:15:31 / 16:31 / 17:31 | EngineCore `shm_broadcast.py:878 “No available shared memory broadcast block found in 60 seconds”` ×3 | workers never reply |
| 00:14:4x–00:18:28 | **GPU4 (rank4 = `PP2_TP0`, pid 222) pinned at 100 %, other 7 GPUs idle**; no traceback, no dmesg reset | wedge |
| 00:18:28–31 | killed by the experiment's own capture-stall guard (240 s after the first `Capturing CUDA graphs` line; boot 562 s of a 900 s budget) | **1 boot of 3 spent** |

**Diagnosis.** The wedge is inside `qwen_triton_warmup()` (`vllm/model_executor/warmup/
qwen_triton_warmup.py`), called unconditionally from `kernel_warmup()` (`kernel_warmup.py:314`)
after the PP warmup and before the *final* `capture_model()`. A ran the identical warmup sequence
and completed it within a few seconds (its final graph capture is logged at 16:04:10→16:04:15);
under TP2×PP4 one rank spins a GPU at 100 % while the others wait, which reads as a launched
warmup kernel hanging (not a Triton compile storm: a compile would burn host CPU, and the
handles/pids showed one GPU spinning).

A secondary difference worth naming: TP=2 selected the `CUSTOM` all-reduce backend for its TP
groups (`Using ['CUSTOM']`), while A's TP8 groups use `[]` (RCCL process group). The warmup
functions are local kernels, so this is not the primary hypothesis — but a future bisect should
also add `--disable-custom-all-reduce` as a one-flag control, because a warmup-time collective
mismatch cannot be excluded from the log alone.

**Would the eager fallback have helped? No — so it was deliberately not spent.** `--enforce-eager`
only clears `kernel_config.enable_jit_warmup`, which already finished in 0.00 s; `kernel_warmup()`
is called unconditionally (`gpu_worker.py:1636`) and `qwen_triton_warmup()` runs inside it
regardless. The fallback would re-enter the same code and is predicted to wedge identically. That
is a code-reading prediction, stated as such.

**What the failed boot still establishes (worth keeping):**
1. **Zero-offload TP2×PP4 fits the GPU: 15.81–16.16 GiB/rank vs TP8's 20.31 GiB/rank** — i.e.
   **−4.2…−4.5 GiB/rank**, the replication saving predicted by the ledger (HC and the other
   replicated tensors are held for 12 layers instead of 48). This is the first direct measurement
   of the memory side of the layout argument.
2. **KV memory/rank 7.19 → 11.55 GiB (+61 %)** — a serving-capacity benefit that is real at the
   memory level. The engine's `3,623,481 tokens` (13.82×) should **not** be quoted as a 6.2×
   capacity win yet: it is exactly 4× the ~0.94 M tokens expected from 11.55 GiB at TP8's
   per-token KV rate (12.9 KB/rank), i.e. it matches `pp_size`, so vLLM's PP token accounting
   needs verification before anyone promises 6.2× concurrency.
3. Both hard blockers of the historical PP work are **gone on the current tree**: `notes/22`'s
   communicator deadlock (PP warmup line) and PP+cudagraph capture (profiling capture 2/2, 4–6 s).
   The remaining blocker is the GDN warmup wedge — an engine bug, not a layout property.

**Diagnostic plan for a future retry (cheap, Python-only, no rebuild):**
1. Worktree patch: env-gate the `qwen_triton_warmup(...)` call (`if os.getenv(
   "VLLM_GFX906_SKIP_QWEN_TRITON_WARMUP","0") != "1": ...`) — it is pure Python, so one boot tells
   us whether skipping that warmup lets PP4 reach ready (first-token JIT cost goes up; acceptable
   for a probe). **Pre-registered retry gate: 1 boot; if it reaches ready, immediately run the
   canonical probe + numerics; else close the layout question for good.**
2. If confirmed, bisect the six `_warm_*` calls in `qwen_triton_warmup.py` (gated rms-norm,
   causal-conv1d fwd, fused post-conv, fused sigmoid gating delta-rule update, state
   gather/scatter, MTP path) — each is one line to gate, same worktree.
3. During the hang: `py-spy dump --pid 222` (or whichever rank owns the spinning GPU; map with
   `rocm-smi --showpids`) and `dmesg` — this distinguishes host-blocked-on-kernel from a
   compile/CPU stall, which the 100 % GPU + idle peers already suggests.
4. Do **not** expect `VLLM_GFX906_FLA_SINGLE_CONFIG` to help: the pin covers FLA chunked-prefill
   autotune, not these warmup kernels.
5. One-flag secondary control: `--disable-custom-all-reduce` (B's TP groups selected the `CUSTOM`
   backend where A's use `[]`). Cheap to include in the same retry boot's flag set only if the
   first (skip-warmup) probe does not already identify the locus.
6. Tooling traps for the retry (from `quick-probe`, 2026-12-15): (i) **do not pass `--check` on a
   MULTIVEC-only A′/B′** — the 54.5–56.5 ms c8 reference band is pinned to the two-flag canonical
   env, so a correctly measured MULTIVEC-only mirror (~56.7–56.9 ms) will intentionally read
   out-of-band; compare A′ vs B′ rows directly (and their rep spread). (ii) `--no-gdn` gives the
   one-boot MULTIVEC-only mirror and auto-labels the row `probe-mv`; with the rest of the env
   identical its `env_sha` should equal this A row's `c35804da`.

### 4.5 Post-decision baseline update (00:51, after the B failure — does not change the verdict)

While this note was being written, the team adopted a **second flag into the canonical env**
(`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`, next to the already-adopted `VLLM_GFX906_Q8_MULTIVEC=1`) and
booted the new canonical TP8 reference (`results/scoreboard.csv`, label `kfusion-gdn`, utc
2026-12-14T16:51Z, boot mode): tree `41b5b24f87`, `env_sha=83b30def`, binary
`_C.abi3.so b4fe2226cb37` (the 00:27 combined build), KV 584,612:

| current canonical TP8 row | value |
|---|---:|
| `step_c1_ms` | **21.43** |
| `step_c8_ms` | **55.58** (agg 143.94 tok/s) |
| `prefill_4096_tok_s` | 1666.5 |
| `ttft_512_ms` | 492.6 |

**This does not change anything in §4/§5.** A was the *correct* control for the B attempt: both
arms were to run on one binary (`7d9d98feac9d`) with the env mirrored exactly (MULTIVEC-only +
PP warmup for B). B never produced a server, so no cross-env comparison was ever made; the
INVALID class rests on the boot failure, not on a number. For the record: the current canonical
TP8 baseline is ~2 % faster at c8 than tonight's A control (55.58 vs 56.74 ms), so any future
shard-layout retry must mirror the **then-current** canonical env and repeat the A′ control on the
same binary/env as B′ (the scoreboard's `env_sha`/`env_delta`/`binary_c` columns make that
auditable — this is exactly the discipline `notes/38` now spells out).

---

## 5. Decision and recommendation

**Class: INVALID** — B never became a running server, which satisfies the first condition of the
pre-registered INVALID row ("B never answers"). The same row's "wedge > 15 min" is a *sufficient*
condition for waiting, not a requirement: the experiment's own stall guard fired at 9m22s after
4 min with zero new information, consistent with the boot contract's no-new-information rule.
Per the rule: **TP8 stays as the serving config. There is no evidence to switch layouts.**

### 5.1 Recommendation

1. **Serving config unchanged: TP8 (8 ranks) + the adopted flags** (`notes/29` §P env +
   `Q8_MULTIVEC=1`, and — after this A/B — also `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`). Measured
   controls: at A/B time (MULTIVEC only) c1 step **21.98 ms**, c8 **56.74 ms**, **141.0 tok/s**,
   prefill@4k **1669 t/s**, TTFT@512 **495.6 ms**; current canonical two-flag row (§4.5):
   **21.43 / 55.58 ms / 143.94 tok/s / 1666.5 t/s / 492.6 ms**.
2. **Close the topology argument.** The L1 matrix rules out the switch-locality story as a reason
   for TP2×PP4: same-switch is +4.5 % on bulk P2P and identical at the 5 KiB class the collectives
   use. Do not justify shard changes with `lspci` topology; the surviving arguments are rank-count
   collective latency and replicated-tensor traffic/compute.
3. **Do not re-propose TP2×PP4 on performance grounds until the GDN warmup wedge is fixed**; a
   retry is technically cheap (Python-only gate + 1 boot, within the 3-boot/hypothesis cap) and is
   the only way the two surviving arguments can be tested end-to-end.
4. **Where the layout question would pay if it ever works:** −4.2…−4.5 GiB/rank of weights
   (measured), +61 % KV memory/rank (measured), 4× less aggregate replicated-HC prefill compute
   (moerepack's arithmetic, `notes/33` §8.5, throughput-only), 2× fewer ranks in every TP
   collective. Counterweight unchanged: 4 serial PP stages on a single request.
5. **Immediate retuning is unaffected:** `notes/37` lever ③ (fuse 96 ARs → 48) is a
   collective-count/latency lever, not a topology one (see §3.2); the MULTIVEC adoption already
   moved c8 step from ~60 to 56.7 ms.

### 5.2 Predictions, scored

| prediction (§2b) | outcome |
|---|---|
| P2P: small same-switch edge at 64 MiB, flat at 5 KiB | **correct** (+4.5 % / 0.995×) |
| per-token per-rank bytes 2.766 → ~1.79 GB (−35 %) | **direction confirmed on the memory side** (weights −4.2…−4.5 GiB/rank, KV +61 %); the decode-traffic consequence untested |
| c8 aggregate +15…+55 %; c1 step 0.5…1.5× | **untested** — B never reached ready |
| prefill@4k / TTFT 2–4× worse (PP serialisation) | untested |
| PP+cudagraph may fail | **did not fail** in the profiling capture; the boot died later, in the GDN warmup |

---

## 6. Raw artifacts

* P2P valid run: `results/2026-12-14/p2p/20261214T154952Z/` (matrix.json, matrix.md, lspci-tv.txt,
  rocm-smi-bus.txt, env.json). Invalid first attempt (harness bug, kept for the record):
  `results/2026-12-14/p2p/20261214T154722Z/`.
* A ladder row: `results/scoreboard.csv` label `shardA` (utc 2026-12-14T16:07:11Z) +
  `results/quick_probe/20261214T160711503056-attach-83f4699d10f5.json`.
* A numerics: `logs/44_shard/A.json`, `logs/44_shard/A.quick_probe.out`, `logs/44_shard/A.numerics.out`.
* B boot (failed): `logs/ab/shardB-8103.log` (+ `.meta.txt`, `.restart.out`), container
  `qwen38-ab-shardB-8103`; guard script `scratch/sh_b_boot.sh`.
* Harnesses: `scratch/sh_peer_matrix.py`, `scratch/sh_p2p_run.sh`, `scratch/sh_measure.sh`,
  `scratch/sh_numerics.py`, `scratch/sh_report.py`.
* Boot cost: A = 0 boots (attach; quick-probe's slot), B = 1 boot (eager fallback deliberately not
  spent — §4.4), C not run. Total hypothesis cost 1 boot of the 3-boot cap.

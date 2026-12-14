# 21 — Living optimization log (autonomous loop)

Started 2026-12-13 23:56. Owner: coordinator (`lead`). Goal: drive vLLM on 8x MI50 for
Qwen3.8-Flash-Next Q8_0 from "loads but does not token" to the hardware roofline, one solved
bottleneck at a time.

## Ground rules for this phase (learned the hard way)

1. **One worktree per agent.** `scratch/wt-<name>` created with `git worktree add` from `gfx906-opt`
   plus symlinks to the built `vllm/*.so`. Python edits are isolated; nobody breaks anybody's boot.
   Only the coordinator merges into `gfx906-opt`.
2. **Default-OFF** for every unvalidated switch. The tree must always `import vllm` and boot.
3. **One 188 GB load at a time.** Two concurrent loads OOM (measured).
4. **Boots are the expensive unit** (~5-7 min + 2 min test). Every experiment must state the
   decision it could change *before* it runs.
5. Every result goes in a note with the exact command. Negative results are results.

## Current known blockers (2026-12-13 23:56)

| id | blocker | status | next action |
|---|---|---|---|
| B1 | GDN prefill wedge: Triton `_causal_conv1d_fwd_kernel` launch never retires; first host sync blocks; needs frequent drains that serialise offload staging | characterised (`notes/20`) | cadence sweep; break the dependency on staging syncs |
| B2 | TP2xPP4 PP communicator deadlock: lazy PP P2P communicator races the sampled-token broadcast on the same group | root-caused (`notes/17` §5) | pre-create P2P comms at init |
| B3 | TP4 needs ~9 GiB/rank expert offload (134 GB / 4 ranks > 32 GB), which is what makes B1's drains load-bearing | arithmetic | TP8 with padded expert intermediate (768) would need zero offload |
| B4 | Q8_0 MoE cannot shard 8 ways (640/8 = 2.5 blocks) | root-caused | TP8-pad removes it |

**Key hypothesis for the next experiment**: B1 may only bite when the in-flight window contains
MoE staging copies. A **zero-offload** configuration (TP2xPP4 once B2 is fixed, or TP8-pad) may not
wedge at all. That makes B2/TP8-pad worth more than any kernel micro-optimisation right now.

## Throughput targets (from the measured roofline)

- HBM copy 803 GB/s, read-only 769 GB/s; dot4 51.8 TOPS; fp16 26.4 TFLOPS.
- Decode, TP4: 1889 MiB/rank/token -> 2.83 ms/token -> **353 tok/s** HBM ceiling (398 at copy roof).
- llama.cpp yardstick on this box, same weights: tg128 46.2 / 41.5 / 35.3 tok/s at depth 0/32k/128k;
  pp512 857, pp4096 2190, pp131072 1728 t/s.
- So the first meaningful milestone is **> llama.cpp**; the theoretical ceiling is ~8x that.

## Log

### 23:56 — loop started
- Created goal with 40 continuation rounds; two isolated worktrees (`wt-ppcomm`, `wt-tp8pad`).
- Dispatching two independent code paths in parallel (B2 fix, B4/TP8-pad), both Python/loader level,
  each testing in its own worktree so neither can break the other's boot.

### 00:20-00:50 — B2 fixed; B1 narrowed to an interaction, not a kernel
- **B2 (PP deadlock) FIXED and merged** (`964408313d`, `VLLM_GFX906_PP_WARMUP`, default off). The
  PP stage P2P and the sampled-token broadcast communicators are now materialised during worker
  warmup, before any collective. Verified: TP2xPP4 (zero offload) produced its first token ever
  (TTFT 297 s); with the gate off it hard-deadlocked.
- **B1 is offload-independent and PP-independent**: reproduced at 16.4 GiB/rank with *zero* expert
  staging in the log. So the "zero offload will not wedge" hypothesis is refuted.
- **B1 is not a defective kernel**: standalone 100 iterations of `_causal_conv1d_fwd_kernel` at the
  real shape (dim 2560, seqlen 512, BLOCK_M 8) return in 0.20–0.24 ms each, max err 1.4e-3 vs
  `F.conv1d`. The wedge is therefore a *launch-window/interaction* effect, consistent with the
  fork's own comment about a "deep in-flight launch window".
- **TP8-pad (B4)** is loadable and numerically correct (L0 74 passed, L1 5.3e-4 vs tp1, rank 7 exactly
  zero, unpadded control NaN) but is now a hedge: it will very likely hit the same wedge. It also
  uncovered a **second TP8 alignment bug** — the shared expert's `ffn_down_shexp` down_proj shards
  its quantised K axis 640/8 = 80 = 2.5 blocks — fixed by replicating the shared expert at TP8.
- **New idea in flight**: the 8-marker drain set made TP4 complete but was slow because it
  serialises expert staging; at **TP2xPP4 there is no staging**, so the same drains should be nearly
  free. `pp-comm` is measuring that now. If it works we have a baseline config and `matrix` runs.

### 01:00-01:40 — root cause of the per-layer 5 s: **the TP all-reduce** (669 stalls, all at AR points)
Timed-marker boot (TP2xPP4, zero offload): 669 syncs > 500 ms, every one at a TP all-reduce point —
318 at the MoE TP-AR, 79 at the attention TP-AR, 108 at `out_proj` (RowParallel) — average **~4 s per
5 KB all-reduce**, GPU idle, host in `BusyWaitSignal::WaitRelaxed`. The standalone RCCL measurement for
that size is **42.9 µs** (`notes/01_runtime.md`), so the engine path is ~10^5 off.

Exonerated with measurements: Triton compiles (cache static, no clang children), PLE (one layer only),
GGUF MMQ/MoE/conv (`conv-kernel`: real 36-layer op cycle at ~9 ms/layer, 500x short), PP transport
(fixed by `964408313d`), launch-depth/shape hazards (4096-deep launches and seqlen 64..4096 all clean).

**Milestone: TP1xPP8 (zero TP collectives) is 25x faster** — TTFT 290 -> 153 s, decode 235 -> **9.4 s/token**
(median gap 8.6 s). Residual ~9 s/token = the serialized 8-stage PP chain at ~1.1 s/stage, with stacks
showing `_pp_send_work` `handle.wait()` and `recv_object`. Cold-cache confound: 16 kernels compiled
during that request, so a warm run is needed.

Next tests queued: warm-cache TP1xPP8; **TP2xPP4 + `--disable-custom-all-reduce`** (if the fork's custom
AR is the culprit, plain RCCL's 43 µs makes TP2xPP4 strictly better: 4 stages instead of 8);
`SYNC_PP` A/B to isolate the PP handoff cost.

### 02:00 — SECOND root cause: FLA GDN autotune compile storm (fixed), conv hazard unmasked
`conv-kernel` found the real explanation of the "5 s per layer": the FLA chunked-prefill kernels are
`@triton.autotune`d with **~150 variants total** (chunk_o 36, scaled_dot_kkt 27, delta_h 12,
solve_tril 16+16+12, cumsum 4+6), compiled **on the host** at first call, and **re-triggered whenever
the specialization key changes — per layer**. Standalone `chunk_gated_delta_rule`: **>120 s cold**
(watchdog-killed) and still >90 s warm with +141 cache entries per call; with the configs pinned to one
each: **0.658 s first call, then 3.8-4.2 ms**.

**Fix merged**: `ef7d0f4928` + witness `192b6cf1e3` — `fla/ops/gfx906_pin.py` pins 8 autotuners on
gfx906 (`VLLM_GFX906_FLA_SINGLE_CONFIG=0` restores full tuning). Verified in-engine: witness line
printed, `~/.triton/cache` **static at 2617 entries** through a whole boot+request.

With the compiles gone, the *second* bug is unmasked: the `_causal_conv1d_fwd_kernel` launch hazard
(`notes/20`) blocks ~100 s per stage with the GPU idle. Both bugs are real and were stacked — the
compile pauses had been draining the queue and hiding the conv hazard.

Milestone table (all zero-offload, 512-token prompt):
| config | TTFT | decode |
|---|---|---|
| TP2xPP4, pre-pin | 290 s | 235 s/token |
| TP1xPP8, pre-pin (warm) | 69.3 s | 8.8 s/token |
| TP2xPP4, **pin**, no drains | >300 s (conv hazard dominant) | — |
| TP2xPP4, pin + drains | measuring | measuring |

### 02:50 — THIRD finding: the pipeline is the cost, not the kernels
Torch profiler on TP1xPP8+pin (CPU+CUDA activities, one request):

```
rank0 top by device time:  record_param_comms 102.0 s / 16 calls        (nccl:broadcast 93.9 s / 8)
                           all model kernels   < 1 s for the whole request
rank0 prefill forward      1.043 s wall / 0.373 s GPU     broadcast spin 68.7 s
rank0 decode forward       1.02 s wall / 0.09 s GPU       broadcast spin 8.2 s
```
Standalone 2-rank latency (100 iters): **NCCL P2P 5 KiB p50 56 µs**, all-reduce 5 KiB 67 µs, Gloo
isend/recv 38 µs. So the transport is fine; the seconds are **PP pipeline serialisation** charged to the
NCCL spin kernels (a `send` that spins 2 s is waiting for a stage that arrives 2 s late), and the
profiler shows **no overlap**: every token walks the 8-stage chain, ~1 s of wall per stage against
~0.1-0.4 s of GPU work.

Conclusion: **PP with a single request is the wrong shape.** The lever is to remove PP from the serving
path — TP8 with the padded expert shards (merged, default off) + the FLA pin, which the board is
testing now.

### 04:20-05:00 — TP8 (zero offload, no wedge) and the memory-pressure ladder
TP8-pad + pin boots with **zero expert offload** at 20.29 GiB/rank and no wedge. But every
kernel-bearing segment costs a fixed ~4-13 s with the device idle. Ladder (one variable at a time,
startup forward, all 8 ranks):

| lever | per-segment | markers/s |
|---|---|---|
| baseline (`HSA_TOOLS_LIB=1`, PLE on host) | 13.4 / 14.8 / 15.5 s | 4/s |
| + PLE in VRAM (`--engram-config cpu_offload:false`, mandatory at TP8) | 8.2 / 7.7 / 8.0 s | — |
| + `HSA_TOOLS_LIB=0` (now verified safe; the old =1 workaround can be dropped) | 7.1 / 7.4 / 7.4 s | — |
| + checkpoint unmap/fadvise (`VLLM_GFX906_UNMAP_CHECKPOINT=1`) | ~5.5-6.5 s | — |
| + manual `drop_caches` | **~4 s** | **7/s** |

Measured cause of the first big win: every worker held **VmSize 227 GB vs RSS 2.7 GB** — six mmap'd
GGUF shards surviving loading (55 M page-table entries) — fixed by `ba12e4cb79`/`29c31b1781`
(madvise + close + `posix_fadvise` after `process_weights_after_loading`), witness
`VmSize 418.9 -> 242.9 GB`, 71.4 GB after the loader exits.

Rejected with measurements: host CPU contention (`HSA_ENABLE_INTERRUPT=1` no help; load 20-31 on 32
cores is real but not causal; `OMP=1` slows the load 4x), the all-reduce and all its backends
(`notes/26`), clocks (1725 MHz during the stall), queue count, the collective payload (5 KiB == 10 MB
== fixed 13.3 s in-engine), two communicators.

Open hypothesis under test: **8 workers x ~19 GB host RSS + a 188 GB page cache = permanent reclaim
pressure on a 377 GB box**, which is exactly why every memory lever helped and why the 0.6B model (no
pressure) is clean. If the ~19 GB/rank host copy of the weights is freeable, that is a ~150 GB win and
probably the end of the fixed per-batch stall.

### 05:20-06:05 — host setup requirements; two more hypotheses tested
- **Required host setup discovered and applied** (`notes/28`): `vm.compact_unevictable_allowed=0` and a
  real memlock limit (the box's hard limit was 8 MiB, so `mlock2(MLOCK_ONFAULT)` had been failing on
  every boot and `host_memory_lock.py`'s protection never ran). `infra/drun.sh` now passes
  `--ulimit memlock=-1:-1`; dockerd's own limit was raised with `prlimit`.
- **mlock A/B: negative.** With `Mlocked: 68.1 GB` in `/proc/meminfo` and every worker logging
  `mlocked 6.72 GiB … (0.00 GiB failed)`, the per-segment stall did not move (14.12 / 15.05 s vs
  13.4 / 14.8 s). So the MMU-notifier/reclaim theory is refuted, though the host setup is still
  required for correctness of the pinning path.
- Corrected measurement: in the **zero-offload** arm the pinned host shmem is **6.89 GB/worker**, not
  16.11 GB — the larger figure came from an arm that had ~15 GiB/rank of experts offloaded.
- **`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` must be raised** (default 300 s) for any run at this speed;
  the executor killed 8 workers mid-prefill on the first profiler arm.
- Live hypotheses now: VRAM-capacity/GTT migration (20.29 GiB weights + KV on a 32 GiB card under a
  0.90 cap) and per-launch cost inside the engine process (cudagraphs test queued).

### 08:00-08:40 — RESOLVED: `VLLM_DISABLE_PYNCCL=1` (now the gfx906 default) — engine is servable
The per-segment stall was the **engine's PyNccl all-reduce call path**: a fixed ~13.3 s per call,
payload-independent, in-engine only (standalone the same library is at the PCIe roof). Skipping
pynccl and using the RCCL process group turns the whole engine around:

| segment | pynccl | RCCL PG |
|---|---|---|
| `linear_attn.proj_done` | 12.6-15.2 s | **1.00 ms** |
| `linear_attn.out_proj` | 13.1-15.2 s | **0.47 ms** |
| `moe.experts_post` | 12.8-13.6 s | **0.21 ms** |
| startup forward (48 layers) | 23-30 min | **35 s** |

Landed as a **default** (`2bcc79abd6`, `pynccl_disabled()`, witness log, `VLLM_GFX906_USE_PYNCCL=1`
escape hatch), verified with a boot that sets no pynccl env at all.

**First full end-to-end numbers (TP8, zero offload, KV 599,249 tokens):**
| cell | TTFT | TPOT | decode | prefill |
|---|---|---|---|---|
| S1 512/256 | 492.9 ms | 77.6 ms | 12.93 t/s | 1039 t/s |
| S2 4096/256 | 2454 ms | 81.4 ms | 12.33 t/s | 1669 t/s |

So vLLM is now **1.21x faster than llama.cpp on pp512** and 0.76x on pp4096, but **0.28x on decode**
(12.9 vs 46.2 t/s). Decode is ~130x above its weight roofline (~0.6 ms/token), and the two candidate
costs are ~2000 launches/step and 96 all-reduces/step — cudagraphs (`notes/30`) is the next lever.

### 09:20-09:40 — cudagraphs: TPOT 77.6 -> 55.0 ms (+41 % decode); concurrency bug found
**Cudagraphs work now that pynccl is gone.** `cudagraph_mode=FULL_AND_PIECEWISE`, capture sizes
[1,2,4,8,16]: warmup 37-39 s (was 1369 s with pynccl), PIECEWISE 5/5 in 36 s then 4 s, FULL 2/2 in 2 s.
TTFT 499 ms warm (unchanged), **TPOT p50 55.0 ms, 18.2 tok/s** vs eager 77.64 ms / 12.93 tok/s. Flat
across warmup depths. Decomposition: ~22.6 ms of launch/queue overhead removed, ~6.5 ms is the 96
all-reduces, ~48 ms remains in replay + the eager piecewise side (QSA indexer / GDN core / PLE conv).

**Concurrency bug (blocks M4/M8, found by `matrix2`):** `low_latency_gemm.py` dispatches
`num_m <= 4` to `_hc_gemv_kernel`, which does `tl.arange(0, NUM_M)`; Triton refuses a non-power-of-2
arange, so **decoding exactly 3 sequences raises CompilationError and kills the EngineCore**. The
config therefore serves at most 2 concurrent sequences. Warmup windows show 4-way ~31.5 tok/s and
8-way ~44.7 tok/s aggregate — fixing this is worth more than any kernel optimisation left.

**Full baseline matrix (eager, TP8, zero offload, KV 599,249 tokens):**
| cell | TTFT | TPOT | decode | prefill | vs llama.cpp |
|---|---|---|---|---|---|
| S1 512/256 | 492.9 ms | 77.6 ms | 12.93 t/s | 1039 t/s | 1.21x pp512 |
| S2 4096/256 | 2454 ms | 81.4 ms | 12.33 t/s | 1669 t/s | 0.76x pp4096 |
| S3 32768/256 | 20.4 s | 82.0 ms | 12.25 t/s | 1603 t/s | 0.93x pp131072 |
| S4 131072/256 | 85.6 s | 81.8 ms | 12.27 t/s | 1531 t/s | 0.89x pp131072 |
| P1 131072/1 | 85.6 s | — | — | 1531 t/s | — |
| M2 2x131k | 129.3 s | 249.5 ms | 7.23 t/s | serialized prefill | — |
| M4/M8 | crashed | — | — | — | GEMV bug above |

**TPOT is depth-flat (77.6 / 81.4 / 82.0 / 81.8 ms at 512 / 4k / 32k / 128k, +5.4 % over 256x)** —
the QSA indexer is not the long-context bottleneck; the per-token cost is context-independent.

### 09:45 — arm B: decode 44.8 tok/s, matching llama.cpp; prefill already ahead
The decisive config is **`-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
-cc.cudagraph_capture_sizes=[1,2,4,8]`** — decode-only graphs *without* torch.compile:

| arm | TPOT p50 | decode tok/s | TTFT (warm) | capture |
|---|---|---|---|---|
| eager baseline | 77.64 ms | 12.93 | 492.9 ms | — |
| A: compile + `FULL_AND_PIECEWISE` | 55.0 ms | 18.2 | 499 ms | 36 s PIECEWISE + 5 s FULL |
| **B: `mode=none` + `FULL_DECODE_ONLY`, sizes [1,2,4,8]** | **22.0 ms** | **44.8** | 0.50 s | **2/2 in 9 s, 4/4 in 2 s, no Inductor** |

3.53x the eager baseline. With compile, decode is dispatched through piecewise segments *plus* eager
splitting ops, so the graph does much less work — which is why the fork's own
`use_gfx906_gguf_expert_graph` requires `mode=NONE` + `FULL`/`FULL_DECODE_ONLY`.

**Against the yardstick (same box, same weights, llama.cpp):** decode **44.8 vs 46.2 t/s (0.97x)**,
prefill **1039 vs 857 t/s at 512 (1.21x)**, 1669 vs 2190 at 4096 (0.76x), 1531 vs 1728 at 128k (0.89x).

Remaining decode budget at 22 ms: ~6.5 ms is the 96 all-reduces (30 %), ~15 ms is graph replay plus
engine per-step CPU. That is the next round (AR probe on this exact config + a replay/CPU split).

### 10:15 — arm-B serving ladder: 1/2/8 streams
| streams | pure step | per-stream | **aggregate** | vs llama.cpp 46.2 |
|---:|---:|---:|---:|---:|
| 1 | 22.0 ms | 45.6 t/s | **45.6** | 0.99x |
| 2 | 30.0 ms | 33.3 t/s | **67.0** | 1.45x |
| 8 | 131 ms | 7.6 t/s | **61.1** | 1.32x |

Two findings:
1. **The protocol cells' mean TPOT overstates decode badly** (651 ms mean vs 131 ms median ITL at M8): ~30 tokens
   per stream are emitted one-per-4096-token chunk while another stream prefills (2.5 s each). The
   scheduler admits prefills serially, so wall-clock aggregate (5.73 t/s) must not be read as serving
   throughput. That is a scheduler-policy finding in its own right.
2. **Per-step cost grows 22 -> 30 -> 131 ms from batch 1 to 8**, so aggregate peaks at 2 streams. Weights are
   shared across the batch, so this is *not* bandwidth — it is a per-sequence cost inside the step
   (host-side loop or per-sequence ops outside the graph). If the step stayed at ~22-30 ms at batch 8,
   aggregate would be ~360 t/s. **This is now the largest single opportunity left.**

### 12:30 — the four end-to-end A/B arms on the shipped config (arm B)
| arm | delta (e2e) | verdict | vs kernel-level prediction |
|---|---|---|---|
| **repack** (`Q8_REPACK_MMQ` off→on) | S2 prefill **+3.57 %**, P1 prefill **+3.03 %**, S2 TTFT **-3.45 %** | **real win** | kernel predicted +34-55 %; at TP8 the expert GEMMs are only 96 columns wide, so the repacked layout has far less to win |
| **moe_ladder** (GEMV ladder + top-k rank) | S1 decode **+2.00 %**, TPOT **-1.96 %** | **real win** | predicted +3-4 %; consistent |
| **mtp** (speculative, 2 tokens) | S1 decode **-26.4 %**, S2 **-32.4 %**, TPOT +36/48 % | **real LOSS** | speculative decode breaks the FULL decode graph (different verify-step shape), giving up the 3.53x graph win |
| shape (TP8 vs TP2xPP4) | not run | — | TP2xPP4 was 235 s/token before the pynccl fix; no longer relevant |

The MTP negative is a real result: on this stack speculative decoding costs more than it gains because it
conflicts with decode graphs. Worth recording so nobody retries it without disabling cudagraph for the
verify step first.

### 13:20 — the "batch-8 cliff" is a **>4-row model-path switch**, not the graph
Fine-grained curve (S1 512-in/256-out, shipped config, KV 584,612):

| streams | 1 | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pure step ms | 22.0 | 27.8 | 33.9 | 34.4 | **128.8** | 128.6 | 127.9 | 128.2 |
| aggregate t/s | 45.6 | 71.9 | 88.5 | **116.3** | 38.8 | 46.7 | 54.8 | 62.4 |

**Controls:** with `cudagraph_capture_sizes=[1,2,4]` the 5+ rows run eager and the cliff is unchanged
(c5 = 120.1 ms, c8 = 134.6 ms vs graph c4 = 34.4 ms) ⇒ **not a graph artefact**. Steady 8-way decode is
device-bound (GPUs 99-100 % @1725 MHz, host flat 24.8-25.4/32 cores at batch 1/2/4/5 alike).

**Two >4-row thresholds found and priced:**
1. **FIXED — `qwen4exp_hc_mix` is templated for 1..4 token rows**; above that every one of the ~97
   two-stage HC mixes per step fell into a 5-kernel Triton chain. Every kernel is token-parallel, so
   4-row chunking + concatenation gives **8-stream step 128.4 → 110.0 ms, aggregate 62.4 → 72.7 t/s
   (+16.6 %)**, bit-exact vs the per-row path, no change at ≤4 streams. Landed `7931337d1d` and made
   **default-on** (`2e7b28514f`, `VLLM_QWEN4EXP_HC_MIX_MAX_ROWS=4` restores the old cut-off).
2. MoE MMVQ→MMQ crossover at `num_tokens >= 5` (`VLLM_GGUF_MOE_MMQ_MIN_TOKENS`): only 3.4 ms.
   Ship the env; not the cliff.

**~73 ms remains open** at 5+ streams, device-bound and fixed-per-step (eager 5→8 rows costs only
+4.8 ms/row, while *crossing* the 4-row line costs 86-94 ms). `batch8` is enumerating the remaining
row-count-keyed switches in the AMD path.

### 14:10 — SECOND root cause of the concurrency cliff, and it was the dominant one
`_mmvq_safe_batch()` (`layers/quantization/gguf.py`) capped every dense Q8_0 weight with ≤5120 output
rows at **6 activation rows**, above which the op falls through to the dense MMQ grouped GEMM. At TP8
every dense projection except `lm_head` is under that threshold, and the `[8]` decode graph pads every
5–8-request step to 8 rows — so nearly every dense projection in the step took the MMQ path. That is
device-bound and fixed-per-step, exactly matching the signature.

| config | c5 | c8 | aggregate c8 |
|---|---:|---:|---:|
| shipped baseline | 128.6 | 128.4 | 62.3 t/s |
| + HC chunking (landed) | 110.7 | 110.0 | 72.7 t/s |
| **+ MMVQ band widened to 8 (landed)** | **57.4** | **59.7** | **134.0 t/s** |
| + both + `Q8_MULTIVEC=1` | 55.2 | 57.1 | ≈140 t/s |

**128.4 → 57.1 ms/step (−56 %), 62 → ~140 tok/s aggregate (2.25×)**, unchanged at ≤4 streams
(22.0 / 28.7 / 34.4 ms). Both fixes are default-on: `7931337d1d`, `2e7b28514f`, `15199cfa9c`.

Residual: 57.1 ms vs the 4-row trend's 45.6 ms = +11.5 ms of padded-batch overhead (8× dense weight
re-streaming + doubled attention/MoE). The 30 ms / 267 t/s target would need weight sharing across rows
beyond these GEMV kernels; no dispatch cliff remains.

### 22:00 — resumed: two agents dispatched for the next phase
Customer service stopped (llama services left `enabled`, one command to restore:
`sudo systemctl start llama-server llama-webui llama-tunnel`), all 8 GPUs free.

| agent | owns | mission |
|---|---|---|
| `reval2` | all 8 GPUs | full re-validation matrix on the two cliff fixes (S1-S4, P1, M2/M4/M8, fine ladder 1..8) + numerics gate (greedy canary, PPL batch1-vs-8, first-divergence) |
| `moerepack` | none yet (CPU-only) | close the 4k-prefill gap (1668 vs llama.cpp 2190 t/s): measure where Q8_0 MoE expert prefill time actually goes, then decide repack vs grouping-overhead fix vs nothing |

**Decode budget analysis to guide the next round** (batch-8 step = 57 ms, batch-1 = 22 ms):
- weight bytes are *shared across the batch*, so the 8-stream floor is close to the 1-stream floor;
  the 1-stream floor is ~0.6-1.1 ms of HBM traffic per rank per token, i.e. **we are ~20-35x off the
  roofline even at batch 1**.
- ~6.5 ms of the 22 ms is the 96 all-reduces (96 x 68 us, measured).
- the rest is ~2000 kernels/step at ~8 us of GPU-side scheduling each -> the forward is
  **kernel-count-bound**, not bandwidth-bound. That is the next big lever: fewer, larger kernels
  (fusions) or a coarser graph decomposition, not more bandwidth tuning.

### 22:05 — external research round (49 citations) and the power-cap check
`research-web` delivered `notes/39_external_research.md`. Key external facts that changed priorities:
- **An external fork runs our exact model (177B Qwen3.8-Flash-Next/Q8_0) on 4x MI50** and publishes
  tg64 49.2 tok/s no-spec / ~62 with MTP (draft-len 2), claim **MTP +17-40 %**. Our 45.6 tok/s is
  therefore ~7 % behind a hand-tuned fork, and our earlier MTP **-26 %** is almost certainly an
  artifact: on ROCm vLLM silently overrides `cudagraph_mode` to PIECEWISE for dynamic spec decode,
  and forcing FULL recovered 105.6 -> 168.2 tok/s. -> new agent `mtp-retry`.
- **Breakable cudagraph flags**: our arch is already in the ROCm breakable default list
  (`vllm/config/vllm.py:134`) and `_normalize_piecewise_cudagraph_mode` (`:1322-1342`) silently strips
  PIECEWISE when `mode=none` — so `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE` is a
  **zero-code** experiment, plus `--long-prefill-token-threshold` (default 0) for the serialized-prefill
  pathology. -> `sched-throughput`.
- **llama.cpp PR #21698 two-phase `load_tiles_q8_0`** (VRAM->reg->LDS): MI50-measured Q8_0 MoE
  pp512 +28.6 %, MoE pp512 +36.2 %, tg ~0 %. Our only losing cell is prefill @4096. -> `moerepack`.
- **All-reduce `NCCL_ALGO=Tree`** (ring over 8 ranks = 14 hops vs <=3 tree) and **HIP graph per-node
  replay cost** (published 2.6-2.75 us/node, where graphs gave zero gain and "the only mitigation is
  fusing kernels") -> added to `profile-decode`'s run.
- **Power cap: CLOSED.** All 8 cards report `power1_cap = power1_cap_max = 225 W` (max for MI50), sclk
  1725 MHz / mclk 1000 MHz under load. The external +22 % was a card capped at 125 W; we have no headroom.

### 22:20 — reval2 ladder: the concurrency cliff is gone
| streams | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pure step ms | 22.0 | 27.8 | 33.9 | 34.4 | **57.8** | 58.4 | **60.0** |
| aggregate tok/s | 45.6 | 71.9 | 88.5 | **116.2** | 86.5 | 102.7 | **133.4** |

* 4->5 jump is now **+23.4 ms (1.68x)** vs the pre-fix **3.74x**; the >=5 plateau is flat at 57.8-60.0 ms.
* **8-stream aggregate 133.4 tok/s vs 62.3 pre-fix = 2.14x**, and <=4 streams bit-for-bit at the
  published 22.0 / 27.8 / 33.9 / 34.4 ms.
* Numerics gate PASS: intra-boot greedy canary identical, PPL b1 1.3421 vs b8 <= 1.3421, 8 concurrent
  streams coherent over 4 distinct prompts, divergence pattern consistent with fp16 accumulation order.
  (`bench/ppl.py`'s 4.22-4.25 "gate band" is the llama.cpp fork's own corpus reference, not a vLLM
  gate — flagged so it is never quoted as a failure.)
* Missing free win identified: `VLLM_GFX906_Q8_MULTIVEC=1` is not in the shipped env; batch8 measured
  c8 59.7 -> 57.1 ms with it (~140 tok/s aggregate). reval2 is adding it as a third arm.

### 22:35 — roofline ledger: HC is 47 % of the traffic, and the ceiling is ~1.1 ktok/s
`roofline-model` delivered `notes/37_roofline_ledger.md` (commit `6803a22ae8`). The most important
corrections and the roadmap:

**One decode token at TP8 costs 2.766 GB/rank = 3.596 ms at the 769 GB/s roof. Measured 21.95 ms => 6.1x.**

| component | GB/token/rank | share | measured | ratio |
|---|---:|---:|---:|---:|
| **HC mixes (fp16, REPLICATED)** | 1.303 | **47.1 %** | 15.62 ms | 7.2-9.2x |
| MoE routed experts (top-10, 96-col pad) | 0.376 | 13.6 % | 15.18 ms | 5.2-7.8x |
| GDN projections | 0.277 | 10.0 % | 13.14 ms | launch-bound |
| router (F32 replicated) | 0.252 | 9.1 % | — | ~9x |
| shared expert | 0.251 | 9.1 % | — | — |
| QSA projections + indexer | 0.131 | 4.7 % | 3.66 ms | launch-bound |
| lm_head + PLE + state + gather + rest | 0.176 | 6.4 % | — | — |

* The old TP4 ledger was **75 % short**: it assumed HC was Q8 and sharded; it is **fp16, replicated**
  (1.24 GiB, required for 20.31 GiB/rank to add up). TP8 is only 17 % less per-rank traffic than TP4.
* Step budget: **6.5 ms AR + 3.60 ms HBM-at-roof + 11.85 ms kernel fixed cost** (~2000 launches x 5.9 us;
  independently cross-checked by eager 57.1 ms vs graph 34.4 ms = 22.7 ms of launch cost).
* **Batch 8 reads 12.545 GB/rank/step** (dense weights re-streamed 8x by generic MMVQ `grid.y=vecs`,
  HC x2, experts x8 routes) => 16.31 ms roof; with weight sharing 5.570 GB => 7.24 ms => **1105 tok/s**
  aggregate. Measured 134. So the 4.3x is levers 1+3+4, not bandwidth.
* **Honest ceiling: ~1105 tok/s aggregate at batch 8** (HBM-only, 74 distinct expert routes
  irreducible); 582 practical with the un-fused 96-AR chain. Batch 1: 278 roof / 99 practical /
  45.6 measured.

**Ranked levers** (all with arithmetic in the note):
1. batch-5..8 weight-sharing GEMV + true 8-row HC (12.545 -> 5.57 GB) -> 330-437 tok/s aggregate;
2. **HC fp16->Q8 + fewer HC kernels** (-2.6 ms c1, -5.2 ms c8) -> new agent `hc-opt`;
3. fuse the 96 ARs into 48 (-3.3 ms = 15 %);
4. kernel-count fusions (HC 291->97, GDN in-proj 144->36, MoE 144->96);
5. MoE expert prefill repack (prefill only, `moerepack`); 6. fills are <3 % — deprioritised.

### 22:50 — HC 专项：账本被证实，且发现"零代价"量化
`hc-opt` 的 phase-1（`notes/42_hc_opt.md`, `6151937bd8`）：
* HC 确实是 **fp16 且全 8 卡复制**：`down_block_inject [336,10240] + up [10240,320]` x96 两段混合 +
  final，共 **1,302,855,680 B/token/rank = 47.11 %**，与账本逐字节一致。
* **关键**：checkpoint 里这些张量**本来就是 Q8_0**（679,608,320 B），加载时被展开成 fp16（1.30 GB）。
  用 ggml 公式重新量化后**完全恢复 checkpoint 的 int8 码与 fp16 scale：0 处不匹配，max|Δw| = 0.0**。
  所以 HC→Q8 **没有量化质量代价**，只是撤销一次浪费的加载期展开，且累加精度还略好。
* `GGUF_HC_UP_QUANT` 不能直接扩展：GGUF 量化 linear 没有 `.weight`，会让融合的 native op
  (`_use_native_decode_mix`) 静默失效。改法：在 `process_weights_after_loading` 里另建 Q8_0 缓冲
  （+692 MB/rank 常驻）。
* **lever ④（把 3 个 HC kernel 融成 1）被算术否决**：N→D→U 是硬跨 CTA 依赖，需要 grid-wide barrier，
  194 次 barrier（1-3 µs）≈ 省下的 194 次 launch（0.3-1.1 ms），且有死锁风险。不值得投。
* 预期收益：Q8 单独 **−1.8…−2.4 ms c1 / −3.5…−4.9 ms c8**；两者都上 **−2.0…−2.9 ms c1（19.0-19.9 ms，
  +10-13 % → 50.5-52.6 tok/s）**、**−4.4…−6.2 ms c8（145-150 tok/s 聚合）**。
* 顺带发现：c8 时 HC 是 **582 次 launch / 2.606 GB/step**（被 4 行分块重复流式读 2 次），
  这是 `wide-gemv` lever ① 的前置条件。

### 23:34 — reval2 final: the fixes are validated; MULTIVEC adopted
Board released 23:33:35. All numbers from `bench/l3_report.py`/metrics.

**Fine ladder (pure step ms / aggregate tok/s)** at 1/2/3/4/5/6/8 streams:
`22.0/45.6, 27.8/71.9, 33.9/88.5, 34.4/116.2, 57.8/86.5, 58.4/102.7, 60.0/133.4`.
Plateau 57.8-60.0 (spread 4 %); 4->5 is +23.4 ms (1.68x) vs pre-fix +94.4 ms (3.74x);
**c8 aggregate 62.3 -> 133.4 = 2.14x**; <=4 streams bit-for-bit published values.

**Shipped matrix:** S1 492.9 ms/22.06/45.50 t/s/1038.7 t/s; S2 2457/22.50/44.63/1667.4;
S3 20 461/22.88/43.88/1601.4; S4 85 641/24.11/41.64/1530.5; P1 85 759 ms/1528.4 t/s.
M2 29.9 ms/66.9 t/s; M4 36.9/108.3; M8 63.0/127.0 (was 131/61.1 = 2.08x). Wall aggregates stay
prefill-bound (M4 2.87, M8 5.86 t/s) per sched-throughput's ~98 % finding.

**Arm 3 = shipped + `VLLM_GFX906_Q8_MULTIVEC=1` — ADOPTED.** c1 22.0, c5 55.5, c6 56.2, c8 57.1 ms ->
90.2/106.7/**140.1 tok/s** aggregate; M8 cell 59.73 ms/133.9 t/s. c1 greedy ids bit-identical
(128/128); c8 ids diverge as expected (accumulation order), texts coherent; PPL b8 1.1519 vs b1 1.1679.

**Numerics gate PASS**: canary bit-identical within boot + across the arm3 reboot; coherence over 8
streams x 4 prompts; PPL b8 <= b1 (1.306-1.342 vs 1.342); first-divergence at 4/27/49/51 explained by
accumulation order + staggered admission (same spread in the pre-fix dumps), not a regression.
`bench/ppl.py`'s "FAIL" band 4.22-4.25 is the llama.cpp fork's own corpus reference — flagged.

Provenance: arm2 KV 586,829; arm3 KV 584,612; capture FULL 2/2 -> 4/4; `Using []` tp:0+ep:0;
20.31 GiB/rank; no offload line; measured `.so` sha256 4b3cb104.

### 23:50 — 两个决定性的负面结果，把主战场重新定位
**预填：宽 tile MoE 内核是干净的负面（`moerepack`, 2.5 分钟 L1 probe, GPU0）。**
* legacy tile=8 实测 w1 367 GB/s / w2 349 GB/s（45-48 % 字节屋顶），并非贴着屋顶。
* tile 32/64 在**所有 M 上都更慢**：M=4096 链条 17.9/13.9 ms vs legacy 12.5 ms（慢 1.43x/1.11x）；
  M=512 慢 2.4x。机制：Q8_0 宽 tile **不是带宽受限**（4-6 TFLOPS = dot4 峰值的 8-12 %），
  它的每 token 激活 staging / 内层循环才是瓶颈；该 kernel 为 Q4/Q5/IQ 调优，Q8_0（2x payload,
  K=96 down-proj 只有 3 个 block）是它最差的情形。**不接线、不提交。**
* 数值 **逐位相同**（maxabs=0）——是正确的重排，只是这里更慢。唯一占优的情形是 64 个热门
  expert 的路由偏斜（tile 64 在 w1 上快 1.41x），不是我们的均匀路由。
* **关键重定位**：专家链 = 12.52 ms/层 x 48 = **601 ms = 预填的 24.5 %**，dense 约 9.6 %，
  MoE 内部两次 fill 仅 14.8 ms（**0.6 %**，证实 fill 不是问题）。所以**预填的约 65 % 既不是 dense
  也不是专家 GEMM**——是 attention/GDN/PLE/HC/collective/launch。1668 vs llama.cpp 2190 t/s 的
  差距在那里，而不在 GEMM。

**decode：权重共享 GEMV 是第二个干净的负面（`wide-gemv`, L1, GPU2, 无需编译）。**
* 设计正确（WIDE8: 4 lanes/block, 权重行整批读一次, `float acc[8][4]`），数值 maxrel ≤ 4.9e-4。
* 但按真实 TP8 shard 组合字节加权：dense c8 成本 shipped **9.38 ms** → multivec 5.07 → WIDE8 6.17
  → WIDE8V4 **4.78** → fork 参考 4.60 ms。最好的宽变体只比**已在树里的 multivec** 好 0.3 ms，
  叠加 L2 掩蔽后 e2e **≤0.5 ms**，低于 2 ms 落地门槛。**不启用、不为此花 boot。**
* 原因（对账本的重要修正）：**82 % 的 dense 字节在 N ≤ 1536 的 shard 上**，ROWS=4 时只发射
  192-384 waves（填满 60 CU 需要 ~480），所以**所有**内核（包括 fork 的）在那里都只有 84-151 GB/s。
* **账本修正：lever ① 的 dense read-once 上限是 4.6-5.1 ms/step，不是 0.96 ms；`134 → 330-437 tok/s`
  的定价不可达。** 剩余 dense 时间（~216 次 768-1536 行 shard 的 launch，10-25 µs/次）是
  **kernel-count 问题（lever ④）**，不是带宽问题。`step_c8 < 40 ms` 需要 **④ + HC ②**。

**新增两个专项**：`ar-fuse`（96 次 AR → 48，c1 −3.3 ms = 15 %）、`kernel-fusion`（launch 数，④）。

### 00:00-00:10 — post-fix probe roundup (P2P, AR, HC prefill, launch count; NCCL_ALGO closed)
- **Tree frozen**: build from `c81c19213c` (23:41:22) → `_C.abi3.so` sha256 `7d9d98feac9d…` (131,129,968 B), `_rocm_C.abi3.so` `e56579e814b8…`. All reval2 numbers were measured on the old `.so` `4b3cb104…` (12-13 18:30); new binary is default-OFF-equivalent to the shipped one (quick-probe `probe-mv` check reproduces the reference band).
- **P2P topology (28-pair hipMemcpyPeer, solo, 8 cards)**: 64 MiB same-switch 28.174 vs cross 26.973 GB/s (+4.5 %, z=+142; matches notes/01's 27–28 GB/s anchor); 1 MiB 0.982×; 64 KiB 0.965×; **5 KiB 0.995× flat**. → The Switchtec switch layer prices only bulk P2P; it does not explain the TP8 all-reduce cost. Any TP2×PP4 case rests on rank-count latency + replicated traffic, not topology. (`results/2026-12-14/p2p/20261214T154952Z/`; first attempt `…154722Z` invalid — `torch.cuda.synchronize()` without a device argument only syncs device 0.)
- **NCCL_ALGO / NCCL_PROTO — CLOSED: no free win** (8-rank RCCL all-reduce, engine PG, median of 200): 5 KB default Ring **83.84 µs**, Tree 83.52, Simple 137.20, Tree+Simple 119.68; 10 KB default 84.16 vs Tree 121.12; 40 KB 137.12 default; 10 MB default 939.44 vs Tree 1379.68. Tree is neutral at 5 KB and +47 % at large sizes; Simple is worse at small sizes. **Do not spend an engine boot on NCCL_ALGO.** 96×83.8 µs = 8.05 ms/step eager — the ledger's 6.5 ms figure was an eager/custom-comm estimate.
- **AR in-graph (ar-fuse, HIP graph, RCCL subgroup = engine path)**: 5 KB **36.8 µs/AR**, 10 KB 37.7, 20 KB 48.2, 40 KB **78.9**, 80 KB 80.3; chain 96×5 KB = **3.53 ms c1**, 96×40 KB = **7.57 ms c8**, 48×10 KB = 1.81, 48×80 KB = 3.85. Eager p50 88.9 µs @5 KB (matches 83.8). **Ledger correction: the 96-AR chain is 3.53 ms at c1 and 7.57 ms at c8 in-graph — not 6.5 ms eager.** The literal 96→48 attn+MoE concat is not implementable (MoE input depends on the reduced attn output; strictly serial).
- **HC prefill (moerepack, M=4096) — stays fp16**: down+inject `[4096,10240]×[10240,336]` 2115.7 µs @ 13.3 TF (50 % fp16 roof); up `[4096,320]×[320,10240]` 1383.2 µs @ 19.4 TF (74 % roof); ×96 = **335.9 ms = 13.7 %** of the 2455 ms prefill step. Latent Q8 reroute through `ggml_mul_mat_a8` = 6200 µs/mix → 595 ms = 24.2 % (**1.77× slower**) → no prefill Q8; hc-opt's Q8 work is decode-only unless a fresh dp4a kernel beats 13.3/19.4 TF.
- **Launch-count / occupancy (kernel-fusion)**: hipOccupancy generic 16 blocks/CU (fill 960), row_tile<4> 16, multivec<1,8> 28 (fill 1680). In-graph M=1: GDN group 2060 rows 12.47 µs/449 GB/s (1030 blk, 1.07 waves); QSA qkv 2048 10.92 µs/510; gdn_qkv 8.64 µs/403. M=8 multivec: GDN group 37.18 µs/151; QSA qkv 35.23/158. **Grouped GDN in-proj qkv+z+b+a vs separate**: M=1 24.71→10.48 µs/layer (×36 = **−0.51 ms/step**), M=8 88.20→34.52 µs/layer (×36 = **−1.93 ms/step**) — the next launch-count lever.
- Wide MoE tile (32/64-token) **NO-GO** (1.11–1.43× slower than shipped 8-token, bitwise identical; expert chain 601 ms = 24.5 % of prefill at 45–48 % HBM roof; ~65 % of prefill is GDN/PLE/HC/QSA/collectives). Wide Q8 GEMV **NO-GO** (best 324 GB/s < 400; dense read-once @c8: shipped 9.38 → multivec 5.07 → V4 4.78 vs fork 4.60 ms; ≤0.5 ms e2e). Both stay committed default-OFF.

---

**Last update: 2026-12-15 07:02** — this log was last edited at 00:01; the round-2 → round-4
record (final canonical row `tp8moe`: c1 17.915 / c8 51.633 / agg 154.94 / prefill_4096
2137.908 / TTFT@512 438.727 / TTFT@4096 1915.892 / S2 1914.15 / P1 66 577.8 / KV 536,707 /
`.so 66b8fb13` / env 17 vars) is in **`notes/99_FINAL_REPORT.md` §17–§22** + `notes/29` §Q +
`notes/37` rev 5.24 + `notes/33` §16 + `notes/42` §12; the overnight retrospective (boot
count 26, velocity, the L1-baseline lesson, 3 executed rule changes) is `notes/40_retro_2.md`.
Entry-doc rule: every round close-out appends a `Last update` line here (`notes/34` patch 6).

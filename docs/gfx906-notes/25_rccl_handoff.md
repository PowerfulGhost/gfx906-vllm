# 25 — The PP hand-off is not RCCL: standalone NCCL/Gloo vs the engine's multi-second waits

Date: 2026-12-14 02:55-03:10 (Asia/Shanghai). Owner: agent `pp-comm`.
Tree: `scratch/wt-ppcomm` @ `192b6cf1e3` (includes the FLA autotune pin `ef7d0f4928`
and the PP warmup). Server: container `ppc13`, TP1 x PP8 + pin, zero offload, 8x MI50.
Profiler trace: `/tmp/prof/dp0_pp{0..7}_tp0_*.profiler_out.txt` and the matching
`.pt.trace.json.gz` (one 512-token request, max_tokens=4: TTFT 68.8 s, 3 decode
steps at 8.4 s/token).

## 0. TL;DR

The engine spends ~99.8 % of device time in RCCL spin kernels (`nccl:broadcast`
11.7 s/call, P2P `nccl:send` 2.02 s/call, `nccl:recv` 2.07 s/call) while the whole
request's model kernels sum to <1 s. **The transport is not the problem**: measured
standalone on the same box, the same 5 KiB operations cost tens of microseconds.
The multi-second calls in the engine are the *wait for the peer* (the NCCL kernel
spins until the neighbouring stage posts its matching op), i.e. pipeline
serialization, not RCCL latency.

## 1. (a) No per-call communicator creation

`grep -c "new 2-rank NCCL communicator"` on boots that served requests:

| log | shape | count |
|---|---|---|
| `logs/ppc13_prof.out` | TP1xPP8, served 2 requests (profiled one had 16 NCCL calls/rank) | 14 |
| `logs/ppc12_tp1_pin.out` | TP1xPP8, served 1 request | 14 |
| `logs/ppc10_all.out` | TP2xPP4 | 12 |
| `logs/ppc7_fla.out` | TP2xPP4 | 12 |

14 = 7 stage pairs x 2 ranks (PP8); 12 = 3 pairs x 2 ranks x 2 PP groups (TP2xPP4) —
exactly the warmup's creation set, O(pairs), not O(calls). The warning is emitted at
init by `VLLM_GFX906_PP_WARMUP`, long before the profiled request. **Hypothesis 1
(per-call communicator creation) is refuted.**

## 2. (b) Standalone latency, 2 ranks, 100 iterations, mean / p50 / p99

`/tmp/rccl_handoff_bench.py`, two workers on GPUs 0-1, `init_process_group("nccl")`
plus a `gloo` subgroup, pinned CPU tensors, 5 KiB = 2560 fp16:

| operation | mean | p50 | p99 |
|---|---|---|---|
| NCCL `isend/irecv` 5 KiB | 58.5 us | 56.1 us | 182.0 us |
| NCCL `batch_isend_irecv` 5 KiB | 119.8 us | 77.3 us | 4211.5 us |
| NCCL `isend/irecv` 1 MiB | 81.6 us | 53.4 us | 2757.1 us |
| NCCL `all_reduce` 5 KiB | 68.0 us | 66.9 us | 94.5 us |
| NCCL `all_reduce` 1 MiB | 62.7 us | 61.7 us | 88.4 us |
| Gloo `isend/irecv` 5 KiB (pinned CPU) | 91.6 us | 37.9 us | 3599.0 us |
| Gloo `all_reduce` 5 KiB (pinned CPU) | 844.0 us | 329.6 us | 6259.3 us |

This reproduces the 42.9 us RCCL all-reduce already in `notes/01_runtime.md`.
**Hypothesis 2 (RCCL P2P pathological for small messages) is refuted** — the
engine's 2-12 s per hand-off is 4-5 orders of magnitude above the transport.

## 3. What the engine time actually is

Profiler tables (rank 0 / PP0 and rank 7 / PP7, full files in `/tmp/prof`):

```
rank0  record_param_comms        102.025 s device / 9.351 s CPU, 16 calls (6.38 s/call)
         nccl:broadcast           93.940 s,  8 calls (11.74 s/call)
         nccl:send 0->1            8.085 s,  4 calls ( 2.02 s/call)
       execute_context prefill     0.373 s,  1 call
       all other kernels          <0.25 s total (MoE 4.4 ms/call, mm 0.7 ms/call)
rank7  execute_context_1(512)      8.640 s span
       nccl:recv 7<-6              8.283 s,  4 calls (2.07 s/call)
       all model kernels          ~0.2 s total
```

A 5 KiB `nccl:send` spinning 2.02 s means the receiver posted its matching `irecv`
2 s late; the receiver is late because the previous stage's output has not reached
it yet. The broadcast's 11.7 s is the last stage arriving after the whole chain.
That is the pipeline's serialized critical path being charged to the NCCL kernel,
not RCCL overhead. The transport itself costs 50 us.

The CPU side shows the same wait from the host: 0.58-0.69 s per NCCL call, then
`causal_conv1d_recurrent_gated_delta_rule_gfx906` 62 ms/call (0.94 s over 15 calls
on rank0) and `qwen4_exp_qsa_with_output` 42 ms/call as the largest real host costs.

## 4. Candidate fixes, with risk

1. **Overlap microbatches across PP stages** (the real lever). The profile shows no
   overlap: every step waits for the sampled-token broadcast before the next, so
   8 stage latencies serialize. With the model kernels at <1 s/request, hiding 7 of
   the 8 stage waits under compute would take 8.4 s/token to ~1 s/token. Risk:
   touches the PP scheduler/sampling path (`v1/engine/core.py`,
   `step_with_batch_queue`), the most delicate code; needs correctness tests for
   sampling order and KV/state slots. Highest payoff.
2. **Trim the per-hop host path** (metadata exchange, RPC dispatch): the engine's
   CPU cost is 0.6 s per NCCL call, but the standalone transport is 56 us, so this
   is peer-wait, not CPU work; a shape-cached hand-off would not remove the wait
   unless the waits are caused by serialization inside `send_tensor_dict`'s
   metadata round-trip (gloo `isend_object`/`recv_object`). Profiling the metadata
   path specifically (CPU-only spans between the NCCL calls) would settle it.
   Risk: low, contained in `GroupCoordinator`/`vllm/distributed/pp_transport`.
3. **Host-staged PP transport** (Gloo/pinned CPU through the existing
   `_pp_transport` hook): explicitly **not** indicated — NCCL P2P is already 56 us,
   so moving it to Gloo cannot help and adds copies. Reject.
4. **GPU_MAX_HW_QUEUES on TP2** (queued, not run yet): addresses the TP2-only
   `Runlist is getting oversubscribed` warning, not the TP1 hand-off waits.

## 5. Next diagnostic if the overlap path is taken

The chrome traces (`/tmp/prof/*.pt.trace.json.gz`) have per-event timestamps; a
timeline for rank0 of the 512-token request showing the gaps between
`nccl:broadcast`/`nccl:send` and the model kernels would show directly whether the
time is the *wait for the upstream* (stage k-1) or the *launch gap on this rank*.

## 6. For the record (one sentence)

**Standalone p50 NCCL P2P is 56 us while the engine's `nccl:send` is 2.02 s, so the
engine number is PP pipeline serialization charged to the spin kernel; the lever is
the shape (TP8 = no PP) or batch overlap, never the transport.**

### 6.1 Timeline evidence from the chrome trace (rank0, 512-token request)

Parsed from `/tmp/prof/dp0_pp0_*.pt.trace.json.gz` (4.47 M events):

| event (rank0/PP0) | wall start | duration | device time |
|---|---|---|---|
| `execute_context_1(512)_generation_0(0)` (prefill step) | 0.000 s | 1.043 s | 0.373 s |
| `nccl:send 0->1` (prefill handoff) | 1.058 s | 8.085 s | spin |
| `nccl:broadcast` (prefill sample broadcast) | 1.058 s | **68.657 s** | spin |
| `execute_context_0(0)_generation_1(1)` (decode 1) | 68.785 s | 1.020 s | 0.090 s |
| `nccl:broadcast` (decode 1) | 69.806 s | 8.210 s | spin |
| `execute_context_0(0)_generation_1(1)` (decode 2) | 77.415 s | 0.045 s | 0.006 s |
| `nccl:broadcast` (decode 2) | 78.022 s | 8.023 s | spin |

Two numbers matter: the last stage's prefill arrival is the 68.7 s broadcast wait, and
the *host* time of one rank's 6-layer forward is ~1.0 s (device time 0.09-0.37 s) —
i.e. ~170 ms of host launch/forward time per layer, with the GPU kernels themselves at
0.7-4.4 ms. So the per-token 8.4 s = 8 serialized stage forwards (~1 s of host work
each) + handoffs, and the spin kernel is only the observer. This also explains the
earlier TP2 "4.9 s per layer": the TP2 process pair multiplies that host path and
re-exposes the queue hazard.

## 7. Draft (NOT RUN): PP batch-overlap plan

Config facts (`vllm/config/vllm.py:731`): `max_concurrent_batches = pp_size`, raised
to `pp_size + async_scheduling_depth - 1` when `--async-scheduling` is on. The batch
queue (`step_with_batch_queue`, `vllm/v1/engine/core.py:1023`) fills only while the
scheduler has work, so **overlap needs more than one concurrent request**; vLLM does
not split a single request into microbatches. With `--max-num-seqs 1` the queue can
never hold a second batch and the pipeline serializes no matter what.

Proposed arm (when tried): `--max-num-seqs 4 --max-num-batched-tokens 2048
--async-scheduling`, ≥2 concurrent 512-token requests. Expected: stage k processes
batch m while stage k+1 processes m-1, so per-token latency falls toward one stage
time (~1 s) and aggregate throughput rises ~pp_size-fold; single-request latency does
not improve. Risks: PP queue/sampling ordering, doubled in-flight KV and state slots,
and the host-forward ~170 ms/layer floor stays. The TP8 shape removes the chain
entirely and is the preferred fix; this plan is the PP fallback.

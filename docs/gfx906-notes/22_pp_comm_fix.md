# 22 — PP communicator deadlock: env-gated warmup fix, first TP2xPP4 token, and the GDN wedge with zero offload

Date: 2026-12-14 00:00-00:45 (Asia/Shanghai). Owner: agent `pp-comm`.
Worktree: `scratch/wt-ppcomm` (branch `gfx906-opt`, base `a49fb678d1` + the patch in §1; the
compiled `vllm/*.so` are symlinked from `gfx906-vllm`, no rebuild). Image `gfx906-py:v2`.
Server: container `ppc`, TP2 x PP4 on all 8 GPUs, port 8100.
Config (the zero-offload shape, **no `--cpu-offload-gb`**): `--dtype half --tensor-parallel-size 2
--pipeline-parallel-size 4 --max-model-len 8192 --gpu-memory-utilization 0.90 --max-num-seqs 1
--max-num-batched-tokens 2048 --mamba-ssm-cache-dtype float32
--attention-config '{"indexer_kv_dtype": "fp16"}' --engram-config '{"cpu_offload": true}'
--enforce-eager --no-enable-prefix-caching`, env `VLLM_GFX906_QSA_FUSED_PREPARE=0
VLLM_GFX906_QSA_KV_REPLICATE=1 VLLM_GFX906_Q8_REPACK_MMQ=0 VLLM_GFX906_PP_WARMUP=1
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800`.
Launcher: `scratch/ppcomm_launch.sh` (`NAME=ppc TP=2 PP=4 WARMUP=1`).

## 0. TL;DR

* **The PP communicator deadlock (B2) is fixed by the warmup.** With
  `VLLM_GFX906_PP_WARMUP=1` the PP stage P2P and sampled-token broadcast communicators are
  materialised during engine init (16:18:17-16:18:42, ~2 min before the first request; RCCL logs
  its "new 2-rank NCCL communicator" warning there for all 8 ranks), and no lazy creation happens
  at request time. The pipeline then crosses every stage boundary and **TP2xPP4 produced its first
  token: TTFT 297.4 s for a 512-token exact-id prompt** (previously every run hard-deadlocked
  before sampling; `notes/17` §2 M5, `notes/99` §10.2).
* **The remaining blocker is the GDN prefill wedge, and it reproduces with zero offload.**
  One stage at a time (both of its TP ranks) blocks in `Stream.synchronize` at
  `causal_conv1d.py:1002` with its GPUs idle, while later stages wait in `recv_object`; a later
  capture shows the wedge has moved from stage 0 to stage 1. That is ~70 s per stage => the 297 s
  TTFT (4 stages serialised), and decode re-hits it every step.
* **B1's "zero-offload may not wedge" hypothesis is refuted.** This shape has no expert staging at
  all: 16.04-16.41 GiB weights+non-torch and 0.24 GiB peak activation per rank, whole 134 GB model
  resident. The wedge is independent of expert offload and of PP.

## 1. The fix (env-gated, default OFF)

Files changed (only these two):

* `vllm/v1/worker/gpu/pp_utils.py`: new `PPHandler.warmup_communicators()`.
  * one blocking 1-element `send_tensor_dict`/`recv_tensor_dict` per PP stage boundary, using the
    production `GroupCoordinator` path (`pp_group.send_tensor_dict(dst=rank+1)` /
    `recv_tensor_dict(src=rank-1)` on the PP `device_group`, metadata on its gloo `cpu_group`);
  * even group ranks send first then receive, odd ranks receive first then send, so for every
    boundary one side sends in round 0 and the other receives in round 0 (and the other direction
    in round 1): no rank waits on a peer that is itself waiting;
  * one 1-element int64 broadcast on the sampled-token sibling group (send on the last rank, recv
    on the others), so the broadcast communicator is materialised too;
  * `logger.info_once("gfx906 PP warmup: stage P2P and broadcast communicators materialised")`.

* `vllm/v1/worker/gpu_worker.py`: `VLLM_GFX906_PP_WARMUP` constant (same parsing as
  `VLLM_GFX906_SYNC_PP`, default `0`) and, at the top of `Worker.compile_or_warm_up_model`, call
  `self.model_runner.pp_handler.warmup_communicators()` when PP is active.

Turn it on with the one-line flag **`VLLM_GFX906_PP_WARMUP=1`**. Default `0` leaves the tree's
behaviour byte-identical.

Invariant stated in the docstring: *the PP P2P communicator must exist before any collective is
posted on this group*. The broadcast sibling group already exists upstream
(`make_sibling_device_group` in `PPHandler.__init__`), but its communicator is itself created
lazily at the first broadcast, so warming only one of the two would leave the race alive; the
warmup covers both. This is why fix candidates (1) and (2) of `notes/17` §5 are implemented
together, and why the sync-PP experiment (E6) could not fix it: the deadlock was at communicator
creation, not in the deferred handle.

Pre-boot validation (no GPU): `py_compile`; CPU-only container import test with a ROCm device stub
(`vllm` resolves to the worktree, `PPHandler.warmup_communicators` present,
`VLLM_GFX906_PP_WARMUP=0` default); a mocked schedule test that extracts the real function with
`ast` and executes it for PP world 2/3/4/8, asserting the round matching above.

## 2. Boot and first token

```
NAME=ppc TP=2 PP=4 WARMUP=1 setsid bash scratch/ppcomm_launch.sh \
  > logs/ppc_tp2pp4_warmup1.out 2>&1 &
```

* Engine init 122.57 s, server up in 4 min. Memory per rank: `Actual usage 16.04-16.41 GiB
  (weights + non-torch), 0.24 GiB peak activation, 0.0 GiB CUDAGraph, KV 12.13-12.51 GiB`; no
  offload sizing line, no `--cpu-offload-gb`.
* `python3 scratch/pp4_probe.py --prefix 512 --n 8 --ignore-eos --timeout 300`
  => `297.42 chunk=0 piece_len=2 finish=None usage=False`, then no further chunk (client killed at
  340 s). One token, first ever for this shape.
* Engine log: `Avg prompt throughput: 51.2 tokens/s, Avg generation throughput: 0.1 tokens/s` at
  the first (and only) completed step.

## 3. The GDN wedge, zero offload, PP

Capture A (~00:29:30, request in flight, live py-spy):

```
PP0_TP0: Stream.synchronize (torch/cuda/streams.py:108)
         causal_conv1d_fn (causal_conv1d.py:1002)            <- gfx906 launch-safety drain
         GatedDeltaNetAttention._forward_core (gdn_linear_attn.py:911)
         GatedDeltaNetAttention.forward (gdn_linear_attn.py:704)
PP1/PP2/PP3: recv_object (parallel_state.py:982) <- irecv_tensor_dict
             <- Worker.execute_model (gpu_worker.py:2423)
GPU use: 0-4 % on all 8 cards
```

Capture B (~00:30:00, full dumps in `logs/ppc_wedge_stacks/`):

```
PP0_TP0 (222): idle (stage 0 got through, so the wedge cleared for it)
PP1_TP0 (226), PP1_TP1 (230): Stream.synchronize <- causal_conv1d_fn:1002
                              <- _forward_core:911 <- forward:704   (both TP ranks)
PP2_TP0/PP3_TP0/PP3_TP1: recv_object <- irecv_tensor_dict <- execute_model:2423
EngineCore: step_with_batch_queue (core.py:1100)      <- batch in flight, normal
```

The stage running its first GDN layer is stuck on the fork's post-conv launch-safety drain on both
TP ranks, with the GPUs idle; later stages are blocked in `recv_object`. It migrates stage by stage
(A: stage 0, B: stage 1), which serialises the prefill across the 4 PP stages and explains
TTFT ~= 4 x 70 s. This is the same `causal_conv1d.py:1002` wedge as `notes/20` / `notes/99` §11,
now in the only zero-offload shape on the box.

Raw evidence: `logs/ppc_wedge_evidence.md`, `logs/ppc_tp2pp4_warmup1.out`,
`logs/ppc_wedge_stacks/`, `logs/ppc_probe2*`.

## 4. What was not run / next

* **WARMUP=0 A/B not run**: the lead's instruction on hitting the wedge was to record and stop.
  The fix is supported by the init-time communicator creation and by the pipeline reaching
  `sample_tokens` (previously the M5 hard deadlock); a one-boot A/B would make it airtight.
* **TP4xPP2 not run** (the QSA KV-replication path). It is not zero-offload (TP4 needs ~9 GiB/rank
  offload), so by §3 it would be expected to wedge too.
* **Next blocker is the wedge**, not PP: the lead's drain-cadence sweep (bound the prefill launch
  window without serialising the offload staging) is the relevant axis now. The PP fix removes the
  other blocker and should be kept for any PP arm.

## 5. Milestone record — end-to-end numbers after the PP fix (2026-12-14 00:00-02:40)

Strict ordering (all zero expert offload unless stated, 512-token exact-id prompt,
`--enforce-eager --no-enable-prefix-caching`, Qwen3.8-Flash-Next Q8_0 on 8x MI50):

| config | TTFT | decode | what it established |
|---|---|---|---|
| TP2xPP4, before any fix | none (hard deadlock) | — | PP P2P-vs-broadcast deadlock (`notes/17` §5) |
| TP2xPP4 + `VLLM_GFX906_PP_WARMUP=1`, pre-FLA-pin | 297.4 s | 1 chunk then stall; later 234.96 s / 236.85 s per token | first token this shape ever produced; PP deadlock fixed, GDN conv wedge remains |
| TP2xPP4 + WARMUP + `WEDGE_TRACE=1`, pre-pin | 288.3 s | 0.004 tok/s | drain markers observe but do not remove the per-layer stalls |
| TP1xPP8, pre-pin | 152.8 s cold / 69.3 s warm | 8.8 s/token (0.11 tok/s) | 25x decode improvement without TP collectives; 34 kernels compiled during the request |
| TP2xPP4 + FLA pin (`ef7d0f4928`) | >300 s (client timeout) | — | pin works (Triton cache static at 2617), but the causal-conv1d launch wedge is unmasked and migrates stage to stage |
| TP2xPP4 + pin + `WEDGE_TRACE=1` | >300 s | — | gets past the conv, then blocks >80 s at the first MoE `experts_post` sync (custom all-reduce on) |
| TP2xPP4 + pin + `--disable-custom-all-reduce` | >300 s | — | backend `['PYNCCL']`; still the conv wedge (PP0 60-80 s, then PP1), so custom all-reduce is not the conv-stall cause |
| TP2xPP4 + pin + no-AR + `WEDGE_TRACE=1` | >300 s | — | pipeline advances but ~2-3 min per stage; the drains themselves are too expensive |
| **TP1xPP8 + pin** | **71.2 s** | **8.7 s/token median (0.11 tok/s)** | best end-to-end config so far; Triton cache static, one process per GPU, no dmesg warnings |

Findings that constrain the remaining work:

* The FLA autotune pin removes ~80 s of cold TTFT at TP1 and all compile traffic
  (cache static), but leaves the steady decode unchanged (8.8 -> 8.7 s/token at TP1).
* Per layer, TP1xPP8 costs ~0.18 s (8.7 s / 48 layers); TP2xPP4 costs ~4.9 s
  (235 s / 48 layers) — the remaining hazard is **TP-dependent, ~27x**, and
  `amdgpu: Runlist is getting oversubscribed` appears only under TP2 (two worker
  processes per GPU). The TP2 stalls sit at whichever sync follows a module
  (conv, `moe.experts_post`, `attn_done`, `out_proj`), GPU idle, host busy-wait
  in `rocr::core::BusyWaitSignal::WaitRelaxed`; dmesg shows **no GPU reset or
  ring timeout** during any stall.
* `--disable-custom-all-reduce` does not change the conv stall (it happens before
  any all-reduce), so the custom AR is not the TP2 hazard. PLE `disk_offload` is
  rejected on ROCm (`requires a Qwen4Exp model on CUDA`), so the PLE-prefetch
  hypothesis cannot be tested with a config flag.
* `GPU_MAX_HW_QUEUES` is the untested lever for the TP2 queue/Runlist theory.

## 6. Torch profiler on the working config (TP1xPP8 + FLA pin)

One profiled request (512 ids, max_tokens=4): TTFT 68.8 s, 3 decode steps at 8.4 s/token.
Files: `/tmp/prof/dp0_pp{0..7}_tp0_*.profiler_out.txt` + `.pt.trace.json.gz` (rank0..7).
Rank 0 (PP0), top device times:

```
record_param_comms                        102.025 s  16 calls  (6.38 s avg)
  nccl:broadcast                           93.940 s   8 calls (11.74 s avg)   <- sampled-token broadcast
  nccl:send 0->1                            8.085 s   4 calls  (2.02 s avg)   <- PP handoff
execute_context_1(512)_generation_0(0)      0.373 s   1 call
execute_context_0(0)_generation_1(1)        0.102 s   3 calls
_C::ggml_moe_a8                             0.053 s  12 calls  (4.4 ms avg)
aten::mm                                    0.042 s  57 calls
ChunkGatedDeltaRuleFunction                 0.020 s   5 calls
```
Rank 7 (PP7, last stage): `execute_context_1(512)` spans 8.640 s, `nccl:recv 7<-6`
8.283 s / 4 calls; all model kernels together ~0.2 s. CPU side per rank:
`record_param_comms` 9.35 s (rank0) / 11.06 s (rank7) over 16 calls = 0.58-0.69 s
**per 5 KB NCCL call**, then `causal_conv1d_recurrent_gated_delta_rule_gfx906`
0.94 s / 15 calls (62 ms/call) and `qwen4_exp_qsa_with_output` 0.17-0.22 s.

Conclusions:
* 99.8 % of device time is RCCL **spin** kernels (broadcast + P2P send/recv), not
  model work: the whole request's model kernels sum to <1 s. The "180 ms/layer" at
  TP1 is the serialized PP pipeline's communication wait, not a kernel.
* The per-call CPU cost (0.58-0.69 s for a 5 KB message) is pathological and is the
  same disease previously measured on the TP all-reduce; the PP P2P + broadcast use
  the same RCCL path.
* No microbatch overlap is visible: each step waits for the sampled-token broadcast
  (11.7 s per call) before the next, so 8 stages serialize.

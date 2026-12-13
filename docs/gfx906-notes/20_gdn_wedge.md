# 20 — The gfx906 first-prefill wedge: exact location, evidence, and a recipe that produces a token

Date: 2026-12-13 22:03-23:25 (Asia/Shanghai). Author: agent `gdn-wedge`.
Tree: `gfx906-vllm` @ `a49fb678d1` (branch `gfx906-opt`; base `9f49791113` + the diagnostic
patch committed in §6, env-gated default OFF, no `build_ext`). Image `gfx906-py:v2`.
Server: container `wedge-trace`, TP4 on GPUs 0-3, port 8100.
Config: the standard TP4 boot from the task (`--max-model-len 8192 --gpu-memory-utilization 0.92
--max-num-seqs 1 --max-num-batched-tokens 2048 --cpu-offload-gb 9 --enforce-eager
--no-enable-prefix-caching`), env `VLLM_GFX906_QSA_FUSED_PREPARE=0 VLLM_GFX906_QSA_KV_REPLICATE=1
VLLM_GFX906_Q8_REPACK_MMQ=0 HSA_TOOLS_LIB=1`.

## 0. TL;DR

* **The wedge is a launch-window (compute-ring) hazard, not a defective kernel.** The host sync that
  observes it is the fork's gfx906 "launch-safety drain",
  `torch.cuda.current_stream(x.device).synchronize()` at
  `vllm/model_executor/layers/mamba/ops/causal_conv1d.py:1002`, executed immediately after the Triton
  prefill conv launch `_causal_conv1d_fwd_kernel[grid](...)` at `causal_conv1d.py:954`
  (kernel defined at `causal_conv1d.py:228`, `BLOCK_M = 8`, `BLOCK_N = 256`, `dim` per rank /
  `seqlen=512`). The GPU is idle (0 % use, no waves) because the ring stops retiring work: the
  launch is enqueued but never completes, so the first host sync blocks forever.
* **Decisive proof that it is the window and not the conv kernel's code:** the *same* 512-token
  exact-id request that wedges on every previous boot (notes/10.3, notes/17 §2) **completes** when
  the GDN prefill window is bounded by env-gated `torch.cuda.synchronize()` markers before/after the
  conv, before/after the chunked-prefill kernel, and around the MoE staging:
  **TTFT = 274.41 s**, then decode at <0.01 tok/s under the same instrumentation (§4). The conv is
  the first launch in a drained window there, and it never wedges.
* **`AMD_SERIALIZE_KERNEL=3` cannot be used at TP4 on this stack.** It never reaches a request: it
  deadlocks the *profiling dummy run's TP all-reduce* (`ncclAllReduce`, all 4 ranks, GPU idle). The
  serialisation turns each NCCL launch into a host-blocking call and the collectives deadlock. The
  usable equivalent is fine-grained Python syncs (§2.3).
* **The cheap single-drain fixes do not work (all tested, §3).** A pre-launch drain *inside*
  `causal_conv1d_fn` (after the fp16->fp32 cast) wedges the request at that new sync; the same drain
  at the call site (before `causal_conv1d_fn`) wedges the boot's 2048-token dummy prefill at that
  new sync; and the marker set minus the MoE-staging drains reintroduces the request wedge with the
  ranks diverging (two at `proj_done`, one in `torch.unique`). **One drain per GDN layer is too
  sparse.** The hazard is the *launch-window depth / cadence*, so the working recipe needs a drain
  every few launches (~7-8 per layer in the marker build), not one moved sync. A production fix is
  a cadence limiter, not a single relocated drain (§5).
* Working recipe today: the diagnostic patch + `VLLM_GFX906_WEDGE_TRACE=1` (§4). It is a
  *correctness* recipe (first forward completes, tokens flow), not a throughput recipe: the six
  syncs/layer serialise the 9 GiB CPU-offload expert staging and make decode very slow.

## 1. Exact location of the wedge

| item | value |
|---|---|
| kernel | Triton **`_causal_conv1d_fwd_kernel`** (prefill), `vllm/model_executor/layers/mamba/ops/causal_conv1d.py:228` |
| launch site | `_causal_conv1d_fwd_kernel[grid](...)`, **`causal_conv1d.py:954`** (inside `causal_conv1d_fn`) |
| blocking host sync | `torch.cuda.current_stream(x.device).synchronize()`, **`causal_conv1d.py:1002`** (fork's gfx906 launch-safety drain, `VLLM_GFX906_TRITON_CAUSAL_CONV1D_SYNC=1`, default on) |
| model call path | `GatedDeltaNetAttention._forward_core` (`gdn_linear_attn.py:906` conv call) ← `Qwen4ExpDecoderLayer.forward` (`vllm/models/qwen4_exp/amd/model.py:330`) ← `Qwen4ExpModel.forward` (`amd/model.py:597`) ← `Worker.execute_model` (`gpu_worker.py:2411`) |
| first layer | layer 0 is `linear_attention`; it is the first GDN layer of the prefill, and the first host sync of the request |
| symptom | GPU use 0 % on all 4 GPUs, no waves, ~450 % host CPU per worker, requests never return; only killing the process recovers |

With `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0` the wedge moves to the next host sync anywhere downstream
(observed: `torch.unique(return_inverse=True)` in the GGUF MoE staging,
`vllm/model_executor/layers/quantization/gguf_moe_staging.py:163`). That is the same hazard: the
first sync *after* the wedged window blocks, wherever it is. **The blocking sync is not the culprit;
the window it drains is.**

## 2. Evidence

### 2.1 Before (uninstrumented, from the previous boots)

```
Worker_TP0..TP3 (all four):
  Stream.synchronize (torch/cuda/streams.py:108)
  causal_conv1d_fn (vllm/model_executor/layers/mamba/ops/causal_conv1d.py:1002)
  GatedDeltaNetAttention._forward_core (gdn_linear_attn.py:906)
  Qwen4ExpDecoderLayer.forward (amd/model.py:330)
  Qwen4ExpModel.forward (amd/model.py:597)
  Worker.execute_model (gpu_worker.py:2411)
```
(notes/10.3 and notes/17 §2, reproduced on every TP4 boot; `rocm-smi --showuse` = 0 % on all GPUs.)

### 2.2 `AMD_SERIALIZE_KERNEL=3` — attempted, unusable at TP4

Command (full launcher in `scratch/wedge_serve.sh`):

```
SERIALIZE=3 NAME=wedge-ser3 bash scratch/wedge_serve.sh     # AMD_SERIALIZE_KERNEL=3
```

Outcome: the boot never reached a request. At the **profiling dummy run** (`Worker.determine_available_memory
→ GPUModelRunner.profile_run → _dummy_run → model forward`), all four workers wedged in
`NCCLLibrary.ncclAllReduce` (`pynccl_wrapper.py:521`), GPU use 0 %, each worker ~450 % CPU
(RCCL busy-poll), >2 min until killed:

```
Worker_TP0:  NCCLLibrary.ncclAllReduce <- PyNcclCommunicator.all_reduce
             <- tensor_model_parallel_all_reduce <- RowParallelLinear.forward (linear.py:2046)
             <- GatedDeltaNetAttention.forward (gdn_linear_attn.py:721) <- layer 0
             <- _dummy_run (model_runner.py:998) <- profile_run (model_runner.py:1125)
Worker_TP0 (native): rocr::core::BusyWaitSignal::WaitRelaxed (libhsa-runtime64.so)
Worker_TP1/2/3: ncclAllReduce <- MoERunner._maybe_reduce_final_output (moe_runner.py:548)
```

Saved in `logs/wedge_stacks/serialize3_nccl_deadlock.txt`, log `logs/wedge_ser3.out`.
Conclusion: serialising every launch makes NCCL launches host-blocking and the collectives deadlock
before any request. **Do not use `AMD_SERIALIZE_KERNEL` with TP>1 on this stack.**

### 2.3 Fine-grained sync instrumentation — what actually isolated it

Patch (§6): a `wt(tag)` helper prints a marker and calls `torch.cuda.synchronize(device)`; markers
are placed at (per layer): before/after the GDN projections, at `_forward_core` entry, before/after
`causal_conv1d_fn`, before/after the chunked-prefill call, after `out_proj`, after the attention
block, around the MoE experts call, and around the `torch.unique` in the MoE staging
(`VLLM_GFX906_WEDGE_TRACE=1`, default OFF).

Run:

```
TRACE=1 NAME=wedge-trace bash scratch/wedge_serve.sh        # TP4, AMD_SERIALIZE_KERNEL=0
# server READY 22:28:40; request fired automatically on readiness:
python3 scratch/pp4_probe.py --prefix 512 --n 16 --ignore-eos --progress-file logs/wedge_probe_progress.txt
```

What the markers show (`logs/wedge_trace.out`, `logs/wedge_stacks/trace_markers.txt`, 6,411 lines):

1. The boot's own dummy forwards (2048-token decode-like profiling run and the prefill warm-up
   forwards) traverse layers 0-46 with `conv_pre`/`conv_post`/`chunk_pre`/`chunk_post` all returning:
   the conv and chunk kernels are healthy at these shapes when each stage is drained.
2. The 512-token request traverses **every** layer's `conv_pre`/`conv_post`/`chunk_pre`/`chunk_post`
   and `out_proj` with no hang, at all 4 ranks.
3. **First SSE chunk at t = 274.41 s** (`piece_len=2`): the first forward that always wedged without
   the markers completes with them.

This is the decisive A/B: same binary, same weights, same request, same GPU, the only change is the
set of stream drains → wedge vs token.

## 3. Experiment log

| # | experiment | command (all via `scratch/wedge_serve.sh`) | outcome |
|---|---|---|---|
| E0 | baseline (prior boots) | standard TP4, no markers | wedge at `causal_conv1d.py:1002`, GPU 0 % (notes/10.3, 17 §2) |
| E1 | kernel serialisation | `SERIALIZE=3` | **never reached a request**: profiling dummy run deadlocked in `ncclAllReduce` (all ranks, GPU 0 %) |
| E2 | sync markers | `TRACE=1` | **works**: 512-token request completes prefill, TTFT 274.41 s, decodes |
| E3 | pre-drain **inside** `causal_conv1d_fn` (after the fp16->fp32 cast) | `PRESYNC=1 CONVSYNC=0` (`VLLM_GFX906_TRITON_CAUSAL_CONV1D_PRESYNC=1`) | boot reached READY (~11 min), then the **request wedged at the new sync** `causal_conv1d.py:968` (all 4 ranks, GPU 0 %): the window before the cast was already stuck -> a post-cast drain is too late |
| E4 | pre-drain at the **call site** (`_forward_core`, before `causal_conv1d_fn`) | `PRESYNC=1 CONVSYNC=0` (`VLLM_GFX906_GDN_PREFILL_SYNC=1`) | **wedge moved into the boot**: the 2048-token profiling dummy prefill hung at the new sync (`gdn_linear_attn.py:925`, all 4 ranks, GPU 0 %, >3 min) -> **one drain per GDN layer is not enough**; the hazard is launch-window depth, and the fork's 1/layer + our 1/layer both leave it too deep |
| E5 | the E2 marker set **minus the MoE/staging drains** (prefill-stage drains only) | `TRACE=1 SKIP=moe.unique,experts,attn_done,moe_done` | **wedge returns** on the request, ranks diverge: two ranks at the `proj_done` sync (`gdn_linear_attn.py:733`), one in `torch.unique` (`gguf_moe_staging.py:165`), GPU 0 % -> the MoE-stage drains are load-bearing, not incidental |
| — | `GDN_CHUNK_PREFILL=0`, `MAXBT=256`, `HIP_LAUNCH_BLOCKING` | not run | the two drain placements above answered "can one cheap sync replace the marker set?" = no; timebox ended |
| — | serialisation with TP1 / no collectives | not run | TP4 needs TP>1; a TP1 micro-harness of layer 0 would be the next isolation step |

## 4. Minimal recipe that produces a token (measured)

```
cd /home/powerfulghost/dsh_inference_optimize
TRACE=1 NAME=wedge-trace GPUS=0,1,2,3 PORT=8100 bash scratch/wedge_serve.sh
# wait until: curl -s http://127.0.0.1:8100/v1/models   (boot ~12 min with markers on; ~5-6 min off)
python3 scratch/pp4_probe.py --prefix 512 --n 16 --ignore-eos
```

`TRACE=1` adds `VLLM_GFX906_WEDGE_TRACE=1`; the rest of the launcher is the checked-in TP4 config
plus `VLLM_GFX906_QSA_FUSED_PREPARE=0 VLLM_GFX906_QSA_KV_REPLICATE=1 VLLM_GFX906_Q8_REPACK_MMQ=0
HSA_TOOLS_LIB=1`.

Measured with a 512-token exact-id prompt (`scratch/pp4_probe.py --prefix 512 --n 16 --ignore-eos`,
seed 1234):

* **TTFT = 274.41 s** (512 prompt tokens → 1.87 tok/s prefill under the six-sync instrumentation).
* **Decode is not usable in this build.** The first output token is the 274.41 s chunk; the next
  chunk arrived at 492.05 s with `piece_len=0` (an empty/usage-only chunk), i.e. TPOT >= 3 min per
  token under the full marker set, because every decode step also drains (and therefore serialises)
  the 9 GiB CPU-offload expert staging. The 16-token request was killed rather than waited out, so
  **no coherent text was captured**. E5 (the faster variant) never reached a token.
* **No benchmark-grade recipe exists yet.** The full marker set is the only measured configuration
  that completes the first forward, and it is a correctness recipe (~1.9 tok/s prefill, <0.01 tok/s
  decode), not something to hand to `matrix`.

### 4.2 The failed fast variants (exact)

| variant | config | where it died |
|---|---|---|
| one drain inside `causal_conv1d_fn`, after the cast | `VLLM_GFX906_TRITON_CAUSAL_CONV1D_PRESYNC=1`, `..._SYNC=0` | boot reached READY, then the 512-token request blocked at the new sync `causal_conv1d.py:968` (all 4 ranks, GPU 0 %): the window before the cast was already stuck |
| one drain at the GDN call site | `VLLM_GFX906_GDN_PREFILL_SYNC=1`, `..._SYNC=0` | boot never served: the 2048-token profiling dummy prefill hung at the new sync `gdn_linear_attn.py:925` (all 4 ranks, GPU 0 %, >3 min) |
| full marker set minus MoE/staging drains | `VLLM_GFX906_WEDGE_TRACE=1 VLLM_GFX906_WEDGE_TRACE_SKIP=moe.unique,experts,attn_done,moe_done` | request wedged: ranks diverged (2 at `proj_done`, 1 in `torch.unique`), GPU 0 % |

The two drain variants above were reverted; the tree at commit `a49fb678d1` contains only the
diagnostic markers.

## 5. Interpretation and what to try next

* The ring wedge is a **launch-window depth/cadence hazard in the GDN prefill**, not one bad kernel.
  With a drain every few launches the same request completes; with one drain per layer it does not,
  and the failure point moves with where the drain is placed (conv post -> conv pre -> boot dummy
  prefill -> `torch.unique`). Idle GPU + host blocked is the constant; the blocking sync's identity
  is an artefact of placement.
* The MoE staging region is part of the hazard: removing its drains (E5) reproduces the wedge with
  the ranks diverging. It is not only the conv/projection window.
* **No benchmark-grade fix exists yet.** Do not hand `matrix` the marker recipe: it needs
  `VLLM_GFX906_WEDGE_TRACE=1` and runs at ~1.9 tok/s prefill and <0.01 tok/s decode.
* Next experiments, in order (each one boot, ~10-13 min with drains):
  1. **Drain cadence sweep** — keep the marker call sites but make `wt()` sync only every K-th call
     (`K = 2, 4, 8`; one env var, one line in `wedge_trace.py`). This directly measures how deep
     the window may get. A working K gives a cheap production fix (a counter-backed drain every K
     launches), estimated cost K/GDN-layer.
  2. **`--max-num-batched-tokens 512`** + the call-site drain: the boot's profiling dummy prefill
     then has the request's shape, so the one-drain-per-layer variant can be tested against a boot
     that serves. (This is the cheapest route to a 2-line fix if the 2048-token dummy is the only
     reason the call-site variant failed.)
  3. **`GPU_MAX_HW_QUEUES=1`** (`infra/drun.sh` currently forces 4) with the standard config: if the
     hazard is a multi-hardware-queue state, one queue may avoid it without any sync.
  4. `--max-num-batched-tokens 256` (tiny chunk) as a depth limiter, and `VLLM_QWEN4EXP_GDN_CHUNK_PREFILL=0`.
* Do **not** use `AMD_SERIALIZE_KERNEL=3` at TP>1: it deadlocks the profiling run's TP all-reduce
  before any request (§2.2).
* The `torch.unique` manifestation with `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0` is the same hazard,
  not a second bug: the first host sync after the wedged window is `torch.unique` in the MoE staging.
* Offload question (for the lead): decode could not be measured cleanly, so the cost split between
  the 9 GiB/rank expert offload and the model itself is still open. The one quantitative signal is
  that the staging drains are load-bearing and that serialising them costs >=3 min/token — the
  staging path is a large term, but its share of a *clean* decode step is unmeasured. TP2xPP4
  (zero offload) cannot be recommended or rejected from this run.

## 6. Diagnostic patch in the tree (default OFF) — committed

Commit **`a49fb678d1`** ("agent: gfx906: env-gated sync markers to localise the first-prefill wedge")
on `gfx906-opt`: 4 modified files (+17 lines) + new file
`vllm/model_executor/layers/wedge_trace.py`. No build step. `wt(tag, device)` is a no-op unless
`VLLM_GFX906_WEDGE_TRACE` is set; `VLLM_GFX906_WEDGE_TRACE_SKIP=<comma-separated substrings>`
leaves matching sites async (used by E5). `git status` is clean at that commit.
The failed one-drain variants (`VLLM_GFX906_TRITON_CAUSAL_CONV1D_PRESYNC`,
`VLLM_GFX906_GDN_PREFILL_SYNC`) were reverted and are **not** in the tree.
To drop the diagnostics completely: `git revert a49fb678d1` (or `git reset --hard 9f49791113` if
nothing else was committed on top).

## 7. Artifacts

* `scratch/wedge_serve.sh` — TP4 launcher with `SERIALIZE/CONV/CONVSYNC/GDNCHUNK/MAXBT/TRACE/SKIP/PRESYNC/GPUS/NAME/PORT`.
* `scratch/wedge_pyspy.sh` — py-spy dumper (python + native) for a container.
* `scratch/wedge_bench.py` — 512-token streaming TTFT/TPOT/tok-s client (full text on stdout).
* `logs/wedge_trace.out` + `logs/wedge_stacks/trace_markers.txt` — E2 (working recipe) boot/request + 6,411 markers.
* `logs/wedge_probe_progress.txt`, `logs/wedge_probe_out.txt` — E2 timeline (TTFT 274.41 s).
* `logs/wedge_ser3.out`, `logs/wedge_stacks/serialize3_nccl_deadlock.txt` — E1 evidence.
* `logs/wedge_predrain.out` (E3), `logs/wedge_presync.out` (E4), `logs/wedge_fast.out` +
  `logs/wedge_fast_progress.txt` (E5).
* Prior evidence: `notes/10.3`, `notes/17_pp4_fix.md` §2, `logs/pp4_stacks_1951/`.

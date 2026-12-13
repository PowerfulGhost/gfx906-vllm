# 24 — GDN prefill "causal-conv wedge": the conv is innocent, the stall is a Triton compile storm

Date: 2026-12-14 00:34–01:45 (Asia/Shanghai). Owner: agent `conv-kernel`.
Tree: `scratch/wt-conv` (worktree of `gfx906-opt` @ `964408313d`, `vllm/*.so` symlinked from
`gfx906-vllm`). GPU 0 only, no 188 GB model load, every experiment a standalone launch harness.
Raw results: `scratch/wt-conv/results/conv_wedge/` (`.log` + `.tsv` + per-entry `logs/`).

## 0. TL;DR

1. **The Triton prefill conv kernel never wedges.** 100/100 iterations with a sync each, then
   up to **8192 launches behind a single `synchronize()`**, every prefill shape
   (`seqlen` 64–4096 × `dim` 2560/5120), every launch parameter (`num_warps` 1/2/4/8,
   `num_stages` 1/2/3/4, `BLOCK_M` 1/2/4/8/16/32, `BLOCK_N` 128/256/512/1024), every gfx906
   environment knob tested (17/17), and 2/4/8 concurrent processes on one GPU: **100 % PASS**.
   There is no launch-window-depth hazard, no shape hazard, no parameter fix, and no env fix.
2. **The seconds-scale stall is host-side and lives in the FLA GDN chunked-prefill pipeline**
   (`chunk_gated_delta_rule`, `gdn_linear_attn.py:578`), not in the conv. A standalone call with
   real shapes stalls **> 90–120 s with the GPU at 0 % and the host process at ~197 % CPU**
   (state `Rsl`), and each attempt writes **~140 fresh Triton cache entries**, dominated by
   `chunk_fwd_kernel_o` and `chunk_scaled_dot_kkt_fwd_kernel`. That is a **Triton
   autotune/compile storm**, not a compute-ring hang.
3. The engine's numbers fit it: 4 PP stages × ~70 s = 297 s, "migrating stage to stage", with
   "GPU idle 0–4 % and ~450 % host CPU per worker" — the signature of compilation, not of a
   spinning ring. The conv's post-launch sync (`causal_conv1d.py:1002`) is simply the next host
   sync after the storm, so it is where the process *appears* stuck.
4. **Smallest fix, implemented and verified**: pin the FLA gfx906 autotune config lists to one
   config each (~150 compiles per specialization class -> ~6). The same standalone GDN prefill call
   goes from **>120 s (watchdog-killed, GPU idle) to 615 ms cold / 4 ms warm**. Patch is in the
   worktree: new `vllm/model_executor/layers/fla/ops/gfx906_pin.py` + 4 lines in
   `fla/ops/__init__.py`, default ON only on gfx906, escape hatch
   `VLLM_GFX906_FLA_SINGLE_CONFIG=0`. Details and measurements in §10.

## 1. Method and fidelity

`experiments/conv_harness.py` replicates the fork's launch
(`vllm/model_executor/layers/mamba/ops/causal_conv1d.py:954`) of
`_causal_conv1d_fwd_kernel` (`:228`) with the real prefill tensors and the launcher's exact
positional arguments:

| item | value |
|---|---|
| shape | `dim=2560`, `seqlen=512`, `batch=1`, `width=4` (`qwen4exp.embedding_length=2560`, `qwen4exp.ssm.conv_kernel=4` from the GGUF) |
| constexprs | `BLOCK_M=8`, `BLOCK_N=256`, `NP2_STATELEN=4`, `KERNEL_WIDTH=4`, `SILU_ACTIVATION=1`, `HAS_BIAS=1`, `HAS_CACHE_INDICES=1`, `HAS_NULL_BLOCK=1`, `HAS_INITIAL_STATES=0`, `launch_pdl=False` |
| runtime | `num_warps` default 4, `num_stages=2`, grid `(64, 10)`, channel-last `x` |
| fidelity | max abs error vs an `F.conv1d` reference: **1.4e-3** (fp16) |
| `launch_pdl` | `current_platform.is_arch_support_pdl()` is **False** on gfx906 (`platforms/interface.py:1750`), so the real path has no `gdc_wait` either |

Every run is wrapped by `conv_harness.Watchdog` (no completed iteration for N s → dump
`ps`/`rocm-smi --showuse`/`--showpids`, then `os._exit(9)` so the card recovers) and by a shell
`timeout`; each sweep entry runs in its own process (`experiments/sweep.py`) so one bad config
cannot eat the sweep.

## 2. Does the conv kernel alone wedge? — no

`01_kernel_loop.py --iters 100` (sync each iteration): 100/100, 0.20–0.24 ms/iter, no wedge.
Log `01_kernel_loop.log`.

## 3. In-flight window depth (hypothesis 1) — no threshold

`03_window_child.py --n N`: N launches back to back, **no** host sync, then one
`torch.cuda.synchronize()`, repeated. Matrix `01_depth`, log `01_depth.log`, table `01_depth.tsv`.

| N launches in flight | rounds | total launches | result |
|---|---|---|---|
| 1 | 2048 | 2048 | PASS |
| 2 | 1024 | 2048 | PASS |
| 4 | 512 | 2048 | PASS |
| 8 | 256 | 2048 | PASS |
| 16 | 128 | 2048 | PASS |
| 32 | 64 | 2048 | PASS |
| 64 | 32 | 2048 | PASS |
| 128 | 16 | 2048 | PASS |
| 256 | 8 | 2048 | PASS |
| 512 | 4 | 2048 | PASS |
| 1024 | 2 | 2048 | PASS |
| 2048 | 2 | 4096 | PASS |
| 4096 | 2 | **8192** | PASS (0.50 s) |
| 256× 2560² fp16 GEMM (control) | 2 | 512 | PASS |
| conv+GEMM interleaved (control) | 32/8/2 | 512 | PASS |

**No depth threshold.** 8192 conv launches behind one sync complete in 0.50 s. The
"deep in-flight launch window" theory is dead at kernel level, and so is a "drain every K
launches" fix (it would have no kernel-level basis). Note also that the fork's baseline already
drains after **every** prefill conv (`causal_conv1d.py:1002`, default ON), so the engine's
un-drained window is only ~15–25 launches — far below anything that can be tested here.

## 4. Shape dependence (hypothesis 2) — none

Matrix `02_shape`, table `02_shape.tsv`, 14/14 PASS at `BLOCK_M=8`, `BLOCK_N=256`:

| seqlen \ dim | 2560 | 5120 |
|---|---|---|
| 64 | PASS | PASS |
| 128 | PASS | PASS |
| 256 | PASS | PASS |
| 512 | PASS | PASS |
| 1024 | PASS | PASS |
| 2048 | PASS | PASS |
| 4096 | PASS | PASS |

## 5. Launch-parameter sweep — 19/19 PASS

Matrix `03_params` (`n=256` in flight × 4 rounds), table `03_params.tsv`. `BLOCK_M` 1/2/4/8/16/32,
`BLOCK_N` 128/256/512/1024, `num_warps` 1/2/4/8, `num_stages` 1/2/3/4, plus baseline: **all PASS**,
no combination changes behaviour, so there is **no one-line launcher fix** to be had
(`BLOCK_N=512` is merely slower: 26 s vs 8–10 s for the same entry).

## 6. gfx906 environment sweep — 17/17 PASS

Matrix `04_env`, table `04_env.tsv`. `GPU_MAX_HW_QUEUES` 1/2/4/8, `HSA_ENABLE_SDMA` 0/1,
`HSA_USE_SVM=0`, `HSA_ENABLE_INTERRUPT` 0/1, `HSA_NO_SCRATCH_RECLAIM=1`,
`AMD_SERIALIZE_KERNEL` 1/2/3, `HIP_LAUNCH_BLOCKING=1`, `AMD_DIRECT_DISPATCH=1`,
`ROCR_QUEUE_PRIORITY=0`, baseline: **all PASS**. Nothing changes behaviour because at kernel
level there is nothing to change.

## 7. Mixed-kernel depth and multi-process contention — all PASS

* Matrix `06_mix` (20/20 PASS): Q8_0 `ggml_mul_mat_a8` windows up to 2048 deep; Q8+conv
  interleaved up to 2048; a 10-op "GDN layer" mix (`topk`/`sort`/`unique`/`index_select`/MMQ/conv)
  up to 1000 deep; allocator churn (`alloc`); a 216-launch full-forward model, 1 and 3 rounds.
* Matrix `05_multiproc` (9/9 PASS): 2/4/8 processes on GPU 0 each running deep conv windows,
  4 processes running Q8+conv, 8 processes running the layer mix and 8×512-deep conv. No
  multi-process ring interaction at this scale.

## 8. The engine's per-layer op cycle, timed stage by stage

`08_layer_cycle.py --layers 12 --drain conv --sync-stage 1 --experts 64` (host drain between
stages, real fork kernels: 2× Q8_0 `ggml_mul_mat_a8` in-projections, Triton prefill conv, chunked
prefill stand-in, Q8_0 out_projection, then `moe_align_block_size` + w1 `ggml_moe_a8` +
`silu_and_mul` + `ggml_quantize_row_q8_1` + w2 `ggml_moe_a8` + weighted reduce, exactly
`gguf.py:2450-2530`). Log `08_cycle_timing.log`.

| stage | p50 ms | mean ms | max ms (warm-up/JIT) |
|---|---|---|---|
| in_proj, 2× Q8_0 2560² | 1.031 | 21.19 | 262.8 |
| Triton prefill conv | **0.116** | 134.4 | 1746.1 |
| chunked-prefill stand-in (3 kernels) | 0.060 | 1.11 | 13.7 |
| out_proj, Q8_0 2560² | 0.529 | 0.55 | 0.70 |
| MoE region (align + 2 MMQ + silu + quant + reduce) | 7.435 | 9.72 | 36.2 |
| **per layer, steady state** | **≈9.2 ms** | | |

The no-drain variants (`drain none`, 36 layers × 2 rounds, stage toggles nomoe / noconv /
onlymoe / convdrain, logs `08_cyc_*.log`) all PASS as well. So the conv + GGUF MMQ + MoE prefill
region is ~9 ms/layer, ~500× away from the engine's reported ~5 s/layer: **it is the victim, not
the cause**, and it cannot wedge by itself.

## 9. The actual stall: FLA chunked-prefill Triton compile storm

`10_chunk_gdn_probe.py` calls the real `chunk_gated_delta_rule` (FLA, `fla/ops/chunk.py:293`,
i.e. `gdn_linear_attn.py:578`) with real GDN prefill shapes (`T=512`, `H=16`, `K=V=128`, bf16,
`cu_seqlens=[0,T]`, fresh tensors per call). Two runs, the second with the Triton cache already
warm:

| run | observation |
|---|---|
| cold (`10_chunk_probe.log`) | watchdog fires at 120 s: **no iteration completed**, GPU 0 at **0 %** |
| warm (`10_chunk_probe_warm.log`) | watchdog fires at 90 s: process state **`Rsl`, 197 % CPU**, GPU 0 at **0 %**; 141 **new** Triton cache entries in 10 min |

New cache entries by kernel during the stall (warm run): `chunk_scaled_dot_kkt_fwd_kernel` 54,
`chunk_fwd_kernel_o` 28, `recompute_w_u_fwd_kernel` 18, `merge_16x16_to_64x64_inverse_kernel` 12,
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64` 12, `chunk_local_cumsum_scalar_kernel` 4. The
autotune config sets are `chunk_o` = 2×2 BK/BV × 3 warps × 3 stages = 36, `kkt` = 3 BK × 3 warps ×
3 stages = 27, `chunk_delta_h` = 12, `solve_tril` 16 — ~120–150 compilations per specialization
class at ~0.5–1.5 s each on this box.

Interpretation:

* The stall is **host CPU compiling Triton kernels**, GPU idle. That is exactly the engine
  signature: "GPU 0–4 %, no waves" + "~450 % host CPU per worker", TTFT 274 s, and the
  "~70 s per PP stage" pattern (each of the 4 stage processes pays its own storm, sequentially,
  because the first forward of stage *n+1* cannot start until stage *n* sends its activations).
* The conv's post-launch sync `causal_conv1d.py:1002` is the **next host sync after the storm**,
  which is why py-spy/`faulthandler` always names it. Removing the conv only moves the first
  sync (observed: `torch.unique`), and replacing the conv with `F.conv1d` moves it again — both
  are consistent with a stall that has nothing to do with either kernel.
* It also explains why the marker build "worked" (274 s TTFT): it was simply allowed to wait
  through the storm, and why the counter-intuitive cases in notes/20 behaved as they did (a drain
  placed anywhere only changes which sync observes the storm).
* `TRITON_CACHE_AUTOTUNING=1` (which `vllm/env_override.py:181` already forces) does **not**
  prevent it: the storm is *compilation* of every autotune config, and it re-triggers when the
  specialization key changes (freshly allocated/gathered per-layer tensors, alignment classes).

### Why this is not a compute-ring hang

* A spinning ring or spinning waves shows **GPU 100 %**; every stall observed here has the GPU at
  0 % and the process at ~200 % CPU in `R` state.
* `AMD_SERIALIZE_KERNEL=3` deep-locking the profiling all-reduce (notes/20 §2.2) is also a
  host-side RCCL behaviour, not evidence of a ring hazard.
* The fork's own comment ("ring spins at 100 % only killing recovers") never matches what the
  hardware counters show in these runs.

## 10. The smallest change that removes the stall — PATCHED AND VERIFIED

The stall is the number of Triton compilations, so the fix is to stop compiling ~150 autotune
variants. The FLA kernels are autotuned via `@triton.heuristics` → `@triton.autotune` → `@triton.jit`;
truncating the inner autotuner's `.configs` to one config removes the storm without touching any
kernel body. Implemented in the worktree and **verified on GPU 0**:

```
scratch/wt-conv/vllm/model_executor/layers/fla/ops/gfx906_pin.py        (new, 80 lines)
scratch/wt-conv/vllm/model_executor/layers/fla/ops/__init__.py         (+4 lines, call apply())
```

`gfx906_pin.apply()` is a no-op off ROCm/gfx906, is on by default only on gfx906, and has an escape
hatch `VLLM_GFX906_FLA_SINGLE_CONFIG=0`. It pins:

| module | kernel | configs before |
|---|---|---|
| `fla/ops/chunk_o.py:105` | `chunk_fwd_kernel_o` | 36 |
| `fla/ops/chunk_scaled_dot_kkt.py:82` | `chunk_scaled_dot_kkt_fwd_kernel` | 27 |
| `fla/ops/chunk_delta_h.py:149` | `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 12 |
| `fla/ops/solve_tril.py:83,158` | `solve_tril_16x16_kernel`, `merge_16x16_to_{32x32,64x64}_inverse_kernel` | 16 / 16 / 12 |
| `fla/ops/cumsum.py:75,128` | `chunk_local_cumsum_{scalar,vector}_kernel` | 4 / 6 |

Measured effect on the standalone GDN prefill call (T=512, H=16, K=V=128, fresh tensors per call):

| | first call | call 2 | call 3 | triton cache delta |
|---|---|---|---|---|
| no patch, cold cache (`10_chunk_probe.log`) | **> 120 s** (watchdog, GPU 0 %, no progress) | — | — | +158 |
| no patch, warm cache (`10_chunk_probe_warm.log`) | **> 90 s** (watchdog; process `Rsl` at 197 % CPU, GPU 0 %) | — | — | +141 |
| pinned (`10_chunk_probe_pinned.log`, probe-level pin) | **658 ms** | 4.2 ms | 3.8 ms | 0 |
| pinned via the shipped module-level patch, no probe flags (`10_chunk_probe_patched.log`) | **615 ms** | 4.0 ms | 3.8 ms | 0 |

So the same call goes from "hangs with the GPU idle until the watchdog kills it" to 0.6 s cold /
4 ms warm. That is the whole engine pathology in one number.

Caveats and follow-ups:

* Pinning to `configs[0]` is *correct* (configs differ only in tile/warps/stages) but not
  necessarily throughput-optimal. A follow-up should pick one measured config per kernel for
  gfx906 (the fork already uses that pattern in `_ROWS_KERNEL_PROFILES` for QSA).
* The storm re-triggers per *specialization key* (fresh/gathered per-layer tensors, alignment
  classes), so a boot-time pre-warm alone is **not** sufficient — `10_chunk_probe_warm.log` shows
  a full second storm with a warm disk cache.
* `TRITON_CACHE_AUTOTUNING=1` (already forced by `vllm/env_override.py:181`) caches *timings*, not
  compilations, and misses whenever the key changes, so it does not fix this.

## 11. Alternatives considered and closed

| option | why it is not the fix |
|---|---|
| change `BLOCK_M`/`BLOCK_N`/`num_warps`/`num_stages` | 19/19 parameter combos PASS; no combination changes anything |
| a "drain every K launches" limiter | depth has no threshold (8192 in flight PASS); the baseline already drains per conv |
| gfx906 env knobs | 17/17 PASS, including `GPU_MAX_HW_QUEUES` 1/2/4/8, `AMD_SERIALIZE_KERNEL`, `HSA_ENABLE_INTERRUPT`, `AMD_DIRECT_DISPATCH` |
| HIP prefill conv | `gfx906_decode_kernels.cu` has only decode/MTP kernels: `..._mtp_update_width4_kernel` is capped at `query_len <= state_len - 2` and buffers ≤64 tokens per thread. `csrc/mamba/gdn_prefill_conv.cu` is a real fused prefill conv but **CUDA-only** (`__nv_bfloat16`, `tanh.approx.f32`, `__ffma2_rn` gated to sm_103a, `current_platform.is_cuda()`); a HIP port is ~80 lines (drop the length guard and the `candidate_tokens[64]` buffer, keep the rolling `col0..col2`), but it would not remove the stall because the stall is not in the conv |
| reduce expert offload / PP shape | orthogonal: the stall is per-process compilation, present with zero offload and without PP |

## 12. Artifacts

* `scratch/wt-conv/experiments/` — `conv_harness.py`, `01_kernel_loop.py`, `03_window_child.py`,
  `sweep.py`, `gen_matrices.py`, `07_moe_probe.py`, `08_layer_cycle.py`, `10_chunk_gdn_probe.py`,
  `matrices/*.json`
* `scratch/wt-conv/results/conv_wedge/` — `01_kernel_loop.log`, `01_depth.{log,tsv}`,
  `02_shape.*`, `03_params.*`, `04_env.*`, `05_multiproc.*`, `06_mix.*`, `08_cycle_timing.log`,
  `08_cyc_*.log`, `10_chunk_probe.log`, `10_chunk_probe_warm.log`, `logs/`

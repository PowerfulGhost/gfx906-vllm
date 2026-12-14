# 99 — Final report: Qwen3.8-Flash-Next Q8_0 on vLLM with 8x MI50 (gfx906)

Date: 2026-12-13. Author: coordinator (`lead`) + 12 subagents.
Everything below is traceable to a file in this repo; every number carries the command that produced it
in the referenced note. Where we failed, it says so and says why.

---

## 1. Executive summary

**Delivered**

1. A **working gfx906 inference stack in containers** (ROCm 7.14 + prebuilt `torch 2.14.1+gfx906` +
   `triton 3.9.0`), with the whole metal characterised (HBM, P2P, RCCL, rocBLAS, Triton, `torch.compile`):
   `notes/01_runtime.md`, `infra/`.
2. A **fork of the maintained gfx906 vLLM** (`ttdxq/gfx906-vllm` @ `2d34adc8`, vLLM 0.26-dev) that
   **builds from source on our stack with zero HIP/C++ compile errors** — 3 build fixes + 3 runtime
   fixes, all documented: `notes/10_build_gfx906.md`, `infra/build_vllm_gfx906.sh`.
3. The **188 GB Q8_0 GGUF loads and serves** on 8x MI50. Three legal parallel shapes were measured:
   TP4 (20.8 GiB/rank), TP2xPP2 (25.7 GiB/rank + 6 GiB expert offload), and **TP2xPP4
   (16.1 GiB/rank, no offload, 2,043,084 KV tokens)**. Config and tokenizer are synthesised from GGUF
   metadata; 1224/1224 tensors map: `notes/09_gguf_integration.md`.
4. **Three llama.cpp optimizations ported into vLLM and measured** (kernel L1 + module L2):
   - **Q8_0 repacked two-plane prefill GEMM: +34 % … +55 %** on the model's real dense GEMM list,
     **bitwise identical** to the existing MMQ, 24.6 TFLOPS = 47 % of the `v_dot4_i32_i8` roofline.
   - **MoE Q8_0 GEMV geometry ladder: +3.4 … +4.0 %** on a 48-layer decode pass with real weights.
   - **Router top-k by rank: −25 %** kernel time, bitwise-identical ids/weights.
   Full detail: `notes/13_port_mmq.md`, `notes/14_port_moe.md`.
5. A **layered benchmark harness** (L0 correctness / L1 kernel / L2 module / L3 end-to-end) with an
   interleaved A/B runner, exact-token prompts, and per-run provenance (1925 rows in
   `results/summary.csv`): `bench/`, `notes/06_bench_protocol.md`, `notes/11_harness.md`.
6. The **llama.cpp reference yardstick on this exact rig** with the same Q8_0 weights:
   pp512 857 t/s, pp4096 2190 t/s, pp131072 1728 t/s, **tg128 46.2 / 41.5 / 35.3 t/s at 0 / 32k / 128k**.
7. A **complete decode roofline ledger** from the checkpoint's own headers: 1889 MiB/rank/token at TP4
   → **2.83 ms/token = 353 tok/s** HBM ceiling, with the per-component split (`results/profile/roofline_ledger.json`).

**Not delivered (and why)**

**No steady-state end-to-end tok/s for the real model.** The engine loads and serves, but every legal
configuration fails at the first forward step or runs at ~0.1 tok/s. Three distinct root causes were
isolated; none is our code:

| config | memory | outcome | root cause |
|---|---|---|---|
| TP4 | 20.8 GiB/rank | no forward | **QSA merged-QKV cannot shard 2 KV heads over 4 ranks**: `13312/4 = 3328 = 6.5 x 512`. Fused path: `assert main_gate_out.shape == main_q_out.shape`; non-fused path: `split_with_sizes … 3328`. Needs KV-head **replication**, not sharding. |
| TP2xPP2 | 25.7 GiB/rank + 6 GiB offload | generates at **0.1 tok/s** | routed experts stream over PCIe every token (random top-10 of 512) — the "bad regime" of the offload model |
| TP2xPP4 | 16.1 GiB/rank, **0 offload**, 2.04 M KV tokens | first step **RPC timeout**, then ~0.1 tok/s | not yet isolated; the workers sit idle in `worker_busy_loop` while the engine reports 0.1 tok/s, so it is not a kernel or an OOM |

The honest comparison: llama.cpp does **35.3 tok/s** at 128k with the same weights on the same GPUs.
vLLM currently does ~0.1 tok/s and therefore cannot yet be benchmarked against it. See §5 for the
ranked fix list — this is a fork bug, not a hardware or toolchain limit.

---

## 2. What the hardware actually does (measured roofline)

From `notes/01_runtime.md` / `infra/sysinfo.md`, all on MI50 32 GB, ROCm 7.14, torch 2.14.1+gfx906:

| item | measured |
|---|---|
| HBM copy / add / read-only | **803** / 1317 / **769 GB/s** (spec 1024) |
| rocBLAS fp16 4096x4096 (N=K) | M=1 0.17 · M=16 2.44 · M=512 13.2 · M=4096 10.9 TFLOPS (12.7 direct `hipblasGemmEx`) |
| bf16 | works but **1.96-2.45x slower** than fp16 → fp16 only |
| P2P GPU0→others | **works**, 27.2-28.5 GB/s (host-staged 9.3-10.5) → never disable P2P |
| RCCL 8-rank all-reduce | 22.2 GB/s busbw @256 MB, 8.5 @1 MB, 0.97 @64 KB; **5 KB message = 42.9 µs** (latency-bound) |
| Triton 3.9 `tl.dot` fp16 | 6.70 vs rocBLAS 8.68 TFLOPS (1.29x, untuned) — viable on gfx906 |
| not available | hipBLASLt (0 gfx906 kernels), aotriton FlashAttention, fast bf16 |
| ISA ceilings (from the ecosystem docs) | `v_dot4_i32_i8` **51.8 TOPS**, packed fp16 26.4 TFLOPS, int8→fp16 expand + `fdot2` 1.0 TOPS |

Decode traffic at TP4, per rank per token (`results/profile/roofline_ledger.json`):
MoE routed experts 598 MiB (32 %), **GDN projections 526 MiB (28 %)**, lm_head+embd 322 (17 %),
HC 163 (9 %), QSA+indexer 161 (9 %), router+shared 120 (6 %). Total **1889 MiB** → 2.83 ms at 700 GB/s.
Context scaling: only the indexer grows (0.02 ms @512 → 4.6 ms @128k); QSA's attention itself is
depth-independent because of the 2048-token sparse budget.

---

## 3. The llama.cpp side, and what transferred

The reference fork (`/home/powerfulghost/qwen38-flash-next/llama.cpp` @ `gfx906-opt`,
110 fork commits, +11.9 kloc) was catalogued into 16 techniques with their measured effects and their
retractions: `notes/02_llamacpp_catalogue.md`, `notes/02_measured_baseline.md`.

Of the 16, **11 are already present (often in better form) in the new vLLM base**, 1 is structurally
unportable, and 4 were real gaps (`notes/12_gap_analysis.md`). We ported the three that measured as
wins and recorded the rest as negative results:

| port | mechanism | measured | status |
|---|---|---|---|
| **Q8_0 two-plane repack + 64x128 dp4a prefill GEMM** | `qs_stride = ne0 + (16 if ne0%128==0)`, scale plane at `ne1*qs_stride`; row tiles on `blockIdx.x` | **+55.0 / +34.2 / +36.9 / +40.6 %** at M=512/2048/4096/16384 (bitwise identical to MMQ; 24.56 TFLOPS best class) | landed, `VLLM_GFX906_Q8_REPACK_MMQ=1`, default off |
| **MoE Q8_0 GEMV geometry ladder** | LANES/ROWS by (K,N); 640-wide rows take 16x8 | down +10.2/+12.0/+16.2/+7.1 % at M=1/2/4/16; **48-layer decode pass +3.37/+3.98 %** (real weights) | landed |
| **Router top-k by rank** | one block/row, 512 ordered-bit compares, softmax over k winners | **16.07 → 12.03 µs (−25.1 %)**, bitwise-identical ids/weights | landed, M<=16 gated |
| thin-GEMV ladder | BLOCK_K = min(1024, next_pow2(K)) | +20-39 % on HC down M<=4, **0 decode effect** | landed, M-gated; reported as a negative result |
| `VLLM_GGUF_Q8_0_FAST_MMVQ=1` | their "fast" kernel | **−18…−45 %** (scalar MACs, linear in M) | documented as a trap; keep off |
| M=1 GEMV | — | already **627-660 GB/s = 80 % of the read ceiling** | nothing to win |
| M=5..8 dense cliff | `grid.y = vecs` re-reads the weight per token | M=4→5 is **1938 → 5407 µs (3.8x)**; fix = **2.30x** at M=8 | fix implemented, waiting for a build slot |

Rejected after measurement: T3 HC chain (the fork files are SM100-only; the real gfx906 path is
already 3 launches), T6/T7 GDN (already beyond the fork), T11/T14 (sparse gather is already the
architecture), T2 (push-based AR already default at TP2), few-block launch fusions (4-5 µs launch floor).

---

## 4. Status of every configuration tried

| # | config | GPUs | memory | result |
|---|---|---|---|---|
| 1 | TP4, fused QSA prepare | 4 | 20.8 GiB/rank | assert `main_gate_out.shape == main_q_out.shape` |
| 2 | TP4, `VLLM_GFX906_QSA_FUSED_PREPARE=0` | 4 | 20.8 GiB/rank | `split_with_sizes … 3328` (same root cause, one step earlier) |
| 3 | TP2, auto offload | 2 | — | CUDA OOM: estimator provisions 39.4 GiB/GPU, ~65 needed |
| 4 | TP2, `--cpu-offload-gb 55` | 2 | 7.9 GiB/rank | loads, thrashes (host swap), no tokens |
| 5 | **TP2xPP2** | 4 | 25.7 GiB/rank + 6 GiB | **serves and generates, 0.1 tok/s** |
| 6 | **TP2xPP4** | 8 | **16.1 GiB/rank, no offload, 2.04 M KV tokens** | inits (91.5 s), listens, first `sample_tokens` times out; then 0.1 tok/s |
| 7 | TP1 (small model, same engine) | 1 | — | **works**: coherent 64-token text at 43.7 tok/s; L3 S1 TTFT 30.6 ms, TPOT 21.7 ms |
| 8 | Qwen4Exp dummy weights | 1 | — | model path executes end-to-end (garbage text, as expected) |

The small-model result (7) proves the engine, sampler, OpenAI server, KV cache and the harness are all
sound on gfx906; the failure is specific to the Qwen4Exp execution path at TP>2 / PP>2.

---

## 5. What to do next (ranked, with the evidence)

1. **QSA KV-head replication for TP>2** (blocks TP4; ~100 lines in the GGUF merged-QKV adapter +
   `qsa_prepare`'s per-rank head derivation). Evidence: `13312/4 = 3328 = 6.5 x 512`.
   This is the highest-value fix: TP4 is the memory-optimal 4-GPU shape and the one all the tuning
   arms in `notes/15_sweep_plan.csv` assume.
2. **PP4 first-step stall.** Workers idle in `worker_busy_loop`, engine at 0.1 tok/s, zero offload,
   2 M KV tokens free. Next probes: `py-spy` all 8 workers during the stall; `NCCL_DEBUG=INFO` on one
   rank; `--disable-custom-all-reduce`; PP2 vs PP4 step timing. This config is otherwise perfect.
3. **Expert residency policy** (if TP2xPP2 is ever the fallback): the measured 0.1 tok/s is the
   PCIe-streaming regime profiler predicted (281 MiB/token over ~7 GB/s → ~40 ms/token). Keep the hot
   512-expert set resident and never stream on the decode path.
4. **GDN projections** are 28 % of decode traffic and nobody optimises them: 108 GEMV launches/token.
   Fusing qkv+gate there is the largest untouched kernel lever.
5. **Land the M=5..8 multivec fix** (2.30x measured, bitwise-safe) — it is the band hit at 5-8
   concurrent requests.
6. Re-run the matrix in `notes/15_sweep_plan.csv` (INT8/INT4 QSA KV → 2-3x concurrency; MTP depth 2 →
   +25-35 % decode per the fork's own Qwen4 measurement) once (1) or (2) is fixed.

---

## 6. Repo map

```
notes/00_context.md          live decision log + environment facts
notes/01_runtime.md          metal numbers, toolchain verdicts
notes/02_*                   llama.cpp fork catalogue, measured baseline, extracted kernels
notes/04_vllm_audit.md       upstream vLLM AMD Qwen4Exp path audit
notes/07_*                   gfx906 ecosystem intel (what exists, what is dead)
notes/08_q8ops.md            Q8_0 kernel design map + shape->kernel table + all timing tables
notes/09_gguf_integration.md GGUF->vLLM map, sharding rules, memory plan, boot forensics
notes/10_build_gfx906.md     build recipe + every patch with rationale
notes/12_gap_analysis.md     what to port and what not to (evidence-based)
notes/13_port_mmq.md         repacked prefill GEMM: +34..55 %, bitwise identical
notes/14_port_moe.md         MoE GEMV ladder (+3.4..4.0 %), top-k rank (-25 %)
notes/15_knobs.md + csv      216 env knobs census + 63-arm sweep plan + memory verdict
notes/16_profile.md          roofline ledger, config status table, profiler tool verdict
infra/                       Dockerfiles, drun.sh, gpu_alloc.sh, build/run scripts, bench scripts
bench/                       layered harness (runner, L1/L2/L3, A/B, parity, prompts)
kernels/                     standalone HIP harnesses for Q8_0 GEMM/GEMV/MoE
gfx906-vllm/                 the fork, branch gfx906-opt, 6 local commits (ports + fixes)
results/                     1925 measured samples + traces + roofline ledger
```

**Fork state**: `PowerfulGhost/gfx906-vllm`, branch `gfx906-opt`
(base `ttdxq/gfx906-vllm@gfx906/main` = `2d34adc8`), commits:
`8ef60bce4f` HIP VMM startup fix · `b4656180a7` repacked prefill GEMM · `046a0d8d35` repack wiring ·
`bea2ab7df2` dispatch by registration · `444b235e10` MoE GEMV ladder + top-k rank ·
`8423fb9539` QSA fused-prepare gate.

---

## 10. Addendum (evening session): the blockers are now named, reproducible bugs

After the first report, three more hours of work turned "the engine stalls" into **two named,
reproducible bugs with code-level evidence**, and validated the QSA fix at load time.

### 10.1 TP4 QSA KV-head sharding — **FIXED at load time**

Root cause (agent `qsa-tp4`): the GGUF fast path in `QKVParallelLinear.weight_loader` sliced every
checkpoint shard as `rows // tp_size`, so at TP4 K/V kept 128 of a 256-row head and the fused qkv had
**3328 rows = 6.5 heads** instead of the head-aligned **3584 = 14 slots** (12 q/gate pairs + 1 k + 1 v,
with the KV head *replicated* across each group of `tp/total_kv = 2` adjacent ranks — vLLM's own
`num_kv_head_replicas` convention, which the GGUF early-return bypassed).

Fix: `gguf_qkv_local_shard()` in the GGUF branch only, env-gated `VLLM_GFX906_QSA_KV_REPLICATE`
(**default off**), plus `derive_main_q_heads()` in `qsa_prepare` (asserts the width-derived head count
against the layer's). TP1/TP2 take the historical branch byte-for-byte. L0: 15/15, including the
assertion that the old path reproduces the broken 3328 and the new one gives 3584.

**Validated end-to-end at weight-load time**: TP4 boots, loads 23.47 GiB/rank, sizes the KV cache
(8,738 tokens at `--max-model-len 8192`), serves `/v1/models`. Both original failures are gone.
TP4 needs `--cpu-offload-gb 9 --gpu-memory-utilization 0.92` (at 3 GiB offload the KV budget is
`-0.73 GiB`; at 9 GiB it is `+5.03 GiB`).

### 10.2 TP2xPP4 stall — **communicator-level deadlock, root-caused**

Evidence (agent `pp4-debug`, in-flight `py-spy`, twice 10 s apart, `logs/pp4_stacks_1951/`):

```
PP2_TP0/TP1: isend (c10d:3286) <- isend_tensor_dict <- send_tensor_dict <- execute_model:2449   [BLOCKED SENDING TO PP3]
PP3_TP0/TP1: irecv (c10d:3343) <- irecv_tensor_dict <- recv_tensor_dict <- execute_model:2401   [BLOCKED RECEIVING FROM PP2]
PP0_TP0/TP1, PP1_TP0/TP1: sample_tokens -> NcclBroadcast.recv                                   [broadcast posted]
```

A blocking send and its **correctly matched** receive are wedged at the same instant while earlier
stages have a **collective broadcast posted on the same NCCL ProcessGroup**
(`get_pp_group().device_group`). The log emits `An unbatched P2P op ... new 2-rank NCCL communicator`
exactly once at the first request: the lazy P2P communicator handshake races the broadcast that the
earlier stages already posted. Ruled out with evidence: engine/scheduler/batch-queue, shm_broadcast,
PP dispatch, TP2 all-reduce, the conv kernel itself, NCCL P2P transport (`NCCL_P2P_DISABLE=1` same),
OOM; `copy_engine` PP transport is gfx950-only.

Ranked fixes (in `notes/17_pp4_fix.md` §5/§10): (1) **pre-create the PP P2P communicators at init**
(one blocking 1-element send/recv per rank to its neighbour in `PPHandler.__init__`), before any
collective is in flight; (2) give the sampled-token broadcast its own ProcessGroup so collectives and
P2P never share a communicator; (3) avoid PP (TP4, now that 10.1 is fixed).

A synchronous PP transport was also implemented as an experiment (`VLLM_GFX906_SYNC_PP`, default off,
`gpu_worker.py`): it did not fix it — the deadlock is at the communicator level, not in the deferred
handle, which is exactly why fix (1) is the right one.

### 10.3 The next wedge: GDN prefill

With the PP deadlock out of the way (TP4, no PP at all) the first forward wedges all 4 workers in
`Stream.synchronize` immediately after the **Triton `causal_conv1d` prefill launch**
(`vllm/model_executor/layers/mamba/ops/causal_conv1d.py:1002`, the fork's own gfx906 "launch-safety
drain"). With `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0` (eager fallback) the wedge **moves** to
`torch.unique(return_inverse=True)` with idle GPUs — i.e. an upstream kernel never completes and the
first host sync blocks forever. This is the same class the fork's own comment describes
("deterministically wedges the GPU compute ring mid-prefill ... only killing the process recovers"),
but their drain does not cover it at these shapes.

Next probes for whoever continues: identify the `torch.unique` call site (full `py-spy` stack below the
frames we captured; `grep` finds no `unique` in the AMD model path, so it comes from a helper), and
try `AMD_SERIALIZE_KERNEL=3` for one boot to distinguish a launch-window race from a true kernel hang.

### 10.4 What this changes about the deliverable

The three optimization ports (§4) are unaffected — they were validated at kernel/module level with
bitwise or tight numerical evidence. The end-to-end matrix still needs one of: PP fix (1), or TP4
past the GDN wedge. Everything else is ready: the harness is armed (`bench/`, 16/16 self-test), the
golden-outputs path and parity are wired, and `bench/ab_*.sh` can run the four A/B arms as soon as a
server produces a token.

---

## 11. Addendum 2 (late evening): the GDN prefill wedge, fully characterised

### 11.1 What it is

| item | value |
|---|---|
| kernel | Triton prefill **`_causal_conv1d_fwd_kernel`**, `vllm/model_executor/layers/mamba/ops/causal_conv1d.py:228` |
| launch site | `causal_conv1d.py:954` (`BLOCK_M=8`, `BLOCK_N=256`), inside `causal_conv1d_fn` |
| first observed at | the host sync the fork itself added, `causal_conv1d.py:1002` |
| GPU state during the wedge | **idle (0 % use, no waves)**: the launch is enqueued but never retires, so the first host sync blocks forever |
| with `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0` | the wedge moves to the next host sync anywhere downstream (observed: `torch.unique(return_inverse=True)` in the GGUF MoE staging, `gguf_moe_staging.py:163`) — i.e. **the sync is not the culprit, the in-flight window it drains is** |

This is the same class the fork's own comment warns about ("deterministically wedges the GPU compute
ring mid-prefill ... only killing the process recovers the card"), but their post-launch drain only
*observes* it at these shapes.

### 11.2 What does NOT fix it (all measured, one boot each)

| attempt | result |
|---|---|
| `AMD_SERIALIZE_KERNEL=3` | **unusable at TP>1**: never reaches a request; deadlocks the profiling dummy run's TP all-reduce (`ncclAllReduce`, all 4 ranks, GPU 0 %) |
| drain **before** the conv launch (inside `causal_conv1d_fn`) | wedges at the new sync (`causal_conv1d.py:968`) |
| drain **before** `causal_conv1d_fn` at the call site | boot's 2048-token dummy prefill wedges at the new sync (`gdn_linear_attn.py:925`) |
| `--max-num-batched-tokens 512` | no change |
| `GPU_MAX_HW_QUEUES=1` | no change |
| the 8-marker set minus the MoE-staging drains | wedge returns; ranks diverge |

### 11.3 What DOES work, and why it is not benchmarkable

An 8-marker drain set (`VLLM_GFX906_WEDGE_TRACE=1`, diagnostic, default off) makes the first forward
complete: **TTFT 274 s for a 512-token prompt, decode < 0.01 tok/s**. The drains are load-bearing
because they serialise the ~9 GiB/rank CPU-offload expert staging, so this is a correctness recipe,
not a throughput one — it must not be handed to the benchmark harness.

### 11.4 Conclusion and the honest remaining gap

On this stack **every legal parallel shape is now fully explained**, and none of them produces
steady-state tokens:

| shape | status | blocker |
|---|---|---|
| TP4 | loads and serves (after the QSA fix) | GDN prefill wedge (§11.1) |
| TP2xPP4 | loads, 0 offload, 2.04 M KV | PP communicator deadlock (§10.2) |
| TP2xPP2 | generates | PP deadlock + expert offload → 0.1 tok/s |
| TP1 | small model works | the 188 GB model cannot fit one card |

The three optimization ports (§4) remain valid and measured: they were evaluated at kernel and module
level with bitwise or tight numerical evidence, and `bench/ab_*.sh` is wired to confirm them
end-to-end the moment a server produces a token. The wedge is a fork/hardware-toolchain interaction,
not a vLLM algorithm or a port problem, and it is now documented precisely enough that the next step
is mechanical: either bound the prefill launch window without serialising the offload staging
(cadence sweep K, or a per-chunk drain that does not touch the staging path), or remove expert
offload from the equation (fix §10.2 and use TP2xPP4).

---

## 12. Addendum 3: the "gfx906 wedge" was a Triton autotune compile storm — found and fixed

The stall that blocked every end-to-end run in §10-§11 was not a hardware hazard at all.

### 12.1 Root cause

The FLA chunked-prefill kernels behind GDN (`chunk_o`, `chunk_scaled_dot_kkt`, `chunk_delta_h`,
`solve_tril` x3, `cumsum` x2) are `@triton.autotune`d with **~150 variants in total**
(36 + 27 + 12 + 16 + 16 + 12 + 4 + 6). The first call compiles **all of them on the host**, and the
specialization key changes **per layer** (gathered/fresh tensors differ), so the compile set is
re-entered layer after layer. Measured standalone on gfx906 with the real shapes:

| | first call | cache delta |
|---|---|---|
| as shipped | **>120 s** (killed by watchdog) | +158 entries |
| as shipped, warm cache | >90 s | +141 entries |
| **configs pinned to one each** | **0.658 s** | 0 |
| pinned, steady state | **3.8-4.2 ms** | 0 |

The fingerprint matches everything we misread for hours: GPU at **0-4 %** while the step takes
seconds, host at **200-450 % CPU**, `~/.triton/cache` **growing during requests**, the stall
"migrating" stage by stage (it was the next layer's compile), and the fact that adding drains only
moved which `synchronize` observed it.

### 12.2 The fix

`vllm/model_executor/layers/fla/ops/gfx906_pin.py` (commit `ef7d0f4928`, witness log `192b6cf1e3`):
pin each of the 8 autotuners to its first config on gfx906, wired in at the end of
`fla/ops/__init__.py`. No-op off gfx906; `VLLM_GFX906_FLA_SINGLE_CONFIG=0` restores full tuning.
Verified in-engine: the witness line prints and `~/.triton/cache` stays **static at 2617 entries**
through a whole boot and request.

### 12.3 What it exposed

With the compiles gone, a **second, genuine hazard** is unmasked: the `_causal_conv1d_fwd_kernel`
launch can still fail to retire (~100 s per stage, GPU idle), and the MoE/TP-all-reduce point shows a
similar stall. So the compile pauses had been *draining the queue* and hiding them. Both are being
chased with the now-clean instrumentation:

- drains (`VLLM_GFX906_WEDGE_TRACE=1`) do prevent the conv stall — measured A/B: with drains PP0 gets
  past the conv and later blocks at the MoE/AR; without drains it blocks at the conv;
- `--disable-custom-all-reduce` (plain PYNCCL) does not change the conv stall, and with drains on the
  pipeline advances but at 2-3 min/stage, i.e. the drains themselves cost more than they save;
- there is **no amdgpu reset in dmesg** during any stall, so this is not a driver-timeout recovery.

### 12.4 Also fixed and landed in this addendum

| commit | what |
|---|---|
| `964408313d` | PP stage P2P + broadcast communicators materialised at init (`VLLM_GFX906_PP_WARMUP`) — TP2xPP4 went from hard deadlock to producing tokens |
| `2742d0358f` | TP8 zero-offload: block-aligned expert shards (`VLLM_GFX906_MOE_PAD_INTER`) + shared-expert replication; L0 76 passed, L1 5.3e-4 vs tp1, rank-7 contribution exactly 0, unpatched control NaN |
| `192b6cf1e3` | the FLA autotune pin + its witness |
| `afa41633f6` | restore the timed wedge-trace markers dropped by an index merge |

### 12.5 Best-measured table

| config (all zero-offload unless noted) | TTFT (512 tok) | decode |
|---|---|---|
| TP2xPP4, pre-pin | 290 s | 235 s/token |
| TP1xPP8, pre-pin (warm) | 69.3 s | 8.8 s/token |
| TP2xPP4, pin, no drains | >300 s (conv stall) | — |
| TP2xPP4, pin + drains | advances, 2-3 min/stage | — |
| TP2xPP4, pin + plain RCCL | >300 s (conv stall) | — |
| TP1xPP8 + pin | measuring | measuring |

llama.cpp on this same box with the same weights: **pp512 857 t/s, tg128 46.2 t/s**. So there is still
a very large gap, but for the first time every remaining second is attributable to named code rather
than to an unexplained "wedge".

---

## 13. Addendum 4: the overnight optimization loop (state at 06:30)

### 13.1 What was fixed and landed

| commit | change | effect |
|---|---|---|
| `964408313d` | PP stage P2P + broadcast communicators materialised at init (`VLLM_GFX906_PP_WARMUP`) | TP2xPP4 went from hard deadlock to producing tokens |
| `ef7d0f4928` + `192b6cf1e3` | **FLA chunk-prefill autotune pinned to one config per kernel** (`VLLM_GFX906_FLA_SINGLE_CONFIG`), witness logged | removed a ~150-variant host-side compile storm that cost >120 s per GDN call and re-triggered per layer; cache now static in-engine |
| `2742d0358f` | MoE expert shards padded to whole Q8_0 blocks + shared-expert replication (`VLLM_GFX906_MOE_PAD_INTER`) | **TP8 becomes legal**: zero expert offload at 20.29 GiB/rank; L0 76-90 passed, L1 5.3e-4 vs tp1, unpatched control NaN |
| `ba12e4cb79`/`29c31b1781` | checkpoint mmaps released after loading (`VLLM_GFX906_UNMAP_CHECKPOINT`) | VmSize 227 GB -> 71.4 GB per worker; ~25 % off the first-prefill segments |
| `6b3a272037`/`e7f54a8a66` | CPU-only import + test gate repaired | `drun.sh --gpus none -- pytest tests/gfx906 -q` = 76 passed, 14 skipped |
| `ce77b2d535` + 2 | env-gated in-engine all-reduce host/device probe | the tool that proved the collective is not the bottleneck |

Host setup that is now **required** and documented in `notes/28`: `vm.compact_unevictable_allowed=0`
and a real memlock limit (`--ulimit memlock=-1:-1`; the distro hard limit was 8 MiB, so
`mlock2(MLOCK_ONFAULT)` had been failing on every boot). `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` must be
raised (default 300 s kills workers mid-prefill at the current speed).

### 13.2 The open bottleneck, stated precisely

After the pin removed the compile storm, the engine still spends **~14 s in every kernel-bearing
segment** of a forward (`linear_attn.proj_done`, `linear_attn.out_proj`, `moe.experts_post`), while:

* the GPU sits at its **idle clock (925 MHz)** and 0-7 % busy during the stall, bursting to 1725 MHz;
* VRAM has **12.6 GB free** and GTT is 14-62 MB (no capacity/migration effect);
* the host is **not** blocked inside collectives (0.118 ms measured);
* a 5 KiB and a 10 MB in-engine all-reduce cost the **same** ~13.3 s of stream time;
* the same work standalone is fast: `pynccl` 0.060 ms @5 KiB / 0.963 ms @10 MB (19 GB/s, at the PCIe
  roof), fp16 GEMM at the exact TP8 shapes 0.085-0.47 ms, a 36-layer cycle of the real
  conv/MMQ/MoE ops **9 ms/layer**, the causal-conv kernel clean at every depth (4096 launches in
  flight) and every shape;
* the engine/environment is innocent: **Qwen3-0.6B TP1 runs at 46.1 tok/s with a 21.4 ms median gap**
  on this same box, and a tiny Qwen4Exp at TP1 has 0.02-0.04 ms segments;
* every memory lever moves it (PLE out of the fault path -39 %, unmap -25 %, drop_caches -45 %) but
  none removes it, and none of the compute-side levers (queues, clocks, interrupts, thread counts,
  backends, HSA tools, mlock of pinned shmem) moves it at all.

The measurement that will close it is a CUDA-activity profiler trace of one real TP8 prefill, giving
the top-15 kernels by device time together with the gap structure and the host runtime calls that
overlap the gaps. That run is in flight; the candidate classes it distinguishes are (a) one kernel
with a degenerate grid, (b) many kernels whose sum is the stall (then: per-launch cost in this
process, and cudagraphs is the native fix — the cudagraph A/B is queued), or (c) mostly gaps (then:
the host runtime is doing the work, and `hipModuleLoadDataEx`/rocBLAS JIT were both seen in the small
arm and must be checked at these shapes).

### 13.3 Best measured configurations

| config | TTFT (512 tok) | decode |
|---|---|---|
| TP1xPP8 + pin, zero offload | 71.2 s | 8.7 s/token |
| TP2xPP4 + PP warmup, zero offload | 297 s | ~235 s/token |
| TP8 + pad + pin, zero offload | ~35 min/forward (not servable) | — |
| Qwen3-0.6B TP1 (control) | 0.142 s | **46.1 tok/s** |
| llama.cpp same weights/box (yardstick) | pp512 857 t/s | tg128 46.2 t/s |

The gap between the 0.6B control and the 188 GB model on the same hardware, with every individual
kernel measured fast in isolation, is the strongest single clue that the remaining cost is a
*process-level* device interaction rather than arithmetic.

---

## 14. RESOLVED: the per-segment stall was the PyNccl all-reduce call path

**One flag, found by elimination, then made a property of the fork.**

`VLLM_DISABLE_PYNCCL=1` removes the stall completely. The engine's `PyNcclCommunicator.all_reduce`
has a **fixed ~13.3 s cost per call inside this engine process**, independent of payload (5 KiB and
10 MB cost the same). Standalone, in a clean process, the same library is at the PCIe roof
(0.060 ms @5 KiB, 0.963 ms @10 MB = 19 GB/s), so this is an engine-side call-path defect, not a
transport limitation.

### Before / after (TP8, zero offload, 512 ids)

| segment | pynccl | RCCL process group |
|---|---|---|
| `linear_attn.proj_done` | 12.6-15.2 s | **1.00 ms** (p50) |
| `linear_attn.out_proj` | 13.1-15.2 s | **0.47 ms** |
| `moe.experts_post` | 12.8-13.6 s | **0.21 ms** |
| startup forward (48 layers) | 23-30 min | **~35 s** |

| request | before | after |
|---|---|---|
| 512 ids, 64 out | >300 s TTFT, no token | **TTFT 1.59 s, 10.76 tok/s** (median gap 90.0 ms), coherent text |
| 128 ids, 64 tok | — | TTFT 2.05 s, 8.98 tok/s |

### Why it disguised itself so well

* `wt()` markers call `torch.cuda.synchronize(device)` — **device-wide**, so each marker drains
  whatever pynccl wait was pending, no matter which segment it came from. That is why a segment with
  **no collective of its own** (`proj_done` = HC + column-parallel in-projections) appeared to stall
  identically, and it is why the entire investigation kept chasing kernels.
* The GPU was genuinely idle (925 MHz, 0-7 % busy) and the host returns from the call in 0.118 ms, so
  every host-side and device-side probe pointed elsewhere.
* Every memory lever moved the number by tens of percent, which looked like a memory cause.

### Landed

Commit `2bcc79abd6`: `pynccl_disabled()` in `vllm/distributed/device_communicators/pynccl.py` skips
PyNccl by default on gfx906 with a witness log line, keeping `VLLM_GFX906_USE_PYNCCL=1` as the escape
hatch. Verified with a boot that sets **no** pynccl env at all: witness printed, `Using [] all-reduce
backends`, sub-millisecond segments, TTFT 1.59 s, 10.76 tok/s.

`notes/26` §10 records the correction (its earlier "the collective is exonerated" was wrong; its
*transport* conclusion was right), and `notes/27` §0.1/§10 records the resolution.

### Where this leaves the project

First servable configuration of the whole exercise: **TP8, zero expert offload, 10.8 tok/s decode,
1.6 s TTFT at 512 tokens**. For reference, llama.cpp on the same box with the same weights reaches
46.2 tok/s at depth 0, and the HBM decode roof measured earlier is ~353 tok/s at TP4. So the remaining
gap is now ordinary engineering — launch overhead (~2000 launches/step), 96 all-reduces/step, and the
per-component kernels — instead of an unexplained 10^4 stall. The benchmark matrix and the four A/B
arms are running on this configuration.

---

## 15. Final matrix on the shipped configuration (arm B)

> **SUPERSEDED for the batch-5–8 decode and concurrency numbers by §16** (the two
> decode-cliff fixes landed after this matrix: c8 went 128 ms → 59.7/60.0 ms and the
> 8-stream aggregate 58–61 → 133.4 t/s). Single-stream cells are re-measured within
> 0.7 % in §16.3. Keep this section for the single-stream record and for §15.3/§15.5.

Config: **TP8, one PP stage, zero expert offload (20.31 GiB/rank), PLE table on host**,
`-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`,
`--max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096
--no-enable-prefix-caching`, PyNccl disabled by default, `--max-num-seqs 8`, KV 584,612 tokens.
Yardstick: llama.cpp on the same box with the same weights (`pp512 857`, `pp4096 2190`, `pp131072 1728`,
`tg128 46.2`, `tg128@32k 41.5`, `tg128@128k 35.3`).

### 15.1 Single stream

| cell | TTFT | TPOT | decode | prefill | decode vs llama.cpp | prefill vs llama.cpp |
|---|---|---|---|---|---|---|
| S1 512/256 | **494 ms** | 21.99 ms | **45.63 t/s** | **1037 t/s** | 0.99x | **1.21x** |
| S2 4096/256 | 2455 ms | 22.44 ms | 44.73 t/s | 1668 t/s | 1.08x (@4k) | 0.76x |
| S3 32768/256 | 20.46 s | 22.78 ms | 44.07 t/s | 1602 t/s | 1.06x (@32k) | 0.93x |
| S4 131072/256 | 85.98 s | 23.93 ms | 41.94 t/s | 1524 t/s | **1.19x** (@128k) | 0.88x |
| P1 131072/1 | 86.28 s | — | — | 1519 t/s | — | 0.88x |

**Decode is depth-flat: 21.99 → 23.93 ms over a 256x context change (+8.8 %).** The QSA sparse
indexer is not the long-context bottleneck at these depths.

### 15.2 Concurrency (pure decode step, isolated with a 512-token prompt and 256 output tokens)

| streams | TTFT | step | per-stream | **aggregate** | vs llama.cpp 46.2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 494 ms | 22.0 ms | 45.6 t/s | 45.6 t/s | 0.99x |
| 2 | 742 ms | 28.7 ms | 35.0 t/s | **63.5 t/s** | 1.37x |
| 4 | 1473 ms | 34.4 ms | 29.2 t/s | **100.0 t/s** | **2.16x** |
| 8 | 2413 ms | 128.1 ms | 7.8 t/s | 58.3 t/s | 1.26x |

**A cliff between batch 4 and 8** (34 → 128 ms per step). Host load average is flat at 24.5-25.0 on
32 cores across both phases, so it is not host contention; the evidence points at a batch-8-specific
GPU path (the [8] FULL graph replay and/or a kernel that widens above 4 rows). If the step held at
30 ms at batch 8 the aggregate would be ~267 t/s; we get 61. That is the largest remaining
opportunity and it is now precisely bounded.

### 15.3 Scheduler finding: prefills are admitted serially

Cells with concurrency > 1 admit **one prefill at a time** (server log `Running: 1 Waiting: n`), and
already-decoding streams get **one token per 4096-token chunk** (~2.5 s) while another stream
prefills. That is why the cell-mean TPOT at M8 is 651 ms against a 131 ms median ITL, and why the
wall-clock aggregate (5.73 t/s) must **not** be read as serving throughput. Reported separately
because it is a policy property, not a hardware limit.

### 15.4 Scorecard against the yardstick

| metric | vLLM (this work) | llama.cpp (same weights, same box) | ratio |
|---|---|---|---|
| pp512 | 1037 t/s | 857 | **1.21x** |
| pp4096 | 1668 t/s | 2190 | 0.76x |
| pp131072 | 1524 t/s | 1728 | 0.88x |
| decode, single stream, depth 0 | 45.6 t/s | 46.2 | 0.99x |
| decode, depth 32k | 44.1 t/s | 41.5 | **1.06x** |
| decode, depth 128k | 41.9 t/s | 35.3 | **1.19x** |
| decode, 4 concurrent (aggregate) | **100.0 t/s** | not measured here | — |

So on this hardware and these weights, vLLM now **matches or beats the llama.cpp fork on decode and on
short-prompt prefill**, and trails it only on 4k prefill (0.76x). The remaining headroom against the
HBM roofline is still large (decode floor ~0.6-1.1 ms/token per rank vs 22 ms measured), and after the
batch-8 cliff the next targets are the 96 all-reduces per step (~6.5 ms of the 22 ms) and the
graph replay/eager side (~15 ms).

### 15.5 The optimisations that made this possible (all landed, all default-on where safe)

| commit | change | measured effect |
|---|---|---|
| `964408313d` | PP stage P2P + broadcast communicators materialised at init | TP2xPP4: deadlock → tokens |
| `ef7d0f4928` | FLA chunk-prefill autotune pinned to one config per kernel | removed a 150-variant compile storm (>120 s per call, re-triggered per layer) |
| `2742d0358f` | TP8 expert shards block-aligned + shared-expert replication | TP8 legal, zero offload |
| `2bcc79abd6` | **PyNccl all-reduce disabled by default on gfx906** | 13.3 s → sub-ms per collective; engine became servable |
| `85873c9833` | 3-row HC GEMV routed to the wide kernel (+ coupled BLOCK_K fix) | removed a crash that capped the server at 2 concurrent sequences |
| `ba12e4cb79` | checkpoint mmaps released after load | VmSize 227 GB → 71 GB per worker |
| cudagraph config | `mode=none` + `FULL_DECODE_ONLY`, sizes [1,2,4,8] | decode 77.6 → 22.0 ms (**3.53x**) |
| `6b3a272037`,`e7f54a8a66` | CPU-only import/test gate repaired | 76 passed without a GPU |

Plus the three original kernel/module ports (Q8_0 repacked prefill GEMM +34-55 %, MoE GEMV ladder
+3-4 % decode, router top-k -25 %), whose end-to-end A/B arms are running.

---

## 16. Shipped numbers after the two decode-cliff fixes (REVAL2, 2026-12-14 ~22:00)

> **§15 is superseded by this section for every batch-5–8 decode and concurrency number**
> (its c8 = 128 ms / 58–61 t/s / M8 131 ms are pre-fix). §15's single-stream cells stand
> (re-measured within 0.7 %). §15.3 (serialized prefills) and §15.5 (commit table) remain
> valid; §16.7 lists exactly what changed.

The configuration is §15's arm-B cudagraph config with **the two decode-cliff fixes now
default-on** in `gfx906-opt`: `7931337d1d` + `2e7b28514f` (fused HC decode op serves >4 token
rows by 4-row token-parallel chunking) and `15199cfa9c` (`_mmvq_safe_batch` small-row MMVQ
band widened 6 → 8, the `[8]` decode-graph padding width). No kill-switch env is set;
PyNccl keeps its code default (off). Full protocol, per-rep telemetry and run ids: `notes/29`
§P; mechanism: `notes/31` §9.5–9.6.

### 16.1 Provenance (boot contract)

| field | value |
|---|---|
| engine tree | `gfx906-vllm` @ `gfx906-opt`, boot HEAD **`a7bd9ce491`** (docs-only delta); code-bearing commits `2bcc79abd6`, `7931337d1d`, `2e7b28514f`, `15199cfa9c` |
| flags | `--max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --no-enable-prefix-caching -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]` |
| env | `VLLM_GFX906_MOE_PAD_INTER=1; VLLM_GFX906_QSA_KV_REPLICATE=1; VLLM_GFX906_QSA_FUSED_PREPARE=0; VLLM_GFX906_UNMAP_CHECKPOINT=1; HSA_TOOLS_LIB=0; VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` (no `VLLM_DISABLE_PYNCCL`: off is a code default). **Recommended production addition: `;VLLM_GFX906_Q8_MULTIVEC=1`** — env-only, validated as arm 3 (§16.4/§16.6), no-op at ≤4 streams. §16.2–§16.5 numbers were measured without it |
| image | `gfx906-py:v2` `sha256:a5c7b649…` |
| weights / offload | `Model loading took 20.31 GiB` (79.0–82.7 s/rank), **no `Estimated … offload` line** (zero expert offload), PLE on host |
| KV | `GPU KV cache size: 586,829 tokens` (2.24× concurrency at 262,144) |
| graphs | `Capturing CUDA graphs (FULL): 2/2` then `4/4`; resolved `cudagraph_mode=FULL_DECODE_ONLY`, `cudagraph_capture_sizes=[1,2,4,8]`, `max_cudagraph_capture_size=8`, no PIECEWISE pass |
| all-reduce | `Using [] all-reduce backends … group 'tp:0'` and `'ep:0'` |
| boot-to-healthy | ~3.2 min (21:59:35 → 22:02:48) |
| runs | ladder `results/2026-12-14/l3/20261214T1403*Z-r2ladder-c*`; matrix `20261214T141202Z-reval2-single`, `20261214T142052Z-reval2-conc`; numerics `logs/reval2/numerics-shipped.json` |

### 16.2 Fine-grained ladder, post-fix (S1 512 in / 256 out, 2 reps + 1 warmup)

Pure step = median per-request ITL after the last >200 ms interleaved-prefill stall
(`notes/29` §A.4), median over streams and reps.

| streams | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pure step (ms) | 22.0 | 27.8 | 33.9 | 34.4 | **57.8** | **58.4** | **60.0** |
| harness TPOT (ms) | 22.0 | 28.8 | 34.0 | 34.5 | 57.5 | 58.4 | 59.7 |
| aggregate (t/s) | 45.6 | 71.9 | 88.5 | 116.2 | 86.5 | 102.7 | **133.4** |
| pre-fix pure step (ms) | 21.9 | 27.8 | 33.9 | 34.4 | 128.8 | 128.6 | 128.2 |
| **+ MULTIVEC=1 (arm 3, recommended)** | 22.0 | — | — | — | **55.5** | **56.2** | **57.1** |

The **pre-fix row is not re-measured in this run**: those are `batch8`'s same-tree
kill-switch probe values (`notes/31` §9.2: c5 128.6 / c6 125.0 / c8 128.4 ms with the caps
restored; the ladder probe in §1 gives 128.8/128.6/128.2 ms and 62.3 t/s aggregate at c8).
They are the causal control for the 4→5 comparison; the shipped and multivec rows are the
new measurements.

The plateau is **57.8–60.0 ms at 5–8 streams** (spread 4 %); 4→5 is **+23.4 ms (1.68×)**
instead of **+94.4 ms (3.74×)**; 8-stream aggregate **62.3 → 133.4 t/s (2.14×)**, and
**140.1 t/s** with the recommended `VLLM_GFX906_Q8_MULTIVEC=1`. ≤4 streams are unchanged to
the last digit.

### 16.3 Single stream (3 reps + 1 warmup discarded; medians)

| cell | n_in | TTFT | TPOT | decode | prefill | decode vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 512 | 493 ms | 22.06 ms | 45.50 t/s | 1038.7 t/s | 0.98× |
| S2 | 4096 | 2457 ms | 22.50 ms | 44.63 t/s | 1667.4 t/s | 1.08× (@4k) |
| S3 | 32768 | 20.46 s | 22.88 ms | 43.88 t/s | 1601.4 t/s | 1.06× (@32k) |
| S4 | 131072 | 85.64 s | 24.11 ms | 41.64 t/s | 1530.5 t/s | 1.18× (@128k) |
| P1 | 131072 / 1 | 85 759 ms | — | — | 1528.4 | — |

Decode is still depth-flat: 22.06 → 24.11 ms over a 256× context change (+9.3 %), S4 1.18×
the llama.cpp yardstick.

### 16.4 Concurrency cells (3 reps + warmup discarded)

| cell | TTFT | TPOT (cell mean) | wall aggregate | **pure step** | **pure aggregate** |
|---|---:|---:|---:|---:|---:|
| M2 | 129507 ms | 199.3 ms | 2.833 t/s | **29.9 ms** | **66.9 t/s** |
| M4 | 218915 ms | 534.7 ms | 2.872 t/s | **36.9 ms** | **108.3 t/s** |
| M8 | 95063 ms | 605.4 ms | 5.859 t/s | **63.0 ms** | **127.0 t/s** |

Wall aggregate vs pure decode: the M-cell wall numbers are prefill-bound (§15.3), not
serving throughput — see notes/29 §P.6. The decode engine capability is the pure-step
column.

With the recommended `VLLM_GFX906_Q8_MULTIVEC=1` (arm 3) the only affected cell is **M8**:
pure step **59.7 ms / 133.9 t/s** aggregate (TTFT 95.13 s and wall 5.95 t/s unchanged —
prefill-bound); S1–S4/P1/M2/M4 are no-ops (the switch only selects for vecs 5–8).

### 16.5 Numerics gate (the fixes must not change outputs)

* **Single-stream canary:** greedy batch-1 output is bit-identical across nested probes and
  across the two boots measured (shipped and multivec; 128/128 ids). A dedicated pre-fix
  kill-switch boot was **not** re-run — that boot was skipped to release the board; the
  pre-fix path numbers are `batch8`'s same-tree kill-switch probes (notes/31 §9.2), and
  both fixes are code-path no-ops at ≤4 rows (direct fused HC call; MMVQ cap 8 ≥ any
  ≤4-row step), so an output change would have been a red flag.
* **Coherence at batch 8:** 8 concurrent streams on one prompt and 8 streams over 4 distinct
  prompts all coherent/on-topic; no garbage.
* **PPL (8 KB corpus, `bench/ppl.py`):** batch 1 **1.3421**; batch 8 (8 concurrent scoring
  requests) 1.3062–1.3421 — no regression. The tool's printed `gate=FAIL` compares against
  the llama.cpp fork's own-corpus band 4.22–4.25 (`notes/02`), not a vLLM value; ignore that
  band for this corpus. Decode-token NLL: batch 1 **1.1679** vs batch 8 **1.1239**.
* **Batch-1 vs batch-8 first divergence:** tokens 4 / 27 / 49 / 51 with 3–44 % id match,
  continuations coherent. **This is not a numerics regression:** the two paths accumulate in
  a different order (padded `[8]` graph, shape-keyed GEMV/MoE kernels) and admission is
  staggered (`max_num_partial_prefills=1`), so every stream has a different graph-shape
  history; the same intra-batch spread exists in the stored pre-fix dumps
  (`logs/b8/tokens-baseline-c8.json`, first divergence 4/22). Coherence is unaffected.

### 16.6 Scorecard vs the llama.cpp yardstick

| dimension | vLLM post-fix | llama.cpp (Q4_K_XL, same box) | ratio |
|---|---:|---:|---:|
| prefill pp512 | 1038.7 t/s | 857 | **1.21×** |
| prefill pp4096 | 1667.4 t/s | 2190 | 0.76× |
| prefill pp131072 | 1530.5 t/s | 1728 | 0.89× |
| decode depth 0 | 45.50 t/s | 46.2 | 0.98× |
| decode depth 32k | 43.88 t/s | 41.5 | **1.06×** |
| decode depth 128k | 41.64 t/s | 35.3 | **1.18×** |
| aggregate 2 streams (pure) | 66.9 t/s | — | — |
| aggregate 4 streams (pure) | 108.3 t/s | — | — |
| aggregate 8 streams (pure) | 127.0 t/s | — | — |
| aggregate 8 streams (pure), + `Q8_MULTIVEC=1` (recommended) | **140.1 t/s** | — | — |

**Recommended production config — shipped + `VLLM_GFX906_Q8_MULTIVEC=1` (env-only, no code
change).** The switch only selects the multivec Q8_0 decode GEMV for vecs 5–8, i.e. it is a
no-op for every cell with ≤4 concurrent streams (S1–S4, P1, M2, M4). Measured on arm 3
(`notes/29` §P.7, `notes/31` §9.7): c1 22.0 ms (ids bit-identical to shipped), c5 55.5,
c6 56.2, c8 57.1 ms; M8 cell pure step 59.7 ms / 133.9 t/s. **Verdict: adopt** — faster at
the same coherence/canary gate; batch-8 ids differ from the non-multivec build by
accumulation order (coherent, PPL unchanged), which is why the gate is coherence+PPL, not
bitwise ids.

### 16.7 What changed in §15, and what did not

| metric | §A/§15 (pre-fix) | §P/§16 (post-fix) | Δ |
|---|---:|---:|---:|
| S1 decode | 45.63 t/s | 45.50 t/s | -0.3 % |
| S2 decode | 44.73 t/s | 44.63 t/s | -0.2 % |
| S3 decode | 44.07 t/s | 43.88 t/s | -0.4 % |
| S4 decode | 41.94 t/s | 41.64 t/s | -0.7 % |
| S1 TTFT | 494.1 ms | 492.9 ms | -0.2 % |
| S4 prefill | 1524.0 t/s | 1530.5 t/s | +0.4 % |
| M2 pure step | 30.0 ms | 29.9 ms | -0.3 % |
| M4 pure step | 37.0 ms | 36.9 ms | -0.2 % |
| M8 pure step | 131.0 ms | 63.0 ms | -51.9 % |
| M8 pure aggregate | 61.1 t/s | 127.0 t/s | +107.8 % |

Everything else in §15 (serialized prefill admission; the commit history; the three kernel
ports) remains valid. The decode gap to the roofline is unchanged in kind — the two fixes
removed a dispatch cliff, not the per-step kernel-count cost (§16's c4 = 34.4 ms is still
~30× above the weight-traffic floor).

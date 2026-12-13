# 15 — Performance-knob census of `ttdxq/gfx906-vllm@gfx906/main` + prioritized sweep plan

Status: **analysis only**. No GPU touched, no build run, `gfx906-vllm/` tree not modified.
Base read from the working tree at `/home/powerfulghost/dsh_inference_optimize/gfx906-vllm`
(`git log -1` = `2d34adc8ce Merge pull request #40 from ttdxq/release/qsa-int4-gguf-20261211`).
Companion file (machine-readable plan): [`15_sweep_plan.csv`](15_sweep_plan.csv).

Evidence tags used below:

* **SRC** — read directly from code in the base tree (`file:line` given).
* **DOC** — stated in `README.md`, `docs/features/quantization/gguf.md`,
  `docs/configuration/optimization.md`, or the update log.
* **DERIVED** — arithmetic from `scratch/gguf_inventory.json` + config; no measurement.
* **GAP** — from [`12_gap_analysis.md`](12_gap_analysis.md) (kernel-level reasoning, no measurement).

Our three goals (from the brief, and protocol matrix [`06_bench_protocol.md`](06_bench_protocol.md)):
**#1** single-stream 128k decode (TPOT / out-tok/s), **#2** single-stream 128k prefill (TTFT),
**#3** 2–4 × 128k concurrent throughput (aggregate tok/s).

---

## 0. Verdicts up front

1. **There are 216 gfx906/GGUF/ROCm/NCCL/TRITON env vars referenced somewhere in the tree, but only
   ~60 are live for our workload** (Q8_0 weights, Qwen4Exp = QSA+GDN+HC+MoE(512, top-10 routed + 1 shared = 11 routes), gfx906,
   TP; the K-quant/IQ/AITER/FlyDSL/MLA families are dead code for us). This note lists the live ones
   and marks the dead-but-same-family ones as controls.
2. **The memory story is much better than [`12_gap_analysis.md`](12_gap_analysis.md) §5.2 feared.**
   At TP*PP = 8 every rank holds **16.04 GB of experts + 0.68 GB dense = 16.73 GB** (experts are
   TP-sharded, `gguf_loader.py:67-144`), not "191 GB / 8". With the PLE table host-staged (the
   default, `EngramConfig.cpu_offload=True`), TP8 leaves ~8.4–10.5 GB/GPU for KV + workspace at
   `--gpu-memory-utilization 0.90`. **128k × 4 fits at TP8 with f16 KV at util ≥ 0.90**; it does
   **not** fit if the 54.4 GB PLE table is forced into VRAM.
3. **The default `--gpu-memory-utilization` is not 0.9.** With the extensible KV cache (default on
   ROCm, `config/cache.py:391-404`) it resolves to **1.0** and KV pages are committed after graph
   capture from memory actually free (`config/cache.py:493-499`, `v1/worker/utils.py:800-820`).
   The 0.85/0.90/0.95 arms in the plan are therefore *caps* being tested against a 1.0 default.
4. **Highest expected value, in order:** (a) the TP/PP shape and INT8/INT4 QSA KV (they change the
   feasible operating point, not just speed), (b) MTP depth 2 (DOC +34.5 % decode on Qwen4),
   (c) the Q8_0 GEMV row-tile ladder extension (`ROW_TILE_MIN_ROWS` default 2048 → the 2560-row
   projections never use it; GAP rank 2), (d) prefill chunk pinning vs the gfx906 auto probe
   (`--max-num-batched-tokens`), (e) PLE host vs device.
5. **Do this in one server session per arm.** 188 GB of weights + 54 GB PLE mean a cold start is
   minutes (DOC: 294 s cold / 120 s warm on TP2). Every env var in the live set is read at import or
   in a `static` C++ initializer, so **an env change requires a process restart** — nothing in the
   live set can be A/B'd inside a running server. The only "reuse the server" arms are request-level
   ones (concurrency, prompt length) and the noise repeat.

---

## 1. The serve template (our stack, exact)

Constraints that are *not* negotiable (from [`10_build_gfx906.md`](10_build_gfx906.md) §1–2):

* Host has no ROCm; everything runs via `infra/drun.sh` inside `gfx906-py:v2`, venv mounted at `/opt/venv`.
* **`--dtype half`** — gfx906 has no bf16 ALU (~2× slower, and the fused HC/GEMV paths are fp16-only).
* RCCL P2P **works** here (27–28 GB/s `copy_`): never set `NCCL_P2P_DISABLE=1`.
* Our stack is ROCm 7.14 / torch 2.14.1+gfx906 / triton 3.9.0 / RCCL 2.30.4, **not** the repo's
  ROCm 10.2 wheels — use the build from `notes/10`, not `tools/install-gfx906.sh`, unless we fall
  back to Track B.

```bash
# ---- one arm = one server ----
cd /home/powerfulghost/dsh_inference_optimize
GGUF=/home/powerfulghost/qwen38-flash-next/models/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
MTP=/home/powerfulghost/qwen38-flash-next/models/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf

./infra/drun.sh --gpus 0,1,2,3,4,5,6,7 --name sweep-A00 \
  --env VLLM_GFX906_GDN_DEC_V2=1 \
  -- bash -lc '
    /opt/venv/bin/vllm serve '"$GGUF"' \
      --served-model-name qwen38-flash-next \
      --dtype half \
      --tensor-parallel-size 8 \
      --pipeline-parallel-size 1 \
      --max-model-len 131072 \
      --max-num-seqs 4 \
      --max-num-batched-tokens 4096 \
      --gpu-memory-utilization 0.90 \
      --kv-cache-dtype auto \
      --mamba-ssm-cache-dtype float32 \
      --attention-config "{\"indexer_kv_dtype\": \"fp16\"}" \
      --engram-config "{\"cpu_offload\": true}" \
      --enable-prefix-caching \
      --port 8000
  '
```

Notes on the template:

* `--max-model-len 131072` is pinned instead of the repo's `auto` (DOC: PR #38 reaches 228 672
  tokens on one card with `auto`); pinning removes a confound between arms.
* `--max-num-batched-tokens 4096` disables the gfx906 startup budget probe
  (DOC `docs/configuration/optimization.md:100-112`: the probe only runs when **both**
  `--max-num-batched-tokens` and `--max-num-scheduled-tokens` are omitted). Arm A15 removes the pin
  to compare against the probe.
* `--mamba-ssm-cache-dtype float32` is in the repo's own gfx906 Qwen4Exp example
  (`docs/features/quantization/gguf.md:128-140`). The GDN recurrent state is the only state where a
  precision loss compounds over 128k tokens.
* `--attention-config '{"indexer_kv_dtype": "fp16"}'` is the documented gfx906 default
  (`qsa_indexer.py:137` resolves `auto` → fp16 for fp16 models); we pin it to make the indexer cache
  a controllable axis (fp8 halves it).
* `--engram-config '{"cpu_offload": true}'` is the default (`config/engram.py:47`); pinning it makes
  arm A11 (`false`) a clean single-variable comparison.
* do **not** pass `--compilation-config` or `--enforce-eager` unless the arm says so: explicit graph
  args or eager skip the automatic offload planner (`arg_utils.py:2950-2975`, DOC README:307).
* the server is driven by `bench/l3_e2e.py` (matrix + prompts already implemented):
  `python bench/l3_e2e.py --cell S1,S2,S3,S4,P1 --arm a --server-args "<the flags above>"`.

---

## 2. Part A — knob census

Column meanings: **read at** = the site that consumes it (first read site if many);
**default** = literal default in code; **mechanism** = what actually changes;
**#1/#2/#3** = expected direction for decode-128k / prefill-128k / 2–4×128k throughput,
with the one-line justification; **risk** = LOW (bit-identical or trivially reversible),
MED (numerics or memory-plan change), HIGH (documented numerics loss / known-dangerous).

### A1. GGUF Q8_0 dense decode (weights = Q8_0, 811 tensors, 100 % of the model)

All flags are read once at import in `vllm/model_executor/layers/quantization/gguf.py:75-117`
(`_env_flag`/`_env_int`), or in C++ `static` initializers (cached for process lifetime).

| knob | read at | default | allowed | mechanism | #1 | #2 | #3 | risk |
|---|---|---|---|---|---|---|---|---|
| `VLLM_GGUF_Q8_0_ROW_TILE` | `csrc/quantization/gguf/gguf_kernel.cu:1045`; gate `:1061` | **4** on gfx906, 0 elsewhere | 0,2,4 | rows-per-wavefront of the Q8_0 GEMV; 0 = generic 2-rows/block kernel | **?** the fork measured WPR>1 as a loss on prefill-shaped rows and a win only at 1 row/wave; here it is only used for `rows ≥ 2048` (`ROW_TILE_MIN_ROWS`) so it hits `lm_head` (248320) but **not** the 2560-row projections | 0 (prefill uses MMQ, not MMVQ) | 0 | LOW |
| `VLLM_GGUF_Q8_0_ROW_TILE_MIN_ROWS` | `gguf_kernel.cu:1061` | **2048** | ≥1 | lowers the row threshold at which the row-tile GEMV is used | **+1–4 %?** — this is GAP rank 2: at 2560 rows the projections today run the *generic* kernel; `256` would route `attn_qkv` (10240), `ssm_out`, `attn_q/o`, `gate_up`(QSA q 12288) through the 4-rows/wave kernel. Single-variable test of the biggest decode hypothesis | 0 | 0 | LOW (bitwise: partition is per row) |
| `VLLM_GGUF_Q8_0_FAST_MMVQ` | `gguf.py:87` | **False** | 0/1 | selects the Q8_0 specialised MMVQ path (the "fast" variant) | **?** default off on gfx906; the Q8_0 family is the least-tested type in this tree (GAP §5.1). Cheap to test | 0 | 0 | LOW |
| `VLLM_GGUF_Q8_0_M1_SPECIALIZE` | `envs.py:1783`, used `mmvq.cuh:281` | **0** | 0/1 | specialises the M=1 GEMV instantiation (single-token decode) | **? +0–2 %** decode | 0 | 0 | LOW |
| `VLLM_GGUF_MMVQ_SCHEDULE` | `gguf_kernel.cu:1165` | unset (=off) | `a`, `2`, `3`… | `a` = automatic shared-X scheduling for MMVQ | **?**; scheduling only, no numerics | 0 | 0 | LOW |
| `VLLM_GGUF_MMVQ_SHARED_X` | `gguf_kernel.cu:1188` | **0** | 0/1 | share the quantized activation in LDS across the block (only when `vecs==1` and the shape fits 32 KiB) | **? +0–2 %** | 0 | 0 | LOW |
| `VLLM_GGUF_MMVQ_SCHEDULE_TYPE` | `gguf_kernel.cu:1186` | unset = all types | comma list of ggml type ids | restricts the scheduling change to selected quant types (8 = Q8_0) | use `8` to isolate Q8_0 | 0 | 0 | LOW |
| `VLLM_GGUF_MMVQ_ZERO_OUTPUT` | `gguf_kernel.cu:1129` | **0** | 0/1 | zeros the output buffer before the matvec (debug/repro) | **−0.5–1 %** (extra memset) | − | − | LOW, do not enable |
| `VLLM_GGUF_SHARDED_MMVQ_Q8_CACHE` | `gguf.py:103` | **True** | 0/1 | caches the q8_1 quantized activation across sharded projections of the same input (fork T1.5) | 0/− : disable to measure its value | 0 | 0 | LOW |
| `VLLM_GGUF_Q8_1_BUFFER_CACHE` | `gguf.py:89` | **True** | 0/1 | reuses the q8_1 scratch buffer across calls | 0/−: disable to measure | 0 | 0 | LOW |
| `VLLM_GGUF_SINGLE_MMVQ_Q8_CACHE` | `gguf.py:90` | **False** | 0/1 | cache for the single-weight (non-sharded) MMVQ call | **? +0–1 %** | 0 | 0 | LOW |
| `VLLM_GGUF_GROUPED_MMVQ_OUTPUT_CACHE` | `gguf.py:92` | **False** | 0/1 | cache the output buffer of grouped same-type MMVQ | **?** | 0 | 0 | LOW |
| `VLLM_GGUF_FUSED_MMVQ_OUTPUT_CACHE` | `gguf.py:95` | **True** | 0/1 | same, fused variant | 0/− | 0 | 0 | LOW |
| `VLLM_GGUF_GROUPED_SAME_TYPE_MMVQ` | `gguf.py:104`; kernel `gguf_kernel.cu:2676` | **True** | 0/1 | one launch for ≤8 same-type weights (T1.4); capped at 8 by `_can_group_same_type_mmvq` (`gguf.py:1524`) | **+0.3–1 %?** fewer launches per token | 0 | 0 | LOW |
| `VLLM_GGUF_QKV3_MMVQ` | `gguf.py:106`; gate `:1500` | **False** | 0/1 | q/k/v triplet in one launch, **only for K-quants** — Q8_0 cannot reach it today (GAP rank 7) | **0 for us** (verify with `VLLM_GGUF_LINEAR_PROFILE` hit count; costs a rebuild to change) | 0 | 0 | LOW, expected no-op |
| `VLLM_GGUF_SIGMOID_GATED_OUT_PROJ_MMVQ` / `..._RMS_GATED_...` | `gguf.py:82-85` | **True** | 0/1 | fuse the gated out-projection epilogue into the matvec | small; already on | small | — | LOW |
| `VLLM_GGUF_SHARED_EXPERT_FUSED_ACT_DOWN` | `gguf.py:79` | **True** | 0/1 | fuse shared-expert activation into the down MMVQ | small; already on | — | — | LOW |
| `VLLM_GGUF_MERGED_PADDED` | `gguf.py:102` | **False** | 0/1 | legacy zero-padded concat layout for merged mixed-width layers | memory layout only; do not enable (padded = more VRAM) | 0 | 0 | MED |
| `VLLM_GGUF_COALESCE_SAME_TYPE_SHARDS` | `gguf.py:98` | **False** | 0/1 | coalesce same-type shards into one tensor at load | fewer per-layer launches, more contiguous weight reads; untested family | 0 | ? | MED |
| `VLLM_GGUF_FORCE_DEQUANT_MATMUL` | `gguf.py:112` | **False** | 0/1 | dequantize Q8_0 to fp16 once and use rocBLAS | **not viable**: 2× weight bytes (191→~350 GB), and it also disables the K-quant planar path | — | — | HIGH (memory) |
| `VLLM_GGUF_LINEAR_PROFILE` / `_MAX_TOKENS` / `_LIMIT` | `gguf.py:111,358,378` | 0 / 4 / 24 | bool / int | **counting only**: logs which dispatch each linear layer took | n/a — this is our *liveness witness* (T1.4/T1.6 verification) | n/a | n/a | LOW |
| `VLLM_GGUF_GFX906_MMVQ_MAX_BATCH` | `gguf.py:142` | **8** | ≥2 | M (tokens) up to which MMVQ is used instead of MMQ for dense Q8_0 | **?** crossover for MTP (M=2..4) and for 2–4-token decode batches | ? | ? | LOW |
| `VLLM_GGUF_GFX906_Q4_MMVQ_MAX_BATCH` / `_Q6_` | `gguf.py:147,152` | 16 / 16 | ≥2 | same for K-quants — only reachable with the Q4_K_M MTP file | 0 | 0 | 0 | LOW |
| `VLLM_GGUF_GFX906_SMALL_BATCH_MMVQ` | `gguf.py:109` | **True** (gfx906) | 0/1 | the gfx906 small-batch MMVQ gate | 0/− baseline | 0 | 0 | LOW |

### A2. GGUF MoE (512 experts, top-10 routed + 1 shared = 11 routes, expert-inter 640) — decode + prefill

| knob | read at | default | allowed | mechanism | #1 | #2 | #3 | risk |
|---|---|---|---|---|---|---|---|---|
| `VLLM_GGUF_MOE_MMQ_MIN_TOKENS` | `gguf.py:249` | **5** | ≥1 | token count at which grouped MoE switches MMVQ→MMQ | **0** (decode is 1 token); lowering only affects MTP batch (M=2–4) | **?** with MTP on, higher threshold keeps MMVQ (probably slower for 3 tokens); test 2 and 16 | 0 | LOW |
| `VLLM_GGUF_IQ_MOE_MMQ_MIN_TOKENS` | `gguf.py:260` | 192 (gfx906) | ≥1 | IQ-type prefill crossover — **dead for Q8_0** (IQ-only) | 0 | 0 | 0 | LOW |
| `VLLM_GGUF_MOE_WIDE_MMQ` | `envs.py:1810` | **1** | 0/1 | wider 32/64-token grouped tiles | **0** — DOC: "Q8_0 and Q4_K retain the original tiles"; this is a cheap control | **0** | 0 | LOW |
| `VLLM_GGUF_MOE_PREFILL_FUSED_ACT` | `envs.py:1805` | **1** | 0/1 | fuse SiLU·mul with the down-projection q8_1 quant | 0 | **+?** removes one intermediate write per expert; disable to measure | 0 | LOW |
| `VLLM_GGUF_MOE_PREFILL_REUSE` | `envs.py:1800` | **1** | 0/1 | keep resident experts across prefill staging leases | 0 | **+?** only matters with expert cache active (offload configs) | +? | LOW |
| `VLLM_GGUF_MOE_PREFILL_STAGING_MB` | `gguf_moe_staging.py:324`, `gguf_moe_expert_cache.py:972` | **512** when explicit; **auto** otherwise | 0 = off, else MiB | fixes the UVA prefill staging buffer and **disables auto growth** | affects free VRAM for KV (smaller = more KV) | **+?** only in offload configs | +? | MED (memory plan) |
| `VLLM_GGUF_MOE_EXPERT_CACHE` | `v1/worker/gpu_worker.py:1867`; cache `gguf_moe_expert_cache.py` | **1** (on) | 0/1 | resident-expert cache with route-frequency eviction; only active when experts are host-backed | 0 at TP8 (all experts resident anyway) | 0 | 0 | MED |
| `VLLM_GGUF_MOE_EXPERT_CACHE_WORKSPACE` | `gpu_worker.py:1847` | **1** | 0/1 | lets the decode workspace be loaned to the expert pool, KV backing deferred | **+VRAM** (more KV blocks) | 0 | **+** | MED |
| `VLLM_GGUF_MOE_EXPERT_CACHE_DEFER_KV` | `gpu_worker.py:1406` | **1** | 0/1 | defer KV page commit so the expert pool can grow | **+concurrency** | 0 | **+** | MED |
| `VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH` | `gguf_moe_expert_cache.py:371` | **256** | ≥1 steps | max refresh interval (16,32,64… doubling at first) | ~0 | 0 | ~0 | LOW |
| `VLLM_GGUF_MOE_ASYNC_ROUTES` / `_REFRESH_POINTERS` | `gguf_moe_expert_cache.py:361-363` | **0 / 0** | 0/1 | async route snapshot / fused pointer refresh | ? decode, offload configs only | 0 | ? | MED |
| `VLLM_GGUF_MOE_EXPERT_GRAPH` | `envs.py:1796` | **1** | 0/1 | resident experts inside decode CUDA graphs | **+** decode (graph replay, no host read) | 0 | + | MED |
| `VLLM_GGUF_MOE_DECODE_STAGING` | `gguf.py:2166` | dynamic (auto when cache active & 3 tokens) | 0/1 | stage decode experts through the staging buffer | ? MTP decode | 0 | ? | MED |
| `VLLM_GGUF_MOE_GROUPED_DECODE` | `gguf_kernel.cu:3944` | **off** (=only with `group_by_expert`) | 0/1 | one launch for grouped decode routes (tokens==3, topk≤64, hidden 2560) | **?** MTP-3 decode only | 0 | 0 | LOW |
| `VLLM_GGUF_MOE_WEIGHTED_SUM` | `gguf.py:265` | **True** | 0/1 | fused weighted reduce | 0/− baseline | 0 | 0 | LOW |
| `VLLM_GGUF_MOE_FUSED_W2_WEIGHTED_SUM` / `_MAX_TOPK` | `gguf.py:273-276` | **True / 8** | 0/1, int | fuse the down-projection weighted sum for topk ≤ N | **0 for us: 10 routed routes > 8** → the fusion does not fire; `16` may unlock it | 0 | 0 | LOW |
| `VLLM_GGUF_MOE_FUSED_ACT_QUANT` / `_MAX_TOKENS` | `gguf.py:266-269` | **True / 4** | 0/1, int | fuse activation + q8_1 quant (eager path) | 0 | ? | ? | LOW |
| `VLLM_GGUF_MOE_SMALL_K_SUBWARP` | `moe_vec.cuh:75` | **on** (any value ≠ 0) | 0/1 | sub-warp mapping for small K in `moe_vec` | 0/− baseline | 0 | 0 | LOW |
| `VLLM_GGUF_MOE_HOST_FUSED_ACT_W2` | `gguf.py:107` | **True** | 0/1 | host-side fused act+down for host-backed experts | ? offload configs | 0 | ? | MED |
| `VLLM_GGUF_MOE_PROFILE` / `_TIMING` / `_LIMIT` | `gguf.py:301,332,447` | 0 / 0 / 16 | bool/int | counting/timing only | n/a — witness for which MoE path fired | n/a | n/a | LOW |
| `VLLM_GGUF_SHARED_ACTIVATION` | `envs.py:1780`, `gguf_kernel.cu:2930` | **0** | 0/1 | share one activation quantization across N projections | **?** saves one quant read/write per group | ? | ? | LOW |
| `VLLM_GGUF_MMQ_GRIDSWAP` | `envs.py:1788`, `mmq.cuh:12` | **0** | 0/1 | swap MMQ tile order so the weight tile stays L2-resident | 0 | **+? bit-identical block-order change**; free to try | 0 | LOW |
| `VLLM_GFX906_MMQ_Q4K_SPLIT` | `mmq.cuh:570` | **1** | 0/1 | Q4_K-only split accumulate — dead for Q8_0 | 0 | 0 | 0 | LOW |
| `VLLM_GGUF_KQUANT_PLANAR` / `_TYPES` / `_MIN_ROWS` | `gguf.py:169,207`; `gguf_kernel.cu:1342` | **True** (gfx906) | 0/1 | planar repack for q4_K/q5_K/q6_K — **dead for Q8_0 dense**, but the MTP file `mtp-...-shared-Q4_K_M` is Q4_K/Q6_K so it is live if that MTP is used | 0 | 0 | 0 | MED |

### A3. QSA attention + indexer + GDN + HC (Qwen4Exp-specific)

| knob | read at | default | allowed | mechanism | #1 | #2 | #3 | risk |
|---|---|---|---|---|---|---|---|---|
| `--attention-backend` | `arg_utils.py:1120` | auto → `QWEN4_EXP_QSA_TRITON` for this model | any registered name | selects the attention impl; `TRITON_ATTN` would lose the sparse QSA path | **never change** (0, negative) | − | − | HIGH (loses sparsity) |
| `--attention-config` | `arg_utils.py:1939`; fields `config/attention.py:103,189` | `{}` | JSON | `indexer_kv_dtype` (fp16/bf16/fp8), `indexer_logits_dtype`, backend overrides | fp8 indexer halves the indexer cache (~0.75 GiB at 128k→0.6) | ? fp8 may speed scoring | + | MED (precision) |
| `VLLM_GFX906_ATTN_PREFILL_HIP` | `v1/attention/ops/triton_unified_attention_gfx906.py:82` | **1** | 0/1 | use the hand-written HIP prefill attention (1.75–2.4× their Triton at 16k/64k/131k) | 0 | **−15–30 % TTFT if disabled** → control only | 0 | MED |
| `VLLM_GFX906_TRITON_ATTN_PREFILL_3D` | `..._gfx906.py:49` | **1** | 0/1 | 3-D (head, seq, dim) prefill tile layout | 0 | ? control | 0 | LOW |
| `VLLM_GFX906_TRITON_ATTN_PREFILL_SLIM` | `..._gfx906.py:69` | **1** | 0/1 | slim prefill kernel variant | 0 | ? control | 0 | LOW |
| `VLLM_GFX906_TRITON_ATTN_TUNING` | `..._gfx906.py:33` | **1** | 0/1 | gfx906 schedule tuning (segment counts) on/off | ? | **?** — sets `GFX906_MAX_DECODE_SEGMENTS=128`, `PREFILL_SEGMENTS=2`; a real tuning axis | ? | LOW |
| `VLLM_GFX906_HIP_ATTN_GUARD` | `..._gfx906.py:100` | **0** | 0/1 | sync+log counters per dispatch | n/a (debug; costs a sync) | − | − | LOW, keep 0 |
| `VLLM_GFX906_TRITON_RESHAPE_CACHE` | `triton_reshape_and_cache_flash.py:24` | **1** | 0/1 | fused reshape+store KV (decode) and per-token-head quant store | **?** decode write path | 0 | ? | LOW |
| `VLLM_GFX906_ATTN_MULTI_QUERY_3D` / `VLLM_GFX906_TRITON_UNIFIED_ATTN` | `attention/ops/triton_unified_attention.py:22-25` | **1 / 1** | 0/1 | unified-attention decode path gates | ? | ? | ? | LOW |
| `VLLM_QWEN4EXP_NATIVE_QSA_DECODE` | `models/qwen4_exp/amd/qsa.py:885` | **1** | 0/1 | native single-token QSA decode plan (recorded launch sequence) | **+?** — the whole point of the native path | 0 | 0 | LOW |
| `VLLM_QWEN4EXP_NATIVE_HC_MIX` | `amd/hyperconnection.py:392` | **1** | 0/1 | fused HC combine+norm+down+silu+up+gate for 1–4 rows | **+?** (fork T3 = +7.3 % e2e, already banked) | 0 | 0 | LOW |
| `VLLM_QWEN4EXP_HC_GEMV` | `envs.py:1596` | **1** | 0/1 | GEMV for HC down projections K>8192 at M=1–16 | +? decode | 0 | 0 | LOW |
| `VLLM_QWEN4EXP_GDN_OUT_PROJ_GEMV` | `envs.py:1603` | **1** | 0/1 | GEMV for the [2560,3072] GDN out-proj at M=1 | +? decode | 0 | 0 | LOW |
| `VLLM_QWEN4EXP_SHARED_EXPERT_GATE_GEMV` | `envs.py:1600` | **1** | 0/1 | scalar dot for the shared-expert gate | +? decode | 0 | 0 | LOW |
| `VLLM_QWEN4EXP_SMALL_M_GEMV` | `envs.py:1608` | **1** | 0/1 | avoid `tl.dot` tiles at M≤? | +? | +? | +? | LOW |
| `VLLM_QWEN4EXP_GDN_CHUNK_PREFILL` | `envs.py:1592` | **1** | 0/1 | parallel FLA chunk algorithm for GDN prefill | 0 | **+?** prefill (#2) | 0 | MED (numerics) |
| `VLLM_QWEN4EXP_GDN_KV_STATE` | `envs.py:1612` | **1** | 0/1 | K×V recurrent-state order → coalesced single-token decode kernel | **+?** decode | 0 | 0 | MED (layout) |
| `--mamba-ssm-cache-dtype` / `--mamba-cache-dtype` | `arg_utils.py:1443-1446`; `config/cache.py:310-317` | **auto** (→ model dtype) | auto/float32/float16/bfloat16 | dtype of the GDN recurrent state | float32 = +0.28 MB/token-equiv but exact state over 128k (DOC example uses float32) | — | — | MED (numerics) |
| `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT` | `envs.py:1549` | **False** | 0/1 | shuffled KV layout; QSA consumes pages directly | 0 (unsupported for QSA pages) | 0 | 0 | MED |
| `VLLM_GFX906_GDN_DEC_V2` / `VLLM_GFX906_GDN_MTP_V2` | `csrc/mamba/gfx906_decode_kernels.cu:2863, 2604` | **1 / 1** | 0/1 | packed recurrent decode kernel (and MTP variant) | **control** — disable to measure the banked win | 0 | 0 | LOW |
| `VLLM_GFX906_TRITON_CAUSAL_CONV1D` / `_SYNC` | `mamba/ops/causal_conv1d.py:25,41` | **1 / 1** | 0/1 | Triton causal-conv decode update and its sync variant | control | 0 | 0 | LOW |
| `VLLM_GFX906_GDN_TRITON_PREFILL` | `fla/ops/utils.py:35` | **1** | 0/1 | Triton GDN prefill (vs recurrent) | 0 | **control** — big effect expected | 0 | MED |

### A4. Memory plan / expert residency (PR #36 machinery)

| knob | read at | default | allowed | mechanism | #1 | #2 | #3 | risk |
|---|---|---|---|---|---|---|---|---|
| `--gpu-memory-utilization` | `arg_utils.py:1403`; `config/cache.py:493-499` | **None → 1.0** with extensible KV (0.92 otherwise) | (0,1] | device-memory cap; with extensible KV it is a *cap*, KV pages committed after warmup | 0 (KV not binding at 1×128k) | 0 | **+** directly sets max concurrency | MED (OOM risk at 1.0) |
| `--enable-extensible-kv-cache` | `arg_utils.py:1412`; `config/cache.py:391` | **on** (CUDA/ROCm) | bool | reserve VA, commit pages from measured free memory | 0 | 0 | **+** better KV sizing than the estimate | MED |
| `--kv-cache-dtype` | `arg_utils.py:1415`; impl `qsa.py:186-206` | `auto` (=f16) | `auto,float16,bfloat16,fp8,fp8_e4m3,int8_per_token_head,int4_per_token_head,octave_*` | QSA main KV format: f16 = 2·(2·256)·2 B/token/layer; int8 = 2·(256+4) B (inline per-token-head fp16 scales, `qsa.py:391-430`); int4 = 2·(128+4) B | **0** decode speed (bandwidth of the QSA cache is a small share at 128k; but see GAP §5.6) | 0 | **++** int8 ≈1.6×, int4 ≈3.2× more 128k requests | HIGH (numerics) for int4 |
| `--kv-cache-dtype-skip-layers` | `arg_utils.py:1434`; `qsa.py:995` | `[]` | layer ids or `sliding_window` | keep selected layers at native dtype | DOC README: `3 39` with int8 gives better decode; +16 % KV bytes | 0 | + 16 % KV bytes | MED |
| `--block-size` | `arg_utils.py:1401`; `config/cache.py:185` | **64** | multiple of 16 (QSA requires `MultipleOf(16)`, `qsa.py:236`) | KV page size; also the raw-indexer ring divisor (capacity 4) | smaller = less tail waste at 128k, more pages | 0 | + | LOW |
| `--kv-cache-memory-bytes` / `--num-gpu-blocks-override` | `arg_utils.py:1409,1417` | None | bytes / blocks | pin KV capacity, bypassing the planner | reproducibility arm | 0 | reproducibility | MED |
| `--engram-config` (`cpu_offload`) | `arg_utils.py:1941`; `config/engram.py:47`; class pick `nvidia/ngram_embedding.py:450-470` | **`cpu_offload: true`** | JSON | PLE (54.4 GB, 1 token-embedding table) in **host** memory, rows gathered per step, dequantized on GPU | device PLE should cut per-chunk host lookups (**+?** prefill); costs 6.8 GB/GPU at TP8 | **−? on #1** (decode gather is tiny) | **−** kills concurrency | MED |
| `--cpu-offload-gb` | `arg_utils.py:1484` | None → auto | GiB | UVA offload of `experts` when the auto planner estimates they do not fit | 0 at TP8 | 0 | 0 | HIGH if forced (PCIe reads per token) |
| `--cpu-offload-params` | `arg_utils.py:1486` | auto `{"experts"}` when planner decides | set | which parameter groups go to UVA | — | — | — | HIGH |
| `VLLM_GGUF_MOE_EXPERT_CACHE*` | see A2 | on | — | residency/eviction policy | see A2 | see A2 | see A2 | MED |
| `VLLM_GFX906_TRITON_RESHAPE_CACHE` | see A3 | 1 | 0/1 | KV write path | see A3 | 0 | ? | LOW |
| `VLLM_ROCM_MLOCK_HOST_SHMEM` / `_MAX_GB` / `_LOAD_SWEEP` | `envs.py:1566-1579` | **1 / 0 / 0** | bool / GB / bool | mlock host SHM for the host-resident tables (PLE, offloaded experts) | +? host page-fault stalls | +? | +? | MED (host RAM pressure) |
| `VLLM_ROCM_ENGRAM_HIP_VMM` | `envs.py:1619` | **False** | 0/1 | HIP VMM host memory for DP-shared engram tables (DP>1 only) | 0 | 0 | 0 | LOW |
| `VLLM_GGUF_PREFILL_BLOCK_ALIGN` | `envs.py:1792` | **0** | 0/1 | align hybrid cache pages to the single-request prefill budget (DOC: 4096-token budget can use 2048-token pages) | 0 | **+?** fewer chunk boundaries | 0 | MED (page size ↑ = KV ↓) |

### A5. Comms / distributed (all-PCIe, 2 hops, no XGMI)

| knob | read at | default | allowed | mechanism | #1 | #2 | #3 | risk |
|---|---|---|---|---|---|---|---|---|
| `--tensor-parallel-size` / `--pipeline-parallel-size` | `arg_utils.py:1218,1180` | 1 / 1 | 1..8 | **the** shape knob: TP does 2 all-reduces/layer over PCIe; PP does point-to-point and splits KV per rank | fork data: TP2×PP4 > PP8 on this rig (+4.15 % 128k decode) | +16.68 % pp4096 (fork) | PP gives 2–4× per-rank KV headroom | MED (PP support in this tree unverified) |
| `VLLM_CAR_PUSH` | `csrc/custom_all_reduce.cu:33` | **1** (push) | 0/1 | push-based one-shot custom all-reduce vs pull | **+1.4 %?** vs RCCL (fork B-48); only admitted at `world_size==2` or fully-connected (`custom_all_reduce.py:525`) | — | — | MED (hang on bug) |
| `VLLM_CUSTOM_ALLREDUCE_ALGO` | `custom_all_reduce.cuh:329` | unset | string | select AR algorithm | ? | ? | ? | MED |
| `--disable-custom-all-reduce` | CLI | off | flag | force RCCL | **control** for the AR arm | — | — | LOW |
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` | `envs.py:1625` | **NONE** | FP/INT8/INT6/INT4/INT3/NONE | QuickReduce AR quantization (`csrc/rocm/quickreduce/`) | **?** decode TP8 AR is small; INT8 may help | ? | ? | MED (numerics) |
| `VLLM_ROCM_QUICK_REDUCE_MIN/MAX_SIZE_BYTES_MB`, `_QUANTIZATION_MIN_SIZE_KB` | `envs.py:1644-1657` | None (kernel defaults) | int | size window in which QuickReduce is used | ? | ? | ? | LOW |
| `--enable-expert-parallel` | `arg_utils.py:1318` | False | flag | EP for MoE all-to-all; on single node with PCIe this adds a dispatch/combine | **−** expected | − | − | HIGH (likely unsupported for GGUF) |
| `--all2all-backend` | `arg_utils.py:1331` | auto | enum | all-to-all impl for EP/DP | — | — | — | HIGH |
| `--async-scheduling` | `arg_utils.py:1852` | False | flag | overlap scheduler CPU work with GPU | **+?** decode | **+?** TTFT | +? | MED |

### A6. `vllm/envs.py` entries that matter outside the families above

Only entries that can change L3 numbers for us; the canonical registry is `vllm/envs.py:665-2858`
(368 entries, 103 with `VLLM_` prefixes).

| knob | read at | default | mechanism | direction / note | risk |
|---|---|---|---|---|---|
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `envs.py:1194` | 0 | allow `max_model_len` beyond the model's declared context | not needed: native 262 144 ≥ our 128k | LOW |
| `VLLM_KV_CACHE_LAYOUT` | `envs.py:2188` | None | force a specific KV layout string | **do not** — QSA uses block-compact pages and bypasses this | HIGH |
| `VLLM_BATCH_INVARIANT` | `envs.py:684` | 0 | batch-invariant kernels (disables some fusions) | expect **−**; only for parity debugging | MED |
| `VLLM_ROCM_USE_AITER*` (17 vars) | `envs.py:1375-1527` | mostly False/True for NVIDIA | AITER kernels | **dead for us** (no aiter in our venv, no fp8 on gfx906); leave off | LOW |
| `VLLM_ROCM_USE_SKINNY_GEMM` | `envs.py:1537` | True | skinny GEMM dispatch | gfx906 excluded by `VLLM_SKINNY_ARCHES` (note 10 §2.5) → dead | LOW |
| `VLLM_ROCM_CUSTOM_PAGED_ATTN` | `envs.py:1545` | True | ROCm paged-attention | must stay off for gfx906 (kernel body is `UNREACHABLE_CODE`; note 10 §2.4) | HIGH |
| `VLLM_ROCM_GFX906_ALLOW_BF16` | `envs.py:1560` | False | allow bf16 on gfx906 | never: no bf16 ALU (~2× slower) | HIGH |
| `VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE` | `envs.py:812` | 256 MB | sleep-mode chunk | irrelevant | LOW |
| `VLLM_USE_NCCL_SYMM_MEM` / `VLLM_ALLREDUCE_USE_SYMM_MEM` | `envs.py:2407,2271` | 0 / 1 | symmetric-memory AR | gfx906/ROCm: no NVLS/SymmMem → no-op | LOW |
| `VLLM_WORKER_MULTIPROC_METHOD` | `envs.py:1000` | fork | fork/spawn | fork is right for one node | LOW |
| `VLLM_COMPILE_CACHE_SAVE_FORMAT` | `envs.py:2482` | binary | compile-cache format | startup time (DOC PR #38: 454→294 s) | LOW |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `envs.py:823` | 0 | breakable graphs | interacts with the expert cache/planner; keep 0 | MED |
| `VLLM_ENGINE_ITERATION_TIMEOUT_S` | `envs.py:864` | 60 | watchdog | raise for 128k prefill arms (a 300 s chunk is normal) | LOW |
| `VLLM_ROCM_USE_GFX906_TRITON_CAUSAL_CONV1D_UPDATE` | `envs.py:1554` | False | alternate conv1d update | control | LOW |
| `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF` | `device_allocator/alloc_conf.py:28-30` | unset | allocator config | `expandable_segments:True` can change fragmentation at 128k; one arm worth | MED |
| `NCCL_*` (24 names) / `RCCL_*` | `vllm/utils/nccl.py`, `distributed/…` | n/a | RCCL tuning | `VLLM_NCCL_SO_PATH` must point at our librccl; **do not set `NCCL_P2P_DISABLE`** (P2P verified working) | LOW |
| `TRITON_CACHE_DIR` | `snapshot/runtime.py:112` | `~/.cache/triton` | Triton cache | startup only; keep warm between arms | LOW |
| `TRITON_PRINT_AUTOTUNING` | `jit_monitor.py:105` | 0 | log autotune results | useful during kernel arms | LOW |
| `HSA_TOOLS_LIB`, `HSA_FORCE_FINE_GRAIN_PCIE` | `env_override.py:122` (unset by vLLM) | unset | ROCr tools / fine-grain PCIe | the fork *required* `HSA_FORCE_FINE_GRAIN_PCIE=1` for its broadcast AR; test with `VLLM_CAR_PUSH` arm | MED |

Dead-but-listed (no code path for our weights; do not spend GPU time): `VLLM_GGUF_Q4_K_*`,
`Q5_K_*`, `Q6_K_*`, `K45_*`, `IQ*`, `VLLM_ROCM_AITER_*`, `VLLM_ROCM_MUSE_*`,
`VLLM_ROCM_FP8_MFMA_PAGE_ATTN`, `VLLM_USE_DEEP_GEMM*`, `VLLM_USE_FLASHINFER_*`, `TRITON_MLA`,
`TRITON_FA2`, `VLLM_XPU_*`.

### A7. CLI / engine config (the ones that matter)

Defaults from the config classes; CLI line numbers from `vllm/engine/arg_utils.py`.

| flag | default | values | what it changes | #1 | #2 | #3 | risk |
|---|---|---|---|---|---|---|---|
| `--tensor-parallel-size` (`:1218`) | 1 | 1–8 | weight shard + AR width | ? | ? | **++** | MED |
| `--pipeline-parallel-size` (`:1180`) | 1 | 1–8 | layer split, KV split per rank, p2p | ? | ? | **++** | MED |
| `--dtype` (`:978`) | auto | half/float16/… | compute dtype; **must be half** on gfx906 | 0 | 0 | 0 | HIGH if not half |
| `--max-model-len` (`:992`) | model max (262144) | int / auto | KV capacity requirement per request | 0 | 0 | **−−** if too large | LOW |
| `--max-num-seqs` (`:1772`) | **128** | ≥1 | concurrent sequences; also sizes graph capture | 0 | 0 | **++** (must be ≥ N) | LOW |
| `--max-num-batched-tokens` (`:1758`) | **2048** (or gfx906 auto probe if omitted) | ≥1 | prefill chunk = TTFT vs ITL trade-off; sizes prefill workspace (0.5 GiB + 0.5 MiB/token, `prefill_budget.py:14-24`) | 0 | **++** larger = lower TTFT but −3 GB KV | + | MED (memory) |
| `--max-num-scheduled-tokens` (`:1765`) | None | ≥1 | second half of the auto-probe condition | 0 | **?** | + | MED |
| `--gpu-memory-utilization` (`:1403`) | None → 1.0 extensible | (0,1] | device memory cap | 0 | 0 | **++** | MED |
| `--kv-cache-dtype` (`:1415`) | auto | see A4 | KV format/bytes | 0 | 0 | **++** | HIGH (int4) |
| `--kv-cache-dtype-skip-layers` (`:1434`) | [] | ids | mixed precision per layer | +? | 0 | − 16 % KV | MED |
| `--block-size` (`:1401`) | 64 | mult. of 16 | page granularity | ? | ? | + | LOW |
| `--enable-prefix-caching` (`:1420`) | **None → on** | bool | prompt cache; our benchmark prompts are distinct → no hits, only overhead | −0–1 % | −0–1 % | 0 | LOW |
| `--enable-chunked-prefill` (`:1815`) | on where supported | bool | required for 128k prefill with a small token budget | 0 | 0 (must stay on) | 0 | HIGH if off |
| `--enforce-eager` (`:1001`) | False | flag | disables CUDA/HIP graphs | **−−** (DOC: Qwen4 decode 69.7 tok/s with graphs; eager is the slow path) | − | − | MED |
| `--compilation-config` (`:1936`) | auto | JSON | `cudagraph_capture_sizes`, `mode`, `cudagraph_mode`; explicit values **skip the auto offload planner** | ? decode | 0 | **?** `[1,3]` saves ~0.2 GiB/card (DOC) | MED |
| `--speculative-config` (`:1910`) | None | JSON | MTP draft depth; needs the MTP GGUF (2.78 GB Q8_0) or the fused 191 GB file | **++** (DOC +31.5 % on Qwen4 at depth 2) | 0 (slight −, drafts add tokens) | + | MED (accept rate) |
| `--cpu-offload-gb` / `--cpu-offload-params` (`:1484,1486`) | auto | GiB / set | expert UVA offload | 0 at TP8 | 0 | 0 | HIGH if forced |
| `--mamba-ssm-cache-dtype` (`:1446`) | auto | auto/fp32/fp16 | GDN state precision | ±, tiny memory | 0 | 0 | MED |
| `--engram-config` (`:1941`) | `cpu_offload:true` | JSON | PLE host vs device | see A4 | see A4 | see A4 | MED |
| `--limit-mm-per-prompt` / `--language-model-only` (`:1514,1511`) | None | JSON/flag | multimodal profiling memory; `image:0` does **not** enable auto offload, `--language-model-only` does (DOC README:242) | +free VRAM | +free VRAM | +free VRAM | LOW |
| `--async-scheduling` (`:1852`) | False | flag | CPU/GPU overlap | +? | +? | +? | MED |
| `--enable-expert-parallel` (`:1318`) | False | flag | MoE EP | − | − | − | HIGH |
| `--swap-space` | **removed in V1** | — | preemption is RECOMPUTE, not swap (DOC optimization.md:84-87) | — | — | — | — |
| `--max-num-partial-prefills` | **removed in V1** | — | not in this tree | — | — | — | — |
| `--num-gpu-blocks-override` (`:1417`) | None | blocks | pin KV capacity | repro only | repro | repro | MED |

---

## 3. Part B — memory / feasibility model (DERIVED from `scratch/gguf_inventory.json`)

### 3.1 Weight inventory (1224 tensors, 176.94 G params, 188.21 GB packed)

| component | bytes | share | how it shards |
|---|---:|---:|---|
| MoE routed experts (144 tensors = 48 layers × 3, `[640,2560,512]` Q8_0) | **128.346 GB** | 68.2 % | per-expert unit; TP splits the **expert index** (stacked-expert naming: `gguf_adapters/qwen4_exp.py:152-158`; planner `weights = ceil(experts/tp) + other`, `gguf_loader.py:112-115`); **PP splits layers** |
| PLE / n-gram table (`per_layer_token_embd.weight`, `[160, 320001536]` Q8_0) | **54.400 GB** | 28.9 % | ETP=TP shard; **host-pinned by default** (`EngramConfig.cpu_offload=True`) |
| token_embd + lm_head | 1.351 GB | 0.7 % | vocab-parallel |
| GDN (36 layers: qkv 10240×2560, z 6144×2560, out 2560×6144) | 2.221 GB | 1.2 % | TP |
| QSA (12 layers: q 12288×2560, k/v 512×2560, o 2560×6144) | 0.635 GB | 0.34 % | TP |
| indexer (12 layers, BF16 q/k proj + norms) | 0.039 GB | 0.02 % | TP |
| hyper-connections (48 layers × 2 branches, down/up 10240×320) | 0.684 GB | 0.36 % | TP |
| router (48 × F32 512×2560) + shared expert (3×640×2560) | 0.503 GB | 0.27 % | TP |
| PLE layer weights + output HC + norms | 0.041 GB | 0.02 % | TP |

**Per-GPU weights are identical for all three shapes** because TP×PP = 8 in each:
`experts/8 = 16.043 GB` + `dense/8 = 0.684 GB` = **16.727 GB/GPU** (15.58 GiB).
What differs is *how many layers* each rank owns (KV bytes/rank) and *what the interconnect does*:

| shape | layers/rank | experts/GPU | dense/GPU | weights/GPU | QSA layers/rank | all-reduce/token | p2p |
|---|---:|---:|---:|---:|---:|---|---|
| TP8 / PP1 | 48 | 16.043 | 0.684 | 16.727 GB | 12 | 2 × 48 ranks-8 | — |
| TP4 / PP2 | 24 | 16.043 | 0.684 | 16.727 GB | 6 | 2 × 24 ranks-4 | 1 send/recv per boundary |
| TP2 / PP4 | 12 | 16.043 | 0.684 | 16.727 GB | 3 | 2 × 12 ranks-2 | 3 boundaries |

MTP (optional): `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` = 2.776 GB (32 tensors, layer 48);
at TP8 ≈ **0.35 GB/GPU** on the last PP stage.

### 3.2 KV per token per rank (QSA layers only; GDN layers keep a constant state)

Per-rank main-cache bytes per token per QSA layer (`qsa.py:158,318,391-430`):
`heads_per_rank = max(1, 2 // TP)` = **1 for every TP ≥ 2**, and
`kv_last_dim = 2 · (head_dim + 4)` for int8 (256+4) / int4 (128+4), or `2 · head_dim` f16.

| cache | B/token/layer/rank | B/token over 12 layers (PP1) | 128k request (PP1) | exp. 512k = 4×128k (PP1) |
|---|---:|---:|---:|---:|
| f16/bf16 | 1 024 | 12 288 (12.0 KiB) | **1.611 GB** | 6.44 GB |
| int8_per_token_head | 520 | 6 240 (6.1 KiB) | 0.818 GB | 3.27 GB |
| int4_per_token_head | 264 | 3 168 (3.1 KiB) | 0.415 GB | 1.66 GB |

Divisor by PP (each rank owns fewer layers): PP2 ×0.5, PP4 ×0.25.

Indexer cache (`models/qwen4_exp/common/qsa_indexer.py:910-979`): only the **compressed-key**
cache is per token — one 128-wide row per `compress_ratio = 4` tokens
(`qwen4exp.attention.compress_ratios` = 4 on layers 3,7,…,47), fp16 by default →
64 B/token/layer → **768 B/token → 0.101 GB per 128k** (PP1); `indexer_kv_dtype=fp8` halves it.
The raw-key cache is **one 4-row block per request for its whole lifetime**
(`CircularBufferManager.max_num_blocks_per_req() == 1`,
`single_type_kv_cache_manager.py:1558-1581`), i.e. ≤12 KB per request in total — it does *not*
scale with context. Planning value used below: **f16 13 056, int8 7 008, int4 3 936 B/token/rank**
(main + indexer), i.e. 1.711 / 0.919 / 0.516 GB per 128k request at PP1.

GDN recurrent state (per sequence, not per token): 36 layers × 6 v-heads/rank × 128 × 128 ×
fp32 = **14.2 MB/seq** at TP8 PP1 (fp16 7.1 MB) + 0.55 MB conv. Negligible vs 1.6 GB KV.

Workspace: the prefill probe is `0.5 GiB + 0.5 MiB/token` (`v1/core/sched/prefill_budget.py:14-24`),
i.e. **1.61 GB at chunk 2048, 2.68 GB at 4096, 4.83 GB at 8192, 9.13 GB at 16384**. The planner
sizes KV *after* measuring this peak, so it must be subtracted from the KV budget.
Graph pool + HIP/RCCL overhead: ~1.0 GB assumed (0.7 runtime + 0.3 full-decode graph).

### 3.3 What is left for KV, and how many 128k requests fit

Card = 34.343 GB (31.98 GiB). **free = util·34.343 − 16.727 (weights) − PLE − 1.0 (overhead+graph)
− workspace.** Max single-request context is capped by the model at 262 144.

| shape | PLE | util | chunk | free GB | 128k concurrency f16 / int8 / int4 |
|---|---|---|---:|---:|---|
| TP8 | host | 0.85 | 4096 | 8.78 | 5.1 / 9.6 / 17.0 |
| TP8 | host | 0.85 | 8192 | 6.63 | **3.9** / 7.2 / 12.9 |
| **TP8** | **host** | **0.90** | **4096** | **10.50** | **6.1 / 11.4 / 20.3** |
| TP8 | host | 0.90 | 8192 | 8.35 | 4.9 / 9.1 / 16.2 |
| TP8 | host | 0.95 | 4096 | 12.21 | 7.1 / 13.3 / 23.7 |
| TP8 | host | 0.95 | 8192 | 10.07 | 5.9 / 11.0 / 19.5 |
| TP8 | host | 1.00 | 4096 | 13.93 | 8.1 / 15.2 / 27.0 |
| TP8 | host | 1.00 | 8192 | 11.78 | 6.9 / 12.8 / 22.8 |
| TP8 | **VRAM** | 0.85 | 8192 | **−0.17** | **fails to start** |
| TP8 | VRAM | 0.90 | 4096 | 3.70 | 2.2 / 4.0 / 7.2 |
| TP8 | VRAM | 0.90 | 8192 | 1.55 | 0.9 / 1.7 / 3.0 |
| TP8 | VRAM | 0.95 | 4096 | 5.41 | 3.2 / 5.9 / 10.5 |
| TP8 | VRAM | 1.00 | 4096 | 7.13 | 4.2 / 7.8 / 13.8 |
| TP4×PP2 | host | 0.90 | 4096 | 10.50 | 12.3 / 22.9 / 40.7 |
| TP4×PP2 | host | 0.90 | 8192 | 8.35 | 9.8 / 18.2 / 32.4 |
| TP2×PP4 | host | 0.90 | 4096 | 10.50 | 24.5 / 45.7 / 81.4 |
| TP2×PP4 | host | 0.90 | 8192 | 8.35 | 19.5 / 36.4 / 64.7 |

### 3.4 Verdicts

**(a) Does 128k fit at TP8 with the PLE table in VRAM?**
For one request yes; for concurrency only **1–3 × 128k**: 1.2 at 0.85/4096, 2.2 at 0.90/4096,
3.2 at 0.95/4096 — and **never 4** at any util. At `--gpu-memory-utilization 0.85` with chunk 8192 the
weights + table + workspace exceed the cap and the engine cannot start. With the default chunk
2048 (workspace 1.61 GB) the numbers improve by ~1 request but 6.8 GB/GPU is still pure loss.
**Recommendation: do not put PLE in VRAM for the 128k workloads.** PLE-in-VRAM is only interesting
as a *prefill TTFT* experiment at TP8 with 1 request (arm A11), and it is **impossible** at
TP4×PP2 (13.6 GB/GPU on the stage that owns layer 1) and TP2×PP4 (27.2 GB/GPU), because the table
is ETP-sharded only and the PLE layer lives on one PP stage.

**(b) Does 128k fit with the PLE table host-staged?** Yes, everywhere, with margin:
TP8/PP1 at util 0.85 has 8.78 GB free at chunk 4096 → 5.1 × 128k f16 or 9.6 × int8;
a single 128k request needs only **1.71 GB**. A **262 144-token single request also fits**
(3.42 GB) at every util ≥ 0.85, which is why the repo's `--max-model-len auto` reaches 223k on
one card.

**(c) What does that mean for #3 (2–4 × 128k)?**

| target | TP8/PP1 f16 | TP8/PP1 int8 | TP8/PP1 int4 | TP8 PLE-VRAM f16 | TP4×PP2 f16 | TP2×PP4 f16 |
|---|---|---|---|---|---|---|
| 1 × 128k | yes (≥0.85) | yes | yes | yes (≥0.90) | yes | yes |
| 2 × 128k | **yes** (0.85@4096 = 5.1; 0.90@8192 = 4.9) | yes | yes | 0.90@4096 = 2.2 → just | yes | yes |
| 4 × 128k | **yes at util ≥ 0.90, chunk ≤ 8192** (4.9); also 0.85 with chunk 4096 (5.1); **no at 0.85 with chunk 8192** (3.9) | yes (≥0.85) | yes | **no** (max 3.2 at 0.95/4096) | yes | yes |

So **4×128k fits at TP8** once the PLE table stays host-staged and KV stays f16 — the margin is
19 % at the recommended point (4.9 requests' worth of KV for 4 required) and 48 % at util 0.95.
The binding constraints are therefore *not* memory in the default configuration; they are the
`max_num_seqs` cap, prefill serialization (four 128k prefills are 4× the TTFT of one) and the
aggregate PCIe/interconnect cost. That reframes goal #3: measure it, don't assume OOM.

If it does **not** fit on the real machine (fragmentation, HIP 2 MiB minimum allocation, graph pool
larger than 0.3 GB), the fallbacks in preference order are:
1. **INT8 KV** (`--kv-cache-dtype int8_per_token_head`) — 2× headroom, per-token-head dynamic
   scales, the repo's own recommendation for "long context under memory pressure" (DOC README:306).
   Numerics risk is real but bounded; keep layers `3 39` f16 (`--kv-cache-dtype-skip-layers 3 39`,
   +16 % KV bytes) if quality drops.
2. **PP2 or PP4** — halves/quarters per-rank KV at the same weight footprint (16.73 GB/GPU), at the
   cost of pipeline bubbles and p2p. TP2×PP4 is the fork's proven shape on this rig.
3. **INT4 KV** — 3.2× headroom, highest numerics risk, needs a PPL/parity gate before it is allowed
   in any report.
4. Smaller `--max-model-len` (e.g. 96k) — last resort; it changes the product, not just the config.

---

## 4. Part C — dangerous vs pure-win

**Known-dangerous (numerics or memory-plan change; require the protocol's correctness gates):**

| knob | why |
|---|---|
| `--kv-cache-dtype int8_per_token_head` / `int4_per_token_head` | quantizes K and V with dynamic per-token-head scales; int4 is a 4-bit K/V and will move PPL. Gate with `bench/ppl.py` (±3 %) and the 128-token greedy parity in protocol §Correctness. |
| `--kv-cache-dtype-skip-layers 3 39` | mixed precision → different numerics per layer; DOC says +16 % KV bytes for the same tokens. |
| `--attention-config '{"indexer_kv_dtype":"fp8"}'` | fp8 indexer keys change the *selection* of which 2048 tokens are attended → output can change more than a KV quant. Gate on parity. |
| `--cpu-offload-gb`, `--cpu-offload-params experts`, forced `VLLM_GGUF_MOE_PREFILL_STAGING_MB` | move expert reads onto PCIe; a wrong value silently changes the memory plan and can thrash (each decode token reads up to 11 experts × 3 × 1.7 MB over PCIe). |
| `VLLM_GGUF_FORCE_DEQUANT_MATMUL` | dequantizes to fp16 → ~2× weight bytes; guaranteed OOM at TP8. |
| `VLLM_ROCM_GFX906_ALLOW_BF16=1`, `--dtype bfloat16` | gfx906 has no bf16 ALU; ~2× slower and the fused HC/GDN paths are fp16-only. |
| `--attention-backend` anything other than the QSA backend | loses sparse attention; a 128k dense attention is not runnable in 1.6 GB of KV. |
| `--enable-expert-parallel` | EP all-to-all over PCIe plus a GGUF path that has not been exercised; expected loss, possible hang. |
| `VLLM_GGUF_MERGED_PADDED=1`, `VLLM_KV_CACHE_LAYOUT`, `--kv-cache-memory-bytes` without measuring | change layout/capacity silently; can invalidate the KV page assumptions QSA relies on. |
| `VLLM_CAR_PUSH=0` / custom-AR changes at TP>2 | comms bug → hang, not a wrong number. |
| `--compilation-config` with any explicit value | skips the PR #36 auto expert-offload planner (`arg_utils.py:2950-2975`); only use it in the "pin the graph" arms, never in the baseline. |

**Pure win / no-risk (bit-identical or trivially reversible; sweep first):**

| knob | why safe |
|---|---|
| `VLLM_GGUF_Q8_0_ROW_TILE_MIN_ROWS` | only changes *which* rows use the 4-rows/wave kernel; the reduction order per row is unchanged → bitwise. |
| `VLLM_GGUF_MMQ_GRIDSWAP=1` | block *order* only; bit-identical (comment at `envs.py:1786-1788`). |
| `VLLM_GGUF_MOE_WIDE_MMQ=0` | documented no-op for Q8_0 — use as a control that costs nothing. |
| `VLLM_GGUF_Q8_0_FAST_MMVQ`, `_M1_SPECIALIZE`, `MMVQ_SCHEDULE`, `MMVQ_SHARED_X`, `SINGLE_MMVQ_Q8_CACHE`, `GROUPED_MMVQ_OUTPUT_CACHE`, `SHARED_ACTIVATION` | dispatch/scheduling only; same arithmetic. |
| `VLLM_GFX906_*` attention/GDN/HC gates | they select an existing kernel; keep the switch in the arm and revert if slower. |
| `VLLM_GGUF_PREFILL_BLOCK_ALIGN=1` | page size choice, no numerics; documented off-by-default because it costs KV capacity. |
| `--max-num-batched-tokens`, `--max-num-seqs`, `--gpu-memory-utilization`, `--block-size`, `--num-gpu-blocks-override` | scheduling/capacity only. |
| `--enable-prefix-caching` on/off (distinct prompts) | no cache hits expected; measured delta is the overhead. |
| `--mamba-ssm-cache-dtype float32` | *more* precision, costs 14 MB/seq at TP8 — safe direction (but confirm no slowdown from fp32 state reads). |
| `--language-model-only` | drops the vision tower; free VRAM, no numerics. |

---

## 5. Part D — what their docs actually recommend (and what we inherit)

From `README.md` (§最新更新, §性能优化建议, §性能报告), `docs/features/quantization/gguf.md`,
`docs/configuration/optimization.md`:

1. **Published serve command (Qwen4-35B-A3B, single card)** — README:182-191:
   `serve <gguf> --served-model-name … --port 8000 --max-model-len auto --reasoning-parser qwen3_5`.
   Defaults: single GPU, MTP off, CUDA/HIP Graph **on**; they explicitly say do not pass
   `--enforce-eager` for Qwen4 GGUF (README:195).
2. **TP2 command** — README:202-209: `HIP_VISIBLE_DEVICES=0,1 … --tensor-parallel-size 2
   --max-model-len auto`. (Our hardware has P2P working; theirs assumed it too.)
3. **MTP** — README:213-227: `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`;
   with a separate MTP GGUF add `"model": "...", "quantization": "gguf"`. Measured on Qwen4:
   decode **69.72 → 93.78 tok/s (+34.5 %)** at 4k/512, prefill 967 → 952 (−1.5 %).
4. **INT8 KV** — README:306: "显存紧张且需要长上下文时" use `--kv-cache-dtype int8_per_token_head`,
   with a precision warning. README:313: for Qwen4, keep layers **`3 39`** f16 via
   `--kv-cache-dtype-skip-layers 3 39` to improve decode; the mixed cache costs **+16 % KV bytes**
   vs pure int8 at 128k.
5. **Expert residency / auto offload (PR #36)** — README:307, docs gguf.md:96-125:
   * the automatic planner needs: local MoE GGUF, gfx906, fp16, single-node TP, PP=DP=1, no
     `--cpu-offload-gb`/`--cpu-offload-params`, no explicit compile/graph args, no multimodal;
   * it starts with a 512 MiB pool, measures per-rank free memory after reserving KV and
     workspaces, then grows the pool; a fixed `VLLM_GGUF_MOE_PREFILL_STAGING_MB` disables growth;
   * `VLLM_GGUF_MOE_EXPERT_CACHE=0` disables the cache; refresh interval
     `VLLM_GGUF_MOE_EXPERT_CACHE_REFRESH` (256, doubling 1→16→32→…);
   * our TP8/TP4×PP2/TP2×PP4 shapes all hold all experts resident (16.04 GB/rank), so the cache
     should be inert — verify from the startup log rather than assume.
6. **Startup / context improvements (PR #38)** — README:33 and :351: compile-cache-clear startup
   **454.3 s → 294.0 s (−35.3 %)**; warm restart 119.7 s; single card auto context
   **131 904 → 228 672** tokens with MTP=2 and graphs. Implication for us: keep the Triton/compile
   cache warm between arms (`TRITON_CACHE_DIR`), and expect ~2–5 min per arm for the restart.
7. **Chunked prefill auto-sizing (gfx906)** — docs optimization.md:100-112: when both
   `--max-num-batched-tokens` and `--max-num-scheduled-tokens` are omitted, the engine probes
   candidate budgets up to 16 384 tokens, compares warmed forward throughput, and keeps room for KV.
   **This is a knob we must either pin (for A/B) or test as an arm (A15).**
8. **`--max-num-seqs 1` for single request** — README:312, and `--compilation-config
   '{"cudagraph_capture_sizes":[1,3]}'` saves ~0.2 GiB/card (README:330) but disables the auto
   planner; use only for the 1-request arms.
9. **`--dtype half`** — docs gguf.md:87. **`--mamba-ssm-cache-dtype float32`** and
   **`--attention-config '{"indexer_kv_dtype":"fp16"}'`** in their IQ2_XS example (gguf.md:128-140).
10. **Q8_0 caveat** — docs gguf.md:176-190: the wider grouped MMQ tiles explicitly **do not apply to
    Q8_0**; the Q8_0 prefill path is the original MMQ tile. That reinforces GAP rank 1: our #2 is
    limited by a tile that was never Q8_0-optimised, and no env knob can fix it (needs a kernel port).
11. **Published numbers to expect** (their rig, not ours; use only as sanity bounds):
    Flash IQ4_XS TP2 eager 16k/1k: prefill **833.8**, decode **33.3** tok/s;
    Swift IQ2_XS TP2 experts-resident: **889.8 / 40.7**; Flash 262 105-token retrieval prefill
    **796.2 tok/s** (PR #34). Qwen4 single card 131k input: prefill **949.8**, decode **85.9**.
    Our Q8_0 is 2.2–2.4× the bytes/token of IQ4_XS and runs TP8 over PCIe, so expect
    **decode well below 33 tok/s and 128k prefill in the 300–900 tok/s range** until measured.

---

## 6. Part E — the sweep plan (how to execute it)

The machine-readable plan is [`15_sweep_plan.csv`](15_sweep_plan.csv): one row = one server session,
columns exactly `step,arm,what_changes,exact_flag_or_env,expected_effect,metric,accept_if,est_runtime_min,depends_on`.
The `what_changes` field starts with a tag:

* `SRV-RELOAD:` — new process; weights re-read (page cache warm, ~2–4 min) and Triton/compile cache
  reused. **Every env-var and CLI arm is this**, because all live envs are read at import or in a
  `static` C++ initializer.
* `REUSE-SERVER:` — can run against the already-running server (request-level only: concurrency,
  prompt length, repeats).
* `REBUILD:` — needs a compile of `csrc/` (only the QKV3/Q8_0-GEMM ports; not in this plan).

### 6.1 Prompt set (one session can run all of it)

Already implemented in `bench/l3_e2e.py` (`MATRIX`, `bench/prompts/generated/`):

| cell | input | conc | out | purpose | cost/rep @600 tok/s prefill, 20 tok/s decode |
|---|---:|---:|---:|---|---:|
| S1 | 512 | 1 | 256 | sanity / short decode | 0.5 min |
| S2 | 4 096 | 1 | 256 | short-medium decode | 1 min |
| S3 | 32 768 | 1 | 256 | long-context decode | 3 min |
| S4 | 131 072 | 1 | 256 | **#1+#2** | 4 min |
| P1 | 131 072 | 1 | 1 | isolate prefill (TTFT) | 3.7 min |
| M2 | 131 072 | 2 | 256 | **#3** | 7.5 min |
| M4 | 131 072 | 4 | 256 | **#3** | 15 min |
| M8 | 32 768 | 8 | 128 | throughput ceiling | 6 min |

Prompt tokens are pre-tokenized from files (the harness loads `long_131072` etc.), so every arm sees
the same ids and the server never re-tokenizes differently. Warmup 1 (discarded), reps 3 (median),
palindrome A-B-A ordering.

### 6.2 Run tiers (why the CSV runtimes differ)

* **Tier Q** (cheap decode/kernel screen): S1+S2+S3, 3 reps → ~17 min incl. start.
* **Tier D** (decode + prefill at 128k): Tier Q + S4 + P1, 1 rep for the two expensive cells → ~26 min.
* **Tier C** (concurrency/shape): Tier Q + M2 + M4 at 1 rep → ~40 min.
* Confirm any winner with a 3-rep palindrome on its decisive cell only (+20–45 min).

Runtime assumptions (state them in the log): 128k prefill 600 tok/s, decode 20 tok/s, server start
3 min warm. If measured prefill is slower, every Tier D/C estimate scales linearly; the CSV numbers
are therefore *ordering devices*, not budgets.

Cost of the whole plan (63 rows, from the CSV):

| stage | arms | wall time | stop/go gate |
|---|---:|---:|---|
| 1 shape / KV / MTP | 12 | 6.7 h | does TP2×PP4 boot; does int4 hold parity; does MTP give > 8 % |
| 2 memory plan | 12 | 6.8 h | the util/chunk/PLE operating point for #3 |
| 3 Q8_0 decode dispatch | 13 | 4.3 h | any arm > 2 % on S3 → keep, then combine |
| 4 prefill kernel gates | 9 | 4.3 h | mostly controls; only chunk/gridswap can win |
| 5 module gates (GDN/HC/QSA) | 7 | 2.7 h | controls; quantify the banked wins |
| 6 comms / misc | 6 | 2.8 h | only if stage 1 chose TP > 2 |
| 7 combinations | 4 | 2.9 h | apply winners only |
| **total** | **63** | **30.6 h** | can stop after any stage; stages 1–2 (13.5 h) decide the operating point |

### 6.3 Ordering logic (information per minute)

1. **Baseline + noise repeat** (must exist before any claim; gives the σ for the acceptance rule).
2. **TP/PP shape and INT8/INT4 KV** — they can invalidate the rest of the plan (a shape that does not
   boot, or int4 that fits 4×128k at 0.85, changes which arms matter). Cheap because they are only
   config.
3. **MTP depth** — largest documented decode win (+31–35 %), orthogonal to everything else, but it
   costs a second model load and needs the MTP GGUF.
4. **Chunk / util / PLE** — memory-plan knobs that set the concurrency ceiling.
5. **Q8_0 kernel dispatch knobs** — no rebuild, each 17 min, each individually small (0.3–4 %), but
   additive and they are the only code-free way to attack the decode path.
6. **Prefill-kernel gates** — real effects (HIP prefill attention) but mostly *control* arms that tell
   us what is already banked; they only pay off if a disable reveals a regression.
7. **Comms** — measure `VLLM_CAR_PUSH` / QuickReduce once TP>2 numbers exist.
8. **Combinations** — only after the single-variable pass, and only knobs proven independent.

### 6.4 The 10 highest-priority arms

| # | arm | change | expected effect | why now |
|---|---|---|---|---|
| 1 | `A00_base` + `A00b_noise` | baseline TP8/PP1, f16 KV, PLE host, chunk 4096, util 0.90 | reference; establishes σ (expect 1–2 % run-to-run) | nothing can be concluded without it |
| 2 | `A01_tp2pp4` | `--tensor-parallel-size 2 --pipeline-parallel-size 4` | **+3–7 % decode at 128k**, 4× KV headroom, no 8-way PCIe AR; risk: PP path unverified in this tree | shape can change every other number |
| 3 | `A03_int8kv` | `--kv-cache-dtype int8_per_token_head` | 2× 128k concurrency; decode ±0–2 % (KV bandwidth is a small share at 128k); quality risk bounded | it decides whether #3 is reachable at TP8 |
| 4 | `A04_int4kv` | `--kv-cache-dtype int4_per_token_head` | 3.2× KV headroom; decode ±0–3 %; **numerics gate required** | same, and it is the only way to 4×128k at util 0.85 |
| 5 | `A06_mtp2` | `--speculative-config '{"method":"mtp","model":"…shared-Q8_0.gguf","quantization":"gguf","num_speculative_tokens":2}'` | **+25–35 % decode** if the accept rate mirrors their Qwen4 measurement; −1–2 % prefill | biggest single decode lever in the base |
| 6 | `A12_chunk8192` (and `A15_chunk_auto`) | `--max-num-batched-tokens 8192` / omit both budget flags | 128k TTFT −20–30 % vs 2048; costs ~3.2 GB of KV; auto probe may pick better | #2 is prefill-latency-bound and this is free |
| 7 | `A11_ple_device` | `--engram-config '{"cpu_offload": false}'` | removes per-chunk host PLE gathers: **TTFT −?**; costs 6.8 GB/GPU → 128k×4 no longer fits | only way to know the PLE host cost; also bounds #3 |
| 8 | `A20_rowtile_minrows` | `VLLM_GGUF_Q8_0_ROW_TILE_MIN_ROWS=256` | **+1–4 % decode** (GAP rank 2: 2560-row projections currently use the generic kernel), bitwise | cheapest real decode hypothesis, needs no code |
| 9 | `A22_q8_fast_mmvq` | `VLLM_GGUF_Q8_0_FAST_MMVQ=1` | **0–3 % decode**; Q8_0 is the least-tuned family here (default off) | zero risk, one restart |
| 10 | `A10_util095` | `--gpu-memory-utilization 0.95` (vs 0.90 baseline, and 1.0/extensible) | +1.4 GB KV → 6.7×128k f16 at chunk 4096; risk: less headroom for fragmentation | directly buys #3 concurrency for free if the box is otherwise idle |

Runner-up (keep in the plan, not the top 10): `VLLM_GGUF_MOE_FUSED_W2_WEIGHTED_SUM_MAX_TOPK=16`
(the fused weighted-sum is gated at topk ≤ 8 and our routed top-k is **10**, so it never fires — a likely
free 0.5–1.5 % decode), `VLLM_GGUF_MMQ_GRIDSWAP=1` (bit-identical prefill block order),
`--mamba-ssm-cache-dtype float32` (precision for #1 at 128k).

### 6.5 Execution rules baked into the CSV

* Every arm states the protocol metric it is judged on (`TTFT`, `TPOT`, `out tok/s`, `aggregate tok/s`,
  or `max concurrency` = whether M4 completes without preemption).
* `accept_if` uses the protocol rule: `|Δmedian| > max(1.5 %, 2σ)` at L3, with the σ from `A00b_noise`.
  Memory arms are accepted on "M4 completes with 0 preemptions and KV blocks ≥ 4×131072".
* Nothing is accepted from a single rep unless the effect is > 5 %; winners are re-run with 3 reps.
* Log for every row: git commit, image id, full command, env set, GPU ids, `rocm-smi --showuse`
  before/after, and the startup lines `GPU KV cache size`, `Available KV cache memory`,
  `automatic expert offload`, `chunked prefill budget` (they are the ground truth for the model in §3).
* Do not run two multi-GPU arms at once (PCIe contention invalidates everything).

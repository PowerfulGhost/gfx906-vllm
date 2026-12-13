# 11 — The layered benchmark harness (`bench/`)

Owner: `bench` agent. This note is the reference for *how to measure* anything in this
project; the binding protocol is [06_bench_protocol.md](06_bench_protocol.md), and the
llama.cpp reference numbers are in [11_llamacpp_baseline.md](11_llamacpp_baseline.md).

## 1. Contract

Every measurement is one **cell**: `results/<YYYY-MM-DD>/<layer>/<run-id>/` containing

| file | content |
|---|---|
| `cmd.txt` | the exact command line (copy-pasteable) |
| `stdout.log` | full stdout+stderr of the cell |
| `metrics.json` | `{run_id, layer, config, status, wall_s, cmd, env_hash, env_file, metrics{...}, notes}` |
| `env.json` | date, host, kernel, python, git commits (`vllm/`, `llama.cpp/`), docker image tag **and id**, GPU ids, `HIP_VISIBLE_DEVICES`, the number-affecting env vars, `torch` version/arch list, and `rocm-smi` snapshots (clocks/temps/power/use/vram) **before and after** |
| `requests.jsonl` | (L3 only) per-request TTFT/TPOT samples |

`results/summary.csv` gets one row per metric sample: `run_id, layer, config, metric,
value, rep, git_commit, env_hash, status, date, dir`. `python bench/runner.py summary`
rebuilds it from all `metrics.json` files.

The entry point is `bench/runner.py`; `bench/common.py` is stdlib-only (host python3.13
included) and holds run-dir/env/stat/lease plumbing. GPU cells are executed *inside* the
ROCm image via docker argv built from the same conventions as `infra/drun.sh`.

## 2. Layers

### L1 — kernels (`bench/l1_kernel.py`)

One GPU per job, `python bench/runner.py l1 --gpus 0,1,2,3 --parallel` runs four
containers on disjoint leased GPUs.

Shapes are the **real** ones, from the GGUF inventory (not invented): lm_head
248320×2560, `attn_qkv` 10240×2560, `attn_gate` 6144×2560, `ssm_out` 2560×6144,
router 512×2560 (F32), routed expert gate/up 640×2560 and down 2560×640, shared expert
same geometry, HC 10240↔320 and inject 10240×4, QSA q 12288×2560 (fused q+gate),
k/v 512×2560, out 2560×6144, indexer 512×2560 + 128×2560; M ∈ {1,2,8,64,512,4096}.

Backends per shape/M:
- `gemm_fp16` — torch fp16 matmul = rocBLAS baseline (`F.linear`-equivalent).
- `gemm_q8_dequant` — canonical Q8_0 blocks dequantised to fp16, then matmul
  (the "dequantised reference" the fork's T1.1 compares against).
- `gemm_q8ops` — `kernels/gfx906_q8/gfx906_q8/ops.py` when `q8ops` lands it; the
  adapter tries `matmul_q8_0(x, wq, N, K)` then a few documented aliases.
- `gemv_f32` — fp32 matvec on the catalogue's T4 shapes (48×2560, 512×2560, 4×10240).
- `dequant_q8_0` / `quantize_q8_1` — bandwidth of the two conversion kernels.

Timing uses CUDA events with a 256 MB L2 flush before each rep (`--flush-mb 0` to
disable), 50 reps / 10 warmup by default. Every row stores median/min/max/CV; the L1 CV
gate is 3%.

### L2 — modules on real GGUF weights (`bench/l2_module.py`, alias `bench/l2_gguf.py`)

Loads the actual Q8_0 tensors of one module of one layer onto one GPU through
`scratch/gguf_reader.py` (numpy dequant for Q8_0/F32/F16/BF16 only — those are the only
types this model uses: 811 Q8_0, 389 F32, 24 BF16 tensors) and times forward for M ∈
{1,2,8,64,512,4096}.

Modules and **fidelity** (recorded in metrics.json):

| module | what runs | fidelity |
|---|---|---|
| `moe_block` | router (fp32) → top-10 of 512 → grouped per-expert gate/up/down → shared expert + scalar gate → weighted combine | shapes+math exact; the per-expert loop includes torch launch overhead (production uses one fused grouped-GEMM kernel) |
| `gdn_block` | qkv 10240, gate 6144, alpha/beta 48, causal depthwise conv (k=4), silu, delta-rule recurrence, ssm_norm, ssm_out | projections exact; recurrence is the M=1 decode step. For M>8 the recurrence is replaced by a projections-only path (the O(T²) chunked algorithm is not modelled) |
| `qsa_block` | fused q+gate 12288, k/v 512, q/k RMSNorm, indexer projections (BF16) + scores, attention, output gate, attn_output | projections exact; attention is **dense causal** (Qwen Sparse Attention's top-512-block gather is not modelled yet) |
| `hc_block` | norm(10240) → 320 → 10240, 4-way inject gates | shapes exact, gate algebra approximate (pending the `qwen4exp.cpp` port) |
| `lm_head` | 248320×2560 | exact |
| `ngram_gather` | gather from the 20M-row slice of the 54.4 GB `per_layer_token_embd` table, kept **packed Q8_0**, dequant after gather | exact op, table slice documented |
| `decoder_layer` | `<gdn|qsa> + hc + moe` chained | same caveats as the sub-modules |

`--backends torch,q8ops` selects the `Linear` backend; `--verify` adds a NaN/Inf and
output-norm check (protocol gate 4). Metrics: `<module>.<backend>.M<M>.{ms,tflops,flops,
peak_vram_gib}` plus per-module `fidelity`, `load_s`, `n_params_bytes`.

### L3 — end-to-end (`bench/l3_e2e.py`)

Matrix exactly as in the protocol: S1 512/1/256, S2 4096/1/256, S3 32768/1/256,
S4 131072/1/256, M2 128k/2/256, M4 128k/4/256, M8 32k/8/128, P1 128k/1/prefill-only.

Prompt **token ids** come from `bench/prompts/generated/*.json`, so the server sees
exactly n_in tokens regardless of its tokenizer. Metrics per cell/arm/rep:
`ttft_ms`, `tpot_ms`, `out_tok_s`, `prefill_tok_s`, `agg_out_tok_s`, `wall_s`
(median over concurrent requests for the per-request rates, aggregate = tokens / wall).

Two drivers: `raw` (our own streaming client; default, survives vLLM CLI changes) and
`vllm-bench` (`vllm bench serve --dataset-name random ... --save-result`, imported into
`vllmbench.*` metrics). `--self-test` runs the whole measurement path against an
in-process mock SSE server. Server handling: attach (`--base-url --no-server-start`) or
start/stop per arm (`--server-cmd` or the built-in `vllm.entrypoints.openai.api_server`
line with `--tp/--pp/--max-model-len/...`), arms interleaved palindrome A B B A.

### Correctness (`bench/parity.py`, `bench/ppl.py`)

- `parity.py` compares vLLM greedy 128-token continuations against
  `results/golden/llamacpp_<name>.json` (token match rate, first divergence, exact match,
  logprob top-1 agreement where available; gate ≥ 95 %).
- `ppl.py` computes PPL on the frozen 8 KB text via OpenAI `prompt_logprobs`
  (`echo=true, max_tokens=0`) or the in-process `vllm.LLM`; with no logprob source it
  writes `status=PENDING` and the reason. Gate: within ±3 % of the llama.cpp value
  (4.22–4.25 b1 per the fork's records).

### Prompts (`bench/prompts/`)

`make_prompts.py` builds `short_512`, `code_4096`, `long_32768`, `long_131072` from the
frozen corpus in `bench/prompts/corpus/` (sha256 pinned in `MANIFEST.json`), using a
python re-implementation of GPT-2 byte-level BPE + the `qwen35` pre-tokenizer copied from
`llama-vocab.cpp` (`LLAMA_VOCAB_PRE_TYPE_QWEN35`). The last few tokens are filled with a
single-token filler so the count is exact, and the result is re-checked against
`llama-tokenize --ids --show-count` (vocab-only load, ~0.7 s). All four lengths verify:
512, 4096, 32768, 131072 tokens.

## 3. llama.cpp reference baseline (`bench/llamacpp_ref.py`)

Runs in `mixa3607/rocm-gfx906:7.14-complete-20260802001858` with the prebuilt fork
binaries at `builds/9e8fd6141/bin` (tree `45c604ba9` = `gfx906-opt` HEAD).
Config reproduced from the fork's deployment recipe:

```
HSA_FORCE_FINE_GRAIN_PCIE=1        # mandatory for the custom AR on MI50/PCIe
GFX906_TP_SIZE=2                   # one Meta device per 2 cards => 4 pipeline stages
-sm tensor                         # TP inside a stage, PP across stages
-m <Q8_0 shard 1> -ngl 99 -fa on -ctk f16 -ctv f16 -b 16384 -lm mmap
```

llama-bench tiers (one invocation each; one 191 GB model load per invocation):
`mix_short` (pp512/pp4096/tg128), `prefill_mix` (pp512/pp4096/pp131072),
`decode_deep` (tg128 @ d32768/d131072), `prefill_deep` (pp512/pp4096 @ d32768/d131072).
`--stage golden` starts `llama-server` with the same config and writes greedy
(temperature 0, top_k 1, seed 1, `ignore_eos`) 128-token continuations for five fixed
prompts to `results/golden/llamacpp_<name>.json` (prompt tokens + output token ids + text,
generated twice to prove determinism).

Numbers are in [11_llamacpp_baseline.md](11_llamacpp_baseline.md).

## 4. A/B discipline (`bench/ab.py`)

`python bench/ab.py plan --arms a,b --reps 3` prints `a b b a b a` style palindrome orders;
`ab.py run` executes one shell command per arm in that order and then reports;
`ab.py report --layer l3 --metric S4.a.out_tok_s --run a=<dir> --run b=<dir>` prints
median/min/max/CV per arm and the verdict `real` vs `within-noise` using
`|Δmedian| > max(threshold, 2σ)` (L1 3 %, L2 2 %, L3 1.5 %).

## 5. GPU accounting

`bench/common.acquire_gpus()` delegates to `infra/gpu_alloc.sh` (agent `runtime`) with a
lease id, so the harness and every other agent share one pool. L1/L2 take one GPU each;
L3 and the llama.cpp baseline take all eight and release immediately. `rocm-smi` before/after
is part of `env.json`.

## 6. Known gaps / next

- `qsa_block` attention is dense; the sparse-gather port (T11) and the indexer pool-table
  read (T14) need modelling before they can be evaluated at L2.
- `gdn_block` for M>8 is projections-only; a chunked delta-rule path is needed to
  evaluate prefill changes.
- `hc_block` gate algebra is a placeholder until the `qwen4exp.cpp` forward is ported.
- L2's per-expert MoE loop includes launch overhead (~512×3 small GEMMs at M≥64); a
  grouped-GEMM reference would remove that bias, but the torch reference is the baseline
  by design.
- `parity.py --mode model` (in-process vLLM) is not implemented; use `server` mode.
- L3 has only been exercised with `--self-test` and against llama-server; the vLLM arm
  starts when the engine tree can serve the Q8_0 model.

## 7. First measured results (2026-12-13)

All paths under `results/2026-12-13/`; every number below is a median from the
corresponding `metrics.json` (samples and CVs are in the files).

### 7.1 L1 — Q8_0 kernel arms on real shapes (`q8_bench`, no torch)

`results/2026-12-13/l1/20261213T093257Z-q8bin-m1/metrics.json`
(+ `20261213T093502Z-q8bin-m4`). The binary is `kernels/gfx906_q8/bench/q8_bench`
(hipcc, no torch), run once per M via `bench/runner.py l1 --backends q8bin` with
`Q8_BENCH_ARGS="--m N"`; its CSV is copied next to `metrics.json`.

Median ms, M=1 (dense; weight GB/s in parentheses):

| shape (N×K) | T_MMVQ | T_RT4 | T_RT2 | T_FAST | F_GEMV | HB_F16 (rocBLAS) |
|---|---|---|---|---|---|---|
| lm_head 248320×2560 | 1.042 (648) | **0.976 (692)** | 0.960 (703) | 1.295 | 0.988 (684) | 4.415 (153) |
| attn_qkv 10240×2560 | 0.0498 (559) | 0.0511 | **0.0464 (600)** | 0.0640 | 0.0463 (602) | 0.1498 (186) |
| router 512×2560 | 0.00671 (207) | — | — | 0.00754 | **0.00618 (225)** | 0.1152 (12) |
| shexp_down 2560×640 | 0.00835 (208) | 0.00944 | 0.00926 | 0.01004 | 0.00933 | 0.0984 (18) |
| hc_down 320×10240 | 0.01050 (332) | — | — | 0.01358 | **0.00977 (356)** | 0.5097 (7) |
| ssm_alpha 48×2560 | 0.00506 | — | — | 0.00479 | **0.00429 (30)** | 0.1158 (1) |

M=4: lm_head T_RT4 1.317 / T_MMVQ 1.877 / T_FAST **5.128** (T_FAST falls off a cliff
at M>1); attn_qkv T_RT4 0.0705 / T_MMVQ 0.0948. MoE (`moe_layer`): T_MOE 0.1104 ms
(520 GB/s, relerr 0) vs F_MOE 0.1026 ms (560 GB/s) — but **F_MOE reports relerr 1.1e3**,
so its wall time is not a valid comparison until that numeric mismatch is explained.

Read: the fp16 rocBLAS GEMV (`HB_F16`, = what `F.linear` on dequantised weights does) is
**4.4× slower than the repacked dp4a GEMV at lm_head M=1** (4.42 vs 0.98 ms), which is the
whole point of T1.1; at M=4096 the gap closes (both become rocBLAS-bound: 10.3–10.6 TFLOPS
in §7.2), matching the fork's own observation that the prefill win comes from the repack
MMQ path, not from the GEMV.

### 7.2 L1 — torch/rocBLAS baselines (`l1_kernel.py`)

`results/2026-12-13/l1/20261213T092824Z-l1-torch/metrics.json` (GPU0, `--backends
torch,q8_dequant`, 25 reps, 256 MB L2 flush). Median ms:

| shape | M=1 | M=8 | M=512 | M=4096 | TFLOPS @M=4096 |
|---|---|---|---|---|---|
| lm_head 248320×2560 | 4.215 | 4.690 | 58.27 | 493.45 | 10.6 |
| attn_qkv 10240×2560 | 0.1715 | 0.1778 | 3.693 | 12.31 | 7.1 |
| moe_expert_up 640×2560 | 0.1219 | 0.1234 | 0.2660 | 0.784 | 1.3 |
| moe_router 512×2560 | 0.1222 | 0.1223 | 0.2651 | 1.039 | 1.3 |
| hc_down 320×10240 | 0.5146 | 0.5154 | 0.9904 | 3.790 | 0.7 |
| ssm_alpha 48×2560 | 0.1219 | 0.1214 | 0.1214 | 0.664 | 0.02 |

`Q8_0` dequantised to fp16 then matmul is within 2 % of the fp16 baseline at every M
(rocBLAS-bound), confirming the `q8_dequant` arm is a fair "dequantised reference".
Dequant bandwidth: lm_head 13.64 ms (143 GB/s from the 1.27 GB Q8_0 tensor),
moe_expert_up 0.0617 ms (81 GB/s). q8_1 quantisation: 0.045 ms @M=1, 0.164 ms @M=512.

### 7.3 L2 — modules on real GGUF weights (GPU, torch backend)

`results/2026-12-13/l2/20261213T092827Z-l2-gpu/metrics.json` (GPU2; per-expert grouped
loop, so launch overhead is included), median ms:

| module | M=1 | M=2 | M=8 | M=64 | M=512 | fidelity |
|---|---|---|---|---|---|---|
| moe_block | 4.63 | 7.67 | 20.48 | 82.58 | 156.22 | shapes+math exact; grouped loop overhead included |
| lm_head | 4.38 | 4.28 | 5.08 | 7.53 | 56.84 | exact |
| ngram_gather | 0.1166 | 0.1166 | 0.1175 | 0.1168 | 0.1163 | exact op, 20M-row slice packed Q8_0 |

`ngram_gather` (`20261213T093132Z-l2-ngram`) is flat at 0.117 ms for M 1→512: the gather
is 10 random rows/token (moves ≤ 16 KB) and the kernel launch dominates — as expected for
a GET_ROWS on the 54.4 GB table.

`gdn_block`/`qsa_block`/`hc_block`/`decoder_layer` on GPU:
`results/2026-12-13/l2/20261213T093922Z-l2-attn/metrics.json` (GPU3, 8 reps), median ms:

| module | M=1 | M=2 | M=8 | M=64 | M=512 | NaN/Inf |
|---|---|---|---|---|---|---|
| gdn_block | 1.297 | 1.473 | 3.221 | 3.301 | 22.384 | finite |
| qsa_block | 1.527 | 1.452 | 1.441 | 2.136 | 7.592 | finite |
| hc_block | 1.283 | 1.282 | 1.289 | 1.731 | 2.448 | finite |
| decoder_layer | 7.164 | 10.912 | 29.651 | 89.306 | 186.046 | finite |

`decoder_layer` M=1 = GDN layer: 1.30 (gdn) + 4.63 (moe) + 1.28 (hc) ≈ 7.2 ms measured,
i.e. the module decomposition is coherent. At M=8 the GDN delta-rule recurrence loop
dominates (3.2 ms); at M≥64 the MoE grouped loop dominates again. Remember both caveats:
the MoE loop is launch-bound at large M, and the GDN M>8 path is projections-only.

## 8. Infrastructure bugs found while building this (fixed upstream or in `common.py`)

1. **ROCR/HIP double filtering** (reported to `runtime`, fixed in `infra/drun.sh`): setting
   both `ROCR_VISIBLE_DEVICES=2` and `HIP_VISIBLE_DEVICES=2` makes ROCr filter to GPU2
   first, then HIP index 2 into that 1-device set → **0 devices**. Only HIP (and CUDA for
   torch) should be set. `bench/common.docker_argv` does it correctly; verified `--gpus 2`
   → 1 visible MI50.
2. **llama-bench `-p/-n/-d` are cartesian**, and prefill (`n_gen=0`) / decode
   (`n_prompt=0`) instances live in separate loops — duplicate list values multiply the
   work (a `-p 512,4096 -n 0,0 -d 0,0` tier ran 4 prefill rows for 2 intents). Tiers are
   now deduped grids; 4 invocations cover pp512/pp4096/pp131072 + tg128 at d0/32k/128k.
3. **`q8_bench` F_MOE numeric mismatch** (relerr 1.1e3) — its timing row is kept but flagged;
   do not cite F_MOE until q8ops confirms the reference/scale used for verify.
4. `gpu_alloc.sh` used to mark leases dead from a short-lived wrapper pid (fixed by
   `runtime`: TTL is authoritative now).

### 7.4 Q8_0 arms across M (q8_bench, M=1/4/8 separate runs)

`results/2026-12-13/l1/20261213T093257Z-q8bin-m1` / `…093502Z-q8bin-m4` /
`…093707Z-q8bin-m8` (each `Q8_BENCH_ARGS="--m N"`). Median ms:

| shape | M | T_MMVQ | T_RT4 | T_RT2 | T_FAST | F_GEMV | HB_F16 |
|---|---|---|---|---|---|---|---|
| lm_head | 1 | 1.042 | 0.976 | **0.960** | 1.295 | 0.988 | 4.415 |
| lm_head | 4 | 1.877 | **1.317** | 1.436 | 5.128 | 1.671 | 4.354 |
| lm_head | 8 | 8.333 | 7.691 | **7.596** | 10.276 | **3.288** | 7.275 |
| attn_qkv | 1 | 0.0498 | 0.0511 | **0.0464** | 0.0640 | 0.0463 | 0.1498 |
| attn_qkv | 4 | 0.0948 | **0.0705** | 0.0727 | 0.2159 | 0.0759 | 0.1502 |
| attn_qkv | 8 | 0.3458 | 0.3321 | **0.3229** | 0.4253 | **0.1451** | 0.1529 |

**T_FAST is linear in M** (lm_head: 1.29 → 5.13 → 10.28 ms for M=1 → 4 → 8, i.e. its
weight bandwidth collapses 522 → 132 → 66 GB/s): it re-reads the weight per token instead
of sharing the weight across the token vector. This confirms q8ops' suspicion about the
`vec > 4` path and makes it the first port candidate: at M=8, T_MMVQ/T_RT4 are ~2× faster
than T_FAST at lm_head, and **F_GEMV (the fork's dp4a GEMV) is 2.6× faster than T_FAST**.

Note the M=4→8 jump for every ttdxq arm on lm_head (1.3 → 7.6 ms): at M=8 the kernel is
still a GEMV with an 8-token activation (8 × 1.27 GB of weight traffic if not shared);
the fork's F_GEMV at 3.29 ms is the only arm near the 769 GB/s read ceiling
(`1.27 GB / 3.29 ms = 386 GB/s`, 50 % of ceiling).

## 9. First L3 end-to-end measurement (real vLLM server, 2026-12-13)

Server supplied by `vllm-build`: vLLM fork `ttdxq/gfx906-vllm` @ `2d34adc8`, **Qwen3-0.6B**
(dense, 28 layers, GQA 16/8, head_dim 128, vocab 151936), fp16, `--enforce-eager`,
`--max-model-len 2048`, **TP1**, TRITON_ATTN + gfx906 Triton unified attention,
KV cache 26.4 GiB = 247,360 tokens, GPU0, served at `127.0.0.1:8000`.

Command (client-only; attaches to the running server, acquires **no** GPU):

```bash
python bench/runner.py l3 --base-url http://127.0.0.1:8000 --no-server-start \
    --cell S1 --reps 3 --warmup 1 \
    --model-name /home/powerfulghost/dsh_inference_optimize/scratch/models/Qwen3-0.6B \
    --tag qwen3-0.6b-s1
```

Result `results/2026-12-13/l3/20261213T095414Z-qwen3-0.6b-s1/metrics.json` (S1 = 512 in /
concurrency 1 / 256 out, raw streaming client, n_out verified = 256 tokens every rep):

| metric | rep0 | rep1 | rep2 | median |
|---|---|---|---|---|
| TTFT | 31.52 ms | 30.61 ms | 30.41 ms | **30.61 ms** |
| TPOT | 21.73 ms | 21.71 ms | 21.73 ms | **21.73 ms** (46.0 tok/s/user) |
| output tok/s | 46.20 | 46.25 | 46.19 | **46.20** |
| aggregate out tok/s | 45.93 | 45.99 | 45.93 | **45.93** |
| wall | 5.57 s | 5.57 s | 5.57 s | 5.57 s |

Reproducibility is excellent (TPOT spread 0.02 ms). Prefill throughput 512 tok / 30.6 ms ≈
16.7k tok/s on the 0.6B model.

Limits of this cell: the server's `--max-model-len 2048` means only **S1** of the protocol
matrix fits (S2/S3/S4/M2/M4/M8/P1 all need 4k-128k); and this is Qwen3-0.6B, not the target
Qwen3.8-Flash-Next. The other cells stay **PENDING** until a server with the target model
(with ≥128k context) exists. Also note `vllm-build`'s finding that **vLLM TP>1 currently
hangs on this stack** (first `sample_tokens` RPC never returns; plain `torch.distributed`
all-reduce works), so the TP2×PP4 deployment shape cannot be measured yet.

## 10. L3 hardening + operational runbook (2026-12-13, agent `matrix`)

The L3 layer is armed for the moment a working server exists. The operational
sequence is [`bench/MATRIX_RUNBOOK.md`](../bench/MATRIX_RUNBOOK.md); the plan,
arm list and time budget are [`19_e2e_plan.md`](19_e2e_plan.md). What changed:

- `bench/l3_e2e.py`: streaming per-request TTFT/TPOT/ITL (`requests.jsonl`),
  per-cell hard timeouts (a hung cell becomes PENDING with its symptom and the
  sweep continues), `--concurrency N|CELL=N,...`, and
  `--max-model-len-guard auto|off|<int>` which reads `/v1/models`, `/metrics`
  (`vllm:cache_config_info{kv_cache_size_tokens=...}`) and the server log
  (`GPU KV cache size: N tokens`, `max_num_seqs`) and SKIPS cells the server
  cannot legally serve. `--self-test` now covers 16 checks against a mock SSE
  server, including the timeout path.
- `bench/smoke_cell.py` + `python bench/runner.py smoke`: one S1-shaped request
  with a hard 60 s timeout; verdict measurable (≥ 1 tok/s) / slow / no-tokens /
  no-server. This is the gate before any matrix window.
- `bench/server_restart.sh`: start/stop/restart one server with an env/flag/model
  delta, block until `/v1/models`, write `<log>.meta.txt` (exact config + image
  id + git commit) and `<log>.kv.txt` (the KV-cache size line). Every relevant
  knob is read at import, so A/B arms need exactly this restart hook.
- `bench/ab.py`: `--restart-cmd/--stop-cmd/--ready-url/--preflight/--arm-spec`
  and multi-metric reports; arm commands are shell templates with `${label}`,
  `${env}`, `${flags}`, `${port}`, `${gpus}`, `${log}`, `${rep}`.
- `bench/ab_l3.py` + `bench/ab_{repack,moe_ladder,mtp,tp}.sh`: one-command L3
  A/B arms (server restart per arm, palindrome order, protocol verdict). They
  refuse without `MATRIX_GPU_WINDOW=1`. `mtp` refuses depth ≥ 4 (notes/09).
- `bench/run_matrix.sh`: smoke → S1-S4 → M2/M4/M8/P1 → `l3_report.py`, one
  command, attach-only.
- `bench/parity.py`: `--mode check` validates the five goldens (0/5 now, PENDING
  with the exact golden command); server mode sends the golden **prompt token
  ids** with `return_token_ids=true` and checks the echoed ids. Ready the moment
  `llamacpp_ref.py --stage golden` writes them.
- `bench/l3_report.py`: renders the matrix from `metrics.json` +
  `matrix_status.json` only, with llama.cpp-yardstick ratios and every
  PENDING/SKIPPED reason.

L3 still has **no measured number on the real model**: the only real-model
server has not produced tokens at a measurable rate yet. Per the coordinator,
`:8100` belongs to `pp4-debug` and is not a measurement target; the first real
run starts with the smoke cell.

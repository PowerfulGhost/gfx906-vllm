# 04 — vLLM audit: running Qwen4Exp on gfx906 (MI50)

Scope: read-only audit of vLLM `fbf80a62a7d38b3a2537fd7d78ddcb74909a0dd3` (2026-12-13) at
`vllm/`. No GPU work, no builds. Every claim is tagged:

- **[V]** verified by reading this checkout (file:line).
- **[V-ext]** verified by reading an external repo (prior-art fork, commit hash given).
- **[I]** inferred (reasoning only, no direct evidence). **Do not build a plan on an [I] without a test.**

Answer index for the 13 numbered questions:

| Q | Section | One-line answer |
|---|---|---|
| A1 module map | §A.1–A.2 | `registry.py:116` → `qwen4_exp/__init__.py:37-49` → `amd/model.py`; 48 layers = 12×(3×GDN + 1×QSA), all MoE; no `mega_moe` on AMD |
| A2 kernels | §A.2 table | pure-torch + Triton (QSA/GDN/hc/ple) + hipBLAS(Lt); **no** flash-attn/CK/AITER on gfx906; the only HIP-C++ kernels in the path are the ones we must avoid |
| A3 specialized_decode | §A.3 | gfx950-only, opt-in `--monokernel`, `gfx950` string check + FlyDSL import; **fully disableable by not passing the flag** (default False) |
| A4 quantization | §A.4 | only "unquantized" (bf16/fp16) reaches the AMD path unmodified; fp8/int8 mxfp4 are wired via `quant_config` but all collapse to Triton/aiter kernels that gfx906 cannot run |
| A5 QSA attention | §A.5 | custom backend `Qwen4ExpQSABackend`; Triton `qsa_sparse_paged_attention`; **no** flash-attn/CK needed; bf16/fp16 only, fp8 needs unit scales |
| A6 GDN | §A.6 | `vllm/third_party/flash_linear_attention` Triton + `causal_conv1d` Triton; ROCm auto-path resolves to `"triton"` on gfx906 |
| B7 platform gates | §B.7 | amdsmi reports `gfx9006`; `_ON_CDNA` (rocm.py:238) matches `gfx9` so gfx906 is misclassified as CDNA with `get_cdna_version()==0`; 2 patches needed |
| B8 attention backends | §B.8 | TRITON_ATTN is the only usable generic backend; ROCM_ATTN compiles to `UNREACHABLE_CODE` stubs and **aborts at runtime** |
| B9 MoE | §B.9 | Triton fused MoE only (AITER gated off); gfx906 is explicitly excluded from `gpt_oss_triton_kernels_moe` |
| B10 communication | §B.10 | custom AR + quickreduce both gated off ⇒ RCCL only |
| B11 build | §B.11 | `HIP_SUPPORTED_ARCHS` already contains gfx906; failure list below |
| B12 deps | §B.12 + `04_dependency_matrix.csv` | torch/triton wheels are the gate; aiter must **not** be installed |
| C13 prior art | §C | `PowerfulGhost/vllm-gfx906` (v0.17.1) has ~97 gfx906 commits incl. the exact platform patches + a Q8_0 mmq kernel |

---

# A. Model path map

## A.1 Registration and dispatch

```
vllm/model_executor/models/registry.py:116   "Qwen4ExpForCausalLM" -> ("vllm.models.qwen4_exp", "Qwen4ExpForCausalLM")
registry.py:649                              "Qwen4ExpForConditionalGeneration" -> same module
registry.py:654                              "Qwen4MoeForConditionalGeneration" -> alias of the above
registry.py:796                              "Qwen4ExpMTP" -> same module
vllm/models/qwen4_exp/__init__.py:37-49      __getattr__ dispatch:
                                               is_tpu  -> NotImplementedError
                                               is_xpu  -> .xpu.model
                                               is_rocm -> .amd.model     <-- our path
                                               else    -> .nvidia.model
```
[V] The dispatch is a module-level `__getattr__`, so `import vllm.models.qwen4_exp.amd.model`
works standalone and the nvidia/xpu trees are never imported on ROCm.

`Qwen4ExpForCausalLM` (amd/model.py:685-929) bases: `HasInnerState, SupportsHCSP, SupportsLoRA,
SupportsMRoPE, SupportsPP, Qwen4ExpMixtureOfExperts, IsHybrid, SupportsReplaySSM`.
`Qwen4ExpForConditionalGeneration` (amd/model.py:942-1179) = `Qwen3_5ForConditionalGeneration` +
Qwen3-VL vision tower; for text-only serving it is equivalent to the CausalLM plus a vision tower.

## A.2 Module → kernels table

Legend for "impl": **PT** pure torch, **TR** Triton, **HB** hipBLAS/hipBLASLt via `torch.mm`,
**HIP** in-tree HIP C++ (`csrc/`), **AI** aiter. *(all rows [V] unless noted)*

| # | Module (file:line) | Ops it calls | Impl | gfx906 status |
|---|---|---|---|---|
| 1 | `embed_tokens` `VocabParallelEmbedding` (amd/model.py:418-424) | `F.embedding` + TP all-reduce | PT | OK |
| 2 | PLE / n-gram embedding `Qwen4ExpPLELayer` (amd/ple_layer.py:401-777) | `ple_ngram_ids` (common/ops/ple.py:152, Triton), `ple_gate` (ple.py:242, Triton), `ple_conv` dilated short-conv (ple.py:540, Triton), `PLEVocabParallelEmbedding` gather (common/ngram_embedding.py:71-173), host-shard mmap `bind_file_shards` (ngram_embedding.py:172) | TR + PT + host mem | Triton only; **needs UVA** (`utils/platform_utils.py:62-72`) for the 51B-row table |
| 3 | Gated DeltaNet `QwenGatedDeltaNetAttention` (mamba/gdn/qwen_gdn_linear_attn.py:877-880), instantiated at amd/model.py:222-228 | `in_proj_qkvz`/`in_proj_ba` (HB), `causal_conv1d_fn/update` (mamba/ops/causal_conv1d.py, TR), FLA `chunk_gated_delta_rule` (third_party/flash_linear_attention/ops/chunk.py:281 + chunk_delta_h.py + chunk_o.py + wy_fast.py + solve_tril.py, TR), FLA `fused_recurrent_gated_delta_rule` (ops/fused_recurrent.py, TR), `RMSNormGated` | HB + TR | **critical path**; see §A.6 |
| 4 | QSA attention `Qwen4ExpQSAAttention` (amd/qsa.py:515-817), amd/model.py:241-248 | q/k/v/gate `QKVParallelLinear`+`RowParallelLinear` (HB), `GemmaRMSNorm`, `get_rope` (TR), indexer `QSAIndexer` (amd/qsa_indexer.py), `qsa_select_paged_tokens` + `qsa_sparse_paged_attention` (amd/ops/qsa.py, TR), optional `torch.ops._C.octave_*` (HIP) | HB + TR | Triton only; octave path not built for gfx906 (§B.11) |
| 5 | QSA indexer `QSAIndexer` (amd/qsa_indexer.py:90-448) | `index_qk_proj` `ReplicatedLinear` (HB), `GemmaRMSNorm` ×2, `triton_mrope` (vllm/model_executor/layers/rotary_embedding/mrope.py), `qsa_prepare` (amd/ops/qsa_prepare.py, TR), `qsa_select_paged_tokens` (TR) | HB + TR | Triton `tl.dot` on head_dim 128 |
| 6 | MoE `Qwen4ExpSparseMoeBlock` (amd/model.py:165-183) → `Qwen3NextSparseMoeBlock` (qwen3_next.py:137-268) | router `GateLinear` (HB), `FusedMoEFactory` (qwen3_next.py:241) → Triton fused-MoE (`fused_moe/experts/triton_moe.py`), `shared_expert` = `Qwen3NextMLP` dense (HB), `shared_expert_gate` (HB), `ops.moe_sum`/reduce | HB + TR | Triton MoE; no AITER, no mega_moe |
| 7 | Gated residual / hyperconnection `GatedResidual` (amd/hyperconnection.py:110-326) | `hc_norm` `GroupedGemmaRMSNorm` → `_grouped_gemma_rmsnorm_kernel` (amd/ops/hc.py:12-77, TR); `hc_silu` (hc.py:81-121), `hc_gate_mix` (hc.py:125-184), `hc_combine` (hc.py:188-262), `hc_combine_norm` (hc.py:266-380) — all Triton; two-stage combine uses `rocm_unquantized_gemm_impl` (hyperconnection.py:83-85) | TR + HB | Triton reduction kernels (no `tl.dot`) → **low risk** |
| 8 | Final mixer `hyper_connection_mixer` (amd/model.py:447-463) | same as #7 | TR + HB | low risk |
| 9 | `lm_head` `ParallelLMHead` (amd/model.py:729-736) | `LogitsProcessor` → `ops.logits_processor`/matmul (HB) + `ops.sampler` | HB + PT | OK (vocab 248320 × 2560 ⇒ 1.27 GB bf16 per GPU if not TP-sharded) |
| 10 | MTP `Qwen4ExpMTP` (amd/mtp.py:391-518) | `Qwen4ExpMultiTokenPredictor` (mtp.py:56-390): `ColumnParallelLinear` fuse, `Qwen3_5Model`-style block reuse, optional FlyDSL mono draft (mtp.py:498) | HB + TR | optional; skip in v1 of the port |
| 11 | speculative/EPLB/SP plumbing | `vllm/models/common/ops/sequence_parallel.py` (`sp_all_gather`/`sp_reduce_scatter`/`sp_shard`) | PT/RCCL | only if `--use-sequence-parallel-moe` |

Notes [V]:
- **There is no `mega_moe.py` on the AMD path.** `nvidia/mega_moe.py` (417 lines) is imported only
  from `nvidia/model.py`; `amd/model.py` imports `Qwen3NextSparseMoeBlock` (amd/model.py:48-51).
- `amd/low_latency_gemm.py:9-14` is a **no-op stub** on ROCm ("Keep the standard vLLM linear methods
  on AMD ROCm"), i.e. the NVIDIA low-latency GEMM substitution does not apply — AMD uses plain
  `LinearMethodBase` implementations. This is good news for a custom Q8_0 linear (§F).
- `Qwen4ExpQSAAttention` subclasses `Qwen3NextAttention` (amd/qsa.py:515) but overrides
  `get_attn_backend()` (amd/qsa.py:673) to return its own `Qwen4ExpQSABackend` (amd/qsa.py:168-217),
  so **`--attention-backend` does not select the QSA kernel**.

### Flags for NVIDIA-only / MI300-only dependencies

| Dependency | Where | Severity for gfx906 |
|---|---|---|
| FlyDSL persistent kernels | `specialized_decode/runtime.py:100-160` (`"gfx950" not in arch` → refuse), `mono/kernel.py` (4690 lines) | **harmless**: opt-in, default off (`vllm/config/kernel.py:440`) |
| AITER (`rocm_aiter_ops`) | amd/hyperconnection.py:29, amd/qsa.py:14, gdn:19 | gated by `get_cdna_version()>2` ⇒ off [V] |
| `torch.ops._C.octave_*` (KV store/decode) | amd/qsa.py:385-460 | only built for gfx942/gfx1100/gfx1151/gfx12xx (`CMakeLists.txt:383-420`) ⇒ `octave_fmt is None` on gfx906 ⇒ bf16 `reshape_and_cache_flash` path |
| `_on_rdna4()` wmma sparse geometry | amd/qsa.py:62-108, 249 | False on gfx906 |
| `get_cdna_version()` profiles | amd/ops/qsa.py:16,21,837 | returns 0 ⇒ profile lookup misses ⇒ generic launch params |
| fp8 KV cache requirement | amd/qsa.py:487-500 | only if `--kv-cache-dtype fp8`; bf16 KV avoids it |
| `current_platform.is_cuda()` gate | amd/qsa.py:608 | CUDA-only extra; skipped on ROCm |

## A.3 `specialized_decode/` (5.6k lines): what it is, when it activates

[V] It is a **persistent-kernel decoder for MI355X (gfx950)**, one launch per run of consecutive GDN
layers, 256 CTAs × 512 threads, written in **FlyDSL** (`specialized_decode/README.md:1-40`).

Activation chain [V]:
```
vllm/engine/arg_utils.py:1923   --monokernel
vllm/config/kernel.py:440       KernelConfig.monokernel: bool = False
amd/model.py:486                self.mono = build_specialized_decode(self, vllm_config)
runtime.py:1503-1508            build_specialized_decode: returns None unless kernel_config.monokernel
runtime.py:100-160              unsupported(): rejects "not ROCm", non-gfx950, CUs<256,
                                FlyDSL missing, TP/PP/DP>1, EP, SP-MoE, ReplaySSM,
                                spec method != mtp, >3 draft tokens, wrong shapes, dtype != bf16
```

Hardware assumptions [V]: gfx950 only; ≥256 CUs (i.e. a whole MI355X); wave64 with a 512-thread
block; MFMA-class matrix cores; fp8 KV cache in "full mode"; bf16- or MXFP4-sharded expert weights
read **in place** from AITER layouts (`runtime.py:168-260`).

**Can it be disabled?** Yes — it is off unless `--monokernel` is passed. There is no env var to
disable it, and none is needed. Additionally, even if someone passed the flag, `unsupported()`
refuses gfx906 with a clear message (runtime.py:103-104), so it cannot silently mis-execute.
**Recommendation: never pass `--monokernel`; do not port this directory.**

## A.4 Quantization support on the AMD Qwen4Exp path

[V] Plumbing: `vllm_config.quant_config` is threaded into every linear as
`quant_config=quant_config` (amd/model.py:236, 245, 254; amd/ple_layer.py:472; amd/qsa.py:520-608;
qwen3_next.py:161-241). There is **no AMD-specific linear construction override** — `low_latency_gemm`
is a no-op (§A.2). So the AMD path supports *whatever quantization method vLLM's linear layer
supports*, selected by `--quantization`, with these platform constraints:

| Method | Reaches the Qwen4Exp AMD path? | gfx906 verdict |
|---|---|---|
| none (bf16/fp16) | yes | **the only realistic option** |
| `fp8` / `fp8_per_*` | yes, via `Fp8Config` | [I] dead: needs fp8 MFMA (`csrc/rocm/attention_kernels.cuh:48-50` gates `__HIP__FP8MFMA__` to gfx942/950); vLLM *mistakenly* advertises fp8 (§B.7) |
| `mxfp4`/`modelopt_fp4`/`nvfp4` | `without_modelopt_fp4()` (amd/model.py:91-97) explicitly **drops** the config for PLE/HC weights but keeps it for linears/experts | requires gfx950 MXFP4 (aiter/FlyDSL) ⇒ off |
| `awq`/`gptq`/`compressed-tensors` W4A16 | yes (lists them in `RocmPlatform.supported_quantization`, rocm.py:662-690) | [I] the ROCm kernels for these (`csrc/rocm/moe_q_gemm_rdna3.cu`, `q_gemm_rdna3*`) are RDNA3-only; GPTQ/AWQ falls back to Triton dequant + `f.linear`, so it might work but is untested on gfx906 |
| `gguf` | **not supported at all** in this commit (no `gguf.py`, no `csrc/quantization/ggml/`) | must be implemented — §F |
| **custom Q8_0 linear + Q8_0 experts** | needs a new `QuantizationConfig` + `LinearMethodBase` + `FusedMoEMethodBase` | see §F |

Expert-method selection [V]: `fused_moe/oracle/unquantized.py:66-71` → on ROCm the priority list is
`[AITER, TRITON, BATCHED_TRITON]`; `aiter` is unusable on gfx906 (§B_9) so unquantized MoE lands on
`TritonExperts` (`fused_moe/experts/triton_moe.py`, `_supports_current_device()` = `is_cuda_alike()`,
line 184-185). A Q8_0 expert method therefore has to be a *new* `FusedMoEMethodBase` whose
`create_moe_runner`/`apply` dispatches a custom kernel; there is no existing hook for "GGUF MoE" in
this commit.

## A.5 QSA attention: backend, dependencies, budget semantics

Backend [V]: `Qwen4ExpQSABackend` (amd/qsa.py:168-217), `get_name()` = `"QSA"`-ish, `is_sparse()` =
True, `get_supported_kernel_block_sizes()` → `MultipleOf(16)`, KV manager
`FullAttentionManager` (amd/qsa.py:42, 676-686).

Path [V]:
- KV write: `do_kv_cache_update` (amd/qsa.py:349-410) → bf16/fp16: `ops.reshape_and_cache_flash`
  (in-tree HIP, `csrc/cache_kernels.cu`); fp8/octave: `torch.ops._C.octave_*` (not built for gfx906).
- Attention: `forward` (amd/qsa.py:411-510) → `qsa_sparse_paged_attention` (amd/ops/qsa.py) which is
  a **Triton split-K GQA kernel** `_qsa_sparse_paged_gqa_splitk_kernel` (amd/ops/qsa.py:334-543) with
  `tl.dot(query, keys)` / `tl.dot(p_hi, values, acc=...)` (amd/ops/qsa.py:469-491) and an fp8
  double-dot refinement path (469-491).
- Token selection: `qsa_select_paged_tokens` (amd/ops/qsa.py, called from amd/qsa_indexer.py:360) with
  `_qsa_mqa_paged_kernel`/`_qsa_mqa_paged_rows_kernel` (amd/ops/qsa.py:27-252), also `tl.dot`
  (line 132).

Dependencies: **no flash-attn, no CK, no AITER** [V]. Requires bf16 or fp16 queries
(amd/ops/qsa.py:811, amd/qsa.py:483-486). FP8 KV cache is allowed only with unit scales
(amd/qsa.py:484-500 raises otherwise).

Budget semantics [V]: `self.token_topk = int(config.indexer_budget)` (amd/qsa_indexer.py:104) — the
budget is a **token** count (2048 for this model) of compressed keys selected per query. The indexer
keeps (a) a per-request circular buffer of raw index keys (compressor state, one block per request)
and (b) one compressed key per `indexer_compress_ratio` tokens
(`common/qsa_indexer.py:1-12`). "512 blocks" = `2048 / compress_ratio(=4)`; the block-level top-k is
`indexer_budget // block_size` on the nvidia path (nvidia/qsa.py:210) — on the AMD path the kernel
takes `token_topk` **and** `compress_ratio` and does the selection over compressed rows directly.
Fixed-width output padded with `-1` (amd/qsa_indexer.py:390). `index_share_for_mtp_iteration`
lets later MTP steps reuse step-0 indices (`skip_topk`, amd/qsa_indexer.py:113-115).

`indexer_budget` is also used by `vllm/config/vllm.py:2143-2148` (a config validation for QSA models).

## A.6 GDN (gated delta net)

Location [V]: implemented generically once, in
`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` (3702 lines), with
`QwenGDNAttentionBackend` (line 869) and `QwenGatedDeltaNetAttention` (line 877). The AMD model just
instantiates it (amd/model.py:222-228) with `gqa_interleaved_layout=False`.

Prefill backend resolution for ROCm [V] (`qwen_gdn_linear_attn.py:449-468`):
```
if backend == "auto":                       # additional_config["gdn_prefill_backend"]
    if on_mi3xx() and <shapes ok> and aiter flydsl available: return "aiter_flydsl"
    if on_gfx1151() and <shapes ok> and hip op available:     return "hip"
return "triton"                              # <-- gfx906 lands here (line 468)
```
So on gfx906 the **Triton/FLA** path is used, which means:

- `chunk_gated_delta_rule` → `vllm/third_party/flash_linear_attention/ops/chunk.py:281` orchestrating
  `chunk_scaled_dot_kkt.py`, `solve_tril.py`, `wy_fast.py`, `chunk_delta_h.py`, `chunk_o.py`,
  `cumsum.py`, `l2norm.py` — all Triton `tl.dot` + `tl.cumsum`.
- decode → `fused_recurrent_gated_delta_rule` (`ops/fused_recurrent.py`) and, for MTP,
  `ops/fused_gdn_decode_post_conv_mtp.py`.
- conv → `mamba/ops/causal_conv1d.py` (`causal_conv1d_fn`/`causal_conv1d_update`), because the fused
  HIP `gdn_prefill_conv` is explicitly `current_platform.is_cuda()`-only
  (`mamba/ops/gdn_prefill_conv.py:26`).
- `hip_gdn_chunk.rdna35_gdn_chunked` is gfx115x-only (`mamba/ops/hip_gdn_chunk.py:23-30`) — not us.

gfx906-relevant assumptions in these kernels:
1. **`tl.dot` on bf16 with MFMA shapes.** `chunk_delta_h.py:208-306` does
   `tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))` and `tl.dot(b_k, b_v)` on 64-wide `BV` tiles with
   `num_warps in [2,4]`. On gfx906 there is no MFMA, so Triton must lower `tl.dot` to the FMA path
   [I]; the repo already carries an AMD-specific workaround right there:
   `chunk_delta_h.py:21-22` "Triton's AMD backend fails to lower this kernel with num_stages=4" and a
   `num_stages=1` special case for gfx1250 — evidence that this kernel's pipelining is arch-sensitive.
2. **bf16.** gfx906 has no bf16 ALU and no `v_dot2_f32_bf16` (introduced gfx908) [I], and
   `fused_recurrent_replayssm.py:375` already special-cases ROCm (`input_precision=None`). Running the
   model in fp16 instead of bf16 removes the bf16-dot risk but changes numerics.
3. **`BLOCK`/`num_warps` tuning.** FLA kernels use `num_warps=2/4` (32/64-lane friendly) and
   `FLA_CHUNK_SIZE` from `ops/utils.py:105`; the 64 KB LDS of gfx906 (vs 160 KB on gfx90a+) [I] may
   reject the compiled LDS footprint of `chunk_o`/`chunk_delta_h` at some tile sizes.
4. **Mamba state layout** is dtype-templated through `MambaStateDtypeCalculator` and supports fp32
   states (`get_gdn_mamba_state_dtype_from_config`, amd/model.py:813-822) — a coarse-state fallback
   exists, which we can use if bf16 states misbehave.

Risk ranking for the port: `causal_conv1d` (TR, elementwise) **low**; `l2norm/cumsum/wy_fast/solve_tril`
(TR, small dots) **medium**; `chunk_delta_h`/`chunk_o` (TR, big dots + pipelining) **high**;
`fused_recurrent` decode (TR, vector ops) **medium**.

---

# B. Platform gates

## B.7 `vllm/platforms/rocm.py` — how the arch is queried and what gfx906 hits

Query [V]: `_GCN_ARCH = _get_gcn_arch()` (rocm.py:215) → amdsmi
`asic_info["target_graphics_version"]` (rocm.py:185-197), falling back to
`torch.cuda.get_device_properties().gcnArchName` (rocm.py:213). One-shot at import, plain bools, so
it is Dynamo-safe (rocm.py:213-215 comment).

**Bug:** on MI50 amdsmi returns the string **`gfx9006`** (extra digit), which
`_capability_from_gcn_arch` (rocm.py:244-311) cannot parse [V-ext: `vllm-gfx906` commit `2d999ab2c`
adds `if target_gfx == "gfx9006": return "gfx906"`]. It then raises `ValueError` ("more than 4
digits") or, worse, returns `(90, 0)`. Prior fork eventually hardcoded `_GCN_ARCH = "gfx906"`
(commit `0ac4c0e7c`). **This is patch #0 — nothing else works without it.**

Derived globals on gfx906 [V] (rocm.py:218-236):
```
_ON_GFX1X  = False        _ON_GFX11 = False      _ON_GFX1201 = False
_ON_MI3XX  = False        _ON_GFX9  = False      (_ON_GFX9 only gfx90a/942/950)   <-- rocm.py:230
_ON_GFX90A = False        _ON_GFX942 = False     _ON_GFX950  = False
_ON_CDNA   = TRUE         ("gfx9" substring!)   <-- rocm.py:238
_ON_RDNA   = False        _ON_RDNA4 = False      _ON_GFX1250 = False
get_cdna_version() = 0    (rocm.py:383-392)      get_rdna_version() = 0.0
```
Consequences [V]:
- `on_cdna()` **True** ⇒ `use_rocm_custom_paged_attention()` (rocm.py:483-520) returns **True** for
  head_size 128 / block 16 / gqa 1-16 / no sliding window ⇒ vLLM will call
  `ops.paged_attention_rocm` ⇒ **runtime abort** (§B.8). This is the single most dangerous
  misclassification.
- `supports_fp8()` = `on_cdna() or on_rdna()` ⇒ **True** (rocm.py:1280-1282) ⇒ vLLM will happily accept
  `--quantization fp8` / `--kv-cache-dtype fp8` on a GPU with no fp8. Must be patched.
- `supports_mx()` False (rocm.py:1276). `is_fp8_fnuz()` False (rocm.py:1284-1287) ⇒ `fp8_dtype()` =
  `float8_e4m3fn` (OCP) — for MI50/ROCm the FNUZ spelling is what the headers provide [I].
- `use_custom_allreduce()` False (rocm.py:1296-1299, only gfx94/gfx95).
- `get_device_capability()` → `(9, 0)` (rocm.py:1050-1062) — **aliases gfx90a**, which is why
  `gpt_oss_triton_kernels_moe.py:41-46` explicitly refuses to dispatch on the cap tuple on ROCm.
- `apply_config_platform_defaults` (rocm.py:1138-1180) is a no-op for us (aiter off).
- `check_and_update_config` (rocm.py:1177-1226): no arch-specific forcing for gfx906.
- `HIP_ONLINE_TUNING=1` is set only when aiter+hipBLASLt+`get_cdna_version()>2` (rocm.py:466-473) ⇒ not us.
- `NCCL_RAS_ENABLE=0` is set whenever `torch.version.hip` (rocm.py:478-481) ⇒ good, avoids an RCCL exit aborts.

Env vars that matter for old AMD GPUs (all [V] `vllm/envs.py`):
| Env | Default | Use for gfx906 |
|---|---|---|
| `VLLM_ROCM_USE_AITER` (:1364) | False | **keep False** |
| `VLLM_ROCM_USE_AITER_{LINEAR,MOE,MHA,RMSNORM,MLA}` | True | irrelevant while the master flag is False, but set them to 0 for safety |
| `VLLM_ROCM_USE_SKINNY_GEMM` | (see below) | the wvSplitK path must be off (§B_10/E) |
| `VLLM_ROCM_MOE_PADDING` (:~) | False | leave off (padding exists for aiter layouts) |
| `VLLM_ROCM_FP8_PADDING` | False | off |
| `VLLM_ROCM_QUICK_REDUCE_*` | various | must be disabled (kernels gfx90a+) |
| `VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE` (:793) | 256 | irrelevant |
| `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT` | — | off (aiter layout) |
| `VLLM_ROCM_PARALLEL_INDEX_TOPK` | — | leave default |
| `PYTORCH_ROCM_ARCH` / `CMAKE_HIP_ARCHITECTURES` | — | must contain `gfx906` at build time (§B.11) |
| `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` | — | must agree, both are synced at import (rocm.py:144-166) |
| `NCCL_RAS_ENABLE` | set to 0 automatically | — |

## B.8 Attention backends selectable on ROCm, and what gfx906 gets

Selector [V]: `_get_backend_priorities` (rocm.py:522-560) returns, for non-MLA/non-sparse:
`[ROCM_ATTN, ROCM_AITER_FA?, ROCM_AITER_UNIFIED_ATTN?, TRITON_ATTN, TURBOQUANT, ROCM_OCTAVE]`.
`get_valid_backends` (rocm.py:737-800) filters only through `backend_class.validate_configuration`,
which has **no device-capability check** (vllm/v1/attention/backend.py:296-345) — every backend that
matches dtype/head_size/block_size is "valid".

Per-backend reality on gfx906:

| Backend | Selectable | Compiles | Runs gfx906 | Why |
|---|---|---|---|---|
| `ROCM_ATTN` (rocm_attn.py:131) | yes, **priority 0** | yes | **NO — aborts** | `csrc/rocm/attention_kernels.cuh` only implements `__HIP__GFX9__`(gfx90a/942/950, line 43-46), `__GFX11__` (1813), `__GFX12__` (2591); everything else falls to the `#else` at **3337-3408** where `paged_attention_ll4mi_*_kernel` bodies are `UNREACHABLE_CODE` (= `assert(false)`, active because NDEBUG is re-#undef'd at line 53-58). Dispatch: `chunked_prefill_paged_decode.py:405-441` → `ops.paged_attention_rocm`. |
| `TRITON_ATTN` (triton_attn.py:312) | yes, priority ~3 | yes | **YES** (expected) | pure Triton `tl.dot`; no MFMA requirement; supports block sizes `MultipleOf(16)` (triton_attn.py:344-352). [I] needs fp16 rather than bf16 on gfx906 to be fast/correct. |
| `ROCM_AITER_FA` / `ROCM_AITER_UNIFIED_ATTN` | no | — | no | `is_aiter_found_and_supported()` requires `get_cdna_version()>2` (`_aiter_ops.py:253-273`) |
| `FLEX_ATTENTION` (flex_attention.py) | off the ROCm list | — | n/a | not in `_get_backend_priorities` |
| `TURBOQUANT` / `ROCM_OCTAVE` | yes | `_C` **not built** for gfx906 (`CMakeLists.txt:383-420`) | no | import/registration missing |
| `FLASH_ATTN` (flash_attn.py) | not on ROCm | — | no | needs flash-attn wheel |
| `GDN_ATTN` (gdn_attn.py:133) | chosen by the GDN layer itself | yes | metadata only | kernel work happens in the FLA Triton ops (§A.6) |
| QSA (`Qwen4ExpQSABackend`) | hardcoded for `indexed_attention` layers | yes | see §A.5 | not selectable by flag |

**Realistic choice:** `--attention-backend TRITON_ATTN` **plus** forcing
`use_rocm_custom_paged_attention()` to return False (or the model never reaches ROCM_ATTN because all
its attention layers are GDN/QSA — but the MTP drafter and any `Qwen3NextAttention` fallback would).

## B.9 MoE on gfx906

[V] Usable implementations:
1. **`TritonExperts`** (`fused_moe/experts/triton_moe.py`) — the target. No arch gate beyond
   `is_cuda_alike()` (line 184). Int8/fp8 schemes are offered on any ROCm device (line 197-222) which
   is another over-claim, but the plain bf16/fp16 path is generic Triton `tl.dot`.
2. `BatchedTritonExperts` — same kernels, batched activation format.
3. `AITER` (`rocm_aiter_moe.py`) — unreachable (`get_cdna_version()>2`).
4. `gpt_oss_triton_kernels_moe.py` — **explicitly disabled on gfx906**:
   `_triton_kernel_moe_supports_current_device()` (lines 41-60) dispatches on gfx-string helpers, not
   the capability tuple, "to avoid ROCm capability aliasing — cap (9,0) matches both gfx90a (verified)
   and gfx906 (unverified)", and returns `on_gfx9() or on_gfx1x()` (line 59) — both False for gfx906.
   That is the only gfx906 mention in the whole tree besides `CMakeLists.txt:55`.
5. DeepGEMM / FlashInfer / Cutlass / TRT-LLM MoE — CUDA-only, never selected on ROCm.

There is **no scalar/FMA fallback switch**; the Triton kernel simply compiles with whatever `tl.dot`
lowering Triton picks [I]. No ROCm-specific "arch too old" refusal exists for `triton_moe.py`, so it
will be tried — a compile failure there is a *runtime JIT error*, not a clean refusal.

MoE geometry for this model: 512 experts, top-10 + 1 shared, expert inter 640, hidden 2560
(00_context.md:36-37). With TP8 each rank holds ~265 MB of Q8_0 expert weights per layer
[I: 512/8 × 3 × 2560 × 640 × ~1.06 B].

## B.10 Communication

[V] Chain in `vllm/distributed/device_communicators/cuda_communicator.py:399-482`, in order:
`symmetric-mem op` → `quickreduce` → flashinfer-PCIe-IPC → flashinfer-AR → **aiter custom AR** →
**vllm custom AR** → batch-invariant AR → `symm_mem` → `torch.distributed.all_reduce` → `pynccl`.

Gates on gfx906:
- vLLM custom all-reduce: `use_custom_allreduce()` = `gfx94`/`gfx95` only (rocm.py:1296-1299) ⇒
  `ca_comm` is None (cuda_communicator.py:59-84).
- aiter custom AR: gated by `rocm_aiter_ops.is_custom_all_reduce_enabled()` (cuda_communicator.py:81)
  ⇒ off.
- quickreduce: `csrc/rocm/quickreduce/base.h:22-30` has arch branches only for `__gfx942__`,
  `__gfx908__`, `__gfx90a__` ⇒ **not built/valid for gfx906**.
- flashinfer AR: NVIDIA-only.
- `symm_mem` (symmetric memory) needs HIP VMM + P2P; on PCIe-only, 2-hop, no-XGMI MI50s [I] this will
  either be disabled or slow. `RocmPlatform` sets `dist_backend = "nccl"` (rocm.py:650) which on ROCm
  *is* RCCL.

⇒ **RCCL (`torch.distributed.all_reduce`) is the only real collective.** Where a custom
PCIe-friendly AR would plug in: `vllm/distributed/device_communicators/` — a new class alongside
`custom_all_reduce.py`/`quick_all_reduce.py`, instantiated in
`cuda_communicator.py:91-110` and dispatched in `all_reduce()` (line 399+), with the feature flag on
`RocmPlatform.use_custom_allreduce()` (rocm.py:1296) and `VLLM_ROCM_USE_*` env plumbing in
`envs.py`. For 8 GPUs over PCIe 2-hop, a ring/tree RCCL is likely competitive with anything we could
write; **deprioritize**.

## B.11 Build system

[V] Arch selection:
- `CMakeLists.txt:55` `set(HIP_SUPPORTED_ARCHS "gfx906;gfx908;gfx90a;gfx942;gfx950;gfx1250;gfx1030;gfx1100;...;gfx1201")`
  → **gfx906 is already an accepted target.**
- `cmake/utils.cmake:516-539`: `PYTORCH_ROCM_ARCH` env wins, else `CMAKE_HIP_ARCHITECTURES` (from
  torch), intersected with `HIP_SUPPORTED_ARCHS`; result stored in `VLLM_GPU_ARCHES` (CMakeLists.txt:247-250).
- `VLLM_GPU_FLAGS` come from `get_torch_gpu_compiler_flags` (CMakeLists.txt:256-267).
- Extensions built: `_rocm_C` (paged attn + dispatch; CMakeLists.txt:1350-1360, always),
  `_rocm_C_skinny` (wvSplitK; CMakeLists.txt:1364-1391, skipped only for gfx1250),
  `_C` legacy Octave KV (**only** gfx942/gfx1100/gfx1151/gfx12xx, CMakeLists.txt:383-420),
  `_C_stable_libtorch`, plus mamba/kimi/quicksilver objects.
- `setup.py` shells out to CMake (`CMAKE_HIP_ARCHITECTURES=${PYTORCH_ROCM_ARCH}` path) — the practical
  command is `PYTORCH_ROCM_ARCH=gfx906 pip install -e . --no-build-isolation` inside the ROCm
  container.

**Files that will fail to compile or need guarding for gfx906** (ranked):

| File | Why | Action |
|---|---|---|
| `csrc/rocm/attention_kernels.cuh` | compiles (stub `UNREACHABLE_CODE` bodies at 3337-3408) but its `__HIP__GFX9__` helpers (108-1812) are excluded, so any *use* of `paged_attention_rocm` aborts | **do not patch the .cuh**; disable dispatch in Python (`use_rocm_custom_paged_attention` → False) and/or select TRITON_ATTN |
| `csrc/rocm/skinny_gemms.cuh` | MFMA path gated to gfx90a/942/950 (37-39, `#endif` at 1228); non-MFMA path uses `v_dot2_f32_f16`/`v_dot2_f32_bf16` asm (343-350) — f16 exists on gfx906, **bf16 does not** | [I] may compile; if `v_dot2_f32_bf16` is emitted for gfx906 the assembler errors ⇒ exclude gfx906 from `VLLM_SKINNY_ARCHS` (mirror the gfx1250 exclusion at CMakeLists.txt:1369) and set `VLLM_SKIP_SKINNY_GEMMS`; also disable `wvSplitK` at the Python call site |
| `csrc/rocm/quickreduce/*` | `base.h:22-30` arch branches: gfx942/gfx908/gfx90a only | exclude from the build for gfx906; disable `VLLM_ROCM_QUICK_REDUCE*` |
| `csrc/quantization/w8a8/fp8/amd/*`, `csrc/attention/octave_*`, `csrc/kimi_k3/fused_kda_chunk_kernel_rocm.cu`, `csrc/rocm/*rdna3*` | fp8/MFMA/wmma or RDNA3-only | not selected for gfx906 by CMake (gfx942/950/gfx11 gates) — verify no `unconditionally-added` object refers to them |
| `csrc/moe/*` (topk softplus-sqrt etc.) | CMakeLists.txt:1180-1191 picks wave64 vs wave32 by gfx9-ness → gfx906 takes the wave64 list (correct, wave64=64); the kernel may still use MFMA/dpp | [I] build and see; the wave64 selection is at least *right* for gfx906 |
| `csrc/quantization/ggml/*` | **does not exist** in this commit | must be added by us (§F) |
| `csrc/rocm/torch_bindings.cpp` / `attention_dispatch.cu` | always built | fine |

Expected *symptoms* rather than certain failure paths: `hipcc` errors on
`__builtin_amdgcn_mfma_*`/`v_dot2_f32_bf16`/`__hip_bfloat16` intrinsics, or `ld.lld` "unsupported
target feature". Anything reporting `gfx906` alongside "not supported by the current target" is the
signal. [I] The build is the second gate; the torch/triton wheels are the first.

## B.12 Dependencies

[V] `requirements/rocm.txt`: `common.txt` + grpcio, numba 0.65, datasets/peft/pytest-asyncio,
tensorizer, runai-model-streamer, **conch-triton-kernels 1.2.1**, timm, **amd-quark 0.12**,
**tilelang 0.1.15 + apache-tvm-ffi 0.1.12**, fastsafetensors, **mooncake-transfer-engine-rocm 0.3.14**.
`requirements/common.txt` pulls `transformers>=5.18,<5.28` (Qwen4ExpConfig lives there —
`vllm/transformers_utils/config.py:449-459`), tokenizers, safetensors, xgrammar 0.2.9, llguidance,
outlines_core, etc.

Minimal set to get the engine to start on gfx906:
1. ROCm 7.14 container (has HIP/clang/hipBLAS/rocBLAS/RCCL).
2. `torch 2.15.0+rocm7.14` **built or verified for gfx906** (gate 1).
3. `triton 3.9.0` (gate 1b).
4. `transformers` (Qwen4ExpConfig), `tokenizers`, `numpy`, `safetensors`, `regex`, `pydantic`,
   `fastapi`, `uvicorn`, `pyyaml`, `blake3`, `psutil`, `cachetools`, `filelock`, `packaging`.
5. `gguf` (python) — **not in requirements**, needed for our loader.
6. **Not needed / must not be installed:** aiter, amd-quark, tilelang, conch-triton-kernels,
   mooncake, fastsafetensors, flash-attn, vllm-flash-attn, flydsl, deep_gemm, flashinfer, xgrammar
   (optional), llguidance (optional), numba (only for n-gram spec decode).
7. Built extensions: `_rocm_C`, `_rocm_C_skinny` (or skipped), `_C_stable_libtorch`, `_moe_C`? (see
   CMake targets), and our new GGUF kernels.

---

# C. Minimal viable path on gfx906 (ranked)

The single most important structural fact: **for this model, vLLM's generic attention backends are
barely used.** All 48 layers are either GDN (FLA Triton) or QSA (custom Triton). ROCM_ATTN is only a
risk where a `Qwen3NextAttention` fallback or the MTP drafter appears. That makes a Triton-only port
plausible, and it makes the `tl.dot` question (§A.6, §A.5) the real make-or-break.

**Plan 0 — "does anything run at all" (0.5 day, no vLLM changes).**
Run a *tiny* Triton and torch smoke test in the container: `torch.cuda.get_arch_list()`,
`torch.randn(1024,1024,bf16) @ ...`, a `tl.dot` kernel in fp16 and in bf16, a 64-lane reduction.
Everything downstream depends on these four answers. Record them in `results/`.

**Plan 1 — engine up, model sharded, no QSA/GDN math correctness yet (ranked #1).**
1. Patch `_GCN_ARCH` (§E, patch 1) and `use_rocm_custom_paged_attention` (§E, patch 3),
   `supports_fp8` (§E, patch 4), `rocm_unquantized_gemm_impl` wvSplitK (§E, patch 5).
2. Build vLLM with `PYTORCH_ROCM_ARCH=gfx906`, skinny GEMMs excluded.
3. Reconstruct `config.json` (`Qwen4ExpTextConfig`) + tokenizer from GGUF metadata
   (out of scope here; see 00_context.md:39-40).
4. Serve with `--dtype float16 --quantization gguf` (our loader) or, before the loader exists, a
   **dummy-weight bring-up**: instantiate the model on `meta`, load zeros, run one decode step. This
   separates "does the graph build" from "are the weights right".
5. `--enforce-eager` (no CUDA graphs), `--attention-backend TRITON_ATTN`,
   `--gdn-prefill-backend` unset (auto→triton), no `--monokernel`, no spec decode, TP=1 first.
   **Gate:** 1 token decoded from garbage weights.

**Plan 2 — Q8_0 weights (ranked #2, the actual deliverable).**
Implement the Q8_0 linear + expert methods (§F) on top of Plan 1. This is where the prior art pays
off: `PowerfulGhost/vllm-gfx906` branch `mi50-gguf-q8_0-matmul` has a working `mmq` kernel for Q8_0
(`ggml_mul_mat_a8_q8_0_mi50`, tile 32×64, wave64, `QBLOCKS_PER_SEGMENT 8`) and the older
`vllm-mi50` fork has the full evolution history (§C).

**Plan 3 — make it correct end-to-end.** Per-module numerical A/B against a torch reference on CPU
(GDN layer, QSA layer, MoE, PLE) mirroring
`tests/models/qwen4_exp/amd_specialized_decode/test_mono_gdn.py`'s approach (torch reference of the
decoder layer on random weights) — reuse the *idea*, not the kernel.

**Plan 4 — performance.** Only after correctness: autotune `tl.dot` tiles, decide fp16-vs-bf16,
decide TP/PP split for PCIe, revisit `--kv-cache-dtype fp8` (needs fp8 hardware ⇒ no), maybe a
Q8_0 MoE kernel instead of dequant-to-fp16 + Triton MoE.

**Alternatives considered and rejected:**
- *Use the NVIDIA (`nvidia/`) model path on ROCm by faking the platform* — rejected: it imports
  flashinfer/cutedsl/nvfp4 and `qsa_flashinfer` (§A.2 flags). Not portable.
- *Use the XPU path* — rejected: SYCL.
- *Patch only `csrc/rocm/attention_kernels.cuh` to add a gfx906 branch* — rejected: it needs MFMA
  instructions that do not exist; the Triton backend is the intended fallback (and upstream already
  routes non-native shapes there, rocm_attn.py:146-158).
- *Write a HIP GDN kernel first* — rejected: GDN decode is memory-bound; FLA Triton + `causal_conv1d`
  should be adequate, and the llama.cpp fork already showed the decode bottleneck is the MoE/GEMM
  (00_context.md:55).

---

# D. Build plan (exact commands + expected failures)

All of this runs **inside** `mixa3607/rocm-gfx906:7.14-complete-20260802001858` (host has no ROCm,
no cmake — 00_context.md:12-14). Proxy: `http_proxy=http://127.0.0.1:10808`.

```bash
# 0. container
docker run --rm -it --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add 993 --ipc=host --network host \
  -v /home/powerfulghost/dsh_inference_optimize:/w \
  mixa3607/rocm-gfx906:7.14-complete-20260802001858 bash

# 1. verify the GPU is visible to HIP before anything else
rocminfo | grep -m1 -A3 'Name:.*gfx'      # expect gfx906
rocminfo | grep -c 'gfx906'

# 2. python + wheels  (gate 1: does the wheel contain gfx906 code objects?)
pip install --index-url https://download.pytorch.org/whl/rocm7.14 \
    torch==2.15.0+rocm7.14 triton==3.9.0
python -c "import torch;print(torch.cuda.get_arch_list(), torch.cuda.get_device_capability())"
#    EXPECTED FAILURE MODE A: arch_list == ['gfx90a','gfx942','gfx950'] -> no gfx906 kernels.
#    Then hipBLAS/rocBLAS still JIT/select asm for gfx906 in most cases, but any
#    __builtin_amdgcn_* templated kernel compiled into libtorch will not run. Escalate.

# 3. probe triton (gate 1b)
python - <<'PY'
import torch, triton, triton.language as tl
@triton.jit
def k(a,b,c,N: tl.constexpr):
    i=tl.arange(0,N); x=tl.load(a+i); y=tl.load(b+i); tl.store(c+i, x*y)
for dt in (torch.float16, torch.bfloat16):
    a=torch.randn(4096,device='cuda',dtype=dt); c=torch.empty_like(a)
    k[(1,)](a,a,c,4096); print(dt, c[0].item())
# bf16 may raise "cannot lower dot"/"unsupported dtype" -> decide dtype policy now
PY

# 4. build vLLM (do NOT use the host tree in place; copy or branch first)
cd /w/vllm
export PYTORCH_ROCM_ARCH=gfx906
export VLLM_ROCM_USE_AITER=0
pip install -r requirements/rocm.txt         # may fail on amd-quark/tilelang/mooncake for gfx906 -> drop them
pip install -e . --no-build-isolation -v 2>&1 | tee /w/logs/build_gfx906.log

# 5. after the build: which extensions exist?
python -c "import vllm._rocm_C as m; print([x for x in dir(m) if 'attn' in x.lower()])"
python -c "import vllm._C"      # expected: ModuleNotFoundError (Octave not built for gfx906) -> fine
python -c "import vllm._rocm_C" # expected: OK
```

Expected failures, in the order they will appear:
1. `pip` resolving `amd-quark`, `tilelang`, `conch-triton-kernels`, `mooncake-transfer-engine-rocm`
   without gfx906 wheels → drop them from a trimmed requirements file. [I]
2. `hipcc` on `csrc/rocm/skinny_gemms.cuh` if `v_dot2_f32_bf16` is emitted for gfx906 → exclude
   gfx906 from `VLLM_SKINNY_ARCHS` (`CMakeLists.txt:1368-1369`) and define
   `VLLM_SKIP_SKINNY_GEMMS`. [I]
3. `hipcc` on `csrc/rocm/quickreduce/*` → exclude for gfx906. [I]
4. Runtime: `amdsmi` returns `gfx9006` → `_capability_from_gcn_arch` ValueError at import (patch 1).
5. Runtime: first `paged_attention_rocm` call → `assert(false)` from the stub (patch 3).
6. Runtime JIT: first GDN/QSA Triton kernel → possible `tl.dot`/LDS/num_stages compile error (the
   FLA comment at `chunk_delta_h.py:21-22` is precedent). Mitigation: fp16, `num_stages=1`,
   reduced `BV`, `TRITON_F32_DEFAULT=ieee`? (do not guess — bisect per kernel).

---

# E. Files to patch for gfx906 (ordered, with line refs)

Patch numbering is the recommended landing order. Everything in `vllm/` is analysis-only for now;
apply on a branch.

| # | File:line | Change | Why |
|---|---|---|---|
| 1 | `vllm/platforms/rocm.py:191-195` (inside `_query_gcn_arch_from_amdsmi`) | `if target_gfx == "gfx9006": return "gfx906"` — and/or add `on_gfx906()` + `_ON_GFX906` near `:238-239`, include it in nothing else | amdsmi bug [V-ext `2d999ab2c`]; without it `_capability_from_gcn_arch` raises or mis-parses |
| 2 | `vllm/platforms/rocm.py:230` | decide whether `_ON_GFX9` should stay `{gfx90a,942,950}` (keep as-is) and **add** `_ON_GFX906 = "gfx906" in _GCN_ARCH` + `def on_gfx906()` next to `:359` | needed by patches 4-6 and by any `gfx9`-feature gate; upstream deliberately excludes gfx906 from `on_gfx9()` |
| 3 | `vllm/platforms/rocm.py:483-520` (`use_rocm_custom_paged_attention`) | add `and not on_gfx906()` to the `on_cdna()` branch (or a top-level `if on_gfx906(): return False`) | prevents the `paged_attention_rocm` abort; also silences the wrong-side-of-`on_cdna()` classification |
| 4 | `vllm/platforms/rocm.py:1280-1282` (`supports_fp8`) | `return (on_cdna() or on_rdna()) and not on_gfx906()` | gfx906 has no fp8; the current `on_cdna()` substring match wrongly advertises it |
| 5 | `vllm/model_executor/layers/utils.py` `rocm_unquantized_gemm_impl` (wvSplitK branch, ~`:310`) | `and not on_gfx906()` on the `m > 8 and 0 < n <= 4` branch | [V-ext `66d716150`] wvSplitK is MFMA/dot-asm code; also the "skinny GEMM" enable at `:275-280` should become `(on_gfx9() or on_gfx906())` [V-ext `0b3501124`] |
| 6 | `vllm/_aiter_ops.py:253-273` | nothing to change (already `>2`), but add an assert/log so a future aiter install does not tempt anyone | aiter must stay off |
| 7 | `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:449-468` | nothing needed for v1 (auto→`"triton"`); optionally add an explicit `gdn_prefill_backend` warning for `get_cdna_version()==0` | observability |
| 8 | `vllm/platforms/rocm.py:660-690` (`supported_quantization`) | append `"gguf"` | `verify_quantization` (rocm.py:1243) rejects unknown names |
| 9 | `vllm/model_executor/layers/fused_moe/oracle/unquantized.py:66-71` + a new gguf oracle | register the Q8_0 MoE backend | §F |
| 10 | `csrc/rocm/skinny_gemms.cuh` / `CMakeLists.txt:1368-1369` | exclude gfx906 from `VLLM_SKINNY_ARCHES` (mirror the gfx1250 exclusion) or guard the bf16 dot2 asm | build-time safety |
| 11 | `CMakeLists.txt` (quickreduce object list) | exclude for gfx906 | build-time safety |
| 12 | `vllm/compilation/…`, `vllm/config/compilation.py` defaults | force `--enforce-eager` or PIECEWISE for v1 | CUDA-graph capture over Triton kernels with 64 KB LDS is fragile [I] |

Not to be touched: `vllm/models/qwen4_exp/amd/specialized_decode/**` (gfx950-only),
`csrc/rocm/attention_kernels.cuh` (adding a gfx906 branch is a dead end, §C).

---

# F. Q8_0 integration points (exact signatures to implement)

Current state [V]: this commit has **no GGUF/GGML support** (`ls
vllm/model_executor/layers/quantization/ | grep -i gguf` → nothing; no `csrc/quantization/ggml/`).
Both pieces must be written. The `gguf` pip package (`gguf.GGMLQuantizationType`) is the parser.

### F.1 New module: `vllm/model_executor/layers/quantization/gguf.py`

```python
class GGUFConfig(QuantizationConfig):                    # mirrors QuantizationConfig API
    def __init__(self, weight_segments: dict[str, tuple[int,int,GGMLQuantizationType]]) -> None
    def get_name(self) -> str: return "gguf"
    def get_supported_act_dtypes(self) -> list[torch.dtype]      # [float16] on gfx906 (bf16 emulated)
    def get_min_capability(self) -> int                          # 0 on ROCm  (CUDA: 60/70)
    def get_config_filenames(self) -> list[str]: return []
    @classmethod
    def from_config(cls, config: dict) -> "GGUFConfig"           # reads quantization_config["weight_segments"]
    def get_quant_method(self, layer, prefix) -> "GGUFLinearMethod | GGUFMoEMethod | None"
```
Notes: `get_name()` must be added to `RocmPlatform.supported_quantization` (patch 8) and to
`vllm/model_executor/layers/quantization/__init__.py`'s `QUANTIZATION_METHODS` registry; the Q8_0
block layout is `block_q8_0 {half d; int8 qs[32];}` = 34 B per 32 weights.

### F.2 `GGUFLinearMethod(LinearMethodBase)`

```python
class GGUFLinearMethod(LinearMethodBase):
    def __init__(self, quant_config: GGUFConfig, quant_type: GGMLQuantizationType) -> None
    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int,
                       output_partition_sizes: list[int], input_size: int, output_size: int,
                       params_dtype: torch.dtype, **extra_weight_attrs) -> None
        # register ONE parameter `qweight` of dtype uint8, shape == the raw GGUF byte blob,
        # with weight_loader = a custom loader that memcpys the serialized block bytes
        # (this is what the v0.9 fork did; do NOT dequantize at load time)
    def apply(self, layer: torch.nn.Module, x: torch.Tensor,
              bias: torch.Tensor | None = None) -> torch.Tensor
        # 2-D path  : ops.ggml_mul_mat_a8_q8_0_mi50(qweight, x)       [our HIP kernel]
        # 3-D path  : reshape to (-1, K) then the same, then reshape back
        # fallback  : ops.ggml_mul_mat_a8 / ggml_mul_mat_vec_a8 if we ever add them
        # K % 256 == 0  required by the tile (QBLOCKS_PER_SEGMENT=8 x 32)
```
The prior art's exact call site is `_fuse_mul_mat` in the old `gguf.py`
(`vllm-mi50` commit `dd1a0123`, `vllm/model_executor/layers/quantization/gguf.py`):
```python
if envs.VLLM_USE_MI50_OPTIM_GGUF_MUL_MAT_KERNEL:
    y = ops.ggml_mul_mat_a8_q8_0_mi50(qweight, x)
elif x.shape[0] == 1 and qweight_type in MMVQ_QUANT_TYPES:
    y = ops.ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
elif qweight_type in MMQ_QUANT_TYPES:
    y = ops.ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
```
[v] Reproduce this dispatch shape but make the mi50 kernel the *default* for Q8_0.

### F.3 HIP kernel (new files)

```
csrc/quantization/ggml/ggml-common.h      block_q8_0, QK8_0=32, QI8_0=8   (copy from ggml)
csrc/quantization/ggml/mmq_mi50.cuh       tile 32x64, QBLOCKS_PER_SEGMENT 8, WARP_SIZE_GCN 64
csrc/quantization/ggml/quantize_q8_0_mi50.cuh
csrc/quantization/ggml/gguf_kernel_mi50.cu  torch::Tensor ggml_mul_mat_a8_q8_0_mi50(Tensor W, Tensor X)
```
Wiring (4 edits, exactly as the fork did):
1. `csrc/ops.h` — declare `torch::Tensor ggml_mul_mat_a8_q8_0_mi50(torch::Tensor W, torch::Tensor X);`
2. `csrc/torch_bindings.cpp` — `ops.def("ggml_mul_mat_a8_q8_0_mi50(Tensor W, Tensor X) -> Tensor")` +
   `ops.impl(..., torch::kCUDA, &ggml_mul_mat_a8_q8_0_mi50)`
3. `vllm/_custom_ops.py` — thin wrapper
4. `CMakeLists.txt` — add the `.cu` to `VLLM_ROCM_EXT_SRC` (and one extra compile flag the fork
   needed: `list(APPEND VLLM_GPU_FLAGS "-DHIP_ENABLE_WARP_SYNC_BUILTINS")` for ROCm < 6.3; **not
   needed on ROCm 7.14** [I])
Kernel constraints [V-ext]: `W` row-major `[N, K/32]` of `block_q8_0`, `X` `[M, K]` quantized on the
fly to q8_0, `M` in {1..small}, `K % 256 == 0`, one wave64 per output tile column-half, LDS ≈ 26 KB
(qweight 16 KB + x 8 KB + scales) so it fits gfx906's 64 KB. The fork's later commits
(`7f2b4b15`→`27fdf886`→`a0e13913`→`82a34ad2`) re-tile it 32×32 → 32×64 and add
`mmq_mi50_best_size_lookup.h` (262 lines) — **take the last state (`82a34ad2` / `a0e13913`) as the
starting point, not the first.**

### F.4 `GGUFMoEMethod(FusedMoEMethodBase)`

Two options, pick (b) for v1:
(a) implement `fused_moe/experts/gguf_moe.py` with a Triton kernel that dequantizes per-expert and
does the `tl.dot` — most work, best perf.
(b) `GGUFMoEMethod.create_moe_runner` → dequantize each expert's w13/w2 to fp16 **once** in
`process_weights_after_loading` and delegate to `TritonExperts` (i.e. the config is a *loader*
format, not a runtime format). Memory cost: 512×3×2560×640×2 B = 5.0 GB fp16 per layer [I] — too big
for 8×32 GB. **So (a) is actually required**, or keep the MoE in Q8_0 and write a Triton
dequant-fused expert kernel. Signature to satisfy:
```python
class GGUFMoEMethod(FusedMoEMethodBase):
    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition,
                       params_dtype, **extra) -> None      # uint8 qweight + per-expert d scales
    def get_fused_moe_quant_config(self, layer) -> FusedMoEQuantConfig | None
    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, **kwargs) -> torch.Tensor
    @property
    def supports_eplb(self) -> bool: return False
```
Register the backend in `fused_moe/oracle/` (new `gguf.py` oracle) so it is chosen by
`--quantization gguf` instead of `unquantized.py:66-71`.

### F.5 What to also handle
- `VocabParallelEmbedding` / `ParallelLMHead` for the 51B n-gram table and the 248320-vocab lm_head:
  keep them unquantized (fp16) or add a GGUF path to `PLEVocabParallelEmbedding`
  (`common/ngram_embedding.py:71-173`) — the table is *mmap'd from disk* (`bind_file_shards`,
  line 172), so quantized storage mainly saves host RAM/page-cache, not VRAM.
- `Qwen4ExpModel.load_weights` (amd/model.py:641-682) uses `AutoWeightsLoader` + `WeightsMapper`;
  GGUF tensors arrive with GGUF names, so add a name map (`blk.N.attn_q.weight` → `layers.N...`) or a
  dedicated `load_gguf_weights`. The existing `_EXTRA_WEIGHTS_MAPPER` (amd/model.py:149-162) and
  `packed_modules_mapping` (amd/model.py:701-712) must be honoured, including the fused
  `input_mix_weight_down_block_inject` and `kv_proj`.

---

# G. Open questions (each is a measurement, not an opinion)

1. **Do the torch 2.15+rocm7.14 and triton 3.9.0 wheels contain gfx906 code objects / a gfx906
   target?** (`torch.cuda.get_arch_list()`, `triton.runtime.driver.active.get_current_target()`).
   Blocks everything.
2. **Does `tl.dot` lower on gfx906 for fp16? for bf16?** and at what throughput (measure a 4096³
   matmul in fp16 via Triton vs hipBLAS). Determines dtype policy and whether GDN/QSA/MoE can be
   Triton at all.
3. **Do the FLA `chunk_*` kernels compile for gfx906**, and with which `num_stages`/`num_warps`?
   (`chunk_delta_h.py:21-22` says the AMD backend is fragile here.)
4. **What is the actual LDS usage** of `chunk_o`, `chunk_delta_h`, `_qsa_sparse_paged_gqa_splitk` at
   the model's shapes on gfx906 (64 KB budget) — hip's `-Rpass-analysis=kernel-resource-usage`.
5. **Does `is_uva_available()` work on 8× MI50 over PCIe?** (pinned memory + UVA is mandatory for the
   51B n-gram table; `common/ngram_embedding.py:64` + `utils/platform_utils.py:62-72`).
6. **Does the MTP drafter touch a standard attention backend** (i.e. would ROCM_ATTN be reached)?
   `amd/mtp.py:56-390` was not fully traced.
7. **Which precision does the GGUF Q8_0 dequant path need** — do we run the *activations* in fp16 and
   the Q8_0 blocks against fp16, or emulate bf16? (The model config says bf16; gfx906 has no bf16.)
8. **Does `reshape_and_cache_flash` (`csrc/cache_kernels.cu`) have a gfx906-clean path** for head_dim
   256 (QSA K/V) and 128 (indexer)? It is one of the `__gfx90a__`-guarded files.
9. **How much of the 191 GB actually has to be resident** for TP8: expert weights dominate; measure
   per-layer bytes from the GGUF metadata before choosing TP/PP.
10. **Does the prior-art `mmq` kernel handle the shapes we need** (`K = 2560, N = 512*640` for experts;
    `K=2560,N=248320` for lm_head) — its tile is 32×64 with `K % 256 == 0` and it was only validated
    for the old fork's models.

---

# C (prior art detail). `PowerfulGhost/vllm-mi50` and its successor `vllm-gfx906`

Both cloned blobless into `scratch/` (`vllm-mi50`, `vllm-gfx906`); neither disturbs `vllm/`.

## C.1 `vllm-mi50` (base vLLM v0.9.0)

Branches `large-tile-small-segment`, `scalable-size-kernel`, `temp`; the work is **all ancestors of
`main`**, so `git log main..<branch>` is empty — diff `e1fd1f12` (= tag v0.9.0) `..main` instead.

| Commit | What it does |
|---|---|
| `dd1a0123` | first `ggml_mul_mat_a8_q8_0_mi50`: `csrc/quantization/gguf/{gguf_kernel.cu,mmq_mi50.cuh,quantize_q8_0_mi50.cuh}`, `ops.h`, `torch_bindings.cpp`, `_custom_ops.py`, `envs.VLLM_USE_MI50_OPTIM_GGUF_MUL_MAT_KERNEL`, `gguf.py` dispatch. Also `-DHIP_ENABLE_WARP_SYNC_BUILTINS` for ROCm<6.3 |
| `ab3060bd` | bugfix in `quantize_q8_0_mi50.cuh` |
| `7f2b4b15` | "make tile larger and segment smaller" (32×32 first) |
| `7bef9aab` | tile 32×32, "not fully tested" |
| `27fdf886` | **tile 32×64** (the winner) |
| `a0e13913` | split the kernel into `gguf_kernel_mi50.cu`, add `debug_utils.cuh`, big re-tile |
| `9469d996` | strip 130 lines of dead code from `mmq_mi50.cuh` |
| `82a34ad2` | "scalable size kernel": `mmq_mi50_best_size_lookup.h` (262 lines) — a table of pre-tuned (M,N,K)→config |
| `c42e0dd3` | README: **archived, superseded by `vllm-gfx906`** |

**Relevance:** the *kernel* is directly reusable (same wave64, same LDS budget, same
`HIP_ENABLE_WARP_SYNC_BUILTINS` fix); the *integration* is not (v0.9.0 had `gguf.py` +
`csrc/quantization/ggml/`, and our commit has neither). Cherry-pick conceptually: kernel source +
the 4 build/binding edits + the `_fuse_mul_mat` dispatch shape. Do **not** cherry-pick the v0.9.0
`gguf.py` wholesale — `LinearMethodBase`/`FusedMoEMethodBase` signatures have changed
(`create_weights`, `apply`, `get_fused_moe_quant_config`).

## C.2 `vllm-gfx906` (base vLLM **v0.17.1**, much closer to us)

97 commits matching `gfx906|mi50`. The platform-level ones are exactly the patches in §E and were
written against a vLLM only ~2 releases older than `fbf80a62`:

| Commit | File | Content |
|---|---|---|
| `2d999ab2c` | `vllm/platforms/rocm.py` | `if target_gfx == "gfx9006": return "gfx906"` (amdsmi bug) |
| `0ac4c0e7c` | `vllm/platforms/rocm.py` | hardcode `_GCN_ARCH = "gfx906"` (removes the amdsmi call entirely) |
| `66d716150` | `vllm/model_executor/layers/utils.py` | `and not on_gfx906()` on the wvSplitK branch |
| `0b3501124` | same | enable skinny GEMM on gfx906: `on_gfx9() or on_gfx906()` |
| `37eea1b7d` | attention | "enable upstream fa on gfx906" |
| `f25298d79`, `c281484a3`, `974d44e9a` | `triton_*attention*.py`, `compilation_config` | gfx906 Triton attention tile sizing / "reduce unified attention tiling overhead" / autotune-once |
| `97365a54b` | WNA16 | "Fix WNA16 fallback block config" |
| `22fd5fc9c` | — | **"disable bfloat16"** (confirms the bf16 problem is real, not theoretical) |
| `3cd0d53fe` | `_aiter_ops`/imports | "fix import aiter error" |
| `24617e545` | `layers/utils.py` | "enable skinny unquantized GEMV kernel, add triton unquantized GEMM kernel" |
| `0fd66ca44`, `40781a747` | `requirements/rocm-build.txt`, README | triton 3.3.0 → 3.4.0 pinning (we are on 3.9.0) |
| `11209abed`, `9f5df5b47`, `9817f8022`, `6bfbfd67a` | compilation defaults | faster startup: CompilationLevel/CUDAGraphMode, cuda_graph_sizes 64/128 |
| `5c9886d4b`, `3fa782ea0`, `107794db9` | device-name mapping | "mark devices with names containing Vega_20 as gfx906", map different gfx906 device names to one |
| `c74d50435`, `cecefe423` | `csrc/quantization/ggml/*` | GGUF GEMV: VDR increase, mul_mat_vec block size 128 |
| `cea98a743` | `gguf.py` | "fix GGUF poor batch performance" |
| branch `mi50-gguf-q8_0-matmul` @ `b23ad29c1` | — | **`[MI50] custom mmq kernel when batch > 4 and Q8_0`, gated by `VLLM_USE_MI50_CUSTOM_GGUF_MUL_MAT_KERNEL=1`** — the newest Q8_0 kernel, on v0.9.x |

**Verdict:** these are all still relevant and mostly *port by inspection* rather than by `git
cherry-pick` (v0.17.1 → fbf80a62 drift in `rocm.py` is small for patches 1-5; the attention/compilation
ones need re-reading). The two single highest-value items are the amdsmi `gfx9006` patch and the
`use_rocm_custom_paged_attention` disable — without them nothing starts at all.

# 07 — gfx906 quantized GEMM/GEMV: what exists for Q8_0 / int8 blockwise

Scope: (a) does anybody already run **Q8_0 GGUF weights** in vLLM on gfx906, (b) is Triton
`tl.dot` usable on gfx906 for fp16 GEMM and how fast is it really, (c) what HIP Q8_0
dequant-matmul implementations exist that are *not* llama.cpp, (d) MI50 peak and achieved
TFLOPS/TOPS.

Sources: `scratch/aic/tb/vllm-gfx906-mobydick-main` (ai-infos, base v0.30.0),
`scratch/aic/tb/vllm-0.30.0` (upstream tag), `ttdxq/gfx906-vllm@gfx906/main` (fetched raw),
`0c33/mi50-vllm-lab`, `mxxm-t/mx-llama.cpp` (via the ai-infos dequant doc), plus our own
`vllm/` master clone. **[F]** = read from file/URL, **[I]** = inference.

---

## 0. Bottom line

| question | answer |
|---|---|
| Does `ai-infos/vllm-gfx906-mobydick` have GGUF / Q8_0 **weights**? | **No.** Zero GGUF model-loader code; only upstream's `tests/plugins_tests/gguf/` plugin tests remain. Its own dead-end log records the third-party `vllm-gguf-plugin` route as **NO-GO on this stack**, 0 of 1022 tensors mappable, kernels CUDA-only **[F]** `docs/gfx906/DEAD-ENDS.md` (WHT-1 A1) |
| Does it have Q8_0 **KV cache**? | **Yes**, and it is production-default: `fattn-q8.cuh` (1 273 lines) + `fattn-q8-paged.cuh` (768) + `q8_0_quantize.cuh` (114), Q8_0 block-32, `v_dot4_i32_i8` QK loop |
| Does anyone have Q8_0 **weights** on gfx906 in vLLM? | **Yes — `ttdxq/gfx906-vllm`.** Full `csrc/quantization/gguf/*` (mmq/mmvq/vecdotq/moe, ~600 KB), `gguf.py` (126 KB) with **gfx906-tuned MMVQ batch ceilings**, and `unsloth/Qwen3.8-Flash-Next-GGUF` on its tested list |
| Is Triton `tl.dot` usable for fp16 GEMM on gfx906? | **Yes but mediocre.** Emits `v_dot2_f32_f16` at *full packed rate* (32 instr per 16×16×16) — but measured end-to-end it reaches only **0.59–0.68× hipBLAS fp16** and **57 % of the fp16 record** at best. int8 `tl.dot` reaches **19 %** of the dot4 record |
| Any non-llama.cpp blockwise Q8_0 GEMM? | Effectively **no**. Everything is either llama.cpp-derived (ttdxq's MMQ/MMVQ; the ai-infos FA which shims `fattn-q8.cuh` out of llama.cpp) or per-*channel* int8 (ai-infos W8A16). The one genuinely different *design* is `mxxm-t/mx-llama.cpp` PR #4's two-plane layout |
| MI50 peaks | fp32 11.6 TFLOPS, fp16 **26.4** TFLOPS, int8 **51.8** TOPS (measured, matches AMD's 26.5/53.3); int4 dot8 99 TOPS |

---

## 1. `ai-infos/vllm-gfx906-mobydick`: Q8_0 **KV**, no Q8_0 **weights**

### 1.1 The absence (evidence)

```
$ grep -ril 'gguf' --include='*.py' --include='*.cu' --include='*.cuh' --include='*.cpp' \
    --include='*.h' --include='*.txt' --include='*.toml' .
vllm/model_executor/models/exaone_moe.py          # upstream comment
vllm/model_executor/models/qwen2_moe.py           # upstream comment
vllm/lora/layers/utils.py                         # upstream comment
tests/plugins_tests/gguf/test_gguf_plugin_generate.py    # upstream plugin test
tests/plugins_tests/gguf/test_gguf_plugin_multimodal.py  # upstream plugin test
tests/test_config.py, tools/pre_commit/mypy.py, setup.py # upstream
```
**[F]** no `vllm/model_executor/layers/quantization/gguf.py`, no
`vllm/model_executor/model_loader/gguf_loader.py`, no `csrc/quantization/gguf/`. Confirmed by
directory listing, not just grep.

### 1.2 Why the plugin route failed (they tried it, 2026-09-28)

Their WHT-1 arm A1 row is the most useful negative result in the corpus **[F]**
`docs/gfx906/DEAD-ENDS.md`:

> `vllm-gguf-plugin` 0.0.5 + PyPI `gguf` 0.19.0, real 37.8 GB `qwen4exp` Q8_0 file:
> **0 of 1022 tensors mappable**.
> 1. `GGUFConfigParser.parse` requires `model_type` ∈ transformers'
>    `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES` → `RuntimeError` for `qwen4_exp_text`
>    (the plugin's own check bypasses vLLM's registry).
> 2. **No GGUF→HF name map exists for `qwen4exp`** — llama.cpp's gguf-py carries the arch
>    constant but `get_tensor_name_map(arch, 40)` resolves **0 of 1022**; PyPI `gguf` 0.19.0 does
>    not know the arch at all. Hyper-connections (`hc_*` ↔ `*_hyper_connection.*`), PLE
>    (`per_layer_token_embd`/`ple_*` ↔ `ngram_embedding.shard_*`/`ple_embedding.*`), GDN
>    (`ssm_a` ↔ `linear_attn.A_log`, **including undoing llama.cpp's load-time transforms**), the
>    QSA indexer, and MoE + shared experts would all have to be authored.
> 3. The adapter keys arch off `model_type` → `Unknown gguf model_type`.
> 4. The prebuilt `_C_gguf.abi3.so` links `libcudart.so.13` / `libtorch_cuda.so` / `libc10_cuda.so`
>    — **no ROCm dequant/GEMV path**.
> 5. `gguf-py` must come from a llama.cpp checkout, not PyPI.
> Side finding: **llama.cpp's C++ *does* know `LLM_ARCH_QWEN4EXP`** — the C++ reference arm stays
> available; only vLLM's GGUF path is closed. Reopen gate: upstream ships a ROCm dequant path
> **and** a `qwen4exp` mapping is authored.

**[I] This is the single most valuable paragraph in the ecosystem for us**: it is the exact
failure list we would have hit, and item 2 (the name map) is now solved by `ttdxq`
(`gguf_adapters/qwen4_exp.py`). Item 5 also tells us our Q8_0 → HF conversion can be cross-checked
against llama.cpp's `LLM_ARCH_QWEN4EXP` tensor naming, which our own fork
(`qwen38-flash-next/llama.cpp@gfx906-opt`) already loads.

### 1.3 What it *does* have: Q8_0 paged KV, in production

| file | lines | role |
|---|---|---|
| `csrc/gfx906_fa/kernel/q8_0_quantize.cuh` | 114 | block-32 Q8_0 quantize helper (the numerics contract) |
| `csrc/gfx906_fa/kernel/fattn-q8.cuh` | 1 273 | llama.cpp-derived Q8 FA kernel (contiguous) |
| `csrc/gfx906_fa/kernel/fattn-q8-paged.cuh` | 768 | paged-KV variant — **this is the vLLM-v1-compatible one** |
| `csrc/gfx906_fa/kernel/ggml_shim.cuh` | 243 | lets llama.cpp's kernel compile inside a torch extension without ggml |
| `csrc/gfx906_fa/gfx906_fa_gather.cu` | 903 | fused paged gather **+** quantize (bit-equal to quantize∘gather) |
| `csrc/gfx906_fa/gfx906_fa_quant.cu` | 215 | standalone quantize |

Numerics contract, quoted **[F]** `q8_0_quantize.cuh:10-13`:

> block of 32 fp16 values → 34 bytes (fp16 scale + 32 int8). amax via `shfl_xor` tree (fixed offset
> order 16,8,4,2,1), `d = amax/127`, `id = d>0 ? 1/d : 0`, `qi = clamp(rintf(v*id), -128, 127)`.
> Bit-exact with the original `quantize_q8_0_dense_kernel` — the fused kernel reuses this helper
> unchanged, so gather+quantize is bit-equal to quantize(gather(x)).

One half-warp (32 lanes) per block; a 64-lane wavefront runs two blocks independently
**[F]** `:36-40`. The QK dot uses `v_dot4_i32_i8` at measured full rate, and — importantly —
**there is no faster i8×i8 instruction to migrate to** **[F]** `docs/gfx906/dequant-instructions.md:104-115`:
`v_dot4c_i32_i8` is rejected by the assembler as "instruction not supported on this GPU (gfx906)",
`v_dot8_i32_i8`/`v_dot8c_i32_i8` as "invalid instruction" (they pass ISel, the *assembler* rejects
them — `-S` output is not an availability answer).

### 1.4 Related int8 work in the same fork (dense path, not KV)

`csrc/rocm/dense_gemv_gfx906.cu:593-1250` — **W8A16**: signed int8 weights, **per-output-channel**
fp16 scale `s[N]`, in-register `dequant_i8_to_h2(uint4)` → 8× `half2`, fp16 math, M=1 and M≤4
kernels + fp16-atomic K-split epilogue. Measured **400–790 GB/s**. Two transferable facts
**[F]** `:604-618`:

* *"P2 measured per-128-group scales cost 28 % more than per-channel"* — i.e. blockwise scaling has
  a **real, quantified** cost on this chip (28 %), which for Q8_0 we pay unconditionally.
* Triton int8 GEMV reached only 170–600 GB/s where their HIP kernel sits at 400–790
  ("NH-2 NO-GO", `docs/gfx906/DEVLOG-nemotron-h.md`) — a HIP-vs-Triton gap of roughly 1.3–2× on
  the same shapes, consistent with the GEMM numbers below.

---

## 2. `ttdxq/gfx906-vllm`: the Q8_0 **weight** path that exists

### 2.1 Kernel inventory (all **[F]** from the GitHub trees/contents API, sizes in bytes)

| file | size | role |
|---|---|---|
| `csrc/quantization/gguf/gguf_kernel.cu` | 167 927 | bindings + launchers (torch::Tensor ↔ ggml blocks) |
| `csrc/quantization/gguf/mmvq.cuh` | 132 305 | **mat-vec (decode)**; + `mmvq_prepared.cuh`, `mmvq_schedule.cuh` |
| `csrc/quantization/gguf/vecdotq.cuh` | 128 190 | per-format dot products; the Q8_0 dot is `__dp4a`/`v_dot4_i32_i8` |
| `csrc/quantization/gguf/mmq.cuh` | 49 834 | **mat-mat (prefill)** |
| `csrc/quantization/gguf/moe.cuh` | 42 985 | MoE routing + expert loop; + `moe_common.cuh`, `moe_vec.cuh`, `moe_prefill{,_32,_64}.cuh` |
| `csrc/quantization/gguf/dequantize.cuh` | — | fallback dequant-to-fp16 |
| `csrc/quantization/gguf/ggml-common.h` | — | block layouts: `#define QK_K 256`, `#define QK8_0 32`, `#define QI8_0 (QK8_0/(4*QR8_0))`, `struct { half d; int8_t qs[QK8_0]; } block_q8_0` |

That is vLLM's **pre-deletion** GGUF kernel set (the one our master no longer has) re-vendored and
gfx906-adapted. `block_q8_0` is the canonical 34-byte llama.cpp layout — same as the ai-infos KV
quantizer, so the two are byte-compatible.

### 2.2 Loader and gfx906-specific scheduling (the part nobody else has)

```
vllm/model_executor/layers/quantization/gguf.py                      126 KB
vllm/model_executor/layers/quantization/gguf_moe_expert_cache.py      37 KB
vllm/model_executor/layers/quantization/gguf_moe_staging.py           12.5 KB
vllm/model_executor/model_loader/gguf_loader.py                       13 KB
vllm/model_executor/model_loader/gguf_adapters/{base,generic,qwen3_5,qwen4_exp,gemma4}.py
     qwen4_exp.py = 28.5 KB   ← the GGUF→HF name map for OUR architecture
vllm/transformers_utils/gguf_utils.py                                 58 KB
```

gfx906-specific knobs inside `gguf.py` **[F]** (raw file, line numbers as fetched):

| env var | default | meaning |
|---|---|---|
| `VLLM_GGUF_Q8_0_FAST_MMVQ` | **0** | alternate Q8_0 MMVQ kernel — *off by default*, i.e. there is a known-faster Q8_0 variant that is not yet trusted/defaulted. **This is the first flag to benchmark.** |
| `VLLM_GGUF_GFX906_SMALL_BATCH_MMVQ` | **1** | gfx906-only, `on_gfx906()`-gated |
| `VLLM_GGUF_GFX906_MMVQ_MAX_BATCH` | **8** | above this M, fall back from MMVQ to MMQ |
| `VLLM_GGUF_GFX906_Q4_MMVQ_MAX_BATCH` / `_Q6_` | 16 / 16 | per-format ceilings |
| `VLLM_GGUF_REPACK_IQ4_XS_TO_Q8_0` | **0** | repack IQ4_XS → Q8_0 layout: "doubles iq4_xs weight bytes (×2.09 VRAM) and its q8_0 decode … on gfx906 **below the native iq4_xs paths (~440–600 GB/s)**" |

Two things to take from that comment block **[I]**:
1. **440–600 GB/s is the achievable decode-GEMV bandwidth** on this box for GGUF MMVQ — against
   MI50's ~800 GB/s HBM peak that is 55–75 % of peak, which is the realistic ceiling for a
   block-quantized M=1 GEMV.
2. Q8_0 is *not* always the right storage: for a 191 GB model, IQ4_XS + native path beat a
   Q8_0 repack on both bytes *and* bandwidth on gfx906. Our Q8_0 choice is driven by quality, and
   we should not expect it to win on speed.

### 2.3 Evidence it actually runs our model

README_EN "Tested and confirmed working" **[F]**:
`unsloth/Qwen3.8-Flash-Next-GGUF` (UD-IQ4_XS), `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GGUF` (IQ2_XS),
`unsloth/Qwen4-35B-A3B-GGUF`, `unsloth/Qwen3.8-27B-GGUF`, `unsloth/Qwen3.6-35B-A3B-GGUF`,
`unsloth/Qwen3.5-27B-GGUF`, `Qwen/Qwen3.5-{0.8,2,4,9}B` (F16). Their Nov-2026 note says the
`qwen4exp` GGUF work covers "Hyper-Connections, gated DeltaNet, QSA; sharded checkpoints and
**quantized PLE**" plus "grouped-quantized MoE kernels (**IQ2_XS / IQ3_XXS / IQ3_S / IQ4_XS /
Q2_0 / Q5_0**)". Q8_0 appears as a *kernel* (Q8_0 MMVQ, and as the repack target) but **not** in the
tested-model list — **[I]** so Q8_0 is the least-exercised format in their tree. We would be the
first to run `Q8_0` through it, which is a risk to plan for, and also the reason the Q8_0 numerics
(test vs a llama.cpp reference on the same GGUF) must be our first gate.

---

## 3. Is Triton `tl.dot` usable on gfx906 for fp16 GEMM?

### 3.1 What it lowers to (ISA-level, measured by dumping `kernel.asm['amdgcn']`) **[F]**

`docs/gfx906/RECON-qwen38-flash-qsa.md` §4, stock Triton v3.8.0 `GCN5_1`, 16×16×16 dot:

| operand dtype | lowering | instruction count |
|---|---|---|
| fp16 × fp16 → fp32 | `v_dot2_f32_f16` | **32** |
| bf16 × bf16 → fp32 | **scalar `v_fmac_f32` upcast — no bf16 instruction exists** | 60 `v_fmac_f32` + 4 `v_fma_f32` |
| int8 × int8 → int32 | `v_dot4_i32_i8` (+ `v_perm_b32` packing) | **16** |

No `v_mfma` anywhere (`getMfmaVersion` = 0). Corroborated by the fork's own compile probe:
generated ISA contains `v_dot4_i32_i8`, `v_pk_fma_f16`, wavefront 64, **without MFMA/WMMA**
**[F]** `docs/gfx906/UPGRADE-0.30.0.x.md` §"Hardware and numerical review".

### 3.2 So is the fp16 dot "full rate"? Yes at the instruction level.

`docs/gfx906/dequant-instructions.md` re-verified against the *built production kernel* by
`clang-offload-bundler -unbundle` + `llvm-objdump -d` **[F]**: `flash_attn_tile_q8<128,128,16,2>`
P·V accumulate is **1024× `v_pk_fma_f16`** (1 instruction per 2 MACs) and `v_dot2_f32_f16` is
*also* 1 instruction per 2 MACs. Conclusion recorded there: a `v_dot2_f32_f16` rewrite of P·V
**buys zero instructions** — it is a precision-only change. Do not repeat that experiment.

### 3.3 …but end-to-end GEMM performance is compiler-bound, not ISA-bound

Measured on production prefill shapes (`4096/1024/256 × 34816/14336/5120 × 5120/17408`),
`benchmarks/kernels/gfx906/int8_triton_dot_probe.py` **[F]** `DEAD-ENDS.md` A8W8 row:

| arm | result |
|---|---|
| Triton int8 A8W8 vs same-codegen Triton fp16 | 1.10–1.18× |
| Triton int8 A8W8 vs hipBLAS fp16 | **0.59–0.68×** |
| Triton int8 achieved | **19 %** of the 25 877 GMAC/s dot4 record |
| hipBLAS fp16 achieved | **57 %** of its record (7.57 TFLOPS at `[4096,34816,5120]`) |
| activation quant cost | 0.13 ms = 0.14 % of the GEMM (never the bottleneck) |
| `dot4` verified emitted & exact | 2048 `v_dot4_i32_i8` vs 4096 `v_dot2_f32_f16` for the same work, maxdiff 0 vs fp64 |

Their verdict: *"the compiler gap (1.5–1.7×) exceeds dot4's 1.96× ISA edge"*.

### 3.4 Practical reading for us **[I]**

* For **fp16 `tl.dot`**: expect ~50–60 % of 26.4 TFLOPS ≈ **13–15 TFLOPS** at large shapes if you
  match hipBLAS, and ~half that from naive Triton. Triton is fine for *fused* ops (attention,
  MoE routing) and bad as a GEMM replacement.
* For a **Q8_0 GEMV/GEMM**, Triton is the wrong tool on this chip: the 1.3–2× HIP-vs-Triton gap on
  identical int8 shapes (both the GEMM probe and the GEMV probe) is larger than any algorithmic
  advantage we could get. Write HIP (`v_dot4_i32_i8`) or lift the existing HIP.
* The **one** legitimately faster dot on this chip is `v_dot8_i32_i4` (49 600 GMAC/s = 1.92× dot4,
  at half the operand bytes) but it needs **int4 on both operands** — a Q4 format change, not an
  instruction swap. Recorded as their open item T5, break-even "1.3× needs 14 % of the dot8 record,
  2× needs 22 %".

---

## 4. Existing HIP kernels for Q8_0 dequant-matmul that are *not* llama.cpp

Ranked by how much is genuinely non-llama.cpp.

### 4.1 `ttdxq/gfx906-vllm` MMQ/MMVQ — llama.cpp kernels, **vLLM integration + gfx906 tuning is new**

The kernels are llama.cpp's (`vecdotq`/`mmq`/`mmvq` lineage → vLLM upstream → deleted → re-vendored),
so the *arithmetic* is not novel. What is new and worth taking:
* the torch-side ABI (`gguf_kernel.cu`), including `mmvq_prepared`/`mmvq_schedule` (a *prepared*
  weight form — i.e. they already do a load-time repack, same idea as `mxxm-t`'s two-plane layout);
* **gfx906 batch ceilings** (MMVQ up to M=8, Q4/Q6 up to 16, then MMQ) — a measured crossover, which
  is exactly the tuning we would otherwise have to sweep;
* `benchmark_gguf_mmvq.py` + `test_gguf_fixed_cols_gfx906.py` — a ready-made bench and numeric gate;
* a `Q8_0_FAST_MMVQ` variant kept behind a default-off flag.

### 4.2 `mxxm-t/mx-llama.cpp` PR #4 "q8 repack" — llama.cpp, but the **layout study** is the value

Still llama.cpp, but it answers the question "does a smarter Q8_0 layout pay on gfx906?" with
measurements **[F]** `docs/gfx906/dequant-instructions.md:68-80`:
two-plane layout (contiguous int8 quants plane + separate f16 scale plane per 32-value sub-block),
dp4a-based weight kernels, **PPL bit-identical to native MMQ/MMVQ on 3 models**:

| regime | our analog | layout-change delta |
|---|---|---|
| single-token mat-vec (weight streaming, byte-bound) | B=1 decode GEMV | **neutral (−1.1 … +6.4 %)** |
| multi-token GEMM (LDS-staged, double-buffered, issue-bound) | prefill / spec-decode Sq>1 | **+21 … +51 %** |

Their one single-token win (+6.4 % dense) was a **fused GLU/bias epilogue** (dual accumulator, one
quantized read feeding two weight streams) — an epilogue effect, not a layout effect. Portable
mechanics: scales read as a separate `uint16` plane with masking (`*dp & rmask`), k-major scale
staging in LDS (`sWdh`) for the GEMM path.

**The transferable rule [F]:** *"Layout work does not pay on byte-bound single-token streaming
paths… Price layout changes for the multi-token/issue-bound side of the stack."* For us that means:
Q8_0 decode stays interleaved 34-byte blocks (no repack), and any repack budget goes to prefill /
spec-decode.

### 4.3 `ai-infos` W8A16 — per-channel, not blockwise, but the best *structural* template

`csrc/rocm/dense_gemv_gfx906.cu:593-1250` (see §1.4). Reasons it is the right skeleton to copy:
it already solves everything except the block scale — signed-int8 pre-shift at load
(`i8_byte()`), 16-byte/thread weight slices as `uint4`, `dequant_i8_to_h2` into 8 `half2`,
KCHUNK/RPT geometry per shape, fp16-atomic K-split for long-K, and a per-output-row scale
epilogue kernel. A Q8_0 port changes: scale index `n` → `(n, k/32)`, weights
`uint4` (16 int8) → `block_q8_0` (34 B), and — for M>1 — accumulate in int32 and dequantize the
*result* (see §5).

### 4.4 Not GEMM (listed so nobody re-derives them)

* `0c33/mi50-vllm-lab` `kernels/{fa_pth,pth_dec}` — attention over vLLM's int8 **per-token-head**
  KV cache; `fa_pth` = fork FA taught to read int8 KV in place (4.45 TFLOPS, 3.5× the Triton
  kernel's 1.1–1.3); `pth_dec` = split-K decode kernel computing 24 MTP rows from one K/V read
  (3.2–4.5×), graph-safe.
* `dc740/gfx906` — dense (non-paged) tiled FA, `v_dot2_f32_f16` QK + `v_pk_fma_f16` PV,
  head_dim ≤64/128/512, ~1.6× Math-SDPA at S≥4K; D=128 10.63 ms vs 14.44 ms with its
  interleaved lane→dim map off (i.e. LDS bank conflicts worth 1.36×).
* ai-infos `csrc/gfx906_fa/` Q8 paged-KV (see §1.3).
* ai-infos `moe_q_gemm_gfx906.cu` — W4A16 grouped GEMM (int4 weights, fp16 act).

---

## 5. What the ISA evidence says we should build (design decision, **[I]** but heavily constrained)

1. **Never dequantize to fp16 and then dot.** `i8→half2 expand + 2×fdot2 = 1 002 GMAC/s = 0.17×`
   of the fp32-FMA baseline, 25× slower than raw dot4 **[F]** `dequant-instructions.md:31-32`.
   A Q8_0 kernel must feed `v_dot4_i32_i8` directly (16 instr per 16×16×16, vs 32 for fp16) and
   apply `d` (the block scale) **after** the integer dot.
2. **Except at M=1**, where the whole thing is byte-bound: the GEMV is a weight-streaming problem and
   the dot instruction choice is irrelevant. ai-infos measured their long-K GEMV at **100 % of the
   HBM floor** (227.6 µs for K=17408) and `mxxm-t` measured layout changes as neutral there. So:
   M=1 → optimise bytes-read and launch count; M>1 → optimise the int32 accumulator path.
3. **Block scale arithmetic is the tax.** Per-channel → per-128-group cost 28 % in the W8A16
   measurement **[F]**; Q8_0's per-32 blocks will cost more. The mitigation used by both gfx906
   forks is the same: **read the scales as a separate fp16/uint16 plane and stage them k-major in
   LDS** (`sWdh`), not as part of the weight record.
4. **Prefill M>1 is where the +21…+51 % layout money is** (§4.2), and where `v_dot8_i32_i4`
   (1.92× dot4) becomes thinkable if we were ever willing to store int4 on both operands.
5. **Budget the ALU correctly:** fp32 softmax/dequant ALU around the dot is *not* the bottleneck at
   these ratios — the QK dequant in the FA kernel is "scale mult + cvt + fp32 FMA per 4-lane result"
   and there is "no instruction upgrade available" for it **[F]** `dequant-instructions.md:141-146`.

---

## 6. MI50 numbers, for the record

| metric | measured (this ecosystem) | AMD spec |
|---|---|---|
| fp32 FMA | 5 824 GMAC/s = **11.6 TFLOPS** | 13.3 |
| packed fp16 FMA | 13 210 GMAC/s = **26.4 TFLOPS** | 26.5 |
| `v_dot4_i32_i8` | **25 877 GMAC/s = 51.8 TOPS** | 53.3 |
| `v_dot8_i32_i4` | **49 600 GMAC/s = 99 TOPS** | — |
| achieved fp16 GEMM (hipBLAS, 4096×34816×5120) | **7.57 TFLOPS** (57 % of record) | — |
| achieved fp16 GEMM (Triton, same) | ~4.3–4.5 TFLOPS **[I]** from the 0.59–0.68× ratio | — |
| achieved int8 GEMM (Triton A8W8, same) | ~19 % of dot4 record ≈ 9.8 TOPS | — |
| achieved W4A16 prefill (ai-infos custom) | **5.46 TFLOPS = 0.93× the fp32-FMA record** | — |
| achieved GGUF MMVQ decode bandwidth | **440–600 GB/s** (native IQ4_XS paths) | ~800 GB/s HBM |
| achieved W8A16 GEMV bandwidth (ai-infos HIP) | 400–790 GB/s | ~800 GB/s |
| achieved attention over int8 KV (Triton, before/after `0c33` rewrite) | 1.1–1.3 → **4.45 TFLOPS** | — |

Hardware facts that explain all of the above **[F]** `arkprojects.space/wiki/AMD_GFX906`:
MI50 = GCN5.1, `gfx906`, 60 CU, **wavefront 64**, 64 KiB LDS, 4 MiB L2, 256 KiB VGPR file,
16 KiB L1 vector cache, no MFMA/WMMA, no native bf16.

---

## 7. First five things to measure (cheapest → most informative)

1. `triton 3.9.0` from `download.pytorch.org/whl/rocm7.14` → does a fp16 `tl.dot` kernel emit
   `v_dot2_f32_f16` and not scalar FMAs? (5 min; decides whether we need the 8-line triton patch.)
2. Q8_0 `block_q8_0` round-trip vs the arithmetic in `q8_0_quantize.cuh:36-60` on one tensor
   (30 min; locks our quantizer to llama.cpp bit-exactness before any kernel work).
3. Decode GEMV bandwidth of the existing llama.cpp Q8_0 MMVQ on one MI50 at M=1, K=5120/17408
   (1 h; gives the real ceiling number our own kernel must beat).
4. Same at M=8/16/64 to find the MMVQ→MMQ crossover on *our* card, and compare with `ttdxq`'s
   defaults (8 / 16 / 16).
5. `VLLM_GGUF_Q8_0_FAST_MMVQ=0` vs `=1` A/B on the same weights (once the loader is ported) —
   free information that fork already encoded.

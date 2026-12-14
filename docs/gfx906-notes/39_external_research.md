# 39 — External research: published gfx906 / Q8_0 / MoE / graph / spec-decode work that applies here

Owner: `research-web` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Scope: **read-only external research.** No GPU, no code change, no boot. Every claim below carries a
URL; anything I could not source is marked **[unsourced]** and is only in §8 (open questions).
Target state being served: `notes/29_e2e_matrix.md` §A / `notes/99_FINAL_REPORT.md` §15 —
TP8 × PP1, Qwen3.8-Flash-Next Q8_0 GGUF, 20.31 GiB/rank, zero offload,
`mode=none + FULL_DECODE_ONLY`, 45.6 tok/s single-stream, 100 tok/s at 4 streams,
prefill 1037/1668/1524 t/s @512/4096/128k.

---

## 0. TL;DR — the five things that matter

1. **There is a public fork that runs *our exact model* (177B Qwen3.8-Flash-Next / `qwen4exp`) on
   4× MI50 and publishes decode numbers: 49.2 tok/s `tg64` without speculation, ~62 tok/s with MTP
   at 1 user, 98 at 6 users** — `sixvolts/llamacpp-gfx906-furnace`
   <https://github.com/sixvolts/llamacpp-gfx906-furnace>. Our 45.6 tok/s is **7 % below their
   no-spec number**, i.e. we are at parity with a heavily hand-tuned fork, and **no public source
   claims >50 tok/s for a 177–180B model on MI50s without speculative decoding**. The 74 / 85 / 168
   tok/s headlines circulating are **27B** models (see §7.1). Our number is not the anomaly; the
   anomaly is that we *rejected* MTP.
2. **MTP is not a loss on this model on this hardware — our −26 % is an implementation artifact.**
   Same-model evidence: furnace reports "MTP single-user decode gain ranges from **+17 % to +40 %**"
   (draft length 2) <https://github.com/sixvolts/llamacpp-gfx906-furnace>; and on a hybrid
   Qwen3.8-27B on ROCm, vLLM **silently downgraded `cudagraph_mode` to PIECEWISE whenever dynamic
   spec decode was on**, costing **60 % of decode** (168.2 vs 105.6 tok/s once forced back to
   `FULL_DECODE_ONLY`) <https://github.com/davetha/mi210-llm-stack/blob/main/docs/61-dflash2-and-the-silent-cudagraph-downgrade.md>.
   That is mechanically the same failure we recorded as "the verify step falls outside the captured
   graph" (`notes/21_optimization_log.md` 13:20, `notes/29_e2e_matrix.md` §5). **Re-test condition:
   `Capturing CUDA graphs (FULL)` in the log, not PIECEWISE.**
3. **HIP graphs do not make small kernels free — they still cost ~2.75 µs per *node*.** Published
   microbenchmark: 3.11 µs/kernel eager vs **2.75 µs/kernel in a hipGraph** on gfx1100, ROCm 7.2.4;
   and the same issue cross-references **2.6–2.7 µs/node on MI350X**
   <https://github.com/ROCm/rocm-systems/issues/15922>. Consequence: our remaining ~15 ms of
   non-collective time has a *hard node-count floor* that only **fusion** reduces ("the only
   mitigation I found is fusing kernels in the application", same issue). This converts "suspected
   kernel-count/launch overhead" into a measurable constant — see R6.
4. **Two cheap, config-only arms we have not run** (both exist in our tree, verified by grep):
   `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `cudagraph_mode=FULL_AND_PIECEWISE` to get **prefill and mixed
   steps captured** without torch.compile (our arch `Qwen4ExpForCausalLM` is already in the ROCm
   breakable default list, `gfx906-vllm/vllm/config/vllm.py:134`), worth **+3…9 % decode** externally
   on gfx942 <https://github.com/vllm-project/vllm/issues/68920>; and
   `--long-prefill-token-threshold` / `--long-prefill-token-threshold-adaptive` (exist, default 0)
   to stop one 4096-token prefill chunk from starving decoders — which is exactly our M4/M8 cell
   pathology (538 / 651 ms cell-mean TPOT, `notes/99_FINAL_REPORT.md` §15.3).
5. **Q8_0 prefill: a measured, gfx906-specific +23…36 % is sitting in an unmerged llama.cpp PR.**
   Rewriting `load_tiles_q8_0` to split VRAM→registers→LDS into two phases (instead of one fused
   loop) gave **MI50: pp512 +28.6 %, pp2048 +29.2 %, and on `qwen3moe 30B.A3B Q8_0` pp512 +36.2 %**,
   with `tg128` unchanged (+1.2 %) <https://github.com/ggml-org/llama.cpp/pull/21698>. Our one
   losing prefill cell is exactly @4096 (1668 vs llama.cpp 2190 = 0.76×). This is the highest-value
   *prefill* idea found.

---

## 1. MI50 / gfx906: what the community actually achieves

### Sources (all read directly)

| # | URL | what it says (one line) |
|---|---|---|
| S1 | <https://github.com/sixvolts/llamacpp-gfx906-furnace> | llama.cpp retune for gfx906 that explicitly serves **"a 177B sparse-attention MoE (Qwen3.8-Flash-Next / Swift 1.5, `qwen4exp`) across four MI50s"**: `tg64 49.2` no-spec (43.7 @32K), 1-user decode 62 with MTP, 6 users 98, `pp8192 1977`, MTP gain +17…+40 %. |
| S2 | <https://github.com/sixvolts/reinstinct/blob/main/gfx906-inference-engine-design.md> | gfx906 design reference: wave64-only, no MFMA, **64 KB LDS**, no BF16, 4 MB L2; states the key thesis — **"the MI50 at batch=1 is launch-bound, not bandwidth-bound"**, ~10 % effective HBM2 at batch 1, community ceiling "~56-57 tok/s on 30B-class MoE", 56-57 tok/s attributed to CPU→GPU dispatch (AQL packet submission). |
| S3 | <https://github.com/0c33/mi50-vllm-lab> + <https://blog.sbm-labs.com/en/posts/mi50-vllm-part-2/> | 2× MI50 vLLM lab: spec decode 10.2 → **73.7 tok/s** (27B, DFlash2 k=7) after fixing fp16 overflow (divide residual by 32 at load) and a sliding-window bug; MTP k=3 49.9 → **65.1** with custom graph-safe kernels; custom host-staged all-reduce **72 → 28 µs bit-identical**; Triton attn only 1.1–1.3 TFLOPS on gfx906 vs 4.45 TFLOPS for the fork's int8-dot FA kernel. |
| S4 | <https://github.com/alex4300/llama.cpp-gfx906-opt/blob/gfx906/README-gfx906.md> | gfx906 fork, Qwen3.8-27B Q4_0 one MI50 @225 W: decode 26.0 → **30.0**, MTP n=3 37.6 → **53.1**; wide 1–8-column GEMV (weights read+unpacked once, activations staged in LDS) is *why* spec decode used to fail on gfx906; **f16 KV is 7–10 % faster than q8_0 KV**; power cap 225 W vs 125 W = **+22 % decode / +25 % prefill**; tensor-parallel over PCIe **−9 %**. |
| S5 | <https://github.com/ggml-org/llama.cpp/issues/31765> | Upstream RFC for gfx906 decode kernels: 2× MI50 Qwen3.8-27B IQ3_S @8k = 29.9 tok/s vs 18.0 for the community build; ablation estimates ~21 % from i-quant/sub-4-bit MMVQ, ~4 % glue fusion, ~5 % **wave64 GDN decode kernel**. |
| S6 | <https://github.com/iacopPBK/llama.cpp-gfx906> | the earlier gfx906 llama.cpp fork whose kernel templates alex4300/furnace reuse (cited by both). |

### What transfers / what does not

* **gfx906 decode is launch/dispatch bound at batch 1** (S2, S5, and our own graph result 77.6 → 22.0 ms
  are three independent measurements of the same fact). Consequence: **anything that reduces the
  launch/node count is worth more than anything that reduces bytes** on this box — the opposite of
  the usual CDNA instinct.
* **Do not trust "tensor parallel is fine" intuition on PCIe.** S4 measured `-sm tensor` over PCIe 3.0
  at **−9 %** and concluded layer-split "adds capacity, not bandwidth". Our TP8 is *forced* by capacity
  (20.31 GiB/rank; TP4 would need ~40 GiB > 32), so this is a constraint, not a choice — but it means
  the 96 all-reduces (§4) are a tax we pay for memory, and AR latency is therefore a first-class target.
* **MI50 power cap is a real, free lever if the host allows it.** S4: 125 W → 225 W gave **+22 % decode
  and +25 % prefill** on one card; S3 ran both cards at 90 W because "the driver default is 190 W".
  We have never recorded our caps — **[unsourced for our box]**, see §8.1.
* **fp16 overflow is a named, gfx906-specific bug class** (S3 bug 1: bf16-trained drafter → residual
  stream > 65504 → inf/NaN by layer 2 → *exactly zero* acceptance). Any draft head we run in fp16 is
  exposed to this. `notes/29` recorded MTP acceptance 1.86–2.17 (healthy), so this is probably not our
  MTP failure mode — but it is the first thing to check if a future draft arm shows 0 acceptance.

---

## 2. Q8_0 quantised inference kernels on AMD

### Sources

| # | URL | what it says |
|---|---|---|
| Q1 | <https://github.com/ggml-org/llama.cpp/pull/21698> | **Two-phase tile load in `load_tiles_q8_0`** (VRAM→registers, then registers→LDS, instead of one fused loop). MI50 Q8_0: pp512 `991 → 1275` (+28.6 %), pp2048 +29.2 %, pp8192 +30.0 %; `qwen3moe 30B.A3B Q8_0` pp512 **+36.2 %**; `tg128` +1.2 % / −0.1 %. Zero effect on RX 6800 XT (+0.1 %). Author reports no VGPR/occupancy regression. |
| Q2 | <https://github.com/mxxm-t/mx-llama.cpp/blob/master/ggml/src/ggml-cuda/q8_repack/README.md> | The **two-plane Q8_0 repack we already ported**, documented in full: `qs_stride = ne0 (+16 when ne0 % 128 == 0)`, int8 plane + separate f16 scale plane, dp4a matvec with `LANES` splitting each 32-value block into 2×16 halves, GEMM tile `BM × (CW × TN_) × BK` with global→register prefetch→LDS (`sW_lo/sW_hi`, k-major scales, `sX_swizzle`), double-buffered K loop, full-vs-checked load paths, epilogue with `float4`. Also documents the **narrow multi-column matvec** (`mul_mat_vec_repacked_nc<ROWS,NWAVES,NCOLS,RPL>`, `2 ≤ ne11 ≤ MAX_TOKENS`) used for spec verify. |
| Q3 | <https://github.com/ggml-org/llama.cpp/pull/16291> | bpermute → **`ds_swizzle`/DPP swizzle ops** for gfx906 in the HIP backend, "+20 % inference speed on average"; quality-verified. |
| Q4 | <https://github.com/sixvolts/llamacpp-gfx906-furnace> | For *our* model: "**multi-column repacked Q8_0 matvecs**", "single-token fusions (quantize on the way out, grouped matvecs, hc mix tail) **extended to a few columns**", "MoE through the per-slot decode kernels". Also: on-disk superblock layout caps a GCN matvec at **~58 % of HBM bandwidth; repacked sustains ~89 %** — and the three-plane repack is what unlocks that. |

### Synthesis for our Q8_0 path

* The **two-plane repack is confirmed as the right layout** by two independent forks (Q2, Q4) and it is
  already landed here (`VLLM_GFX906_Q8_REPACK_MMQ=1`, +34–55 %). **What we have not done is Q1's
  split load pipeline.** Q2's GEMM description says "data flows global → registers (prefetch) → shared
  (…)" — i.e. the llama.cpp master MMQ already has the two-phase idea in *some* variants, and Q1's
  contribution is specifically applying it to the **Q8_0** `load_tiles` path on MI50, where it measured
  +28–36 %. **Action: read our ported `csrc/quantization/gguf/mmq.cuh` `load_tiles_q8_0` and check
  whether the VRAM→LDS move is one loop (then Q1 applies) or two (then it does not). This is a 10-minute
  read, no GPU.**
* **Wide/narrow multi-column matvec (n=2…8) is the shared prerequisite for spec decode on gfx906.**
  All three forks say the same thing: S4 "this is why speculative decoding barely helped on gfx906
  before: the generic kernel unpacked per column and re-read y from L2 per row block"; Q2 ships
  `mul_mat_vec_repacked_nc` for exactly `2 ≤ ne11 ≤ MAX_TOKENS`; Q4 ships "multi-column repacked Q8_0
  matvecs" for "speculative verify and for several decoding sequences". **This is the same defect as
  our unlanded "M=5..8 multivec fix" (`notes/99` §3, 1938 → 5407 µs at M=4→5, fix 2.30×)** — external
  work confirms the diagnosis *and* that the fix is a prerequisite, not a bonus.
* **gfx906 block/tile guidance that transfers:** 64 KB LDS forces small tiles and `num_stages=1`
  (S2, and our own Triton experience); wave64 only, so every tile must be a multiple of 64 lanes;
  DPP/`ds_swizzle` for reductions instead of LDS round-trips (Q3); keep scale plane **adjacent**
  because the narrow matvec holds several rows per lane and reads their scales together (Q2) —
  this is a layout constraint our repack must respect.
* **Dropped:** `v_dot8_i32_i4` (S4 lists it under "what did not work"); IQ-codebooks-in-LDS
  (S4, wrong results); `K_vram 512` (S4, wrong results); dequantise-to-fp16-then-fp16-dot, already
  dead per our own ISA measurement (`v_dot4` 51.8 TOPS vs expand+fdot2 1.0 TOPS, `notes/07` §0.4).

---

## 3. MoE prefill kernels

**Honest assessment: this is the thinnest external area, and the headline vLLM MoE work does not apply
to us because our MoE path is not `fused_moe`-Triton — it is the fork's GGUF Q8_0 MoE ladder.**

### Sources

| # | URL | what it says |
|---|---|---|
| M1 | <https://github.com/vllm-project/vllm/pull/55225> | Fine-grained MoE (E=128, top-8): `moe_align_block_size` costs **~20–27 µs fixed launch per dispatch**, ×2 dispatches ×30 layers = **1.2–1.6 ms per decode token**; default `BLOCK_SIZE_M=64` inflates padding to **98.4 % dummy rows at M=1**; PR adds (a) naive-assignment bypass when `M*topk*4 ≤ E`, (b) `BLOCK_SIZE_M ≤ 16` in that mode, (c) **adaptive tile by batch: M≤64→16, M≤256→32, M>256→64**, (d) fixes `tokens_per_expert` to include top-k. Up to **1.50× on small-batch MoE** (35–46 µs saved per dispatch). |
| M2 | <https://github.com/vllm-project/vllm/pull/72313> | "[Perf][MoE] Scale default Triton FusedMoE config with tokens per expert" — config should be a function of tokens/expert, not batch size. |
| M3 | <https://github.com/vllm-project/vllm/pull/34846> | "[Perf] Improve default triton fused moe configs". |
| M4 | <https://github.com/sixvolts/llamacpp-gfx906-furnace> | For our model: "**MoE through the per-slot decode kernels**" (decode) and a "**grouped 16-token-tile GEMM for prefill**" (single-GPU section) — i.e. the chosen gfx906 MoE prefill tile is **16 tokens per expert-group**, far below the 64 that M1 identifies as padding-wasteful. |
| M5 | <https://arxiv.org/abs/2603.10031> | "Architecture-Aware LLM Inference Optimization on AMD Instinct GPUs: A Comprehensive Benchmark and Deployment Study" — useful for method/roofline framing on Instinct; **no gfx906, no grouped-GEMM tile guidance** (CDNA2/3 only). Background only. |
| M6 | <https://aclanthology.org/2026.emnlp-industry.85.pdf> | CHUNDER: million-token Qwen3 serving on AMD ROCm — relevant only to the *serving* side (§6), not to our MoE tiles. |

### Where this lands for us

* **Applicability of M1's bypass: already present.** Our tree has `_prepare_expert_assignment` with
  `naive_block_assignment = (… and num_tokens * top_k_num * 4 <= global_num_experts …)` at
  `gfx906-vllm/vllm/model_executor/layers/fused_moe/fused_moe.py:1826-1859`. For us E=512, top-k=10 →
  bypass is active for **num_tokens ≤ 12**, i.e. all of decode. **Nothing to gain there.**
* **What *does* transfer is the padding arithmetic for prefill.** At 4096 tokens × 10 = 40 960
  assignments / 512 experts = **80 tokens/expert**. With `BLOCK_SIZE_M = 64` that is 2 tiles = **128
  slots for 80 rows → 37.5 % wasted GEMM rows**; at 32 it is 3 tiles = 96 slots (**20 %** waste); at 16
  it is 5 tiles = 80 (**0 %**). M1's rule (M>256 → 64) is tuned for E≤128; for E=512 the correct rule
  is "size the tile to ≈ tokens/expert". Our 4096-token prefill cell is the one where we are 0.76×
  llama.cpp — this is a plausible part of that gap, and it is a **config/tiling** question, not a
  rewrite. Combined with M4's 16-token grouped tile, the hypothesis is: **our MoE prefill tile is too
  wide for 80 tokens/expert.**
* **The "hidden-state sort vs index" tradeoff** the task asked about: M1 is the only credible source
  and its answer is quantitative — **sorting pays only when `M*topk/E > 0.25`**; below that, index
  directly and skip `moe_align_block_size`. That crossover is 12 tokens for us, so **prefill sorts,
  decode must not** — which our tree already implements.
* **CUDA-vs-ROCm risk:** every M1/M2/M3 number is H100. The *arithmetic* (padding inflation, fixed
  per-dispatch µs) transfers; the *magnitudes* do not.

---

## 4. CUDA-graph-style execution on ROCm

### Sources

| # | URL | what it says |
|---|---|---|
| G1 | <https://github.com/ROCm/rocm-systems/issues/15922> | The most useful number found: **gfx1100, ROCm 7.2.4 — 3.11 µs/kernel eager vs 2.75 µs/kernel node in a `hipGraph`** (n=20 000, `hipGraphLaunch` of a trivial add). Cross-references **2.6–2.7 µs/node on MI350X** and 4.2–5.0 µs eager. In a real exllamav3 decode: 553 k kernels/18.8 s, 61 % shorter than 5 µs, GPU idle 18 %; **graphs moved `hipLaunchKernel` 524 k → 105 k and added 63 k `hipGraphLaunch`, but throughput was identical (71.0 vs 70.3 tok/s) and sub-5 µs inter-kernel gaps stayed** → "the cost is not CPU submission… the only mitigation I found is fusing kernels in the application." |
| G2 | <https://github.com/vllm-project/vllm/issues/68920> | **ROCm `VLLM_USE_BREAKABLE_CUDAGRAPH=1`.** On 8× MI325X/gfx942, GLM-5.3 FP8 TP8: the ROCm default for breakable graphs was emptied in v0.32, so mixed prefill+decode steps ran **with no graph at all**; setting the env var captured ~10 GiB of graphs and moved decode **689 → 847 tok/s (40.3 → 50.5 per request, +23 % aggregate)**; at ~14.5 running the gap is ~3 %, at 17 it is 9 %. Ships "the variable on every GLM-5.3 cell since 10-22". |
| G3 | <https://github.com/davetha/mi210-llm-stack/blob/main/docs/61-dflash2-and-the-silent-cudagraph-downgrade.md> | `_maybe_override_dynamic_sd_cudagraph_mode` silently overrides `cudagraph_mode` to **PIECEWISE whenever speculative decoding is dynamic and the v2 model runner is off**, logs a warning and continues → **60 % of decode lost** on 2× MI210 (105.6 → 168.2 tok/s at 2K once forced to `FULL_DECODE_ONLY`). Rule: *"Verify from the log, never by assumption: `Capturing CUDA graphs (FULL)` is right; `PIECEWISE` means the downgrade fired."* Also a retraction worth copying: an earlier "context length is the lever" conclusion was **wrong** — the short-context boots merely happened to keep FULL graphs. |
| G4 | <https://github.com/vllm-project/vllm/issues/52150> | gfx942 GLM-5.2-FP8: piecewise graph **cold replay corrupts the request's own prefill**; workaround is exactly `cudagraph_mode=FULL_DECODE_ONLY`. Relevant as a *reason not* to move to `FULL_AND_PIECEWISE` blindly. |
| G5 | <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html> | HIP graph API reference (capture modes, `hipGraphInstantiate`, `hipGraphLaunch`, update semantics) — the doc to cite for what is legal inside capture. |
| G6 | <https://github.com/sixvolts/reinstinct/blob/main/gfx906-inference-engine-design.md> | "**HIP graphs require ROCm 7.1+ on gfx906 for stability**" — we are on 7.14, so we are past that gate; also notes `ds_swizzle`/DPP as the fast reduction primitive inside captured kernels. |

### What this changes about our plan

1. **Graph replay is not free, and the residual cost is per-node.** Our step is 22.0 ms; 6.5 ms is
   96 all-reduces; ~15.5 ms is everything else. G1 says each *node* costs ~2.75 µs even when captured.
   A 2000-node graph therefore has a **~5.5 ms floor**, a 4000-node graph ~11 ms. This is the single
   most decision-relevant unknown in the project, and it is **measurable in 30 minutes on one card
   with G1's own 20-line reproducer** (see R6). Until it is measured, every fusion proposal is
   unpriced.
2. **`mode=none` is why we have no piecewise pass.** In our tree,
   `_normalize_piecewise_cudagraph_mode` (`gfx906-vllm/vllm/config/vllm.py:1322-1342`) **silently
   strips piecewise** when `cudagraph_mode.requires_piecewise_compilation() and mode != VLLM_COMPILE
   and not breakable_cudagraph_enabled`. It does **not** fire for `FULL_DECODE_ONLY` (not a
   piecewise-requiring mode), which is why our current arm boots clean. But it means
   `-cc.mode=none -cc.cudagraph_mode=FULL_AND_PIECEWISE` would be silently downgraded **unless**
   breakable graphs are on — and our arch is already in the ROCm breakable default set
   (`Qwen4ExpForCausalLM`, `gfx906-vllm/vllm/config/vllm.py:134`), so the auto-enable path exists.
   **That is R2.**
3. **G3's warning is directly about us.** Our MTP arm used `--speculative-config method=mtp`,
   which is a dynamic-spec path; if the same override exists in our version (I could **not** find
   `_maybe_override_dynamic_sd_cudagraph_mode` by grep in either tree — see §8.2) the downgrade may
   have fired *silently*, and we would have measured "MTP under PIECEWISE" and called it "MTP".

---

## 5. Speculative decoding / MTP

### Sources

| # | URL | what it says |
|---|---|---|
| P1 | <https://github.com/sixvolts/llamacpp-gfx906-furnace> | **Our exact model, 4× MI50, AMD only.** No-spec `tg64 49.2` (43.7 @32K); with `--spec-draft-n-max 2` the 1-user decode is **62** and "MTP's draft acceptance depends on the text (60-65 % on raw wikitext, 80-89 % on instruction-style), so its **single-user decode gain ranges from +17 % to +40 %**; with drafting limited to two generating slots it no longer costs aggregate throughput under load." Also: "Small-batch paths **for speculative verify** and for several decoding sequences: **multi-column repacked Q8_0 matvecs**, MoE through per-slot decode kernels". |
| P2 | <https://github.com/0c33/mi50-vllm-lab> | vLLM on 2× MI50, hybrid Qwen3.8-27B: MTP k=3 **49.9 → 65.1 tok/s** only after the verify-path kernels were rewritten to be **graph-safe** — "it allocates nothing and never waits on the CPU, so it runs inside vLLM's captured GPU graphs. It also covers the MTP draft step." DFlash2 k=7 10.2 → 73.7 after an fp16-overflow fix. Their custom skinny fp16 GEMM for **M ≤ 8** took `lm_head` **10.3 → 3.4 ms**. |
| P3 | <https://github.com/davetha/mi210-llm-stack/blob/main/docs/61-dflash2-and-the-silent-cudagraph-downgrade.md> | On ROCm, spec decode + `FULL_DECODE_ONLY` is **2.21× / 1.58× / 1.49×** over the previous MTP-n2 production config at 2K / 41K / 101K; the enabling act was forcing FULL graphs (see G3). Reference point: MTP n2 was itself the production baseline at 76.0 tok/s @2K on a 27B. |
| P4 | <https://github.com/alex4300/llama.cpp-gfx906-opt/blob/gfx906/README-gfx906.md> | llama.cpp MTP on gfx906, 27B Q4_0, draft length 3: 37.6 → **53.1** (new code) / 31.7 → **47.3** (English prose) after **wide 1–8 column GEMV**; states plainly that the generic kernel's per-column unpack is why spec decode "barely helped on gfx906 before". Ceiling with forced acceptance: 59 → 87.5. Also: draft length should follow acceptance — <50 % use 2, 50–90 % use 3–4, ">90 % does not occur in real workloads". |

### The consensus, stated as a fix for our −26 %

Three independent teams, on gfx906-class AMD, get **+17…+77 % single-stream decode from MTP/spec
decode**, and all three name the same two prerequisites:

1. **The verify step must be inside the captured FULL decode graph.** P2: kernels "allocate nothing
   and never wait on the CPU, so [they] run inside vLLM's captured GPU graphs… also covers the MTP
   draft step". G3: if it is not, vLLM silently falls to PIECEWISE and you lose 60 %, not the 20 %
   you thought you were measuring. Our note recorded exactly this symptom (`notes/29` §5: "verify
   step is outside the FULL decode graph"; `notes/21` 13:20: "worth recording so nobody retries it
   without disabling cudagraph for the verify step first").
2. **Multi-column (n=1…8) Q8_0 matvec must exist**, or verify pays 4–8× the weight re-read. We have
   that fix **implemented but unlanded** (`notes/99` §3, M=4→5 = 1938 → 5407 µs, fix measured 2.30×
   at M=8, "waiting for a build slot").

**Therefore the MTP −26 % should be treated as a *falsified measurement*, not a result**, and the
re-test is cheap relative to its upside: at +17 % we go 45.6 → 53.4 tok/s; at +40 %, 63.8. The cost is
one build (already-written kernel) + two boots + a greedy-text equality check. The honest risk is
model-specific: P1/P2/P4 are all *27B* or *4-card layer-split*; our TP8 + QSA sparse indexer + 51B PLE
table under draft tokens is untested externally, and we measured a **−24 % KV pool** hit from MTP.

---

## 6. Serving side: chunked prefill, scheduler, mixed workloads

### Sources

| # | URL | what it says |
|---|---|---|
| V1 | <https://github.com/vllm-project/vllm/pull/15419> | `long_prefill_token_threshold` in the V1 scheduler: "to support concurrent partial prefill… the tokens from different prefill requests can be added… just need to control the token threshold." Issue it fixes: #14003. |
| V2 | <https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/> | Scheduler config reference — `long_prefill_token_threshold`, `max_num_batched_tokens`, `max_num_seqs`, `scheduler_reserve_full_isl`, etc. |
| V3 | <https://explainvllm.projects.thomaspaul.dev/concepts/scheduler.html> | "The V1 scheduler: one token budget, no phases" — why V1 unifies prefill and decode into a single token budget (which is what makes a threshold knob necessary in the first place). |
| V4 | <https://docs.vllm.ai/en/stable/configuration/optimization/> | Official optimization/tuning page: chunked prefill, CUDA graphs, `max_num_batched_tokens` guidance. |
| V5 | <https://github.com/0c33/mi50-vllm-lab> | Hybrid-model prefix caching on gfx906: two vLLM options took an agent follow-up turn from **12.1–14.5 s → 4.4–5.3 s** TTFT (byte-identical replies) because blocks were 1584 tokens and MTP dropped the last matched block on every hit: `--prefix-match-unit 16` and `--enable-mamba-fine-grained-prefix-cache`. **Verified in our tree: `--prefix-match-unit` exists (`gfx906-vllm/vllm/config/cache.py:204`, `arg_utils.py:1452`); `--enable-mamba-fine-grained-prefix-cache` does NOT** — it is a fork-only patch (mamba state checkpointing), i.e. a *port*, not a flag. |
| V6 | <https://github.com/sixvolts/llamacpp-gfx906-furnace> | Same-model serving data on 4 cards: "Prefill 32K while 5 slots decode: **1342 t/s**"; "Prefill 40K after multi-user decode: 1300–1420"; 6-stream mixed load 20 min: 124 → **191 requests completed**. Shows that **prefill/decode interleaving is solvable on gfx906** — their pp does not collapse when 5 slots are decoding. |

### What this means for our numbers

* Our M4/M8 cells are not a hardware limit; they are a **scheduler policy** limit that we diagnosed
  ourselves (`notes/99` §15.3: one prefill at a time; decoders get one token per 4096-token chunk
  ≈ 2.5 s). V1/V5/V6 say the knob exists (`--long-prefill-token-threshold`,
  `--long-prefill-token-threshold-adaptive`, both present in our tree at
  `gfx906-vllm/vllm/engine/arg_utils.py:1798-1803`, default 0 = disabled) and that same-model AMD
  implementations keep prefill at ~1342 t/s *while* 5 sequences decode (V6).
* **We also disabled prefix caching** (`--no-enable-prefix-caching`). For the single-turn cells that
  is correct; for anything conversational it is leaving V5's 3× TTFT win on the table. This is a
  *benchmark-selection* decision, not a regression.
* **Do not chase `max_num_partial_prefills`**: that is SGLang/Sarathi naming. vLLM V1's equivalent is
  the two `long_prefill_token_threshold*` knobs plus the single token budget (V3). Recommending an
  SGLang flag name for a vLLM engine would be a false lead.

---

## 7. Contradictions and things that do NOT apply

### 7.1 Does anyone claim >46 tok/s decode on ~180B Q8_0 / 8× MI50? — **No.**

* The highest *credible, same-model* number is S1: **62 tok/s single-user decode on 4× MI50 — with
  MTP on, and Q4_K_XL, not Q8_0**; without speculation it is **49.2**. Our 45.6 is 7 % under that.
* The 74 / 85 / 168 tok/s headlines are **Qwen3.8-27B** (S3, P3) — 6.5× fewer weight bytes per token.
  Comparing them to us is a category error, and the 168 figure additionally depends on
  "predictable text" (numbered list): the same server did **30.6 → 6.9 tok/s** moving to prose (P3 §4).
* S5's 29.9 tok/s is a 27B IQ3_S on 2 cards, layer-split. S4's 30.0 / 53.1 is 27B Q4_0 on one card.
* **Conclusion: our decode is not underperforming; it is at the published ceiling for this class of
  hardware, and every source's path to a higher number is either (a) spec decode, or (b) MTP +
  multi-column kernels.** The one thing that *would* contradict us is S1's 98 tok/s at 6 users vs our
  100 at 4 — i.e. our concurrency scaling is fine, but S1 gets there with 4 cards against our 8.

### 7.2 Reported results that conflict with our measurements

| conflict | external claim | our measurement | resolution / what to do |
|---|---|---|---|
| **MTP is a loss here** | S1 +17…+40 % same model; P2 +30 %; P4 +76 %; P3 1.49–2.21× | −26…−32 %, acceptance healthy 1.86–2.17 (`notes/29` §5) | **Most likely our measurement is of a downgraded/uncaptured path** (G3). Re-test with `Capturing CUDA graphs (FULL)` asserted from the log + wide-GEMV landed. If it still loses after that, our result is real and model-specific; record it either way. |
| **P2P works** | S1 builds with `-DGGML_CUDA_NO_PEER_COPY=ON` because "gfx906 PCIe peer copies **crash inside the HIP runtime**"; S4 `-sm tensor` −9 % | our P2P: GPU0→others **27.2–28.5 GB/s**, never disable (`notes/99` §2) | Probably ROCm-version specific (they are on 7.1/7.2, we are on 7.14). **But it is a risk flag**: if a future ROCm bump makes P2P fragile, our AR path (which depends on P2P) breaks. |
| **KV cache format** | S4: **f16 KV is 7–10 % faster than q8_0 KV** at long context on gfx906 (the q8_0 attention kernel reads at 100 GB/s and converts to f16 per step) | we run f16/QSA-int8 paths; `notes/99` §2 indexer is the only depth-growing term | Supports *not* chasing int8/int4 KV for speed (only for capacity). Aligns with our depth-flat result. |
| **Power cap** | S4: 125 W → 225 W = **+22 % decode, +25 % prefill** on one MI50 | never recorded for our box | Free lever if the host allows. Check `rocm-smi --showpowercap` before any perf conclusion. See §8.1. |
| **gfx906 ceiling is launch-bound** | S2: "batch=1 is launch-bound, not bandwidth-bound", ~10 % effective HBM, "~56-57 tok/s ceiling on 30B-class MoE" | our graph A/B: 77.6 → 22.0 ms from capture alone | **Confirms** our hypothesis, and S2's ceiling is only 20 % above our measured 45.6 — the remaining headroom is real but bounded. |

### 7.3 Dropped outright (does not apply to gfx906 or to us)

* **DFlash2 / separate draft models.** 1.8–3.6 GB/rank and *requires prefix caching off* (S3, P3);
  we are at 20.31/32 GiB/rank with zero headroom. MTP (in-model head) is the only viable spec path.
* **AITER, hipBLASLt, aotriton, MFMA/Matrix-Core kernels, DeepGEMM, FP8/NVFP4.** No gfx906 support
  (S2 §ROCm Support Status: "hipBLASLt is primarily gfx90a+/CDNA2+"; MIOpen/rocSPARSE/AITER
  "do not officially support gfx906"). P3/AITER note on gfx90a is explicitly a different arch.
* **bf16 anywhere.** Not supported on gfx906 (S2, verified by our own 1.96–2.45× slowdown).
* **`v_dot8_i32_i4`, IQ codebooks in LDS, `K_vram 512`.** Measured wrong/slower by S4.
* **`moe_align_block_size` bypass.** Already in our tree for num_tokens ≤ 12 (§3).
* **Tensor parallel over PCIe as a speedup.** S4 −9 %; our TP8 is a capacity decision, not a perf one.
* **`max_num_partial_prefills`.** SGLang/Sarathi flag name; wrong engine (§6).
* **Large-batch decode scaling as a target.** S2's launch-bound thesis + our own batch-8 cliff say the
  win is at small batch; chasing batch-8 aggregate before the cliff is fixed is backwards.

---

## 8. Open questions / what I could NOT source

1. **Our MI50 power cap and clock state** — never recorded in `notes/`. S4 says 125→225 W is worth
   +22 %/+25 %; S3 ran at 90 W. **One `rocm-smi --showpowercap --showclocks` closes this.**
2. **Whether our vLLM carries G3's silent spec-decode cudagraph downgrade.** `grep -rn
   "_maybe_override_dynamic_sd_cudagraph_mode"` over both `vllm/` and `gfx906-vllm/` returns nothing,
   and the PIECEWISE overrides I *can* see in `gfx906-vllm/vllm/config/vllm.py:2202-2244` are for
   pooling models, encoder-decoder, and KV connectors — **none for spec decode**. So our version may
   not have the override; but the *class* of bug (a silent cudagraph downgrade) is real and our MTP
   symptom matches it. **Verify empirically from the boot log, not by reading config code.**
3. **HIP-graph node cost on gfx906 specifically.** Published: 2.75 µs (gfx1100), 2.6–2.7 µs (MI350X).
   gfx906 is older/runtime-limited, so it may be worse. **Unknown and decision-critical → R6.**
4. **Whether the MI50 Q8_0 `load_tiles` split (Q1) is already in our ported `mmq.cuh`.** Not checked;
   it is a 10-minute file read, no GPU (§2).
5. **MoE prefill padded-row fraction on our box.** The 37.5 %-waste arithmetic in §3 is *derived*
   (40960 assignments / 512 experts / BLOCK_SIZE_M=64), not measured. Needs one trace or one config
   read of the Q8_0 MoE prefill tile.
6. **No published grouped-GEMM tile study for gfx906.** M4's "grouped 16-token-tile GEMM" is a
   one-line mention in a changelog, not a study. Area 3 is genuinely under-served externally; we are
   ahead of the public literature here and should measure it ourselves rather than search more.

---

## 9. Ranked list — what to try here, by expected gain ÷ cost

Rank = expected gain on *our* numbers divided by cost to test. Gains are my estimates anchored on the
cited external deltas, not promises. "Step" = one boot ≈ 250 s (`notes/29` §A).

**Flag-existence pre-check (done, so nobody chases a phantom):** every option recommended below was
grepped in `gfx906-vllm/` first.

| option | in our tree? | where |
|---|---|---|
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | **yes** | `vllm/envs.py:823`, `vllm/config/vllm.py:1008` |
| `Qwen4ExpForCausalLM` in ROCm breakable defaults | **yes** | `vllm/config/vllm.py:134` |
| `--long-prefill-token-threshold{,-adaptive}` | **yes** (default 0) | `engine/arg_utils.py:1798-1803` |
| `--prefix-match-unit` | **yes** | `config/cache.py:204`, `arg_utils.py:1452` |
| `--enable-mamba-fine-grained-prefix-cache` | **NO** | fork-only patch → a port, not a flag |
| MoE naive-assignment bypass (`M*topk*4 ≤ E`) | **yes** | `fused_moe/fused_moe.py:1826-1859` |
| `_maybe_override_dynamic_sd_cudagraph_mode` (G3) | **not found** | either absent or renamed here → verify empirically |

### R1 — MTP re-test with FULL graphs asserted + the unlanded multi-column Q8_0 matvec · **+17…+40 % decode**
* **(a) Change:** land the already-implemented M=5..8 wide/multi-column Q8_0 matvec fix
  (`notes/99` §3, measured 2.30× at M=8), then re-run the MTP arm with
  `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` **and assert from the boot log
  that it prints `Capturing CUDA graphs (FULL)`, not `(PIECEWISE)`**. Ensure nothing in the draft+verify
  path allocates or syncs on the host during capture (P2's criterion).
* **(b) Expected gain:** S1 gets +17…+40 % on our exact model at 4 cards with draft length 2 →
  **45.6 → 53–64 tok/s**. Our −26 % was measured without the wide kernel and with the verify outside
  the graph, so the delta to close is large.
* **(c) Cost:** 1 build (kernel exists) + 2 boots + greedy-text equality check ≈ half a day.
* **(d) Risk:** **high.** Hybrid GDN state + QSA sparse indexer under draft tokens is untested
  externally; we measured −24 % KV pool. If it still loses with FULL graphs confirmed *and* wide GEMV
  landed, the result is real and we should record it as a negative with a note that the external
  +17…40 % does not transfer to TP8/QSA.
* **Why #1:** largest single expected gain found anywhere, and the cost is a build we already owe.

### R2 — Two config-only arms in one boot pair: breakable cudagraphs and the prefill threshold · **+3…15 % (mixed cells), ~zero cost**
* **(a) Change:** (i) `-cc.mode=none -cc.cudagraph_mode=FULL_AND_PIECEWISE` with
  `VLLM_USE_BREAKABLE_CUDAGRAPH=1` → per `gfx906-vllm/vllm/config/vllm.py:1322-1342` this is the
  *only* way to get piecewise capture without `torch.compile`, and our arch is already in the ROCm
  breakable default list (`:134`); confirm `Breakable CUDA graph enabled` + `Capturing CUDA graphs
  (PIECEWISE): n/n`. (ii) `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive`
  (both exist, `arg_utils.py:1798-1803`, default 0).
* **(b) Expected gain:** G2 measured **+3…9 % decode** from exactly (i) on gfx942, and it is the
  difference between "mixed prefill+decode steps get no graph at all" and getting one. (ii) attacks
  our M4/M8 cell pathology directly (538/651 ms cell TPOT → target <200 ms); it will not move the
  single-stream number. V6 shows same-model AMD keeping 1342 t/s prefill while 5 slots decode.
* **(c) Cost:** 2 boots, **zero code**, zero builds.
* **(d) Risk:** medium for (i) — capture memory against 20.31 GiB of weights and the PLE/QSA capture
  guards (`notes/30` §3); G4 is a standing warning that piecewise cold replay has corrupted prefill
  on gfx942, so validate greedy text and check the KV line. (ii) is low risk but changes benchmark
  semantics — report it as a *mixed-workload* metric, never as decode.
* **Why #2:** the only ideas in this document that cost literally nothing but a restart.

### R3 — Port Q1's two-phase `load_tiles_q8_0` into our repack MMQ · **+10…25 % prefill @4096**
* **(a) Change:** first *read* our `csrc/quantization/gguf/mmq.cuh` `load_tiles_q8_0`; if the VRAM→LDS
  move is a single fused loop, split it into VRAM→registers then registers→LDS, exactly as Q1 does.
* **(b) Expected gain:** Q1 on MI50 Q8_0 measured pp512 **+28.6 %**, pp2048 +29.2 %, MoE Q8_0 pp512
  +36.2 %, tg128 ~0 %. Applied to our weakest cell (1668 t/s @4096 = 0.76× llama.cpp) a conservative
  half-capture is **+10–18 %**, i.e. 1668 → 1830–1970, closing most of the 4k gap; pp512 1037 → ~1150.
* **(c) Cost:** 10-min read, then a kernel edit + rebuild (~2–3 h) + 1 boot A/B.
* **(d) Risk:** low. Pure load-scheduling change, expected bitwise-identical output; the author
  reports no VGPR/occupancy regression, and RX 6800 XT showed no regression (so no cross-arch danger).
* **Why #3:** best gain-per-hour in the whole document, and it is measured *specifically* on MI50 + Q8_0
  + a MoE model — the exact triple we run.

### R4 — All-reduce latency: `NCCL_ALGO`/`NCCL_PROTO` sweep, then a graph-safe staged AR · **+8…19 % decode**
* **(a) Change:** (i) env-only: `NCCL_ALGO=Tree` vs default, `NCCL_PROTO=Simple`, `NCCL_MIN_NCHANNELS=1`
  on the RCCL TP group (one boot each, no code). (ii) if (i) does not move it, port the idea of P2's
  `hostar.cu` — a pinned-host staged reduction with a generation-flag handshake that is **32 µs
  measured, bit-identical over 3000 calls, and explicitly safe to replay inside captured graphs** —
  extended from TP2 to our 8-rank, 2-hop, P2P topology.
* **(b) Expected gain:** 96 ARs × ~68 µs = **6.5 ms of the 22 ms step** (`notes/30` §2). P2 got
  72 → 28 µs (2.6×). Halving our AR cost → 22.0 → 18.75 ms → **45.6 → 53.5 tok/s (+17 %)**; a third
  → +10 %. Because the messages are 5 KB and latency-bound (our own 42.9 µs @5 KB measurement), the
  win comes from *steps*, not bandwidth: ring over 8 ranks is 2(N−1)=14 dependent hops; a
  tree/recursive-doubling is ≤3. "Demystifying NCCL" (arXiv 2507.04786,
  <https://arxiv.org/html/2507.04786v3>) documents that NCCL selects algorithm by message size for
  exactly this reason — our config may simply be on the wrong one.
* **(c) Cost:** (i) 1–2 boots. (ii) 1–2 days of HIP + a correctness harness.
* **(d) Risk:** (i) none, and it may be zero. (ii) correctness (we must require bit-identical vs RCCL),
  and it must be capture-legal or it defeats itself. Note S1 avoids P2P entirely on their runtime —
  our AR work sits on P2P, so keep an RCCL fallback path.
* **Why #4:** second-largest single contributor to the step, and the env half is nearly free.

### R5 — Price the launch floor: gfx906 HIP-graph per-node replay microbenchmark · **enables everything else**
* **(a) Change:** run G1's 20-line reproducer (`hipGraphLaunch` of N trivial dependent kernels,
  N = 1000/5000/20000) on one MI50 under our ROCm 7.14, and multiply by our step's node count
  (countable from a `VLLM_GFX906_*` / profiler trace or by instrumenting the captured graph).
* **(b) Expected gain:** not a direct gain — it is the **ROI function for every fusion**. G1: 2.75 µs
  (gfx1100), 2.6–2.7 µs (MI350X). If gfx906 lands at ~3–4 µs and we have ~2000 nodes, the floor is
  6–8 ms of our 22 ms and the remaining "compute" is only ~7 ms → then fusing 100 launches is worth
  0.3–0.4 ms and *should not be prioritised*, while cutting 500 is worth 1.5–2 ms and should be.
  If gfx906 is ~1 µs/node, the 15.5 ms is real compute and the answer is entirely different (bandwidth
  and tile work, i.e. R3/R6).
* **(c) Cost:** 30–45 min, one card, no build of ours, zero risk.
* **(d) Risk:** none. Worst case it confirms we already knew.
* **Why #5 despite "no gain":** it is the cheapest way to stop guessing about the largest unexplained
  block (15.5 ms) and it decides whether R6 is worth doing at all.

### R6 — Same-model kernel fusions, using S1's feature list as the spec · **+5…10 % decode**
* **(a) Change:** port the *ideas* S1 lists for our exact model that we have never implemented:
  **LDS-resident Gated DeltaNet prefill+decode**, **fused QSA indexer key-pooling + block-scoring**,
  a **block-layout cache kept between decode calls**, **hyper-connection and shared-expert tail
  fusions**, and **grouped matvecs** (i.e. one launch for several GEMV shapes). Prioritise by R5's
  µs/node number, not by intuition.
* **(b) Expected gain:** GDN projections are **28 % of per-token traffic and 108 GEMV launches/token**
  (`notes/99` §5.4) — the largest untouched lever in our profile. Fusing qkv+gate+conv there and
  caching the QSA block layout between steps plausibly removes 60–150 launches and real traffic →
  **5–10 %** decode, plus a smaller prefill gain (S1's QSA prompt path "reads only each row's selected
  keys once the context is 3x the selection", flat cost in depth).
* **(c) Cost:** high — 1–3 weeks of HIP across 4–5 kernels, plus capture-safety review for each.
* **(d) Risk:** medium. Every one of these must be capture-legal (no allocation, no host sync) or it
  makes R1/R2 worse. Validate bitwise/KLD against the eager path as S1 does.
* **Why #6:** largest *absolute* remaining opportunity but the worst gain-per-week; sequence it after
  R5 says whether node count is even the problem.

### R7 — MoE prefill tile vs padding waste · **up to +20 % on MoE prefill rows**
* **(a) Change:** read the Q8_0 MoE prefill path and check the per-expert tile width against
  **80 tokens/expert** (4096 × 10 / 512). At `BLOCK_SIZE_M=64` we compute 128 of 80 useful rows; at 32,
  96; at 16, 80. Apply M1's *principle* (tile ≈ tokens/expert, catch-all block clamp) — not its
  E≤128 numbers — and S1/M4's "grouped 16-token-tile GEMM for prefill" as the gfx906 prior.
* **(b) Expected gain:** eliminating 37.5 % of padded MoE-GEMM rows where MoE is ~2/3 of prefill FLOPs
  → order **+10…20 %** on the 4096-token cell. Overlaps R3 (measure them separately).
* **(c) Cost:** 1 config/tiling read (no GPU) + 1 rebuild + 1 boot.
* **(d) Risk:** medium — narrow tiles raise launch count (M4's "grouped" wording suggests they group
  experts *before* narrowing, which is the right shape); interact with R5's node cost.
* **Why #7:** potentially real, but unmeasured and dependent on a tile width I have not read.

### R8 — Prefix caching + fine-grained prefix match · **3× TTFT on multi-turn, not on these cells**
* **(a) Change:** drop `--no-enable-prefix-caching` for the serving profile and add
  `--prefix-match-unit 16` (exists in our tree, `arg_utils.py:1452`). The second half of V5's fix,
  `--enable-mamba-fine-grained-prefix-cache`, is **not in our tree** — that is a port of mamba state
  checkpointing, so treat it as a separate, code-bearing item, not a flag.
* **(b) Expected gain:** V5 on a hybrid Qwen3.8 model on gfx906: agent follow-up TTFT **12.1–14.5 s →
  4.4–5.3 s** (16k conversation), ~60k conversation ~45 s → **6.2 s**, byte-identical replies. The
  `--prefix-match-unit 16` half alone recovers the >block-size (1584-token) re-read; the state-checkpoint
  half is what removes the last-block miss.
* **(c) Cost:** 1 boot, flags only (for the `prefix-match-unit` half).
* **(d) Risk:** low technically; **it changes what the benchmark measures**, so it must be reported as
  a separate conversational metric, never mixed into the single-turn matrix.
* **Why #8:** huge for the customer-service profile, irrelevant to the numbers we are judged on today.

---

## 10. One-line answer to each research question

1. **MI50/gfx906 published state:** a 177B MoE runs at **49.2 tok/s (no spec) / ~62 (MTP) single-user
   on 4× MI50**; our 45.6 is 7 % behind that and no one does better without spec decode
   <https://github.com/sixvolts/llamacpp-gfx906-furnace>. gfx906 batch-1 is **launch-bound** with a
   ~56–57 tok/s class ceiling <https://github.com/sixvolts/reinstinct/blob/main/gfx906-inference-engine-design.md>.
2. **Q8_0 kernels:** two-plane repack is confirmed standard (we have it); the missing measured win is a
   **two-phase VRAM→reg→LDS `load_tiles_q8_0`** worth **+23…36 % prefill on MI50** with zero decode cost
   <https://github.com/ggml-org/llama.cpp/pull/21698>; multi-column (n≤8) Q8_0 matvec is the
   prerequisite for spec decode and is the same defect as our unlanded M=5..8 fix.
3. **MoE prefill:** the only credible quantified guidance is padding/crossover arithmetic
   (`sort only when M*topk/E > 0.25`; tile ≈ tokens/expert) <https://github.com/vllm-project/vllm/pull/55225>;
   the bypass half is already in our tree, the **tile-width half is worth checking** (80 tokens/expert
   at 4096). No gfx906 grouped-GEMM study exists publicly.
4. **HIP graphs:** replay still costs **~2.75 µs per node**, graphs gave *zero* throughput on a
   small-kernel decode in G1, and **fusion is the only mitigation**
   <https://github.com/ROCm/rocm-systems/issues/15922>; on ROCm, **breakable cudagraphs are worth
   +3…9 %** and are silently off by default
   <https://github.com/vllm-project/vllm/issues/68920>.
5. **Spec decode + graphs:** the known fix is (a) force `FULL_DECODE_ONLY` and verify `(FULL)` in the
   log — the PIECEWISE downgrade costs 60 %
   <https://github.com/davetha/mi210-llm-stack/blob/main/docs/61-dflash2-and-the-silent-cudagraph-downgrade.md>,
   and (b) make the draft/verify kernels **allocate nothing and never sync**, so they are captured
   <https://github.com/0c33/mi50-vllm-lab>. Done together, MTP is **+17…+40 %** on our exact model
   (S1), not −26 %.
6. **Serving:** the vLLM V1 knobs are `--long-prefill-token-threshold{,-adaptive}`
   <https://github.com/vllm-project/vllm/pull/15419> (both present in our tree, default off) plus
   prefix caching with `--prefix-match-unit 16` (present) — together with a *port* of the fork's
   `--enable-mamba-fine-grained-prefix-cache` (absent here) that combination is worth **3× TTFT** on
   gfx906 <https://github.com/0c33/mi50-vllm-lab>; same-model AMD evidence shows **1342 t/s prefill
   while 5 slots decode** is achievable (S1).

---

## 11. Provenance

Read in full or via API/raw (not summaries): S1, S2, S3 (+blog), S4, S6, Q1, Q2, Q3, Q4, G1, G2, G3,
G4, M1, M2, M3, V1, P1–P4. Skimmed only (abstract/landing): M5, M6, V3, V4, G5. Local cross-checks
performed by grep/read against `gfx906-vllm/` and `vllm/` (paths and line numbers cited inline).
No GPU, no boot, no build, no source file modified.

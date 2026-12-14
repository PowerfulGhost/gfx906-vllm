# 42 — HC (hyper-connection) cost: inventory, fuse/quant plan, and the numbers

Owner: `hc-opt` (delegated by `lead`), levers **②** (HC fp16 → Q8) and **④** (HC kernel count)
of [`37_roofline_ledger.md`](37_roofline_ledger.md) §7. Phase 1 = **CPU-only**; no GPU has been
touched (`notes/34`: `reval2` owns the board until handover). Tree `gfx906-opt` @ `6803a22ae8`.

**Status.** Phase-1 deliverable (inventory 1a / mechanism 1b / kernel anatomy 1c / gain table 1d)
complete, plus one new L0 result: **the checkpoint already stores every HC projection as Q8_0, and
re-quantising the shipped fp16 weights recovers the checkpoint's exact int8 codes and fp16 block
scales on 98.9 M sampled weights (0 mismatches, 0.0 max abs difference)** — so the Q8 lever has no
weight-quality cost; see §7.1.
Implementation + L1/e2e/quality are waiting for a **build window** (§9).

---

## 0. TL;DR

1. **Ledger row confirmed exactly**: HC = **1,302,855,680 B/token/rank** fp16 replicated
   (47.11 % of the 2,765,527,200 B ledger) = 1242.50 MiB = 1.6944 ms at 769 GB/s. The full
   breakdown (§2) also corrects one detail the ledger could not see: the *shipped* HC chain is
   already the fused native op, not the Triton chain.
2. **Lever ② is the real win.** Q8_0 (34 B / 32 weights = 1.0625 B/param, *not* exactly half)
   takes HC to **692,142,080 B (53.12 %, 660.1 MiB)**; minus the 12 dead pad rows →
   **681,820,160 B (52.33 %)**. Roof: 1.694 → **0.900 ms** (−0.79 ms). At the ledger's "250 GB/s
   effective HC bandwidth" that is **−2.44 ms**; at the ~345 GB/s the current native chain
   implies it is **−1.8 ms**. Central estimate **−2.1 ms → step_c1 21.95 → 19.9 ms (+10 %)**.
3. **The lever-④ arithmetic in the ledger is wrong for HC as stated.** The "3-kernel chain" is
   **already a fused native op** (`qwen4exp_hc_mix`, `csrc/rocm/skinny_gemms_llmm1.cu:175`), and its
   three kernels are a *hard* cross-CTA dependency chain (norm → down → up-gate): 3 → 1 requires a
   grid-wide barrier (persistent kernel). Barrier cost ≈ launch saving, so a per-mix 3→1 fuse is
   **not worth funding**. The defensible launch-count lever on this path is different and safe:
   **an 8-row template** — at c8 the op is currently chunked 2×4 rows, so HC is **582** launches and
   **2.606 GB/step**; one 8-row pass is **294** launches and 1.303 GB. With Q8 on top:
   **291** launches and **0.692 GB/step at c8 = 3.8× fewer HC bytes than today**.
4. **Corrections to the ledger's own counts** (for bookkeeping): HC launches/step = **294**
   (96 native mixes × 3 + PLE-layer combine × 1 + final mixer × 5), and **582** at c8 — not 291.
   The final mixer is a 5-kernel Triton chain today (native op declines `use_combine=False`);
   it can join the native op for −2 launches.
5. **Quality delta expected ≈ 0 and provably small**: Q8 weights = checkpoint weights, bit-exact
   codes (L0, §7.1). The only arithmetic change is that the Q8 up-projection accumulates in exact
   int32 (per 32-block) × fp32 scale whereas the shipped fp16 kernel uses *fp16 half2 FMA chains*
   (`skinny_gemms_llmm1.cu:139-160`); i.e. the Q8 path is *more* accurate than the shipped one,
   diverging from it by the fp16-kernel noise the model already runs with (~1e-3 relative). PPL
   b1/b8 will be measured, not assumed.
6. **Do not TP-shard HC** — the ledger's arithmetic holds: −1.3 ms of bytes for +6.5 ms of AR.

---

## 1. What the shipped decode step actually runs (the correction that matters)

At TP8 the decode graph uses the **native fused HC op**, not the Triton chain, for every
two-stage mix:

* `hyperconnection.py:437-462` `_use_native_decode_mix()` requires `use_combine`, `hc_count==4`,
  `hc_lowrank==320`, rows ≤ `VLLM_QWEN4EXP_HC_MIX_MAX_ROWS` (default 8), hidden 10240, **fp16**,
  gfx906, and (when capturing) `cudagraph_runtime_mode == FULL`. The shipped MATRIX_ENV
  (`bench/quick_probe.py:88-96`) sets none of the HC env flags, so all defaults above hold and the
  native path is taken. (`notes/14` §3.2 and `notes/30` §3 say the same.)
* `hyperconnection.py:89-109` `_native_hc_mix()` calls
  `torch.ops._rocm_C.qwen4exp_hc_mix(residual, block, injection, norm, down, up, eps)`
  (`csrc/rocm/skinny_gemms_llmm1.cu:175-236`), chunking rows > 4 into 4-row slices
  (`_NATIVE_HC_MIX_ROWS = 4`, line 66).
* The op = **3 kernels**: `qwen4exp_hc_norm_kernel<COMBINE>` (combine + grouped Gemma RMSNorm,
  writes `materialized`, `normalized`), `qwen4exp_hc_down<Tokens>` (down+inject GEMM, silu on the
  first 320 rows, fp16 rounding of the projection first), `qwen4exp_hc_up_gate_kernel<Tokens>`
  (up projection in half2-FMA chains × sigmoid gate × 0.25 mean over 4 branches).
* `use_combine=False` (the final `hyper_connection_mixer`, `model.py:512-516`) is **rejected** by
  the native gate and falls to `hc_combine_norm → down (threshold GEMV) → hc_silu → up (GEMV) →
  hc_gate_mix` = **5 Triton/GEMV launches**.
* Every layer with a pending combine runs one native op for the attn mix and one for the mlp mix
  (`model.py:321-344`); layer 0 additionally materializes the state before PLE
  (`model.py:303-313` → `hc_combine`, 1 launch).

**Per decode step: 48×2×3 + 1 + 5 = 294 HC launches, 1.303 GB of HC weight bytes.**
At c8 (graph padded to 8 rows, > 4 → chunked 2×): **2×(48×2×3) + 1 + 5 = 582 launches, 2.606 GB.**

---

## 2. (1a) Tensor inventory — what is still fp16 and replicated

All three HC projections are `ReplicatedLinear` / `disable_tp=True` and `quant_config=None` →
dequantised to **fp16, resident on all 8 ranks** (`notes/09` §3: the GGUF checkpoint stores them
Q8_0; the adapter dequantises on the host). Hyper-hidden = `hc_count 4 × hidden 2560 = 10240`;
lowrank 320; the merged down+inject module is padded `(-(320+4)) % 16 = 12` rows → 336
(`hyperconnection.py:230`).

| # | module (per GatedResidual) | torch shape | params | fp16 B/rank | ×copies | fp16 total |
|---|---|---|---:|---:|---:|---:|
| 1 | `input_mix_weight_down_block_inject.weight` (merged, 320+4+12 pad rows) | [336, 10240] | 3,440,640 | 6,881,280 | 96 | 660,602,880 |
| 2 | `input_mix_weight_up.weight` | [10240, 320] | 3,276,800 | 6,553,600 | 96 | 629,145,600 |
| 3 | final `input_mix_weight_down.weight` (`use_combine=False`) | [320, 10240] | 3,276,800 | 6,553,600 | 1 | 6,553,600 |
| 4 | final `input_mix_weight_up.weight` | [10240, 320] | 3,276,800 | 6,553,600 | 1 | 6,553,600 |
| | **HC projections** | | **639,631,360** | | | **1,302,855,680** |
| 5 | `hc_norm.weight` (grouped Gemma affine, `hc_per_branch_norm=True` → [10240], fp16) | [10240] | 10,240 | 20,480 | 97 | 1,986,560 |
| 6 | `block_inject_weight` | — does not exist as a tensor: its checkpoint rows are merged into #1 (shard_id 1 of `MergedColumnParallelLinear`, `model.py:154-160`) | | | | |
| 7 | `w_down_inject_folded` buffer (only for the AITER FlyDSL two-stage path) | — allocated **only if** `is_hc_two_stage_enabled()`, which is CDNA3/4-only (`_aiter_ops.py:3076-3080`) → **absent on gfx906** | | | | |
| 8 | per-mix activations: `materialized` + `normalized` [tokens, 10240] fp16 + `down` [tokens, 336] | | | 61,440/token/mix | 97 | 5.96 MB/token (≈0.4 % of the weights) |

**Exactness:** `96×(320+4+12)×10240×2 + 96×(10240×320)×2 + 2×(320×10240)×2 =
660,602,880 + 629,145,600 + 13,107,200 = 1,302,855,680 B = 1242.50 MiB` — **confirms the ledger
byte-for-byte** (`37` §Appendix A.1). Pad rows: `96×12×10240×2 = 23,592,960 B` = 1.81 % of HC
bytes (ledger's "23.6 MB, 0.9 % of HC traffic" is right in bytes; 0.9 % was of the full ledger).

**In the checkpoint** (GGUF, `scratch/_dump_q8_tensors.txt` rows 2-4 and 17-24): `hc_*_down` /
`hc_*_up` are `Q8_0` [10240,320]/[320,10240] = 3,481,600 B each; `hc_*_inject` Q8_0 [10240,4] =
43,520 B. Packed HC total = `48×2×(3,481,600+43,520+3,481,600) + 2×3,481,600 = 679,608,320 B`,
i.e. the model ships **0.68 GB** of Q8_0 HC weight that we currently expand to **1.30 GB of fp16**.

**Q8_0 sizes for the plan** (canonical 34-byte blocks, and 1.0625 B/param in general):

| layout | B/rank/token | vs fp16 | roof @769 |
|---|---:|---:|---:|
| fp16 today | 1,302,855,680 | 100 % | 1.694 ms |
| Q8 incl. the 12 pad rows | **692,142,080** | 53.12 % | 0.900 ms |
| Q8 without pad rows (rows 0..323 only) | **681,820,160** | 52.33 % | 0.887 ms |
| checkpoint packed (what is in the file) | 679,608,320 | 52.16 % | 0.884 ms |

Note the ledger's "1.303 → 0.652 GB (halves)" is 6 % optimistic: Q8_0 costs 1.0625 B/param, so the
saving is **610.7 MB (46.9 %)**, not 651.4 MB.

---

## 3. (1b) How `VLLM_QWEN4EXP_GGUF_HC_UP_QUANT` works today — and why extending it verbatim is only half the move

**Where the quantisation lives (4 sites):**

1. **Loader hook (adapter)** — `vllm/model_executor/model_loader/gguf_adapters/qwen4_exp.py:79-86`
   `_dequantize_hc_projection(name)`: returns `False` (i.e. *keep packed*) for
   `.input_mix_weight_up` when `VLLM_QWEN4EXP_GGUF_HC_UP_QUANT=1`; otherwise `True` for every name
   ending in `_HC_PROJ_SUFFIXES = (".input_mix_weight_down", ".input_mix_weight_up",
   ".block_inject_weight")`. Consumed in `transform_weights()` at lines **429-441**: for kept-packed
   names the raw `.qweight`/`.qweight_type` are forwarded instead of being host-dequantised
   (`gguf.dequantize(...) → torch.from_numpy(...).to(model_config.dtype)`).
2. **Module construction** — `hyperconnection.py:253-270`: the GGUF `quant_config` is passed to
   `ReplicatedLinear` **only for `input_mix_weight_up`**, only under that env flag. Down+inject and
   the final down keep `quant_config=None` (→ fp16).
3. **GGUF quant method** — `vllm/model_executor/layers/quantization/gguf.py:2939`
   `GGUFLinearMethod.create_weights()` registers `qweight` (packed uint8 [N, K/32·34]) +
   `qweight_type`; `process_weights_after_loading()` (3010) runs `_create_padded_weight_param` and
   the shard caches; `apply()` (3453) dispatches M≤`_mmvq_safe_batch` → MMVQ
   (`_fused_mul_mat_gguf_cached_mmvq`), larger M → MMQ.
4. **Decode dispatch** — a GGUF-quantised linear has **no `.weight`**, so
   `_use_native_decode_mix` (`hyperconnection.py:450`) fails on `hasattr(..., "weight")` and the
   whole HC mix silently drops to the **5-launch Triton chain** (`mix()`/`combine_and_mix()`
   fallback, lines 338-358 / 405-427). So today's flag is a **memory-only** knob (its commit
   `666cfb97ed` says exactly that: "reduce replicated weight memory"), and it *costs* launches.

**What it takes to extend it to down/inject (the literal ask), per file:**

* `gguf_adapters/qwen4_exp.py:79-86` — make `_dequantize_hc_projection` also return `False` for
  `.input_mix_weight_down`, `.input_mix_weight_down_block_inject` and `.block_inject_weight`
  (new flag). Trivial.
* `hyperconnection.py:231-252` — pass the GGUF `quant_config` to the merged
  `MergedColumnParallelLinear` (down+inject) and to the final `ReplicatedLinear`
  (`use_combine=False` branch). Easy, but this is the merged+`padding_size=12` path; for GGUF the
  pad is *not* a checkpoint shard, so the packed buffer must be 324 rows wide unless the pad is
  zero-filled in *Q8 block form* and `_zero_output_padding`/`weight_loader_numel`
  (`linear.py:829-864`) are taught about packed params. **Untested combination** — needs a boot.
* **The kernel** — this is the part the flag does not buy: the native op rejects non-fp16 weights
  (`TORCH_CHECK ... "HC mix weights must be FP16"`, `skinny_gemms_llmm1.cu:184-191`). Keeping
  weights packed without changing the kernels therefore *loses* the fusion (294→485 launches/step)
  and reads Q8 through the generic MMVQ GEMVs measured at 8.1 µs (up) / 15.0 µs (down) per mix
  (`notes/14` §1.5) — i.e. **likely a net regression at c1**, and definitely at c8 where it also
  loses the 8-row chunking.

**Decision (this is the plan I will implement, §6):** do **not** route through the GGUF quant
method. Keep the shipped load path untouched (fp16 weights stay for prefill/fallback), and add
**Q8_0 buffers built once in `GatedResidual.process_weights_after_loading`** in exactly the layout
the new native kernels read. This is 3 files (1 Python + 1 CUDA + 1 binding), no loader/quant-method
risk, and it keeps the fused 3-kernel chain. Cost: +692 MB/rank of resident memory (§8).

---

## 4. (1c) Kernel-count anatomy per mix, and what can actually be fused

### 4.1 Native path (what decode runs) — 3 launches per two-stage mix

| # | kernel | grid × block | reads | writes | dependency |
|---|---|---|---|---|---|
| N | `qwen4exp_hc_norm_kernel<COMBINE>` | (4, tokens) × 256 | residual 20 KB/tok, block 5 KB/tok, injection 8 B, norm 20 KB | `materialized` 20 KB/tok, `normalized` 20 KB/tok | — |
| D | `qwen4exp_hc_down<Tokens>` | (336) × 256 (1 row/CTA) | weight row 20 KB, `normalized` 20 KB/tok (re-read by every CTA, L2-resident) | `projected` [tok,336] fp16 (silu'ed for rows <320) | needs **all** of `normalized` |
| U | `qwen4exp_hc_up_gate_kernel<Tokens>` | (2560) × 64 | 4-branch up weights 2.56 KB, `lowrank` 640 B/tok, `normalized` 8 B/CTA | `block_input` [tok,2560] | needs **all 320** `projected` values per branch |

**Fusion analysis (why 3 → 1 is not the cheap win the ledger assumes):**

* **N+D**: D's every CTA needs all 10240 normalised values, produced by 4 CTAs of N. Fusing means
  either a grid barrier, or every D CTA recomputing the combine+norm: +25 KB of L2 reads/CTA
  (residual+block+norm vs the 20 KB it already reads) × 336 CTAs = **+8.4 MB L2 per mix**
  (97 mixes ⇒ ~0.82 GB L2 ≈ 0.3-0.4 ms) to save one launch (~1.5-2 µs graph-mode) ⇒ **negative**.
* **D+U**: U needs all 320 down outputs per branch; D produces them across 336 CTAs ⇒ same barrier
  requirement. Recomputing the down projection inside each of 2560 U CTAs is absurd.
* **N+D+U in one persistent kernel with two grid-wide barriers** is the only true 3→1. On gfx906
  that means an atomic spin barrier; 194 barriers/step at a realistic **1-3 µs each = 0.2-0.6 ms**,
  against the **194 launches saved = 0.3-1.1 ms** if 1.5-5.9 µs/launch. Net **−0.1 … −0.5 ms**,
  with a deadlock-class failure mode if the grid is not fully co-resident. **Verdict: do not
  implement** (the ledger prices HC's share of lever ④ at 194/1000 × 3 ms ≈ 0.58 ms, which is
  inside this uncertainty band; the honest answer is "≈ 0 … −0.6 ms, not −1.7 ms").

**The launch-count win that *is* real and safe is the row template**, not the intra-mix barrier:

| batch | today | with an 8-row template | bytes/step today | with Q8 + 8-row |
|---|---:|---:|---:|---:|
| c1..c4 | 294 | 294 | 1.303 GB | 0.692 GB |
| c5..c8 | **582** (2 × 4-row chunks) | **294** | **2.606 GB** | **0.692 GB** |

At c8 that is **−288 launches and −1.914 GB/step** on the HC path alone. The 12 pad rows can also
be dropped from the Q8 buffer (rows 0..323) for another 10.3 MB/token.

### 4.2 Everything else the HC modules launch

* Triton fallback (`ops/hc.py`), used only when the native gate fails (prefill > 8 rows,
  `VLLM_QWEN4EXP_NATIVE_HC_MIX=0`, bf16, or GGUF-packed HC weights):
  `grouped_gemma_rmsnorm` → `input_mix_weight_*` Linear (1 GEMV each, `Qwen4ExpHCGemvMethod`) →
  `hc_silu` → `hc_gate_mix` = **5 launches/mix**; plus `hc_combine` = 1 when a pending combine is
  materialized by hand. Prefill only: negligible.
* Final mixer (`use_combine=False`): 5 launches/step, 13.1 MB/step fp16 — can join the native op
  (op already supports `block=None`) for **−2 launches** and (with Q8) −6.1 MB.

### 4.3 Numerics of the two candidate fusions

* A persistent N+D+U kernel **can keep numerics identical** (same rounding points, barriers only
  order phases) — but see cost above.
* Extending the native op to `use_combine=False` changes the final mixer from Triton to native
  arithmetic, which differs at ~1e-3 (the fork's own test tolerates `atol=2e-3, rtol=1e-3`,
  `tests/models/qwen4_exp/test_low_latency_gemm.py:118`). Acceptable, gated by its own flag.

---

## 5. (1d) Expected-gain table (arithmetic from the ledger constants)

Constants: HC bytes/bucket from §2; 769 GB/s roof; ledger's HC effective bandwidth assumption
250 GB/s (5.2 ms measured-equivalent); my first-principles estimate of the shipped native chain
**≈39 µs/mix ≈ 3.8 ms/token ≈ 345 GB/s** from the per-kernel times below (L1 will pin it).
Per-kernel budget (M=1, from kernel structure + `notes/14` §1.5 / `notes/08` §3):

| kernel | fp16 today | Q8 (planned) | why |
|---|---:|---:|---|
| norm N | 3-5 µs | 3-5 µs | unchanged |
| down D | 17-19 µs (6.88 MB at ≈360-400 GB/s; 336 CTAs = 1 wave, latency-bound) | **8-10 µs** (3.66 MB, same CTA count, 5 blocked iterations instead of 10 float4 passes) | half the bytes, fewer instructions |
| up U | 16-20 µs (6.55 MB, 2560 CTAs) | **8-10 µs** (3.48 MB) | half the bytes |
| **per mix** | **36-44 µs** | **19-25 µs** | |

| change | c1 step (ms) | c1 delta | c8 delta | basis |
|---|---:|---:|---:|---|
| **(i) HC → Q8 only** (3-kernel native chain, 4-row chunks, no pad rows) | 21.95 → **19.5-20.2** | **−1.8 … −2.4** (−8 … −11 %) | **−3.5 … −4.9** (2 chunk passes × 0.611 GB saved at 250-350 GB/s) | roof −0.79 ms; at 250 GB/s −2.44; at 345 GB/s −1.77 |
| **(ii) launch-count only** (8-row template + final mixer into the native op; 294→100 c1 / 582→100 c8 launches) | 21.95 → 21.7-21.9 | **−0.1 … −0.5** (−0.5 … −2 %) | **−0.6 … −1.3** (288 launches + 2 kernels saved) | 1.5-5.9 µs/launch; c8 also halves chunk overhead |
| **— ledger's "intra-mix 3→1 fuse"** | — | **≈ 0 … −0.5** (barrier cancels launch saving) | ≈ 0 … −1 | §4.1; **not funded** |
| **(iii) both (i)+(ii)** | **21.95 → 19.0-19.9** | **−2.0 … −2.9** (−9 … −13 %) | **−4.4 … −6.2** | sum of the rows above |
| *memo: ledger ② promise* | 21.95 → 19.4 | −2.6 | −5.2 | 250 GB/s + exactly-half bytes |

So the deliverable target is **step_c1 ≈ 19.0-19.9 ms (50.5-52.6 tok/s, +10-13 %)** and
**step_c8 ≈ 53.5-55.3 ms (145-150 tok/s aggregate, +8-12 %)**; the c8 number is the one that beats
the ledger's −5.2 ms because of the 8-row template (lever ①'s "true 8-row HC kernel" prerequisite,
which I get for free in the Q8 kernel and will expose behind its own flag).

---

## 6. Implementation plan (one `_C`/`_rocm_C` rebuild, three default-OFF flags)

**C++ / HIP** — `csrc/rocm/skinny_gemms_llmm1.cu` (+ declarations in `csrc/rocm/ops.h`,
bindings in `csrc/rocm/torch_bindings.cpp`); CMake already lists the file (`CMakeLists.txt:1326`),
so the build footprint is one translation unit + link.

1. `qwen4exp_hc_q8_pack(weight: half[N,K]) -> uint8[N, K/32*34]`
   (`ggml` `block_q8_0` layout: fp16 `d`, int8 `qs[32]`). One launch per module, load-time only;
   formula is ggml's `quantize_row_q8_0`: `d = amax/127` (fp32), store `fp16(d)`,
   `q = round(x/d)` (clamped ±127). Verified bit-exact against the real checkpoint in §7.1.
2. `qwen4exp_hc_mix_q8(residual, block?, injection?, norm, down_q8, up_q8, eps)
   -> (materialized, block_input, injection_view)`, same 3-kernel structure:
   * N: reuse `qwen4exp_hc_norm_kernel` verbatim (unchanged numerics/bytes).
   * D: `qwen4exp_hc_down_q8<Tokens>` — one CTA per (row 0..rows-1); 256 threads; 4 lanes per
     32-weight block (8 int8 each) × 5 iterations; per-block `d` applied in fp32, same
     `projected=fp16(Σ)` then `silu(0.25·projected)` rounding as the fp16 kernel, injection rows
     and (optionally) pad rows written the same way. `rows ∈ {320,336}` runtime arg.
   * U: `qwen4exp_hc_up_gate_q8<Tokens>` — one CTA per output column (2560); 64 threads;
     40 active lanes = (branch, block); int32 dot → fp32 `×d` → branch sum (16-lane shfl) →
     same fp16 gate rounding + `0.25·Σ_branch x_norm/(1+e^-gate)` as the fp16 kernel.
   * `Tokens` templated **1..8** (the Q8 accumulation is `Tokens` floats/lane, not
     [`Tokens`][8], so 8 rows costs ~1-2 VGPRs, not 64 — the Q8 kernel is what makes 8 rows cheap).
3. Instantiate the existing fp16 `down`/`up_gate` templates for Tokens 5..8 as well, so the
   **8-row flag works without Q8** (lever ① prerequisite; register use ~64 VGPR for the fp16 down
   kernel, still one wave at 336 CTAs — L1 will confirm).

**Python** — `vllm/models/qwen4_exp/amd/hyperconnection.py`:

* `VLLM_QWEN4EXP_HC_Q8` (default **0**): in `process_weights_after_loading()` (line 314) build
  non-persistent buffers `_hc_down_q8` ([324 or 336, 10880] u8), `_hc_up_q8` ([10240, 340] u8) from
  the loaded fp16 weights via the pack op, for every `GatedResidual` (incl. the final one).
  `_use_native_decode_mix` + `_native_hc_mix` route to `qwen4exp_hc_mix_q8` when the buffers exist;
  the fp16 weights stay alive for prefill (>8 rows) and the Triton fallback. If the op is missing
  from `_rocm_C` (stale .so) log once and stay fp16 — never crash.
* `VLLM_QWEN4EXP_HC_MIX_ROWS8` (default **0**): chunk two-stage mixes at 8 rows (fp16 or Q8),
  i.e. c5-c8 decode becomes one pass. Independent of the Q8 flag.
* `VLLM_QWEN4EXP_HC_FINAL_NATIVE` (default **0**, stretch): allow the native op for the final
  mixer (`use_combine=False`, 5 → 3 launches).
* No changes to `low_latency_gemm.py`, `ops/hc.py`, the GGUF adapter or quant methods.

**Fallbacks / kill switches**: every path is chosen by `hasattr(torch.ops._rocm_C, ...)` and the
env flags; default env = *byte-identical* shipped behaviour (fp16 weights, 4-row chunks, Triton
final mixer), so a no-op boot must reproduce 21.95 ms.

**Build**: `infra/build_vllm_gfx906.sh --build` (pip editable, incremental ninja; last measured
~6 min) — CPU-only (`drun --gpus none`), then one boot.

**Model-load cost**: the pack step is 97 modules × ~3.4-6.9 MB quantised on device once
(<0.2 s total); no host round-trip.

---

## 7. Validation ladder

### 7.1 L0 — CPU numerics (done for the weight path; chain sim next)

`scratch/hc_q8_exactness.py` (stdlib+numpy+gguf in the CPU container, never touches a GPU) reads
the real GGUF shards and answers "do we recover the checkpoint weights?":

* sample: **44 HC tensors** (layers 0/1/2/12/24/35/47 × {attn,ffn}×{down,inject,up} + `output_hc_*`),
  **98,877,440 weight elements = 3,089,920 Q8_0 blocks** (15.5 % of the HC mass);
* dequantise the checkpoint blocks → `fp16` (exactly what the adapter stores) → re-run
  `quantize_row_q8_0` (`d = amax/127`, round-to-nearest);
* **result: `code_mismatch = 0`, `scale_mismatch = 0`, max |Δweight| = 0.0** on every tensor.
  The only difference from the shipped path is that the shipped path *rounds the dequantised
  product to fp16* before use (max |Δ| = 1.5e-3 = 1 fp16 ulp on the largest up weight; ≤4.9e-4
  relative), while the Q8 kernel multiplies in fp32 — **strictly closer to the checkpoint**.
  ⇒ the Q8 lever has **no additional quantisation loss**; the W/A arithmetic difference is bounded
  by one fp16 rounding the model already pays.

Still to do at L0 (CPU, before/while the build runs):
1. Full-file scan of all 590 HC tensors (extend the same script; ~10 min CPU) to state 100 %.
2. **Chain simulation** in numpy against an fp32 "gold" mix: emulate (a) the shipped kernel's
   documented rounding points (fp16 intermediate round-trips, fp16 half2-FMA chain in U) and
   (b) the Q8 kernels (int32 dot × fp32 scale). Report max/mean relative error of each vs gold on
   the real weights (M=1,2,4,8) — expected: Q8 ≤ shipped. Document the bound in this note.
3. Compounding: feed the per-mix error through a 48-layer synthetic residual stack with the real
   HC weights and random block outputs; verify the relative divergence does not grow superlinearly
   (HC is a residual *mix*, not a stack of nonlinearities, and every block input is RMS-normalised).

### 7.2 L1 — kernel timing (needs the board, ~5 min after the build)

New `bench/hc_l1.py`: CUDA-graph replay of the *real* 294-launch decode HC sequence
(97 mixes, the loaded shapes) under (a) fp16 4-row, (b) fp16 8-row, (c) Q8 4-row, (d) Q8 8-row,
tokens ∈ {1,4,8}; plus per-kernel event timing for D and U alone. Acceptance for going to e2e:
Q8 ≤ 0.65× fp16 for the mix chain at M=1, and the Q8 D/U kernels ≥ 400 GB/s effective.

### 7.3 e2e — one `bench/quick_probe.py --attach` (40 s, no boot of ours)

`step_c1_ms` and `step_c8_ms` deltas vs the scoreboard reference (21.94 / 57.10 ms; the c1 check
band is 10 %, so a ≥1.5 ms win is detectable). Run the four cells
(default, `HC_Q8`, `HC_MIX_ROWS8`, `HC_Q8`+`HC_MIX_ROWS8`) against **one** boot each — i.e. 4 boot
slots if we cannot flip env at runtime, which is why the flags must be independent.

### 7.4 Quality — PPL b1 / b8 if measurable

`bench/ppl.py` (Path A against a live server): b1 and b8 with `HC_Q8=1` vs default. Expectation
from §7.1: delta ≈ 0 (|Δ| < 0.5 %); if a delta appears, report it rather than hide it, and note
that HC is a residual mix so a small cost may still be worth the 10 % step win.

---

## 8. Risks / open items

| # | risk | mitigation |
|---|---|---|
| 1 | **+692 MB/rank resident** (dual fp16+Q8 storage) — cuts KV pool by ~0.65 GiB/rank (~10 % of the 586 k-token pool), might matter for the 256 k-context service | acceptable for an opt-in flag; follow-up P1b: drop the fp16 weight after packing and dequantise on the fly for prefill (>8-row) calls only (~+0.1 % prefill, frees 0.65 GB/rank → net *better* than today) |
| 2 | Q8 up-projection arithmetic differs from the shipped fp16 half2-FMA chain (~1e-3) | L0 (a) confirms Q8 is closer to fp32 gold; PPL b1/b8 measured; `HC_Q8` is a flag so reval2 can A/B |
| 3 | 8-row fp16 template may spill registers → slower c8 | separate flag; Q8 template is the cheap one; L1 measures all four cells before e2e |
| 4 | stale `.so` (op missing) on some agent's boot | `hasattr` guard → silent fallback to shipped path; never a crash |
| 5 | the ledger's −2.6 ms assumes 250 GB/s and exactly-half bytes | this note's honest range is −1.8…−2.4 ms at c1; L1 pins the kernel bandwidth and the note will carry the measured number |
| 6 | per-mix 3→1 fusion is a wash (§4.1) | not implemented; the c8 8-row template delivers the equivalent launch reduction safely |

**Interaction with other owners:** lever ① (`b8` weight-sharing) also touches the HC >4-row path;
the 8-row template here is the *prerequisite* they list, so it should be landed behind its own flag
and handed over rather than duplicated. Lever ③ (AR fusion) is disjoint. Nothing here touches the
MoE path.

---

## 9. Ask

1. **Build window** (CPU-only, ~6 min, `infra/build_vllm_gfx906.sh --build`; no GPU): I will send
   the exact diff first; nothing runs while `reval2` serves.
2. Then **one board slot after the build** for: `hc_l1.py` (~5 min, 1 GPU, no boot) + **one**
   `quick_probe.py --attach` e2e (40 s) — either attached to the boot the lead already plans, or a
   single boot of my own (~75 s) if a slot is available. Default-OFF means the first boot is a
   no-op control and its provenance lines (`Model loading took N GiB`, offload line, `GPU KV cache
   size`) are recorded for the +692 MB memory delta.
3. `bench/ppl.py` b1+b8 on the same boot if the session allows (~2-3 min).

---

## Appendix A — one-line answers to 1a-1d

* **1a** fp16 replicated HC = `down/inject [336,10240] + up [10240,320]` ×96 + final
  `[320,10240]+[10240,320]` = **1,302,855,680 B/token/rank, exactly the ledger's number**
  (+1,986,560 B of norm weights, +5.96 MB/token of activations). The file already ships the same
  tensors as Q8_0 (679,608,320 B).
* **1b** `VLLM_QWEN4EXP_GGUF_HC_UP_QUANT` = adapter keeps the *packed* up tensor
  (`gguf_adapters/qwen4_exp.py:79-86,429-441`) + `ReplicatedLinear(quant_config=gguf)`; but that
  removes `.weight`, so the fused native HC op is silently bypassed (5-launch chain). Extending it
  to down/inject touches `hyperconnection.py:231-270` (merged padded module is the untested part)
  and still requires new Q8 kernels; plan instead builds Q8 buffers in
  `process_weights_after_loading` and adds `qwen4exp_hc_mix_q8`.
* **1c** decode runs 3 launches/mix (N combine+norm, D down+inject+silu, U up+gate) ×96 + 1 + 5 =
  **294/step (582 at c8)**; N→D→U are hard cross-CTA dependencies, so 3→1 needs a grid barrier
  whose cost ≈ the launch saving. Safe launch win = **8-row template** (c8: 582→294) + final mixer
  native (−2). All numerics-preserving except the Q8 up-projection's more-accurate accumulation.
* **1d** **(i) Q8**: −1.8…−2.4 ms c1, −3.5…−4.9 ms c8. **(ii) launches**: −0.1…−0.5 ms c1,
  −0.6…−1.3 ms c8. **(iii) both**: **−2.0…−2.9 ms c1 (19.0-19.9 ms, +10-13 %)**,
  **−4.4…−6.2 ms c8**. Target ≥1.5 ms on `step_c1_ms` and ≥4 ms on `step_c8_ms` before claiming
  the lever.

# 42 — HC (hyper-connection) cost: inventory, fuse/quant plan, and the numbers

Owner: `hc-opt` (delegated by `lead`), levers **②** (HC fp16 → Q8) and **④** (HC kernel count)
of [`37_roofline_ledger.md`](37_roofline_ledger.md) §7. Phase 1 = **CPU-only**; no GPU has been
touched (`notes/34`: `reval2` owns the board until handover). Tree `gfx906-opt` @ `a154805d8d`
(phase-1 analysis `6151937bd8`, patches `4a2a5b8f8b` + `da50116705` + `a154805d8d`).

**Status (final for tonight).** All three phases are done: inventory/mechanism/kernel anatomy/gain
table (§§0-6), implementation behind default-OFF flags (commits `4a2a5b8f8b`, `da50116705`,
`a154805d8d`), L0 CPU numerics, on-device numerics and L1 on one MI50.

**The two results that matter:**
1. **Quality: the lever is nearly free.** The GGUF checkpoint already stores every HC projection as
   Q8_0, and repacking the shipped fp16 copy recovers the checkpoint's exact int8 codes and fp16
   block scales (0 mismatches / max |Δw| = 0.0 over 20.0 M blocks = 100 % of the HC mass, §7.1).
   The one new numerical step in the final kernels (q8_0 quantisation of the shared K=320 low-rank
   activation, needed by dp4a) was measured **on device** at **3.3-3.5e-4 relative on the mix
   output** (§10.5) — ~0.03 %, not the 0.5 % L0b upper bound (L0b charged the weight-format change
   to the activation quantisation as well).
2. **Speed: below the gate.** The Q8 down projection halves its kernel exactly (27.9 -> 14.1 us,
   1.98x), but the up-gate kernel is bound by its **2560-CTAs x 1-output-column geometry**, not by
   ALU: fp16 25.2 us, v1 scalar 33.1 us, v2 dp4a 35.7 us. Net chain **-0.10 ms at M=4** (batch-1
   step ~-0.1 ms, the 1.5 ms gate fails) and **-1.91 ms at a padded width of 8** (single 8-row pass
   9.906 vs 11.819 ms; c8 ~55.0 ms, just at the gate). The fix path (quantise the low-rank once
   outside the up kernel, or 4 columns per CTA) is specified in §10.5 and needs one more build
   cycle; the flags stay **default-OFF**. Independently useful pieces: the Q8 down projection
   (1.98x) and the 8-row template for b>=5 (§10.5).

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
5. **This is not a quantisation trade — it is undoing a wasteful fp16 expansion at load.**
   The GGUF checkpoint already stores every HC projection as Q8_0; the loader dequantises it to
   fp16, and the decode kernels then re-read the expanded copy. Repacking the expanded fp16 back to
   Q8_0 recovers **the checkpoint's exact int8 codes and fp16 block scales** (L0, §7.1: 0
   mismatches / max |Δw| = 0.0 over 98.9 M sampled weights), so there is **no quantisation-quality
   cost at all**. The only arithmetic change is that the Q8 up-projection accumulates its dot product
   in fp32 scale × exact integer products where the shipped fp16 kernel uses *fp16 half2 FMA
   chains* (`skinny_gemms_llmm1.cu:139-160`) — i.e. the Q8 path is *more* accurate, diverging from the
   shipped one only by the fp16-kernel noise the model already runs with (~1e-3 relative). That is
   what makes this safe to consider default-ON later; PPL b1/b8 will still be measured, not assumed.
6. **Do not TP-shard HC** — the ledger's arithmetic holds: −1.3 ms of bytes for +6.5 ms of AR.
7. **Measured outcome (L1, one MI50, §10.5):** the down projection halves (1.98x) but the up gate is
   geometry-bound (35.7 us vs fp16 25.2), so the chain is only **−0.10 ms at M=4** and
   **−1.91 ms at a padded width of 8**. Below the c1 gate (1.5 ms), just at the c8 gate (55 ms);
   default-OFF, with the fix path (§10.5) needing one more build. Quality is not the obstacle: the
   on-device activation-quant error is 3.3-3.5e-4 relative (§10.5), ~15x below the L0b bound.
8. **Prefill is not a precision lever** (measured by `moerepack`, §10.4): live fp16 HC prefill GEMMs
   are 335.9 ms = 13.7 % of the 2455 ms step at 60 % of the fp16 roof; the shipped Q8 MMQ path
   `ggml_mul_mat_a8` is 1.77x *slower* on these shapes (595.2 ms). Routing prefill to Q8 was
   drafted, priced and dropped.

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
  that means an atomic spin barrier.

> **Rejected lead, kept so nobody re-spends the day — "fuse the 3-kernel HC chain into 1".**
> 97 mixes × 2 in-mix barriers = **194 grid-wide barriers/step** at a realistic **1-3 µs each =
> 0.2-0.6 ms**, against **194 launches saved = 0.3-1.1 ms** (1.5 µs graph-mode dispatch, up to 5.9 µs
> eager). Net **≈ 0 … −0.5 ms**, with a deadlock-class failure mode if the grid is not fully
> co-resident, and the ledger prices HC's entire share of lever ④ at only 194/1000 × 3 ms ≈
> 0.58 ms anyway. The honest number is "0 to -0.6 ms", **not** the -1.7 ms the raw launch count
> suggests. (The 2-kernel variant is worse than neutral: fusing N into D costs +8.4 MB of L2 reads
> per mix — each of 336 D CTAs recomputes the combine+norm — ≈ 0.3-0.4 ms for one saved launch.)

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

## 6. Implementation (one `_C`/`_rocm_C` rebuild, four default-OFF flags)

**C++ / HIP** — `csrc/rocm/skinny_gemms_llmm1.cu` (+ declarations in `csrc/rocm/ops.h`,
registrations in `csrc/rocm/torch_bindings.cpp`; CMake already lists the file, `CMakeLists.txt:1326`,
so the build footprint is one .cu + one tiny binding TU):

1. `qwen4exp_hc_q8_pack(weight: half[rows,K]) -> uint8[rows, K/32*34]` — load-time-only kernel that
   writes canonical ggml `block_q8_0` (fp16 `d = amax/127`, `q = round(x/d)` clamped ±127, exactly
   `quantize_row_q8_0`). L0 says this reproduces the checkpoint bytes (§7.1).
2. `qwen4exp_hc_q8_dequant(q8) -> half[rows, K]` — the inverse, used only by the optional
   drop-fp16 variant to serve the >8-row (prefill) path.
3. `qwen4exp_hc_mix_q8(residual, block?, injection?, norm, down_q8, up_q8, eps)` — same 3-kernel
   chain and the same rounding points as the fp16 op:
   * N: reuses `qwen4exp_hc_norm_kernel` verbatim (unchanged bytes/numerics);
   * D: `qwen4exp_hc_down_q8<Tokens>` — one CTA per row, 256 threads, 4 lanes per 32-weight block,
     5 blocked iterations over the 320 blocks; per-block `d` applied in fp32, `projected=fp16(Σ)`
     then the same `silu(0.25·projected)` FP16-rounding epilogue; `rows ∈ {320,324,336}`;
   * U: `qwen4exp_hc_up_gate_q8<Tokens>` — one CTA per output column, 64 threads = 4 branches ×
     16 lanes (10 active blocks per branch), fp32 dot, branch reduction over 16 lanes, same
     `fp16(gate)` rounding + `0.25·Σ x_norm·sigmoid(gate)` mix as the fp16 kernel;
   * `Tokens` templated **1..8** (the Q8 accumulators are `Tokens` scalars per lane, so 8 rows is
     cheap — the fp16 kernels' `acc[Tokens][8]`/`acc[Tokens][4]` were also instantiated for 5..8).
4. The fp16 op's `TORCH_CHECK`/switch widened from 4 to 8 rows for the same reason.

**Python** — `vllm/models/qwen4_exp/amd/hyperconnection.py`, all default OFF:

| env flag | effect |
|---|---|
| `VLLM_QWEN4EXP_HC_Q8=1` | in `process_weights_after_loading`, pack the loaded fp16 down/inject (rows 0..323, the 12 pad rows are not checkpoint weights) + up into non-persistent Q8 buffers and route the fused decode op to `qwen4exp_hc_mix_q8`; the fp16 weights stay for prefill/fallback; `hasattr`-guarded so a stale `.so` cannot crash |
| `VLLM_QWEN4EXP_HC_MIX_ROWS8=1` | chunk the fused op at 8 rows instead of 4 (fp16 **or** Q8; requires the rebuild that adds the template, detected via the Q8 op's presence) |
| `VLLM_QWEN4EXP_HC_FINAL_NATIVE=1` | let the final `use_combine=False` mixer use the fused op too (5 → 3 Triton launches; the op already supports `block`-only) |
| `VLLM_QWEN4EXP_HC_Q8_DROP_FP16=1` | after packing, free the fp16 projections (`register_parameter("weight", None)`) and dequantise on demand for the >8-row prefill path; turns +692 MB into **−1.21 GB/rank** vs today at ~+0.1 % prefill cost |

Default env is *byte-identical* to shipped behaviour (fp16 weights, 4-row chunks, Triton final
mixer), so a no-op boot must reproduce 21.95 ms. No changes to `low_latency_gemm.py`, `ops/hc.py`,
the GGUF adapter, the loader or any quant method.

**Tests** — `tests/models/qwen4_exp/test_low_latency_gemm.py`:
`test_hc_q8_pack_is_ggml_round_trip` (pack→dequant→pack is bit-exact, error ≤ half a Q8_0 step),
`test_hc_q8_mix_matches_fp16_with_the_same_weights` (Q8 op vs fp16 op on the same quantised
weights, `atol=2e-3/rtol=1e-3`, the fork's tolerance for the two existing HC paths),
`test_hc_mix_rows8_matches_four_row_chunks` (8-row template bit-identical to two 4-row chunks,
fp16 and Q8).

**Build cost / verification.** Only two TUs change in `_rocm_C`
(`skinny_gemms_llmm1.cu`, `rocm/torch_bindings.cpp`). Both were compiled in-container before the
scheduled combined build (`ninja CMakeFiles/_rocm_C_skinny.dir/.../skinny_gemms_llmm1.hip.o` and
`CMakeFiles/_rocm_C.dir/csrc/rocm/torch_bindings.cpp.o`): clean, no warnings from the new code.
Full rebuild is the shared incremental build (`infra/build_vllm_gfx906.sh --build`, ~6 min, CPU-only).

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

The full-file variant (`scratch/hc_q8_exactness_full.py`) then walked **every HC projection
tensor in all six shards — 290 tensors, 639,631,360 weights, 19,988,480 Q8_0 blocks (100 % of the
HC projection mass, incl. every layer)** — with the same result:

    code_mismatch = 0, scale_mismatch = 0, max_abs(requant - checkpoint) = 0.0, bad_tensors = []

So on this checkpoint the repack is **exactly** the checkpoint weights: no second quantisation,
no weight-level quality delta. What remains is purely the accumulation-order difference of the
up-projection (below), which the L0b chain simulation bounds.

**Chain-level bound (L0b, `scratch/hc_q8_l0b.py`).** Emulating the *actual arithmetic* of both
kernels (fp16 intermediate round-trips, fp32 down accumulation, per-lane fp16 half2-FMA chains in
the shipped up-projection, fp32 integer-scaled dots in the Q8 one) on real checkpoint weights from
layers 0/24/47 + the final mixer, with random fp16 activations, against a float64 reference:

| tokens | shipped vs f64 gold (block_input) | **Q8 vs f64 gold** | Q8 vs shipped |
|---:|---:|---:|---:|
| 1 | 4.82e-4 | **4.21e-4** | 3.67e-4 |
| 4 | 7.02e-4 | **5.84e-4** | 4.10e-4 |
| injection (m=1 / m=4) | 7.60e-4 / 6.67e-4 | **7.30e-4 / 3.69e-4** | 7.56e-4 / 4.86e-4 |

**On-device check (`scratch/hc_v2_gpu_check.py`, after the build).** With weights put through the
pack round trip so both paths see the same numbers, the final kernel pair differs from the shipped
fp16 chain by **`block_input` rel 3.3-3.5e-4 and injection 3-6e-4 at M=1/2/4/8** (`materialized`
exact), and the 8-row template is **bit-exact** against two 4-row chunks. The isolated
activation-quantisation step is therefore ~0.03 % on the mix output, not the 0.5 % of the table
above (L0b compared against fp16-resident weights, so it charged the weight-format change to the
activation quantisation as well). The L0b table is kept as the conservative bound.

So the Q8 chain is **closer to the unrounded reference than the shipped fp16 chain in every case**,
and the shipped-vs-Q8 divergence (the thing PPL would see) is **≤ 4.1e-4 relative** on the
weight-dependent outputs at M=1..4. Compounding is not extrapolated from a synthetic layer stack
(a random block can be made chaotic and is not evidence); the relevant facts are that the
weight-independent residual `materialized` is unchanged, the injection (the scale on the block
output) is a bounded sigmoid, and the divergence enters only through `block_input` at the level
above. The real answer is the measured PPL b1/b8 (§7.4), which the plan still runs.

### 7.2 L1 — kernel timing (needs the board, ~5 min after the build)

New `bench/hc_l1.py`: CUDA-graph replay of the *real* 294-launch decode HC sequence
(97 mixes, the loaded shapes) under fp16 × {4-row, 8-row, 8-row-via-two-4-row-chunks} and
Q8 × the same, tokens ∈ {1,4,8}; plus `torch.profiler` per-kernel device time for
N/D/U. Acceptance for going to e2e: Q8 ≤ 0.65× fp16 for the mix chain at M=1, and the Q8 D/U
kernels ≥ 400 GB/s effective. Runs on one card in the PROBE lane with `wide-gemv`'s
`VLLM_GFX906_Q8_MULTIVEC_WIDE=0`, so the numbers are attributable to this change alone.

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
| 1 | **+692 MB/rank resident** (dual fp16+Q8 storage) — cuts the KV pool by ~0.65 GiB/rank (~10 % of the 586 k-token pool); with ~3 GiB of headroom at TP8 this is a real bite and matters for the 256 k-context service | measured via `quick_probe`'s `kv_tokens`; if it drops, `VLLM_QWEN4EXP_HC_Q8_DROP_FP16=1` is already implemented (frees the fp16 copy, dequantises on demand for the >8-row prefill path, ~+0.1 % prefill) and turns the delta into **−1.21 GB/rank** vs today |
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

## 9. Outcome and what is left

Delivered tonight: inventory/mechanism/counts/gain table (§§0-6), the implementation behind four
default-OFF flags (commits `4a2a5b8f8b`, `da50116705`, `a154805d8d`), L0 weight exactness (§7.1),
L0b chain bound (§7.1), on-device numerics and L1 (§10.5), and the prefill pricing that closed the
prefill half as a pessimisation (§10.4).

**Closed, default-OFF:** `VLLM_QWEN4EXP_HC_Q8` (packed weights + dp4a decode), `_HC_MIX_ROWS8`,
`_HC_FINAL_NATIVE`, `_HC_Q8_DROP_FP16`. They do no harm unset (a no-op boot reproduces the shipped
step) but miss the c1 acceptance gate, so nobody should turn them on as-is.

**Open, in priority order (all need one more build cycle):**
1. up-gate parallelisation: quantise the K=320 low-rank **once outside** the up kernel (97 launches
   per step, +~0.3 ms, or a 32-row cooperative quantiser in the down kernel) and drop phase A, or
   **4 output columns per CTA** (640 CTAs x 256 threads) — target <= 25 us/call (ideally 13-15 us);
   this is the remaining ~2 ms of lever ② at batch 1;
2. then the e2e arm `HC_Q8 + HC_MIX_ROWS8` with `quick_probe.py --attach` + PPL b1/b8 (deprioritised
   by lead tonight in favour of AR/GDN/profiler/scheduler; the env must be set at boot — the flags
   are read in-process);
3. the +692 MB/rank of dual storage is only worth paying if (1) lands: with the fix the recommended
   production arm is `HC_Q8 + HC_MIX_ROWS8 + HC_PREFILL`-free, and `HC_Q8_DROP_FP16` would turn the
   memory delta negative (−1.2 GiB/rank vs today) at ~+0.1 % prefill.

**Constraint for anyone else touching this path:** `HC_MIX_ROWS8` must only be enabled together
with the Q8 kernels — the fp16 8-row template is 1.34x slower than two 4-row chunks (register
spill in `down_vec<8>`, §10.1). And do not TP-shard HC (§6): −1.3 ms of bytes for +6.5 ms of AR.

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

---

## 10. Addendum — first implementation measured (L1), the root cause, and the dp4a fix

*Written at the second build window (2026-12-15 ~00:20), after the v1 patch had been built and
measured on one MI50. Numbers here are device-event / CUDA-graph measurements, not estimates.*

### 10.1 L1 of the v1 kernels: the down projection halved, the up projection went backwards

`bench/hc_l1.py`, 97-mix decode dependency chain (the exact launch structure of one decode step's
HC path), CUDA-graph replay, one MI50, weights 20 KB/MB from `pack()` of the real shapes:

| arm | ms / 97-mix step | effective GB/s of HC weight bytes |
|---|---:|---:|
| fp16, 4-row chunks (**today**) | 5.678 | 229.5 |
| Q8 (v1), 4-row chunks | **5.252** | 129.4 |
| fp16, 8-row via two 4-row chunks (shipped c8) | 11.837 | 110.1 |
| Q8, 8-row via two 4-row chunks | 10.997 | 61.8 |
| fp16, **single 8-row template** | 15.863 | 82.1 |
| Q8, single 8-row template | **9.933** | — |

Per-call kernel time (M=1, profiler): norm 11.1 us; **down fp16 27.9 -> Q8 14.1 us (1.98x, exactly
the byte halving)**; **up-gate fp16 25.2 -> Q8 33.1 us (1.31x *slower*)**.

So v1 delivered only **-0.43 ms/step at c1** (1.9 %) and **-1.9 ms/step at c8** (3.2 %) — below the
1.5 / 4 ms gates. The root cause is not bandwidth, it is instruction shape: the shipped fp16
up-gate kernel accumulates 4 half2 FMAs per lane (4 instructions per 8 weights), while v1's Q8
version did 32 scalar int8->float conversions + FMAs per lane (64 instructions per 32 weights).
At 2560 one-output CTAs the kernel is ALU/latency-bound, so halving its weight bytes made it
slower. The down kernel did not have this problem (fp32 accumulation per element in both versions)
and gained the full 2x.

Second L1 finding, kept as a constraint: **the fp16 8-row template is 1.34x slower than two 4-row
chunks** (register spill: `acc[Tokens][8]` fp32 => 64 registers at Tokens=8). `ROWS8` must therefore
only ever be enabled together with the Q8 kernels; fp16 must keep the 4-row cut-off.

### 10.2 The fix: dp4a up-gate kernel

The up projection is a K=320 dot per (branch, output column). The natural int8 kernel quantises the
**activation** (the 320-wide low-rank vector, shared by all four branches) to q8_0 blocks and uses
`v_dot4_i32_i8`: 8 int32 dp4a + one `dw*dx` scale per lane instead of 64 scalar ops. Shared-memory
phases per CTA (one CTA per output column, 64 threads):

1. phase A: 40 lanes = 10 blocks x 4 quarters quantise the K=320 low-rank vector (per token) into
   10 activation blocks in LDS (`s_qw[token][block][8]` int32 words + one fp16 scale/block);
2. phase B: lane = (branch, block) over 4x10 blocks: 8 dp4a against the packed weight block,
   `acc = dw * dx * sumi` in fp32, 16-lane reduction, gate-mix exactly as the fp16 kernel.

Two correctness bugs in the v1 kernel were found and fixed in the same rewrite, both of which v1
had "got away with" because they are UB rather than deterministic errors:
* the LDS activation blocks are **int32-word aligned** (v1 read int32 out of a byte array);
* the 4-branch sum gather is done with **all lanes active** (v1 called `__shfl_xor` from lane 0
  only; divergent shuffles are undefined, the shipped fp16 kernel does the same thing).
Also: `__dp4a` is **not** a HIP builtin on this ROCm stack — the gguf TUs get it from
`ggml-common.h`; the kernel now carries a local `hc_dp4a` (`__builtin_amdgcn_sdot4` with a scalar
fallback) instead of pulling that header into the skinny-GEMM TU.

Expected from the measured instruction counts: up 33 -> ~13-15 us, chain ~38-40 us/mix =>
**~-2.0...-2.5 ms at c1 and ~-5 ms at c8**; the L1 numbers are recorded in §10.3 when measured.

### 10.3 Numerics of the activation quantisation (L0b, CPU, real checkpoint weights)

The weight path is checkpoint-exact (L0, §7.1); dp4a adds *one* new numerical step, the
activation q8_0 quantisation of the low-rank vector. Emulated against the float64 reference on real
weights (layers 0/24/47 + final, random fp16 activations):

| quantity | M=1 | M=4 |
|---|---:|---:|
| gate-logit max abs error | **0.50** (0.77 % of RMS 18.9) | **0.75** (0.59 % of RMS 9.5) |
| mix output (block_input) rel. error vs shipped fp16 chain | **0.52 %** | **0.55 %** |
| ... vs pure-weight Q8 path (no activation quant) | 0.037 % | 0.041 % |
| shipped fp16 chain's own error vs float64 | 0.048 % | 0.070 % |

So dp4a costs ~10x the pure-weight error and about "one bf16 activation rounding" (~0.4 %) on the
weight-dependent output. It is the same arithmetic every dense and MoE Q8 GEMV in this engine
already performs (Q8_0 x q8_1), but it is a real change: **PPL b1/b8 is the gate before defaulting
the flag ON**, and if it shows a cost the named fallback is per-16 activation scales (halves the
activation step to ~0.25 %, 2 extra fp32 muls per block, no extra bytes).

### 10.4 The prefill half was priced and closed as a pessimisation

`notes/33`/`moerepack` measured the live prefill HC on one MI50 at M=4096: the fp16 GEMM pair is
**335.9 ms = 13.7 %** of the 2455 ms prefill step (down+inject merged 203.1 ms at 13.3 TFLOPS,
up 132.8 ms at 19.4 TFLOPS; 60 % of the 26.4-TFLOPS fp16 roof). Routing the same shapes through
the shipped Q8 MMQ op (`ggml_mul_mat_a8`) costs **595.2 ms (24.2 %) = 1.77x slower**, so the
`VLLM_QWEN4EXP_HC_PREFILL_Q8` reroute was drafted, measured by proxy and **dropped**: precision is
not a prefill lever here, and even a perfect GEMM has only ~136 ms (5.5 % of prefill) of headroom
left. Two corrections from that table belong here: the merged 336-wide down+inject absorbs the
`10240x4` pathology (2116 us merged vs 2207 + 1375 us split), i.e. **padding 324 -> 336 is free**,
and the "0.22 TFLOPS inject" claim only exists in the split form, not in the live path. The
remaining prefill HC lever is work reduction (elementwise chain / layout), not precision.


### 10.5 v2 measured: the up-gate kernel is structural, not ALU-bound — lever-② closes at −0.1 ms c1 / −1.9 ms c8

The dp4a up-gate kernel above was built (`a154805d8d`, `.so` `_C` b4fe2226cb37 / `_rocm_C`
3907faadd49c) and measured on one MI50. **Numerics pass and are better than predicted**:

| check | result |
|---|---|
| decode fp16 vs Q8, `materialized` | bit-exact (weights only enter the block input / injection) |
| decode `block_input` relative error (M=1/2/4/8) | **3.3-3.5e-4** |
| decode injection relative error | 3-6e-4 |
| 8-row template vs two 4-row chunks (Q8) | **bit-exact** on all three outputs |
| prefill MMQ vs fp16 (not shipped, see §10.4) | 5.4e-3 relative |

So the isolated activation-quantisation step costs ~0.03 % on the mix output, not the 0.5 % of the
L0b upper bound: L0b had conflated the weight-format change (fp16 copy -> fp32 dequant) with the
activation quantisation. The quality question for `HC_Q8` is therefore much smaller than feared.

**But the speed target was missed, and the reason is now measured, not guessed.** L1 per call
(97-mix chain, CUDA graph, same harness):

| kernel | fp16 | Q8 v1 | Q8 v2 (dp4a) |
|---|---:|---:|---:|
| norm | 11.1 us | 10.8 | 10.8 |
| down+inject | 27.9 us | **14.1** | **14.1** |
| up-gate (M<=4) | **25.2 us** | 33.1 | **35.7** |

| arm (97-mix HC chain) | ms / step |
|---|---:|
| fp16, 4-row chunks (today) | 5.679 |
| Q8 v1, 4-row | 5.252 |
| **Q8 v2 (dp4a), 4-row** | **5.575** |
| fp16, 8-row via 2x4 chunks (shipped c8) | 11.819 |
| **Q8 v2, single 8-row pass** | **9.906 (-1.91 ms vs c8 today)** |

The down projection still halves exactly as designed (1.98x). The up gate is bound by its *shape*:
2560 CTAs each producing one output column, so each CTA pays a full memory-latency chain (weight
block load -> activation -> reduce -> branch gather) for one value. Replacing 64 scalar ops with 8
dp4a did not shorten that chain; the in-CTA activation mask/quantisation phase (40 lanes, LDS,
`__syncthreads`) added critical-path latency, making v2 slower than v1 at M<=4. Net at batch 1:
**-0.1 ms/step** (v1 was -0.43), i.e. **below the 1.5 ms gate**; at a padded width of 8 the single
8-row pass is worth **-1.9 ms/step** (56.87 -> ~55.0 ms, right at the 55 ms gate).

**What this closes and what remains.** Lever ② as a whole is not a default-ON win on this shape:
the proven pieces are the **Q8 down projection (1.98x, −1.3 ms of the chain)** and the **8-row
template at c5-c8** (−1.9 ms), while the up projection needs a different parallelisation before it
can give the other half. Two candidate fixes, both requiring one more build cycle and neither
attempted in the queue-limited window:
1. **quantise the K=320 low-rank once outside the up kernel** (a 10-block pre-pass, 97 extra
   launches/step ≈ +0.3 ms, or fold it into the down kernel's epilogue via a 32-row cooperative
   block) and drop phase A + its barrier from the up kernel;
2. **4 output columns per CTA** (640 CTAs × 256 threads) so the activation/weight loads and the
   phase-A cost are amortised over 4 outputs and 4-wave CTAs schedule better than 1-wave ones.
The honest next step is L1 on those two variants before any further e2e; the numbers above are the
baseline they must beat (up-gate <= 25 us, ideally ~13-15 us for the full -2.5 ms).

---

## 11. Addendum — the HC prefill GEMMs: B-operand layout (measured 5.0 % prefill, Python-only)

*Found by `moerepack` in the P4 4096-token engine trace, priced by its 1-GPU A/B, implemented in
`hyperconnection.py` behind `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT` (default OFF, M-gated to >= 2048 rows, see 11.6). This is the prefill
half of the HC lever that §10.4 closed as "not a precision lever": it is not precision, it is the
rocBLAS tile selected by the B-operand layout.*

### 11.1 What the trace shows and what the A/B proves

Engine prefill path, per HC mix, M=4096: `_hc_combine_norm` -> down+inject GEMM -> `_hc_silu` ->
up GEMM -> `_hc_gate_mix`. The down+inject call costs **3.66 ms/mix** in the trace (97 calls =
354.7 ms) and the up **1.51 ms/mix** (96 calls = 145.1 ms). The down+inject is **1.7x slower than
the achievable tile for the same FLOPs**, and the only difference is the operand layout.

| arm (M=4096, one MI50, copy included, median of 5) | ms/mix | TFLOPS | % 26.4-TF roof | Cijk kernel |
|---|---:|---:|---:|---|
| **D** `F.linear(x, W[336,10240])` = engine today | **3.768** | 7.5 | 28 | `Alik_Bljk_HHS_BH_MT128x64x16_SE` |
| **D** `torch.matmul(x, W.T)` (non-contiguous B) | 3.778 | 7.5 | 28 | same slow tile |
| **D** `x @ W.t().contiguous()` (**shipped form**) | **2.477** | **11.4** | **43** | `Ailk_Bljk_HHS_BH_MT128x128x16_SE` |
| **D** `x @ WT` pre-allocated row-major `[10240,336]` (ceiling) | 2.133 | 13.2 | 50 | `Ailk_Bljk_HHS_BH_MT128x128x16_SE` |
| D padding test 324 vs 336 | 3.740 / 2.125 | — | — | padding is free |
| D `.t().contiguous()` copy alone (price of the per-call transpose) | 0.362 | — | — | generic strided copy, ~38 GB/s |
| **U** `F.linear(lowrank, W[10240,320])` = engine today | **1.544** | 17.4 | 66 | `Alik_Bljk_HHS_BH_MT128x128x32_SN` |
| **U** `lowrank @ W.t().contiguous()` | 1.571 | 17.1 | 65 | already-fast tile, slightly slower |
| **U** pre-allocated `[320,10240]` (ceiling) | 1.433 | 18.7 | 71 | — |

So: it is the **B-operand memory layout** (contiguous row-major `[K,N]` selects
`MT128x128x16_SE`; the non-contiguous `W.T` selects `MT128x64x16_SE`), not M, not padding, not
`F.linear` itself. Two pitfalls the table settles: non-contiguous `torch.matmul(x, W.T)` is the
*same slow tile* (a silent no-op "fix"), and the up projection already uses the fast tile (a
transposed operand makes it 1.7 % slower).

### 11.2 Shipped choice: option (A), down-only per-call transpose

`x @ W.t().contiguous()` for the **down+inject projection only**, inside the >8-row path
(`_hc_project_down`); the up projection stays `F.linear`; the decode path is untouched (it uses the
fused native op). The transpose is per call (6.9 MB/mix, 0.362 ms/mix) so there is **no resident
transposed copy**: no extra weight memory, no KV-pool change, no `_C` rebuild.

Expected in-engine saving: the trace's 3.66 -> the A/B's 2.477 form, x96/97 mixes = **~-120 ms** on
a 2 455 ms prefill step (**~5 %**); acceptance for the boot is `prefill_4096 >= 1700 tok/s` (from
1666.5, i.e. only -49 ms needed).

Rejected alternatives, recorded with their numbers so nobody re-costs them:
* **(B) cache a pre-transposed row-major down weight** (+661 MB/rank replicated = 6.88 MB x 96):
  saves a further 33 ms (157 vs 124) but cuts directly into the ~3 GiB of KV headroom (lead's
  accounting: ~29 % of the ~584 k-token pool); not worth 33 ms of prefill. If a **fast tiled
  transpose** ever exists at load time the memory question could be revisited — torch's generic
  `W.t().contiguous()` runs at only 38 GB/s, so a per-call cache is not free either.
* **(C) both projections cached**: -167.6 ms for +1.29 GB/rank; the up part buys only 10.7 ms for
  629 MB. No.
* **Non-contiguous `torch.matmul(x, W.T)`**: same slow tile as today, zero win.

### 11.3 Numerics

Identical fp16 inputs and fp32 accumulation; the change is only the rocBLAS tile, hence the K
reduction order. This is the same class of difference the engine already incurs when a shape change
selects another tile. CPU bound (`scratch/l0_gemm_order.py`, fp16 inputs, fp32 accumulation,
one BLAS order vs a 128-wide chunked reduction; M=64, K=10240, N=336): the order-only difference in
fp32 is **3.0e-7 relative (max |d| 4.2e-7)**, and after the fp16 output rounding it is **1.0e-5
relative, max |d| 2.4e-4 = 1 fp16 ulp at the reference RMS of 0.25, with 0.17 % of elements
differing by one ulp**. The boot's c1/c8 unchanged is the acceptance; a greedy/PPL comparison on the
boot is the end-to-end check if one is taken.

### 11.4 Provenance note for the boot row

The boot that measures this arm shows **`bin_stale=1`** by construction: the commit is Python-only
after the `.so` was built, so `_C.abi3.so` mtime is older than the newest commit. The binary is the
same `b4fe2226cb37...`, `git diff a154805d8d..HEAD -- csrc` is empty, and the only engine-code delta
is this default-OFF Python flag; the later `gdn-outproj` rebuild resets the mtime and post-build
boots are `bin_stale=0`. **Result:** boot pending at commit time; the measured row is appended
below once the combined `hc-mmq` boot reports.

### 11.5 The remaining prefill HC cost (not in tonight's scope)

The same P4 trace prices the HC elementwise chain at **94 ms/step**: `hc_combine_norm` 66.8 ms
(95 calls x 0.70), `hc_gate_mix` 25.3 ms (97 x 0.26), `hc_silu` 1.6 ms — ~60 % of their byte roof,
and 95+97+97 launches per prefill chunk. With the GEMM fix the HC prefill total goes from ~594 ms
(24.3 % of the step) to ~470 ms (~19 %); the elementwise chain is then the dominant remainder and
fusing/narrowing it (or the 8-row/pad layout work) is the next contained target after this one.

### 11.6 The ungated flag cost +1.77 ms at c1 / +34-48 ms at TTFT@512 — fixed by an M-gate, validated in the final matrix

The first combined prefill boot (`hc-mmq`: two-flag base + `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` +
`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` (ungated at that point) + `VLLM_GFX906_QSA_PREFILL_NARROW=1` +
`VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`, tree `77f688818c`, 3 passes) measured:

| metric | pre-boot baseline | `hc-mmq` (4 flags, ungated) | delta |
|---|---:|---:|---:|
| prefill_4096 | 1666.5 t/s | **2014.5-2017.1 t/s** | **-425 ms / +20.9 %** (bundle of 3 prefill levers; HC's own share ~-124 ms by L1) |
| step_c8 | 55.58 ms | 55.85-55.97 ms | +0.3 (inside the band) |
| **step_c1** | **21.43 ms** | **23.19-23.21 ms** | **+1.77 ms regression** |
| TTFT@512 | 492.6 ms | 526-540 ms | +34-48 ms |

**What the +1.77 / +34-48 were.** The layout win is a GEMM-tile selection that scales with M, while
the per-call `.t().contiguous()` copy is fixed: at M=512 the whole prefill sequence pays
~0.53 ms/mix x 96 ~= 51 ms of copy while the tile win has shrunk to ~0.2 ms/mix — **break-even is
~1300 tokens**, so the TTFT@512 rise is the copy. The c1 rise matches ~48 weight transposes x
~36.7 us, i.e. one per layer: the ungated flag was reached by a decode-time call to
`_hc_project_down`. The exact caller is **not pinned**: the static gate says
`cudagraph_mode.decode_mode()` for `FULL_DECODE_ONLY` is `CUDAGraphMode.FULL`, decode is captured
via `forward_fn(CUDAGraphMode.FULL)` with `cudagraph_runtime_mode=FULL`, so `_use_native_decode_mix`
should pass at capture and `_hc_project_down` should only be reached by the one `use_combine=False`
final mixer (~0.17 ms); the measurement implies a per-layer non-captured/eager call does reach it
under this config. The gate makes the question moot.

**Fix (commit `e0098e0562`):** the layout path is gated on **`rows >= 2048`**
(`_HC_PREFILL_LAYOUT_MIN_ROWS`), ~0.4 ms/mix of margin over break-even.

**Validated in the final matrix** (`tp8final`, 16-flag bundle: two-flag base + `GDN_OUTPROJ_GEMV` +
the gated `HC_PREFILL_LAYOUT` + `QSA_PREFILL_NARROW` + `FLA_CHUNK_H_TILE=16x4` +
`SMALL_M_GEMV_MAX_M=8`, tree `551bce3909`): aggregated rows

| metric | pre-boot baseline | `hc-mmq` (ungated) | `tp8final` (M-gated, final attach row) |
|---|---:|---:|---:|
| step_c1 | 21.43 ms | 23.19-23.21 ms | **17.867 ms** (ladder 17.89; 17.91/17.87 per rep) |
| step_c8 | 55.58 ms | 55.85-55.97 ms | **52.195 ms** (ladder 52.86-52.97; agg 153.27 t/s) |
| TTFT@512 | 492.6 ms | 526-540 ms | **462.0 ms** (-30 ms vs the 492.6 / 491-493 controls) |
| prefill_4096 | 1666.5 t/s | 2014.5-2017.1 t/s | **2004.7 t/s** (ladder 2008.8) |

The arithmetic closes exactly: `hc-mmq` 23.19 - `GDN_OUTPROJ` 3.48 - the gated copy 1.77 = 17.94,
and the `gdn-outproj`-alone c1 was 17.95. So with the M-gate the layout flag is **c1-neutral**
(the 17.87 is the GDN-outproj arm's own gain plus noise), costs no TTFT@512 (30 ms better than the
492.6 baseline there), and keeps its prefill_4096 share. The c1 attribution is therefore: the
+1.77 was the ungated copy; the M-gate removes it. (The other c1 movement between `hc-mmq` and
`tp8final` is the adopted `GDN_OUTPROJ` lever, not any prefill flag.)

---

## 12. Round 4 — the HC elementwise prefill chain: `combine_norm` was re-reading `block_output` 4× (measured −30.5 ms S2 / −1.02 s P1, bit-exact)

*The last contained prefill lever of the HC family, found after the GEMM-layout fix (§11) and
adopted into the canonical config as `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`. The 94 ms P4 trace
breakdown was `_hc_combine_norm` 66.8 ms (95 calls × 0.70), `_hc_gate_mix` 25.3 (97 × 0.26),
`_hc_silu` 1.6. L1 at the real shapes (T=4096, hidden 10240, HC=4, HC_DIM=2560; graph replay,
15 samples) gives:*

| kernel | shipped ms/call | GB/s (% 769 roof) | candidate | GB/s | saving |
|---|---:|---|---:|---|---:|
| `_hc_combine_norm` | **0.627** | 536 (70 %) | **0.364** (grid=(T,), block once) | 749 (**97 %**) | **0.263 ms/call → −24.9 ms** (95 calls) |
| `_hc_gate_mix` | 0.241 | 782 (~100 %) | — already at the byte roof — | | 0 |
| `_hc_silu` | 0.019 | tiny/launch-bound | — | | 0 |

Scale check, same kernel (all bit-exact): T=2048 0.310→0.188; T=1024 0.150→0.099-0.102;
T=512 0.072→0.056-0.059. Chain at T=4096: **84.8 → 59.8 ms (−29.5 % of the elementwise chain)**.

**Mechanism.** The shipped `_hc_combine_norm` launches `grid=(T, HC)`; each of the four stream
programs loads the *whole* `block_output` row (`block[2560]`) even though it only multiplies it by
that stream's injection scalar → 4 × 21 MB = 84 MB of block reads instead of 21 MB. Its HBM traffic
is therefore 84 (res) + 84 (block×4) + 84 (out) + 84 (y) = 336 MB/call at 536 GB/s. The new
`_hc_combine_norm_fast_kernel` launches `grid=(T,)`, loads `block_output` and `injection` once, and
loops the four streams in registers (same fp32 combine, fp16 round before the norm, same
`[NUM_TILES_PAD, BLOCK_SIZE]` two-axis RMSNorm reduction tree and Gemma `1+w` affine) → 273 MB/call
at 749 GB/s, which is 97 % of the 769 GB/s roof and within 3 % of the 0.354 ms byte floor. **Out and
y are bit-exact** against the shipped kernel (exact fraction 1.0, rel 0.0, max|Δ| 0.0 at
T=512/1024/2048/4096), so the change is numerically invisible.

**Fusion options checked, and why this is the end of the chain:** (a) one kernel for
combine_norm + gate_mix + silu is not possible — the down and up GEMMs sit between
combine_norm → silu → gate_mix, and the activation order in the trace is
`combine_norm → down GEMM → silu → up GEMM → gate_mix`; (b) narrowing: after deduplicating the
block read the kernel is at the byte floor (273 MB/call), and `gate_mix` already runs at ~100 % of
roof; (c) GEMM-epilogue absorption: `gate_mix` could save up to ~147 MB/mix (≈18 ms) if folded into
the up-GEMM epilogue, and combine_norm could fold into the down GEMM (it would remove `y`'s
write+read, ~168 MB/mix ≈ 21 ms), but both require a custom GEMM that beats rocBLAS's 13.2 TF
(down) / 19.4 TF (up) on these shapes — recorded as the follow-up, out of this timebox. `silu`
(1.8 ms total) and `gate_mix` (23.4 ms at roof) are closed.

**Implementation (Triton-only, no rebuild).** `vllm/models/qwen4_exp/amd/ops/hc.py`:
`_hc_combine_norm_fast_kernel` + dispatch in `_hc_combine_norm` behind
`VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1` and **`rows >= 128`** (prefill chunks of 512/1024/2048/4096
were measured; decode rows ≤ 8 keep the shipped `4*N`-program grid, where the single-program grid
would underfill the 60 CUs); `vllm/envs.py` registers both this flag and the existing
`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT`; `tests/models/qwen4_exp/test_hc_ops_amd.py` adds
`test_hc_combine_norm_fast_is_bit_exact` (`torch.equal` on out and y, flag-on vs flag-off, at
T=17/512/1024/2048/4096; 17 rows covers the below-gate no-op). The new kernel is JIT-compiled by
Triton at the first prefill call (~1-2 s during warmup; measured e2e figures are after warmup).
`envs.py` registration removes the "unknown env variable" warning for both HC prefill flags.

**E2E (`tp8hc` boot vs `tp8repack`, FINAL_ENV 15 vars + `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`,
FINAL_FLAGS, `.so ff25938d2c7d`, tree `8ff8970557`, KV 536,707, gate GREEN):**

| metric | `tp8repack` | **`tp8hc`** | delta |
|---|---:|---:|---:|
| step_c1 | 17.956 ms | **17.890 ms** | −0.07 (noise) |
| step_c8 | 52.382 ms | **52.476 ms** | +0.09 (noise; agg 152.45 vs 152.72) |
| prefill_4096 | 2090.69 t/s | **2118.711 t/s** | **+1.34 %** |
| TTFT@512 | 447.912 ms | **445.603 ms** | −2.3 ms |
| TTFT@4096 | 1959.16 ms | **1933.25 ms** | **−25.9 ms** |
| S2 (4096/256, w1+2r) | 1957.9 ms | **1927.4 ms** (1928.8 / 1926.0) | **−30.5 ms (−1.56 %)**, 2125 t/s |
| P1 (131072/1, w0+2r) | 68 137.96 ms | **67 115.1 ms** (67 074.0 / 67 156.2) | **−1022.9 ms (−1.50 %)**, 1953 t/s |

The −30.5 ms S2 is the −24.9 ms L1 saving plus the trace's in-engine overhead (the P4 trace showed
`combine_norm` at 0.70 ms/call vs 0.627 in isolation), consistent with the predicted 1930-1934 ms.
c1/c8 are unchanged as expected (the flag cannot reach decode ≤ 8 rows, and the kernel is
bit-exact). Batch-8 numerics gate: **GREEN**, run as the first measurement of the attach run
(`logs/quick_probe/gate-20261214T220855Z-tp8hc`); the attach row is `results/scoreboard.csv`
label `tp8hc`, utc 2026-12-14T22:09:55Z, `env_sha a9c70667`, trace
`results/quick_probe/20261214T220955259569-attach-8ff89705578c.json`, `bin_stale=0`.
**Adopted** into FINAL_ENV for the canonical config (`VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`); the
unit test was added but not executed on a GPU this round (the boot + gate exercised the real
module; bit-exactness was established by the L1 harness and the gate).

### Round-4 close (canonical row `tp8moe`)

Both round-4 flags were adopted: the canonical env is now **17 vars** (FINAL_ENV 15 +
`VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1` + `VLLM_GFX906_MOE_TWO_PHASE=1`) on the rebuilt binary
**`.so 66b8fb13`** (built from `a1b7c9e9da` + `8ff8970557`), KV 536,707, batch-8 numerics gate
GREEN. Canonical row **`tp8moe`**: c1 17.915 / c8 51.633 / agg 154.94 / prefill_4096
**2137.908 t/s** / TTFT@512 438.727 / TTFT@4096 1915.892 / S2 **1914.15 ms (2140 t/s)** / P1
**66 577.8 ms (1969 t/s)**. The HC-only row `tp8hc` (`.so ff25938d`) stands as measured:
prefill_4096 2118.711 (+1.34 % over `tp8repack`), S2 1927.4 ms (−30.5 ms / +1.64 %); the MoE
two-phase loader added +0.91 % prefill on top (its attribution is in notes/33 §16). **The HC
delta vs `tp8repack` is unchanged** — −24.9 ms L1 over 95 calls, −30.5 ms S2, −1.02 s P1,
bit-exact — and the canonical binary for the final report is now `66b8fb13`.

---

## 13. Round 7 — the c8 4-row chunk-rejoin: chunks write in place (`VLLM_QWEN4EXP_HC_MIX_OUT`), −1.42 ms at c8

*The last glue item in the decode HC path: at a padded width of 8 the rows 5..8 never fit the
4-row fused template, so `_native_hc_mix` splits them into two 4-row calls and joins the three
per-chunk outputs with `torch.cat` (T4's c8 trace: 281.8 chunk cats ~4.5 us = 1.27 ms raw).*

### 13.1 L1 cost breakdown (dev 2, engine-free; `scratch/k7_hc/{l1.py,l1.json}`)

The probe replicates the `_native_hc_mix` glue exactly (slice -> 2x `qwen4exp_hc_mix` -> 3 cats),
CUDA-graph replay, 96 mixes:

| arm (M=8 unless noted) | us/mix | x96 ms | vs current |
|---|---:|---:|---:|
| fp16 2x4 chunks + 3 cats (**current c5–c8**) | 133.1 | 12.78 | — |
| 3 cats alone | 13.0 | **1.25** | cat cost (T4 trace 1.27 ✓) |
| fp16 single 8-row (no cat) | 163.8 | 15.73 | **+2.95** — `down_vec<8>` spill (99.4 us vs 2x27.4) |
| q8 2x4 + cats | 128.1 | 12.29 | −0.49 |
| **q8 single 8-row** (`HC_Q8`+`HC_MIX_ROWS8`) | **103.3** | **9.91** | **−2.86** |
| M1 fp16 single -> M1 q8 single | 33.0 -> 34.8 | | +0.17 ms c1 |

The c8 trace's cat count matches the site count: the decode step calls `_native_hc_mix` 97 times
(96 `combine_and_mix` = 48 layers x attn+mlp HC, plus 1 first-layer `mix` with block=None); all
have rows=8 > chunk=4, so each runs 2 calls + 3 cats -> 96-97 x 13.0 us = 1.25 ms. `_native_hc_mix`
never sees rows > 8 (`_use_native_decode_mix` caps at `_native_hc_mix_max_rows()` = 8), so prefill
(512/4096 rows) never reaches this chunking and takes the combine_norm + GEMM path; rows <= 4
(c1..c4) already take the single-call path (no cats) and are untouched.

**Candidates:** (P4) q8 single 8-row is the biggest c8 win (-2.86 ms) but needs the packed Q8
weights: +0.69 GiB/rank dual storage -> KV 536,707 -> ~485k tokens (-9.7 %) and non-bitwise
(block_input rel 4.3e-4; injection logits rel 0.56 % at M8, 0.98 % at M1) — recorded as a
rejected / round-8 option on the same memory-vs-gain trade that rejected the cached prefill
transpose in §11.2. (P3) fixing the fp16 `down_vec<8>` spill would give ~-2 ms for csrc + a
reduction-order change; not attempted. (P2) `empty`+`copy_` instead of cat is 2 kernels per cat
(6 launches vs 3) -> worse. (P5) no-cat without an out-param is impossible: the op allocates its
own outputs. **(P1, shipped)** out-param csrc: chunks write in place; no cat; kernels/math
unchanged -> bitwise; zero memory; prefill untouched.

### 13.2 Implementation (`5e73433462`, parent `4f16dd6f03`)

- `csrc/rocm/skinny_gemms_llmm1.cu`: `qwen4exp_hc_down_vec_kernel` takes `half* inj_out`; when it
  is non-null the rows 320..323 logits are written to `inj_out[token*4 + (row-320)]` (contiguous
  `[tokens,4]`) instead of `out[token*rows + row]`; `qwen4exp_hc_mix` accepts optional
  `out_materialized/out_block/out_injection` (`nullptr`/None = today's allocate path), validates
  shape/dtype/contiguity of any provided out tensor, uses them when given and returns them.
- `csrc/rocm/ops.h` + `csrc/rocm/torch_bindings.cpp`: the three optional `Tensor?` operands
  (schema defaults `=None`).
- `hyperconnection.py`: `_hc_mix_out_enabled()` (`VLLM_QWEN4EXP_HC_MIX_OUT=1`, default 0); chunked
  `_native_hc_mix` preallocates `out_hidden/out_block/out_injection` and calls
  `op(..., out_hidden[rows], out_block[rows], out_injection[rows])`; for block=None the
  materialized output is the input itself (same values the old cat copied). q8 and
  `HC_MIX_ROWS8` paths untouched; rows <= 4 early-return before the branch.
- `envs.py`: registers `VLLM_QWEN4EXP_HC_MIX_OUT` default False.
- TU-check: `_rocm_C` `torch_bindings.cpp.o` + `_rocm_C_skinny` `skinny_gemms_llmm1.hip.o` compiled
  in the real build tree before the commit (47 s, rc 0). `moe.cuh` untouched.

### 13.3 E2E: control `tp8k7fo` vs treatment `tp8k7f` (same binary `bf98202199a5`, tree `5e73433462`)

Control = 21-var FINAL_ENV; treatment = 21-var + `VLLM_GFX906_MOE_W1_LOOP=8` + `VLLM_QWEN4EXP_HC_MIX_OUT=1`.
Both rows: gate GREEN, `bin_stale=0`, `dirty=0`, KV 536,707 vs 537,151 (+444 tokens = boot spread,
zero memory).

| metric | control | treatment | delta |
|---|---:|---:|---:|
| **step_c8** | 51.662 ms | **50.247 ms** | **−1.415 ms** (agg 154.853 -> 159.213, +2.82 %) |
| step_c1 | 17.908 ms | 17.927 ms | +0.019 ms (guard +/-0.5 ok) |
| prefill_4096 | 2257.435 t/s | 2226.686 t/s | +30.7 ms worse — w1 leg |
| S2 ttft | 1812.0 ms | 1841.0 ms | +29.0 ms worse — w1 leg |
| P1 ttft | 63 149.25 ms | 63 985.8 ms | +836.6 ms (+1.3 %) worse — w1 leg |
| TTFT@512 | 432.845 ms | 435.180 ms | +2.3 ms (noise) |

**HC leg (c8): −1.415 ms, PASS** against the pre-registered Δc8 ≤ −0.8 ms (L1 predicted −1.25 ms;
the trace's 282 cats cost 1.27 ms and there is one saved block=None hidden-slice cat as well).
Attribution by construction: `moe.cuh:820` gates the w1 loop on `ncols_x >= 256 && ncols_y >= 2048`
= M ≥ 2048, so the M=8 decode tier runs the two-phase kernel byte-for-byte and the c8 delta cannot
contain w1; `_native_hc_mix` never sees rows > 8, so `HC_MIX_OUT` cannot reach prefill.
`c1` and `batch1` are bitwise identical between rows (`prompt_ppl 1.2318803027669676` and
`batch1 [1.119467, 1.119467]` identical to the last digit; batch-8 PPL is run-to-run
nondeterministic even across same-binary boots, so it is not a bitwise probe). Gate GREEN both.

**The prefill/S2/P1 deltas are the w1 flag and they are a same-binary regression** (+29 ms S2,
+837 ms P1 against `tp8k7fo`; port-moe's isolated L1 predicted −63…−80 ms). The measurement
script's "ACCEPTANCE: PASS" compared against the stale `tp8k6fo` baseline (S2 1895.6, P1 66 009.6),
not against the same-binary control `tp8k7fo` (1812.0, 63 149.25). **Decision: the HC leg is
adopted on its own; `MOE_W1_LOOP` is withheld** (absent from the canonical env) pending port-moe's
diagnosis of the in-engine reversal. The canonical candidate row is **`tp8k7hc` = 22 vars**
(21-var FINAL_ENV + `VLLM_QWEN4EXP_HC_MIX_OUT=1`), expected c8 50.247 / c1 17.927 with
prefill / S2 / P1 at the `tp8k7fo` control values (2257.4 / 1812.0 / 63 149.25); the `tp8k7f` row
above already measures the HC leg cleanly because the w1 flag is inert at M=8 and HC is inert at
prefill. The round-7 `tp8k7ar` arm then adds the custom push-AR flags on top of `tp8k7hc`.

*Note for the round-7 report: the HC leg is a glue-only win — the c8 HC cost drops by ~1.4 ms
without touching any kernel, memory, KV or prefill; the geometry-bound up-gate (§10.5) and the
packed-Q8 memory trade (P4) remain the open HC items.*

### 13.4 Rows in — canonical `tp8k7hc`; w1 withheld; AR boot hung

**`tp8k7hc` = 22-var canonical** (21-var FINAL_ENV + `VLLM_QWEN4EXP_HC_MIX_OUT=1`; env_sha
`836f9f04`; same b3 binary `bf98202199a5`; tree `b34dc56dd8`; gate GREEN 10:48:49; KV 537,151):
**c1 17.892 / c8 49.889 / agg 160.356 / prefill_4096 2260.3 / TTFT@4096 1812.4 / TTFT@512 432.7 /
S2 1811.9 / P1 63 184.95**. Against the `tp8k7fo` control (c1 17.908 / c8 51.662 / agg 154.853 /
prefill 2257.4 / S2 1811.95 / P1 63 149.25):

| metric | control | `tp8k7hc` (HC only) | delta |
|---|---:|---:|---:|
| step_c8 | 51.662 ms | **49.889 ms** | **−1.773 ms (−3.43 %)**; agg 154.853 → **160.356 (+3.55 %)** |
| step_c1 | 17.908 ms | 17.892 ms | −0.016 ms (flat; bitwise) |
| prefill_4096 | 2257.4 t/s | 2260.3 t/s | unchanged (noise) |
| S2 / P1 | 1811.95 / 63 149.25 ms | 1811.9 / 63 184.95 ms | unchanged (+35.7 ms P1 = noise) |
| KV | 536,707 | 537,151 | +444 tokens (+0.08 %, boot spread) |

`tp8k7f` (w1+HC diagnostic, c8 50.247, Δ −1.415) and `tp8k7hc` (HC only, c8 49.889, Δ −1.773) both
pass the pre-registered Δc8 ≤ −0.8 ms leg; the 0.36 ms spread between them is boot-to-boot c8 noise
(±0.35 ms across the round's boots). The HC effect is a little stronger than the L1-predicted
−1.25 ms on the attach cell: the c8 trace's cat cost was 1.27 ms and the out-param path also
removes the block=None hidden-slice cat, so 1.4–1.8 ms in-engine is consistent; the canonical
number is the `tp8k7hc` row above. `prompt_ppl 1.2318803027669676` and batch-1
`[1.119467, 1.119467]` are identical to the last digit between control and `tp8k7hc` (the new
path is bitwise); `tp8k7hc`'s gate D first-divergence `[4,4,4,4,4,4,4,4,4,22,22,24,24,24,49,49]`
has the same batch-1-vs-batch-8 greedy tie-flip `4`s as canonical `tp8k6f`
(`[4×10, 22×4, 29, 29]`); the gate's healthy rule is 4–61 and it is GREEN (the `tp8k7f` arm had
21–29).

**w1 withheld:** `MOE_W1_LOOP=8` was a same-binary e2e regression (+25–31 ms prefill/S2, +837 ms
P1 vs the `tp8k7fo` control) despite the −63…−80 ms/48L isolated op-level L1; the flag is absent
from the canonical env and its diagnosis/reversal record is in notes/33 §20 + notes/51 §5.

**AR not adopted:** `tp8k7ar` (24-var = 21 + HC + `CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1`)
hung at engine startup (normal load 165.2 s, lazy-init line once, `shm_broadcast` stalls, never
served; killed) → no AR row; the HC-only `tp8k7hc` row is the canonical row (notes/45
§11.7/§11.8). Round-7 canonical = **22 vars**, binary `bf98202199a5`, tree `5e73433462` + docs.

### 13.5 Round-7 close

**Canonical row `tp8k7hc`** (22 vars = 21-var FINAL_ENV + `VLLM_QWEN4EXP_HC_MIX_OUT=1`; env_sha
`836f9f04`; `.so b3 bf98202199a5`; tree `b34dc56dd8` (docs-only §13 on `5e73433462`); KV 537,151;
gate GREEN 10:48:49): **c1 17.892 / c8 49.889 / agg 160.356 / prefill_4096 2260.342 /
TTFT@512 432.708 / TTFT@4096 1812.115; S2 1811.6/1812.2 → 1811.9 ms; P1 63,154.6/63,215.3 →
63,184.95 ms.** vs control `tp8k7fo` (21-var, same b3: c1 17.908 / c8 51.662 / agg 154.853 /
prefill 2257.435 / TTFT@4096 1814.449; S2 1811.95; P1 63,149.25): **Δc8 = −1.773 ms (−3.43 %),
agg +5.503 (+3.55 %) → PASS**; c1 −0.016 flat; prefill +0.13 %; S2 −0.05 ms; P1 +35.7 ms noise;
KV +444 tokens within boot spread. Bitwise: `prompt_ppl 1.2318803027669676` and batch-1
`[1.119467, 1.119467]` identical to the last digit between control and `tp8k7hc`.

The HC c8 gain across the two same-binary arms is **−1.42…−1.77 ms** (`tp8k7f` w1+HC −1.415 vs
`tp8k7hc` HC-only −1.773; boot-to-boot c8 spread ±0.35 ms) — stronger than the L1-predicted
−1.25 ms on the attach cell (attach-order caveat: the L1 counted only the 1.27 ms of cat kernels,
while the out-param path also removes the block=None hidden-slice cat and per-chunk allocation
overhead). `--check` c8 band re-pinned to **49.2–50.9 ms** (was 51.0–53.5) on the canonical row.
w1 (`MOE_W1_LOOP`) is withheld (e2e negative vs same-binary control: prefill/S2/P1 +25–31 ms /
+837 ms); `tp8k7ar` failed at capture → AR not measured; round-7 canonical = **22 vars**.

---

## 14. Round 8b — HC decode kernels at c8: kill the 250 GB/s ceiling (`VLLM_QWEN4EXP_HC_MIX_FAST`), −1.4→−4.9 ms

*Decode-first re-prioritization: the c8 HC block was 11.48 ms (23 % of the c8 step; ~9.7 ms after
the P1 out-param fix) for ~1.5 GB of weights = ~150 GB/s effective vs ~440 GB/s at c1. The
question for round 8b was the kernels themselves, not the geometry. Attribution showed the c8
cost is the 4-row template run twice: norm launch overhead ×2, down instruction-issue bound, up
shfl+epilogue bound; and that an 8-row single call with reworked kernels reaches 68.5 µs/mix
(−4.9 ms projected).*

### 14.1 P4 (packed Q8 8-row single call) — re-evaluated, NO-GO, kept as a documented fallback

Round 7 rejected P4 on a *prefill* memory trade. Under decode-first the trade was re-priced:
`HC_Q8=1; HC_MIX_ROWS8=1` = q8 8-row single call, −2.86 ms vs the **cat** baseline (133.1 µs/mix),
but **P1 already banked the cats**: vs `tp8k7hc` (out-param, no cats, ~120 µs/mix) the incremental
gain is kernel-only: q8 single 103.3 vs fp16 2×4 kernels ~120 → **≈ −1.6 ms** (c8 ~48.1–48.4,
agg ~165–166), c1 +0.17 ms (q8 rows=1), KV 537k → ~485k (**−9.7 %**, 2.05× → ~1.85× of 262k),
numerics non-bitwise (block_input rel 4.3e-4, injection logits 5.6e-3 — 10× worse than the fp16
fast down chain below). **Decision: NO-GO for the boot** — +1.6 ms c8 for −9.7 % KV + non-bitwise
+ a boot slot is dominated by the kernel path; recorded as a round-8 fallback (revisit only if the
kernel path stalls and the last +3 % agg is wanted). Comment corrected: the round-7 "−2.86 ms" was
vs the cat baseline and must not be double-counted on top of P1.

### 14.2 Attribution (method in `scratch/k8_hc/efficiency.md`)

`torch.profiler` segfaults in this container (RC 139) and its graph-replay per-call numbers were
unreliable (undercounted events, inflated small kernels; sum-of-kernels > chain) — superseded by a
standalone HIP harness running the **shipped kernels verbatim**, which matches the engine chains
(c1 8.5+11.4+13.6 = 33.5 vs 33.0; c8 2×(8.5+27.5+26.8) = 125.6 vs ~120 out-param).

| stage | µs/mix at c8 (2×4) | finding |
|---|---:|---|
| norm (×2) | 17.0 | **8.5 µs flat for 4–32 CTAs**; `norm_min` (loads+writes only) 8.2 → fixed launch/latency cost; 2 chunks pay it twice |
| down (2×down<4>) | 55.0 | **instruction-issue bound**: 2 cvt + mul + add per product (~520 instr/thread at T=4), not memory; down<8> 98.5 µs (spill); x re-read 336× from L2 |
| up (2×up<4>) | 53.6 | loads+FMA = **10.5 µs** (6.55 MB at the 606 GB/s read floor; 772 GB/s peak) → **9.2 µs shfl butterfly** (96 wave-shfl/lane × 2560 CTAs; ~4 cycles/wave-shfl) + **8 µs lane-0 sigmoid epilogue**; up<8> 69–71 µs |

c1: norm 8.5 + down<1> 11.4 (605 GB/s, at floor) + up<1> 13.6 (480 GB/s) = 33.5 µs — c1 is
memory-floor bound; the only big c1 win would be removing norm/launch overhead, so the fix is
scoped to rows == 8 (c1..c4 stay bitwise).

### 14.3 Prototypes (µs per kernel call, T=8 unless noted)

| design | shipped | prototype | verdict |
|---|---:|---:|---|
| down 2 rows/CTA, half2 chain, k unroll 1 | 98.5 (down<8>) / 55 (2×down<4>) | **31.2** | shipped; silu rel 3.6e-4 / logit rel 4.1e-4, 49 % bit-exact |
| down 2 rows/CTA, fp32 (`down_r2`) | 98.5 / 55 | 54.2 | near-bitwise (7e-6, logits exact); fallback |
| up 2 cols/CTA, 8 j-slices × 4 branches, 3-step shfl (`up_2col`, u2) | 71.3 (up<8>) / 55.6 (2×up<4>) | **28.9** | shipped; bit_exact 0.9999, rel 1.5e-6 |
| up epilogue-parallel only (`up_epi4`) | 27.8 (T=4) | 23.5 | T=4 −15 %, T=1 −19 %; T=8 spills — not needed |
| up 8 cols/CTA (`up_v3/v3b`) | 71.3 | 56–90 | rejected: 320 CTAs = 5.3 warps/CU → latency-bound |
| up branch-parallel (`up_branch/up_jb`) | 71.3 | 40–52 | T=8 only; T≤4 worse |
| up col-per-lane (`up_col`) | 71.3 | 73–137 | rejected: 160 CTAs, uncoalesced weight |
| down 4 rows/CTA (`down_r4`), k-unrolled (`down_u`) | — | worse | spill / codegen |

Lessons: (1) **occupancy dominates** — keep ~21–42 warps/CU; (2) **shfl is the up tax** (~4
cycles/wave-instr): covering 40 halves and 4 branches per lane-pair cuts wave-shfl 4× (24·T →
5·T) while 1280 CTAs keep ~21 warps/CU; (3) **down is conversion-instruction bound**: the half2
`hmul2/hfma2` chain (4 ops per 8 products) replaces ~24 scalar cvt/mul/add with fp16 product
rounding only; (4) don't unroll both k and token loops (spill).

### 14.4 Shipped fix (`ad93e09ac2`, parent `30279a0e0b`)

`VLLM_QWEN4EXP_HC_MIX_FAST=1` (default OFF): `_native_hc_mix` uses chunk = 8 for rows == 8 only
(one 8-row call; no 4+4 split, no cat); `qwen4exp_hc_mix` dispatches tokens == 8 to
`qwen4exp_hc_down_fast_kernel<8>` (2 rows/CTA, half2 chain, fp32 accumulate, injection via
`inj_out`) and `qwen4exp_hc_up_gate_fast_kernel<8>` (2 cols/CTA, 8 j-slices × 4 branches, 3-step
8-lane shfl, j==0 epilogue); norm is the unchanged kernel on 8 rows. Rows 1..7 keep the shipped
kernels and chunking → **c1..c4 bitwise identical, prefill untouched**; default OFF keeps the
shipped path byte-identical. TU-check green off-tree (`scratch/tu_check.sh`, 60 s); no ops.h /
torch_bindings changes; only `skinny_gemms_llmm1.cu` recompiles.

Projected: 8.5 + 31.2 + 28.9 = **68.5 µs/mix vs 120** → **−4.9 ms c8** (49.9 → ~45.0, agg 160.4
→ ~180). Numerics: c1..c4/prompt_ppl/batch1 bitwise; c8 uses the fast path: down-chain rel 4e-4
on silu/logit rows → block_input rel ~1e-4, injection logits ~4e-4 (10× better than P4-q8's
injection); up rel 1.5e-6; gate expected GREEN.

**Op-level A/B on the built b5 `.so`** (`08a1f5cf5b5c`, installed `vllm-0.1.dev12702+gcc5d4abd2`
= HEAD `cc5d4abd27`; `grep -c qwen4exp_hc_up_gate_fast_kernel` = 5, `..._down_fast_kernel...` = 5;
pre-patch 0/40): canonical 2×4 out-param **117.74 µs/mix** → FAST-on single-8 **58.58 µs/mix**
(CV 0.2 %), shipped single-8 162.88 → **Δ −59.17 µs/mix = −5.68 ms c8** (in-graph the single call
has no inter-kernel gaps, so it beats the standalone −4.9 projection). Numerics on the real ops:
rows=1 and rows=4 **bitwise identical** on/off; rows=8 materialized bitwise, block_input
**rel 9.9e-5** (max_abs 9.8e-4, 0.94 bit-exact), injection **rel 4.9e-4** (max_abs 3.9e-3, 0.41
bit-exact); FAST-off single-8 vs canonical 2×4 out-param **bitwise identical** (all three) → the
only numerics delta in the pair is the fast down chain.

### 14.5 Boot A/B on the clean 23-var base: control `tp8k8df` vs treatment `tp8k8fast` (24-var)

*The pair ran on b5 `.so` `b87f2ebbde25` / tree `36d62dc12c`; control = 23-var canonical env
(`env_sha 5d997c40` — the `tp8k8w1f` env on b5); treatment = the exact same env + one var:
`VLLM_QWEN4EXP_HC_MIX_FAST=1` (`env_sha 5d544910`). Env verified from
`logs/ab/server-tp8k8fast-8100.log.meta.txt` (24 vars, `...VLLM_GFX906_MOE_W1_LOOP=192;VLLM_QWEN4EXP_HC_MIX_FAST=1`,
no GDN_DEC_V2_T8 / GDN_GROUPED_MV / QSA_QKV_MV / QSA_PREFILL_HIP; `docker inspect` at boot too).
**Witness-grep lesson:** `measure.out`'s env-witness grep lists `HC_MIX_OUT` but not
`HC_MIX_FAST`, so the first read of the treatment log looked like it was missing the flag; the
`logs/ab/*.meta.txt` `env_delta` + `env_sha` are the authoritative witness. `tp8k8fast`'s 13:22
row was first mis-labelled as a 26-var run for that reason; it is the valid 24-var HC treatment.*

| metric | control `tp8k8df` (23-var) | **treatment `tp8k8fast` (24-var)** | delta |
|---|---:|---:|---:|
| **step_c8** | 50.609 ms | **45.484 ms** | **−5.125 ms (−10.13 %)** — HC leg PASS (gate −2.5) |
| agg c8 | 158.075 tok/s | **175.886 tok/s** | +11.26 % |
| step_c1 | 17.903 ms | 17.896 ms | −0.007 ms (flat; rows 1–4 bitwise) |
| prefill@4096 | 2373.181 t/s | 2372.29 t/s | −0.04 % |
| TTFT@512 | 432.071 ms | 432.882 ms | +0.19 % |
| S2 ttft | 1729.3 ms (1728.5/1730.1) | 1727.6 ms (1729.7/1725.5) | −0.10 % |
| **P1 ttft** | 60 444.1 ms (60409.7/60478.4) | 66 858.7 / 60 505.4 → mean +5.36 % | **rep0 outlier** (+10.6 %; rep1 +0.10 %) — HC_FAST is inert at prefill rows (>8 never enters `_native_hc_mix`), so P1 must match; re-boot `tp8k8fast2` for a clean P1 row (see 14.6) |
| KV | 537,151 | 537,151 | identical |
| gate | **GREEN (E-red first attach 12:43:40 → same-boot retry 12:44:25 GREEN)**; prompt_ppl 1.2318803027669676, batch1 [1.1195, 1.1195] | GREEN (E-red first attach 13:20:38 → same-boot retry GREEN); prompt_ppl + batch1 **bitwise identical**; batch8 ppl 1.063–1.294 healthy; D [4×10, 22×6] (4–22, healthy) | — |

Gate details: the control `tp8k8df` and the corroborating `tp8k8fast` boot each showed the known
stochastic **E-red-once → same-boot re-run GREEN** pattern: control first attach gate dir
`gate-20261215T044340Z-tp8k8df` (12:43:40): stream 5 char-run ' '×12 + 6-gram ' '×28 → retry
`044425Z` (12:44:25) GREEN; fast first attach `052038Z` (13:20:38): stream 1 char-run ' '×12 →
retry `052120Z` GREEN. E red is not a treatment effect (it occurred on the control too), and it
is not specific to the fast path: the clean re-run `tp8k8fast2` was coherent and GREEN on its
first attempt (`053307Z`), as was b6 `tp8k8qhipfo` (`055202Z`); the only E-red first attaches in
the boot logs are `tp8k8df` and `tp8k8fast` (0 in the b4/b3 boots; notes/38 §13.12 — round-9
E recalibration + N=20 b4-vs-b5 stress). batch-8 PPL is run-to-run nondeterministic across
same-binary boots (as in round 7), so the bitwise probes are prompt_ppl + batch1, which are
identical. rows=1/4 are bitwise identical on/off (see 14.4); rows=8 is the fast path: materialized
bitwise, block_input rel 9.9e-5, injection rel 4.9e-4 — on the clean runs the gate was GREEN with
batch-8 healthy and D in the healthy band, i.e. the fast down chain's fp16-product rounding is
benign.

**HC leg: PASS** — c8 −5.125 ms (−10.13 %) on the clean 23-var base, c1 bitwise/flat,
prefill/S2/TTFT@512 within noise, KV identical, gate GREEN. Op-level A/B predicted −5.68 ms from
117.74→58.58 µs/mix; the engine row gives −5.13 ms (canonical 2×4 in-graph is a bit cheaper than
the isolated 117.74, and boot-to-boot c8 spread is ±0.3–0.5 ms).

### 14.6 Clean re-run `tp8k8fast2` (same 24-var env) — P1 confirmation, canonical row

`tp8k8fast2` (same 24-var env `5d544910`, b5 `.so b87f2ebbde25`, tree at boot `27442c24ce`;
`VLLM_QWEN4EXP_HC_MIX_FAST=1` in `logs/ab/server-tp8k8fast2-8100.log.meta.txt`):

| metric | control `tp8k8df` | **`tp8k8fast2`** | delta |
|---|---:|---:|---:|
| **step_c8** | 50.609 ms | **44.717 ms** | **−5.892 ms (−11.64 %)** — PASS (gate −2.5) |
| agg c8 | 158.075 tok/s | **178.903 tok/s** | +13.18 % |
| step_c1 | 17.903 ms | 17.924 ms | +0.021 ms (flat; rows 1–4 bitwise) |
| prefill@4096 | 2373.181 t/s | 2372.242 t/s | −0.04 % |
| TTFT@512 | 432.071 ms | 431.777 ms | −0.07 % |
| S2 ttft | 1729.3 ms (1728.5/1730.1) | 1728.4 ms (1727.7/1729.1) | −0.05 % |
| **P1 ttft** | 60 444.1 ms (60409.7/60478.4) | **60 473.75 ms** (60449.1/60498.4) | **+0.05 %** (clean; the `tp8k8fast` rep0 outlier was a one-off) |
| KV | 537,151 | 537,151 | identical |
| gate | GREEN; prompt_ppl 1.2318803027669676, batch1 [1.1195, 1.1195] | GREEN **first attempt**; prompt_ppl + batch1 **bitwise identical**; batch8 ppl 1.061–1.220 healthy; D [21×10, 22, 22, 24×4] (healthy 4–61); E all coherent | — |

**HC leg verdict: PASS.** Two same-binary runs of the treatment agree within boot spread
(`tp8k8fast2` c8 44.717 / `tp8k8fast` 45.484; control 50.609 → **−5.1…−5.9 ms, −10.1…−11.6 %**;
agg 158.1 → 175.9–178.9, +11.3–13.2 %); op-level A/B predicted −5.68 ms. c1 flat/bitwise,
prefill/S2/P1/TTFT@512 within ±0.1 %, KV identical, gate GREEN (prompt_ppl + batch1 bitwise;
batch-8 healthy; D healthy; E coherent on the clean run — the E-red-once→retry-GREEN pattern
occurred on the control `tp8k8df` too, so it is sampling noise, not a treatment effect).
**Round-8 canonical = 24 vars** = the 23-var b5 base + `VLLM_QWEN4EXP_HC_MIX_FAST=1`
(`tp8k8fast2`; b5 `.so b87f2ebbde25`).

Provenance caveats (stated for the record; the A/B is valid): both rows run the **same binary**
(`binary_c b87f2ebbde25`, `.so 08a1f5cf5b5c` built 12:33:08; fast symbols 5/5, checked by grep and
exercised by op A/B). `tp8k8fast`/`tp8k8fast2` rows show `bin_stale=1` / `csrc_dirty_since_build=1`:
`csrc/rocm/qsa_prefill_hip.cu` was touched at 13:10 by the deferred QSA-HIP probe — **content
identical to HEAD** (`git diff 36d62dc12c..HEAD -- csrc vllm` is empty; the QSA-HIP change is not in
the build and not in the canonical env); `tp8k8fast2`'s `dirty=1` is a docs file being written at
boot time (HEAD `27442c24ce`; engine sources identical to the build). The control `tp8k8df` row
(`sha 8f93355758`, clean, `bin_stale=0`) is the same binary and the same 23-var env (`5d997c40`).

**`--check` band to re-pin** (bench/quick_probe.py, owner to edit): canonical c8 is now 44.717 →
`step_c8_ms` band **43.8–45.6** (tp8k8fast 45.484 inside; control tp8k8df 50.609 fails by design),
`agg_c8_tok_s` 8000/45.6–8000/43.8 = **175.4–182.6**; source: `tp8k8fast2` 44.717 / `tp8k8fast`
45.484, noise ±0.4 ms.

### 14.7 Round-8b close — what is left in HC

- **Shipped & adopted:** `VLLM_QWEN4EXP_HC_MIX_FAST=1` (`ad93e09ac2`; c8 single-call 8-row fast
  kernels) → c8 50.6 → 44.7 (−5.9 ms), agg +13 %; c1..c4 bitwise; prefill untouched; zero extra
  memory. Together with round-7 P1 (`HC_MIX_OUT`) the c8 HC traffic went from 11.5 ms to ~5.7 ms
  (97 mixes × ~59 µs) at the same weights, i.e. **~150 → ~300 GB/s effective** (still below the
  606–772 GB/s read roof; the remaining gap is the shfl/epilogue in up and the 2-row x re-read in
  down).
- **P4 (packed Q8 8-row single call):** rejected/fallback (§14.1): its incremental gain over the
  fast fp16 path is now ~zero on c8 kernels (q8 single was 103 µs/mix vs fast fp16 58.6), so it is
  **obsolete** except as the KV-shrink option (−9.7 % KV, non-bitwise) — round-9 decision on the
  memory trade alone, using the **q8 fast kernels** if ever pursued.
- **c1:** memory-floor bound (norm 8.5 flat + down 11.4 at 605 GB/s + up 13.6); a c1 win needs the
  norm kernel/launch count removed (e.g. fuse norm into down or drop the separate norm launch),
  not the up/down kernels — c1 stayed bitwise by design in round 8b.
- **Next kernel targets:** up_2col at other token counts (T=1..7; `up_2col T=4` 21.5 vs 28.1,
  T=1 was worse in the 40-lane layout so it needs a per-T choice); down_r2 fp32 variant if a
  near-bitwise path is ever needed (54.8 vs 31.2); norm fusion/removal; and a q8 fast up-gate
  using the `up_2col` layout (the old q8 up-gate 62.8 µs at T=8 was 104 GB/s — geometry-bound).

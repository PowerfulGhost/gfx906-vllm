# 02 — Measured baseline: the fork's own reported numbers, with exact conditions

Source: commit messages of `gfx906-opt` @ `9e8fd6141` (base `c7fc50941`). **Every number here is quoted from a
commit message, not re-measured by us.** Format: `value` (condition). Where the fork retracted or re-measured a
number, both the original and the retraction are listed, and the retraction is the one to use.

Use this file as the cross-check table for our vLLM numbers: for each technique there is a "what to compare
against" line.

---

## 0. The fork's measurement protocol (needed to read the numbers correctly)

Repeated verbatim across the commit messages:

| Item | Value |
|---|---|
| A/B shape | **interleaved palindrome** (ON OFF OFF ON) on the *same build*, or two builds compared in the same session |
| Repetitions | `-r 3` (later `-r 6`/`-r 8`); each arm's individual values are printed, not just the mean |
| Acceptance | "min(ON) > max(OFF)", i.e. effect must clear the per-arm σ |
| PPL acceptance band | **±0.23** on `-b1` / `-b8` perplexity vs the reference arm |
| Bitwise claims | greedy 32-token md5, `--temp 0 --seed 1`; "cmp IDENTICAL" |
| Common flags | `-ngl 99 -fa on -ctk f16 -ctv f16 -sm layer`; `-lm mmap` (fast load, higher noise) or `-lm dio` (4× slower load, lower noise) |
| Noise floor | `-lm mmap` single-arm σ ≈ 0.4–0.9 t/s on ~45 t/s, i.e. **~1–2%**; `-lm dio` lower |
| Hardware | 8× AMD Instinct MI50 32 GB (gfx906), all PCIe 2 hops, no XGMI; ROCm 7.14 in-container; kernel 6.12.113-p2p |

Two measurement-cost data points, useful for planning our own sweeps: "Validation cost per tg128 arm:
146 s (dio) / 62 s (mmap) → 34 s" after the parallel repack; "a 12-arm interleaved A/B drops from 29.5 min to
7.2 min".

---

## 1. T1 — repack group

### 1.1 Incremental type admission
Build `831239776`. Model **Qwen3.8-Flash-Next-UD-Q4_K_XL** (103.7 GiB, i.e. the Q4_K_XL quant, *not* our Q8_0);
8× MI50 gfx906; `-sm layer`; `-lm dio`; `pp512/2048/4096 -n 128 -r 3`; control = same build with `--repack 0`.

| Arm | pp512 | pp2048 | pp4096 | tg128 |
|---|---|---|---|---|
| repack off | 337.2 | 850.3 | 1092.1 | 34.50 |
| + Q4_K (44.6% of bytes) | 343.8 | 878.1 | 1122.0 | 34.63 (**+2%**) |
| + Q5_1 (20.4%) | 367.7 | 938.7 | 1198.9 | 35.55 (**+9%**) |
| + Q8_0 (5.1% of bytes, 503 tensors) | **451.3** | **1161.6** | **1468.4** | 35.26 (**+34%**) |

"Adding this model's remaining types (IQ4_NL, Q5_K, 1.2 GiB) instead costs about 2% at pp2048/4096 (measured
twice, reproduced when reverted), so they stay out". "Token consistency: greedy 32-token generation is
byte-identical with the repack on and off (`llama-cli --temp 0 --seed 1`, two on-runs)."
**Under `-sm tensor` the repack was inert at this commit**: `539.1/519.2 vs 538.9/517.7` with it off — later fixed
by `2f2fbfcde` (meta device now exposes the members' extra buffer types).

> **Cross-check for vLLM**: the pp4096 change (1092 → 1468 t/s) is the *only* large, low-noise number in the whole
> fork. If our Q8_0 prefill is not within ~1.35× of a dequantised/bf16 reference at pp4096, the Q8_0 GEMM path is
> the gap, not the kernels.

### 1.2 Group-level (the number the fork ships as "T1")
Build `dac598fff` (merge), 8× MI50, `-lm mmap -n 128 -r 3 -ngl 99 -fa on -ctk f16 -ctv f16 -sm layer`, kill =
all T1 sub-switches off.
`tg128 ON 36.316 t/s → OFF-KILL 34.849 t/s = **+4.21%**`.
Cleanup laziness axis: "cleaned 36.214 vs raw 35.550 = **+1.87%**（整理没变慢）".
Correctness: greedy 32 tok md5 four arms all `bf8b6468af0bd6645719854d69e263de`; PPL b1/b8 `3.3624 ± 0.22862` /
`3.3935 ± 0.23419` identical per character across arms.
Witnesses (`-v`, 4-token decode): ON shows 24 × `gfx906-repack: repacking` + 1 × `[repack-moe-fusion]` +
1 × `[repack-down-reduce]` + 16 × `_Repacked model buffer size`; the OFF arm has zero fusion witnesses.

### 1.3 Parallel host repack (`e69a554e6`)
| Metric | Before | After |
|---|---|---|
| model load (`-sm layer`, repacking on) | 51 s | **23 s** |
| of which the byte shuffle | 41 s | — |
| `--repack 0` load (no shuffle) | 9.9 s | 9.9 s |
| tg128 | 45.063 | 45.051 (−0.03%) |
| validation cost per tg128 arm | 146 s (dio) / 62 s (mmap) | **34 s** |
Default 16 threads ("32 was not faster on the 32c/64t EPYC"). Output bytes unchanged: PPL `-b1
4.1982 ± 0.22638` both sides, greedy text bit-identical.

### 1.4 Fused up/gate GLU mat-vec (`3defc1f1d`, `6fdbe794f`, `c03e579e2`)
| Commit | Measurement |
|---|---|
| `3defc1f1d` | Qwen3.8-Flash-Next-UD-Q4_K_XL, 8×MI50, `-sm layer -lm dio`, repack fully on, `r=3`, control `GGML_CUDA_REPACK_KQUANT_MOE_FUSION=0`: `tg128 35.26 → 35.87 / 36.30 (+2..3%)`; `pp512 450.7→451.6`, `pp2048 1160.7→1161.7`, `pp4096 1467.2→1467.7` (prefill untouched — the fused path only exists at narrow widths) |
| `3defc1f1d` numerics | PPL b1, 8 chunks × 512: **4.2282 fused vs 4.2120 unfused (+0.38%, ±0.23)**; at batch 512 both exactly `3.7710` (fusion does not fire). Greedy "identical for ~150 characters, then one token flips" |
| `6fdbe794f` | made opt-in for bitwise reasons: `default tg128 34.97` (no witness) vs `fusion=1 tg128 36.56` |
| `c03e579e2` | re-flipped default-on after T12/T13: "palindrome tg128 ON **40.44/40.05** vs `GFX906_NO_MMV_FUSION=1` OFF **39.48/39.53** = **+2.4~2.6%**"; PPL b1 `4.2292` / b8 `4.2394` (b8 bitwise vs historical), greedy 5×3 deterministic md5 `fcbf3e65` |

### 1.5 `q8_multi` grouped decode matvec (`eade2d1e9`, `bc22673f5`, `095b5eb64`)
| Commit | Measurement |
|---|---|
| `eade2d1e9` | `tg128 +1.0%, prefill neutral, greedy outputs byte-identical` |
| `bc22673f5` | liveness fix (graph-adjacent members only): "**tg128 gain drops to ~+0.5%** (noise-edge)"; before the fix, PPL `-b1` read **1943116** instead of ~4.21 and the server answered "The capital of France is" with `' payFEFEFEFEFEFE…'`. After: PPL `-b1 = 4.2120` (identical to `GFX906_Q8_MULTI_OFF=1`), 256-token greedy byte-identical ON/OFF |
| `bc22673f5` meta | **"Everything E2..E7 on that build inherited the corruption and their 'byte-identical' checks were comparing corrupted output to corrupted output."** |
| `095b5eb64` | ITERS input 2× oversized: post-fix `tg128 paired 4-arm 38.70/38.99/38.73/38.98 (mean 38.85)` vs pre-fix reference `38.87/38.90` → neutral; "kept for the eliminated OOB-garbage accumulation hazard" |

### 1.6 Q8_0 c=1 shape→mapping ladder (`08ec36f31`, `4cde92f81`, dropped by `8dc0bb504`)
| Measurement | Value |
|---|---|
| `08ec36f31` default `g` vs legacy `w` | `tg128 39.50/39.49/39.51/39.49 vs 39.08/39.00/38.95` interleaved = **+1.3~1.4%** |
| `08ec36f31` prefill | `pp2048 1227.8 vs 1225.3` (neutral) |
| `08ec36f31` bitwise | greedy 5×3 md5 `278be07e` == legacy; PPL `4.2471 / 4.2394` == pre-change |
| `08ec36f31` **RETRACTION** | "our earlier 'f is +2.9%' ladder bench was inflated by the corrupted `<2,4>` arm and is **retracted**" |
| `4cde92f81` | root cause was the **dispatch grid**, not the `s_part` reduction. After the fix: PPL b1 `o` 4.2251 / `g` 4.2471 (was 111/NaN); `tg128 palindrome g 39.66/39.50 vs o 39.50/39.81 vs f 39.92/39.50` — "all within noise ⇒ **no decode gain from the WPR>1 mapping** (the retracted 'f +2.9%' was a corruption artifact, now honestly ~0)" |

### 1.7 MoE down matvec + weighted reduce (`9524db05a` → `00ab7f428`)
| Commit | Measurement |
|---|---|
| `9524db05a` (E16.3b) | "tg128 palindrome **neutral** across 8 interleaved arms (dr 40.34–41.12 vs off 40.12–40.63) => shipped opt-in". PPL b1 4.2471 in ±0.23 band, b8 4.2394 bitwise-historical; md5 shifts vs the two-launch path `278be07e` vs `fcbf3e65` (reduction order) |
| `00ab7f428` (E17.4) | **supersedes the above**: "8 arms × -r 8 palindrome: **42.820 (off) → 43.426 (default) = +1.41%**", matching an independent 4-arm run (+1.38%); "**E16.3b's 'neutral' verdict was inside the -r 4 noise floor**". PPL b1 4.2339 / b8 4.2409; md5 `274c548e`, 3/3 deterministic |

### 1.8 GLU q8 emit — measured, then dropped (`06ef0a25e`, dropped by `ba219a0ff`)
"`quantize_q8_1` launches **4073 → 3291** per 16-token profile (−782, one per layer per token, zero lookup
misses) yet **tg128 palindrome neutral** (emit 40.33/40.54 vs off 40.57/40.24)". "Under graph replay launch
removal is wall-clock-free, so fusion value must come from kernel time/memory, not launch count."
The `LANES=32`/1024-thread variant was "end-to-end **bitwise identical** to the fused+quantize pair (greedy md5
`fcbf3e65`, PPL 4.2292 b1) but ~1% slower (occupancy)".

---

## 2. T2 / T13 — communication

### 2.1 T2 first landing (`3e8c48855`)
8× MI50 gfx906 + UD-Q4_K_XL, `-sm tensor -lm dio`, A/B vs `GGML_ENABLE_CUSTOM_AR=0` `r=3`:
`pp512 543.5 / 539.4`, `pp2048 518.7 / 519.8`, `tg128 33.80 / 32.44` — "(the tg delta is inside its ±3.1 noise)".
Path witness: with `HSA_FORCE_FINE_GRAIN_PCIE=1` → `path = broadcast F32 + twoshot F32 (peer-write,
size-adaptive, lossless)`; without it → `path = one-shot` and RCCL keeps the collectives.

### 2.2 T2 as merged (`e73f71ebf`)
`-n 128 -r 3`, kernel 6.12.113-p2p, 2026-10-21:
`TP mode (-sm tensor, -lm dio) tg128 ON **30.658** → OFF **29.385** = **+4.33%**`.
`layer mode (default -sm layer, the branch never enters) ON 34.101 vs OFF 33.896 = +0.60% (noise)`.
Correctness: TP-mode PPL b1/b8 `3.3369 ± 0.22466` / `3.3513 ± 0.22620`, greedy byte-identical after stripping the
progress spinner.

### 2.3 B-48 — big messages default to the custom path (`fa07b159c`)
Same binary, interleaved arms, `R=8`, `pp4096`, **TP2×PP4**:
`RCCL **1465.1** t/s vs custom AR **1775.8** t/s = **+21.2%**` (forced-broadcast arm +20.9%).
`decode (-d 0, tg128) 48.79 → 49.47 = +1.38%` (no regression).
Kernel-level witness (rocprofv3 dispatch counts): "new default twoshot 1520 / NCCL 0; with `NCCL_BIG=1`:
0 / 1520".
Rationale quote: "上游按 4090/PCIe4 的字节账把 PP-size AR 交给 NCCL 的 BF16 ring；本机 8×MI50 + Switchtec、
TP2 同交换机，大消息 AR 由 host proxy/launch 主导 ⇒ 字节不是成本".

### 2.4 T13 S6 deployable comparison (`9e8fd6141`)
PP8 `-sm layer` vs TP `-sm tensor` + `GFX906_TP_SIZE=2`, same build `builds/tp2pp4-s6` (tree `45c604ba9`),
R=8 palindrome:

| Arm | Δ | Absolute |
|---|---|---|
| a `-d 0` | **+2.81%** | 47.881 → 49.228 |
| b `pp4096` | **+16.68%** | 1515.978 → 1768.814 ("p68 was **−3.70%**") |
| c `-d 32768` | +4.24% | — |
| d `-d 131072` | +4.15% | 36.282 → 37.788 (3 further palindromes: +4.11 / +4.01 / +4.36 / +3.96) |
| e `pp131072` | **−2.53%** | 3 independent runs, spread ≤ 0.38% |
| f 128k×c4 | burst +17.4%, steady +3.9% | burst TTFT −12.5% |
| g 128k×c8 | burst +16.9%, steady +50.5% | burst TTFT −13.4% |
Correctness (G2 tier C): PPL cand `3.2629 ± 0.03755` vs ref `3.2675 ± 0.03768` = **0.12σ**; opt-out PPL identical
per character. "Deployment must carry `HSA_FORCE_FINE_GRAIN_PCIE=1` (otherwise `broadcast_ok = false` ⇒ every size
falls back to NCCL = p68 behaviour)."

### 2.5 Meta-backend (TP×PP plumbing) numbers
| Commit | Measurement |
|---|---|
| `a1082b434` (events) | PP8 pipeline on/off `40.498 vs 35.894 t/s @ -d 0 (**+12.83%**, +3.167 ms/token)`, "reproducing the known effect (p43: +13.1%, +3.24 ms)" |
| `d2366f2bc` (cpy_tensor) | events alone `40.498→47.245` on PP8 (−d 0, +12.97%) **but `35.889→35.157` on TP2×PP4 (−2.04%)**; with cpy_tensor both improve |
| `1350806b4` (host repack staging) | before: 18 tensors in 70 s then **~180 s per `ffn_down_exps` tensor** (>2 h extrapolated, "presents exactly like a hang"); after: `load time = 68375.84 ms` (68 s), `tg8 = 10.10 t/s` (tg8 is RCCL-first-link polluted by design) |
| `a4f2da3c1` (Meta name identity) | before: one buffer, "allocating **39690.00 MiB** on device 6: cudaMalloc failed: out of memory (expected ~9.6 GiB/card, i.e. 4× too large)"; after: 4 buffers `10993.85 / 9636.94 / 9786.94 / 9612.26 MiB` |
| `0f683d115` (S8 even splits) | "matvec bytes/token **−0.31%**, the down_reduce kernel **−3.25%**, wall clock unchanged (d0 +0.39% / d128k +0.02%), PPL bit-identical" |

---

## 3. T3 — HC chain

| Commit | Measurement |
|---|---|
| `ab5261b6b` ① hc_up_pre | "tg128 **36.4 → 38.3 (+5%)**"; "server 5-turn greedy chain bit-identical" |
| `caa74e6cb` ② hc_post_norm | "tg128 **38.3 → 38.8 (+1.3%)**"; `pp2048` neutral; 5-turn greedy bit-identical |
| `96ddd22ad` ③ hc_sma | "TG 38.8 → 39.5 (+1.7%)"; 5-turn greedy bit-identical — **later retracted**, see below |
| `0fa77b558` | hc_sma demoted to opt-in: "when its pattern engages it measured tg128 **36.15 vs 39.03** for ①+②-only (**−7.7%**)". It does not exist on the current tree |
| `f81007bf3` | all opt-in: "measured tg +5.3% combined (36.3→38.8) but a residual last-bit parity mismatch … defaults ship bitwise-safe (tg128 36.27)" |
| `30d77ed03` | ①+② default-on: "tg128 paired palindrome ON **38.87/38.90** vs OFF **36.40/36.37** = **+6.9%**"; greedy 5×3 md5 `278be07e`; witness `hcup 12/12 emits=12`, `hcpn 8/46` |
| **`67dbc84ac` (shipped)** | **"tg128 ON 39.3108 t/s → OFF 36.6413 t/s = +7.29%"**, 3 independent passes `+7.39% / +7.29% / +7.72%`, "each pass's min(ON) > max(OFF)". Decomposition: **only ① off still +6.03%; only ② off +0.62%**. Long context neutral: `pp32768 Δ = +0.59% / pp16384 Δ = +0.68%`. Correctness: PPL b1/b8 `3.3612 ± 0.22764` / `3.3855 ± 0.23212` identical per character; greedy md5 `b2211daa9d9f423118041f9ebc795992` (1059 B) both arms |
| `c3b017d78` q8 emit | "`quantize_q8_1` **245 → 183** launches/token (1026 → 771 us), kernels/token 2447 → 2385" |
| `a97b93c06` q8 emit closeout | **default stays off**: 4-arm A/B `45.236 vs 45.105 (+0.29%)`, "single-arm sigma is 0.40–0.86 t/s, so n=2/side cannot resolve the effect"; pooled 12 arms **+0.84% mean / +1.33% median** — "real but not resolvable at the 4-arm sample size" |
| `acb139b24` | bug: "the fused loop mixed block k and k+8 amax in one warp reduction"; fix is principled, "no parity change on tested prompts" |

---

## 4. T4 — GCN F32 mat-vec family

`1aedd82c9` (original port): "neutral pp/tg on this model" — **later retracted as dead code**.
`36e0f0201` (E17.2) — two independent bugs (guard `__gfx906__` compiled the whole TU away in the host pass;
only call site was `mmf.cu`, never reached by `ncols_dst == 1`). Measured, `builds/tp-f32`,
kernel-trace-only profile:

| Metric | Before | After |
|---|---|---|
| `f32_matvec` | 3.501 ms/token | **1.720 ms/token (−51%)** |
| aggregate GPU busy | 26.94 ms/token | 25.20 ms/token |
| bubbles | 18.7% | 19.4% (identical) |
| tg16 | 29.81 | **31.58 (+5.9%)** |
| tg128 palindrome | 39.673 | **42.739 (+7.73%)** |
| default-on palindrome | 39.918 | **42.881 (+7.42%)** |
Correctness: reference arm reproduces historical md5 `fcbf3e65`; F32 arm md5 `274c548e`, 3/3 deterministic,
PPL b1 `4.2242` / b8 `4.2409` vs `4.2292` / `4.2394` (in ±0.23). **Non-bitwise by construction** (different
summation order). Real shapes: "2560×48 ×2/layer (GDN beta/alpha), 2560×512 (MoE router), 10240×4 (hc injection),
2560×1".

---

## 5. T5 — SIGMOID→MUL→ADD

`7738602b6` (merge), `-lm mmap -n 128 -r 3 -ngl 99 -fa on -ctk f16 -ctv f16 -sm layer`, kernel 6.12.113-p2p,
2026-10-21: `tg128 ON **34.287** → OFF **33.936** = +1.03%`.
**Explicitly flagged as not a verdict**: "⚠️ +1.03% 在 ±1% 判据边界上（OFF 臂内极差 0.97%），只用于过 G3 门槛，
不作收益定案". Correctness: PPL b1/b8 `3.3537 ± 0.22616` / `3.3486 ± 0.22642` identical per character; greedy
md5 `efcd29e0eae002144cedacc813584c09` both arms.

---

## 6. T6 — conv step fusion

| Source | Measurement |
|---|---|
| `c231b5230`, `builds/tp`, 8-way layer split, spec OFF | `tg128 interleaved 4×{ON,OFF} -r 6: **44.02** (43.91..44.12) vs **43.03** (42.96..43.12) = **+2.3%**`, "every pair separated well beyond sigma" |
| `c231b5230` kernel trace (tg16) | **−108 launches/token**, sum-duration **−0.65 ms/token**: `get_rows −612, concat_cont −612, ssm_conv −612, cpy −612 per 17 evals` replaced by `612 conv_step_concat`; `copyBuffer` unchanged |
| `c231b5230` long ctx | `pp2048 1168.1/1168.0 vs 1168.3/1169.0 = −0.05%` (neutral) |
| `c231b5230` correctness | greedy 3 prompts × 3 arms (ON/OFF/ON): md5 identical (`47389546` / `e53d5a17` / `aaf29d56`) |
| `32cffcc20` E17.6 | `copyBufferRectAligned 41/token` and `copyBuffer g7680 36/token` **gone (−0.25 ms of GPU work)**, "but wall clock is neutral within the noise floor (−0.17% / +0.27%)"; md5 `274c548e` unchanged, PPL `4.2339 / 4.2409` unchanged |
| `1bd7e7a21` (merge) | `tg128 ON **34.521** → OFF **33.954** = **+1.67%**`; `G4 长上下文 (pp4096, -lm dio, -ub 1024, -r 2) = +0.06%` |

---

## 7. T7 — GDN state gather elision

| Source | Measurement |
|---|---|
| `5c701a1eb`, `builds/tp` | `tg128 interleaved 4×{ON,OFF} -r 6 = **44.845** (44.81..44.87) vs **44.025** (43.90..44.23) = **+1.86%**`, "all pairs beyond sigma" |
| kernel trace | `k_get_rows_float_vec` **612 → 0** (−36/token), total **−612 kernels** and **−9.1 ms / 17 evals = −0.54 ms/token**; `gated_delta_net` duration unchanged |
| long ctx | `pp2048 +0.06%` |
| correctness | bitwise identical (3 prompts × {ON,OFF,ON}, same md5 as before) |
| `f5ae760a0` (merge) | `tg128 ON **34.545** → OFF **33.900** = **+1.90%**`; `G4 pp4096 = −0.02%` |

---

## 8. T8 — top-k MoE rank

| Source | Measurement |
|---|---|
| `28f9aa365`, `builds/tp`, 8-way layer split | kernel: `topk_moe_cuda<512,false>` **0.979 → 0.667 ms/token** (`−31.9%`, 13.9 µs/launch; furnace reference 0.636) |
| wall clock | `tg128 interleaved 4×{ON,OFF} -r 6: 45.22/45.06/45.49/45.39 (mean 45.29) vs 44.85/44.63/44.59/44.87 (mean 44.735) = +1.24%`, "every pair beyond sigma" |
| numerics | PPL b1 `4.1982` / b8 `4.2150` vs OFF `4.2339` / `4.2409` (in band, slightly better); "only p1 differs from the pre-change md5"; not bitwise |
| why ids can still diverge | "Routing ids are identical for token 0; from token 2 on, the 1-ulp weight difference cascades into near-tie expert swaps, which is why the greedy text can diverge" |
| `49b595abe` (merge) | `tg128 ON **34.403** → OFF **33.962** = **+1.30%**`; witness: ON 816 × `topk_moe_rank_cuda<512>`, OFF 816 × `topk_moe_cuda<512,false>` and 0 rank kernels |

---

## 9. T9 — elementwise chain

| Source | Measurement |
|---|---|
| `0f8c3ace5` census (dry run) | **251.5 nodes covered → 151.5 launches saved** per token: `n=3 ×48` (GDN alpha+dt softplus), `n=3/n=2 ×4` (hc combine), `n=2 ×128/259/3/1×64` (indexer/QSA tails), `n=5..3 ×1×4`, `n=2 ×10240/320/2560` |
| wall clock (interleaved palindrome, `-lm mmap -n 128 -r 3`) | 4-arm: ON `45.74/45.73` vs OFF `44.68/44.92` = **+2.09%**; 12-arm: ON mean `45.417` vs OFF `44.960` = **+1.02%** (median +1.68%); 6-arm default-on vs explicit off = **+1.16%** (median +1.39%); combined 14 arms/side: **+1.23% mean** |
| correctness | "bit-identical: greedy md5 and PPL (`-b1 4.1982`, `-b8 4.2150`) match exactly on both sides" |
| `955a28d1d` (merge) | `tg128 ON **34.842** → OFF **33.962** = **+2.45%**`; `G4 长上下文 (pp4096, -lm dio, -ub 1024, -r 2) = +0.19%` (neutral) |
| ordering constraint | "T9 的 hook 必须留在 `ggml_cuda_try_fuse` 末尾, 否则会吞掉前面手段的 head 节点" |

---

## 10. T10 — QSA / ldxtk

All from `f6114f498`, `9d4910e84`, `16a97b873`, `1e47c70b8`, and the T10 card via `0bc314cf9`.

| Metric | Before | After |
|---|---|---|
| 16×128k slots, `-ub 512`, single-shot 5.4k prefill | 288 t/s | 289 t/s (**neutral**) |
| re-reserve dumps per prefill | **16** | **3** |
| graph segments per ubatch (incl. synchronize) | 107–122 ms | **4.7–7.3 ms** |
| `-kvu -c 1048576 -np 16` reserve | **112.4 GB/card** | **24.2 GB/card** (PP no longer silently off) |
| same, earlier state | 53.4 GB on device 0 → OOM → silent "retrying without pipeline parallelism" | — |
| tg128 decode | 35.47 / 36.18 | 34.95 / 34.90 (inside noise) |
| 16×128k `-ub 512`, single 5.4k prefill, after the worst-case-pool change | — | `re-reserve 16 → 3 per prefill`, 288 → 289 t/s |
| operator witness | `GGML_LIDX_TOPK=2` → **144** `LIDX_TOPK_CHUNK` nodes (48 layers × 3); default (`n_pool_max × n_ubatch < 2^28`) → **0** | long-context arm `-c 2097152 -ub 512` (2.68e8 > 2^28): raw `=off` → 156 (the legacy parser treated "off" as *on*); clean `=off` → 0; clean `=2` → 156 |
| correctness | test-backend-ops `LIDX_TOPK.*` **12/12** on CPU and ROCm0 (×3 runs); 30/30 after adding the ≤n_top and 512-token cases; md5 `efcd29e0…` (1090 B) across 4 arms; PPL b1 `3.3537 ± 0.22616`, b8 `3.3486 ± 0.22642` identical per character | |

**Bug worth remembering** (`1e47c70b8`): the merge wrote its planes token-axis-contiguous while the tensor is
declared `{2, n_top, n_tokens}`; "the attention mask came out empty, the logits turned into NaN and the generation
degenerated into a constant token". Invisible in practice because "the ldxtk dispatch needs
`n_pool * n_tokens >= 2^28`… and a decode step has `n_tokens == 1`, where both layouts coincide".

---

## 11. T11 — sparse attention gather

| Source | Measurement |
|---|---|
| `dd3c3cad5` | `tg128 -lm mmap -p 0 -n 128 -r 3 -d 65532: **38.71** vs **34.46** t/s = **+12.3%**`; `-d 32768: 42.06 vs 39.27 = +7.1%`; `d=0` neutral; `pp4096/pp32768` neutral ("sparse cannot engage"); kernel `flash_attn_tile 5.382 → 1.983 ms/token` at `d=65532` |
| `24bbcdb41` (merge, palindrome ON OFF OFF ON, same build/session, 2 arms × -r 3) | `-d 65532: 34.458 → 38.706 (+12.33%, 22.7σ)`; `-d 32768: 39.273 → 42.057 (+7.09%, 38.8σ)`; `-d 16384: +1.60% ± 0.51%`; `-d 0: +0.04%`; independent 8-sample re-check `-d 65532 +11.34%` |
| `24bbcdb41` prefill | `pp4096 −0.045%`, `pp32768 −0.003%` (structurally cannot engage: `Q->ne[1] != 1`) |
| kernel detail | `flash_attn_tile 5.382 → 0.591 ms/token` (12 launches/token, 449 → 49 µs/launch); compaction `1.285 ms/token` (107 µs/layer); `flash_attn_*` total `5.557 → 1.983` |
| accuracy | "`max\|dense(mask) − sparse(gather)\| = 9.7e-5` (`\|out\|max = 0.736`)"; PPL b1 @ `-c 32768` Δ = 0.0026 (0.12σ), b8 Δ = 0.0038 (0.18σ) |
| `83062aa60` G3 sweep, `-lm mmap -b 16384`, palindrome ON OFF OFF ON, tol ±1% | `a decode d0 47.271 → 47.296 (−0.05%, R=8)`; `b pp4096 1524.644 → 1525.013 (−0.02%, R=8)`; `c decode d32768 **41.851 → 39.712 (+5.39%, R=8)**`; `d decode d131072 **35.123 → 28.589 (+22.85%, R=8)** ← main working point`; `e pp131072 1577.138 → 1576.991 (+0.01%, R=2)`; `f 128k×c4 steady agg +45.01% / per_req +66.62% / ttft +0.05%`; `g 128k×c8 steady agg +21.74% / per_req +45.90% / burst_ttft −0.07%`, `steady_ttft 903.0 → 927.9 ms (+2.76%, +24.9 ms) = lead, 未定案` |
| the `g` caveat | the G3 acceptance rule mechanically judged `g` a fail on `steady_ttft`; the owner waived it in writing as a *lead*, recording "三点同协议对照方向不一致 128k×c4 +0.05% / 128k×c8 +2.76% / 32k×c8 −0.43%，REP=1 无 σ；后续 = backlog B-28" |
| text md5 is NOT a criterion here | "本 rig 上 decode 文本 OFF-vs-OFF 亦不可复现 ⇒ 文本 md5 不作为判据，PPL 才是" |

---

## 12. Retracted / superseded numbers (do not quote these as wins)

| # | Claim | Status |
|---|---|---|
| 1 | **E16.6 dense-Q8_0 ladder `x` = "+3.1~3.2% tg128"** (`eec26c546`) | **RETRACTED** — "full-x tg128 measured +3.1~3.2% **while corrupt** => NOT usable evidence". The corruption was real: `splitk`-only and `rowu`-only "still corrupt at P1+" |
| 2 | **E16.6b `x` = "+3.2%"** (`740df6643`) | **RETRACTED for good** — after fixing the two index bugs (splitk row offset multiplied the row stride 8×; rowu `<16,ITERS>`→`<64,ITERS>` and an int4 double-count) the ladder became bitwise-Coherent but "tg128 palindrome vs 'g' is NEUTRAL (x 38.87/39.65/39.54 vs g 39.54/39.52/39.56)" |
| 3 | **P5 mode `f` = "+2.9%"** (`08ec36f31`) | **RETRACTED** — "inflated by the corrupted `<2,4>` arm". After the grid fix: `g 39.66/39.50 vs o 39.50/39.81 vs f 39.92/39.50`, "all within noise" |
| 4 | **E16.3b down_reduce = "neutral"** (`9524db05a`) | **SUPERSEDED** — "was inside the −r 4 noise floor"; E17.4 at `-r 8` measured **+1.41%** |
| 5 | **hc_sma (T3 ③) = "+1.7%"** (`96ddd22ad`) | **RETRACTED** — `0fa77b558`: "−7.7% (36.15 vs 39.03)"; dropped entirely |
| 6 | **q8_multi = "+1.0%"** (`eade2d1e9`) | **REVISED DOWN** — "after the fix … ~+0.5% (noise-edge)"; the +1.0% came from a build whose outputs were corrupted ("comparing corrupted output to corrupted output") |
| 7 | **T10 card's "=0 returns bitwise to upstream"** | **FALSE as written**, fixed by `810a3c8a6`: "`iterate_rot` was unconditionally enabled ⇒ `=0` only turned off the budget, the rotation still ran … the rollback lever was fake" |
| 8 | **T1 repack "stays inert under -sm tensor"** | A bug, not a property — fixed by `2f2fbfcde` (meta device did not expose member extra bufts, so "TP arms loaded zero `_Repacked` buffers", which also made T3 dead on the TP path) |
| 9 | **T2 first landing "tg128 33.80 vs 32.44"** | "the tg delta is inside its ±3.1 noise"; the real TP-mode number came later (**+4.33%**) |
| 10 | **GLU q8 emit**, **E16.3a**, **dense `x/h` ladder**, **hc_sma** | Features that were measured neutral and then **deleted** from the tree (`ba219a0ff`, `8dc0bb504`, `68ee3d154`) — do not port |
| 11 | **T5 +1.03%** | Not retracted but the author refuses to call it a gain (at the ±1% boundary, OFF-arm range 0.97%) |

---

## 13. Aggregate / end-to-end numbers (the fork's own "everything on" state)

| Measurement | Value |
|---|---|
| Upstream merge `04bb545ff` PRE vs POST (`experiment-2026-10-22/p2-upstream-verify`) | tg128 **+4.30%**, pp4096 **+2.75%**, pp16384 **+2.05%** |
| Same merge, all techniques ON vs all OFF | `tg128 ON 46.640 vs 全 OFF 35.703 t/s = **+30.6%**`; pp32768 `ON 2500.39 vs OFF 1999.32 = **+25.1%**` |
| Post-fix retest (`p4-merge-fixes`) | `tg128 ON 46.614 vs 全 OFF 35.636 = **+30.8%**`; md5 and PPL lines byte-identical to the above |
| Correctness of the merge | OFF path vs pure upstream: 6 prompts' md5 + PPL b1/b8 **bit-identical**; operator level `LIDX.* 30/30`, `TOP_K_MASK 24/24`, the 5 affected ops `1962/1962`, FAIL=0 |
| Known-broken in the merge (pre-existing, not fork-related) | `test-backend-ops` full suite: `TOPK_MOE(n_expert_groups>0)` and `ADD_<unary>_MUL` fail because their test data uses `random_device`, so the failure set differs per run |

**What this means for us**: the fork claims **+30.8% tg128 / +25.1% pp32768** from the whole technique set relative
to stock llama.cpp on the same hardware. Our vLLM port should be compared against *vLLM*, not against llama.cpp;
the per-technique numbers above are the transferable expectations, and the **sum is not additive** (T9's own
12-arm vs 4-arm spread shows ±1% of method noise on a 45 t/s baseline).

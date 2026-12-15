# 50 — Round 6: kernel-rewrite phase — 4 parallel L1 tracks + MoE w2 expert-loop adopted (`tp8k6f`)

Owner: lead + 4 agents (T1 `moerepack`, T2 `prefill-attn`, T3 `port-moe`, T4 `kernel-fusion`);
`quartermaster` ran the board; `doc-writer` / `roofline-model` / `reval2` wrote the 99 / 37 / 29
addenda. Date: **2026-12-15 07:53–~09:30** (+08:00). Board: 8 GPUs = 4 disjoint probe lane pairs
(0–1 T1, 2–3 T2, 4–5 T3, 6–7 T4) for the L1 window; then the ENGINE lane for two boot pairs.

Status: **closed; T3 + T2 adopted, T1 + T4 closed negative.** Canonical row: **`tp8k6f`**
(21-var env, `.so` epoch `b2`, tree `428a312ace`+).

---

## 0. Headline

- **T3 (MoE w2 expert-loop) — the win**: one block loads the 128-row w2 weight tile once and walks
  `CHUNK` consecutive token blocks (reload only when `expert_ids` changes; dot loop stops at the real
  3 K-blocks instead of the padded 4th). Probe: 3.516 → 2.166 ms/layer (−38.4 %); **in-engine op A/B
  (`torch.ops._C.ggml_moe_a8`, real w2 shape [512,2560,96] Q8_0, M=4096, topk=10): 3905.2 →
  2725.4 µs/layer = −30.2 % = −56.6 ms/48L (CH16; CH8 2779.4 = −54.0 ms/48L), BITWISE IDENTICAL
  (sha256 `29b8c144…` over 104.86M half)**; standard harness: w1 7088.6→7087.8 (untouched), chain
  11916.0→10755.3 ms (−55.7 ms/48L). Env `VLLM_GFX906_MOE_W2_LOOP=16` (default OFF), commit
  `807ee3a83a`; rebuild → `.so a721d9e7…`.
- **T2 (QSA sparse-prefill fulltail kernel) — the second win**: `_qsa_ft_prefill_kernel` (unmasked
  K/V loads, no block-table gather, no validity clamps; 735 vs 1117 static instructions; 239 VGPR,
  0 spills, 4 programs/CU): 11.87–11.96 → 10.03–10.10 ms/layer = **−1.85 ms/layer = −22.2 ms/12L
  (1.18–1.19×)**, numerics max abs **3.05e-5** (the two unmasked steps are bitwise); env
  `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1` (default OFF), commit `f5582a8af1`, Python-only.
- **T1 (GDN `chunk_h`) — negative, closed**: chunk_h 0.557–0.569 ms/layer (×36 = 20.1–20.5; trace
  0.617/22.2), 48 programs on 60 CUs, 1 block/CU, 64 sequential chunks; every Triton config/rewrite
  neutral or slower (single-tile K=128 +0.031 ms/layer → +1.1 ms ×36 bitwise; transposed state
  +0.281 → +10.1; fp32 dots +0.51–1.31 → +18–47); **the two dependent `tl.dot` chains are ≈70 % of
  the kernel (0.39 of 0.56 ms/layer) at ~4.1 TF = 15 % of the 26.4 TF fp16 peak**; two-level scan
  rejected on math+occupancy (the recurrence is affine, `H' = (aI − KᵀDW)H + KᵀDu`, K×K transitions
  ≥2× extra work vs 60/48 = 1.25× fill headroom); HIP candidate ceiling −6.5…−10.4 ms/36L at 1.5–2 h
  → deprioritized. **GDN residual ≈74 ms is kernel-redesign-only and the 15 %-of-peak dot wall
  also governs recompute/chunk_o/kkt.**
- **T4 (decode glue fusion) — negative, closed**: census 76 rows (1996 c1 / 3003 c8 kernels); **in-graph
  glue-launch marginal = 1.96 µs** (dense mixed graph; 1.81 back-to-back) — NOT the 4.03–4.09 µs
  trace duration → real c1 glue stream time ≈1.6 ms (811 calls), epilogue-able c1 share ≈0.9 ms;
  best chain fused cat2+Q8_1: 2.17 vs 5.39 µs/chain → **−0.405 ms c8 / 0 c1** (bitwise cat, byte-exact
  q8_1); best c1 epilogue ≈ −0.16 ms → far below gates. The big c8 glue item is the **4-row HC-chunk
  rejoin `torch.cat`** (329 calls, 1.56 ms raw; 282 chunk cats) → belongs to the **HC 8-row/Q8 path**
  (`notes/42` §9), not glue epilogues.
- **Boots**: `tp8k6off` control (19-var env, `.so a721d9e7`, tree `807ee3a83a`, 08:19:15): gate GREEN,
  c1 17.99 / c8 51.56 / agg 155.2 / prefill_4096 2162.0 / TTFT@512 436.9 / **S2 1895.2 / P1 66 005.15**
  → **vs `tp8gdn`: S2 −0.4 ms / prefill +0.09 % / P1 −0.01 % / c1 +0.18 % / c8 +0.05 % → NO rebuild
  drift on the new binary epoch** (`.so a721d9e7` ≡ `66b8fb13`).
- **First treatment attempt `tp8k6`** (21-var env, same `.so`): gate GREEN (prompt PPL 1.231880
  identical to control); **S2 1811.35 (−83.85 ms, −4.43 %)**, **P1 63 187.9 (−2 817 ms, −4.27 %)**,
  TTFT@512 431.8 (−5.1), c1 18.00 flat, warm attach prefill_4096 **2267.8 t/s / 1806.1 ms** —
  **but c8 53.64 (+2.08 ms, +4.1 %, agg 149.1)**. Root cause found in code: `_gguf_moe_mmq_min_tokens()`
  = 5 → **c8 decode (M=8) takes the MMQ `ggml_moe_a8` path** → the w2 loop, whose grid at M=8
  collapses to ~100 programs (vs two-phase ~1480) → latency-bound → +44 µs/layer. **Fix `428a312ace`:
  gate the loop to `n_tokens >= 128` (prefill only)**; rebuild → `.so b2`.
- **Final pair `tp8k6fo` (control, 19 vars) / `tp8k6f` (treatment, 21 vars) on `.so b2`** (M-gated
  loop): S2 **1895.0 → 1813.25 ms (−81.75 ms, −4.31 %)**, P1 **66 035.5 → 63 230.2 ms (−2 805.3 ms,
  −4.25 %)**, prefill_4096 **2158.77 → 2260.63 t/s (+4.72 %)**, c8 **51.58 → 51.67 (+0.09 = noise,
  restored)**, c1 17.97 → 17.94; gate GREEN both (prompt_ppl 1.231880 identical) → **ADOPT BOTH →
  canonical `tp8k6f`**, **prefill parity CROSSED: 2260.6/2190 = 1.032× (S2 1.031×; P1 1.20×)**.

---

## 1. Track results (L1 window 07:53–08:40, engine-free, 4 lanes)

| track | target | L1 result | gate | verdict |
|---|---|---|---|---|
| T1 `moerepack` | GDN `chunk_h` (22.2 ms/36L) | 0 ms recovered: configs exhausted, 3 rewrites neutral/slower; dot wall 15 % of peak; scan rejected | ≥ −10 ms | **negative** |
| T2 `prefill-attn` | QSA sparse prefill (296 ms trace / 143 ms narrow basis) | **−1.85 ms/layer = −22.2 ms/12L, 1.18–1.19×**; maxabs 3.05e-5 | ≥ −25 ms | **below L1 gate**; adopted on the pre-registered e2e S2 arm |
| T3 `port-moe` | MoE w2 (3.905 ms/layer, 45 % roof, 111k blocks) | **−30.2 % in-engine (3905→2725 µs/layer) = −56.6 ms/48L**, bitwise | ≥ −50 ms | **GO** |
| T4 `kernel-fusion` | decode glue (`norm_elem` 811 calls, 3.39 ms c1) | calibration: real launch marginal 1.96 µs → real c1 glue ≈1.6 ms; best chain −0.405 ms c8, best epilogue −0.16 ms c1 | ≥ −1.5 c1 / −2.5 c8 | **negative** |

**Rules honoured**: current arm = the engine's own op in the same process (`torch.ops._C.ggml_moe_a8`,
`_qsa_sparse_paged_attention`/engine narrow kernel, the FLA chunked chain, engine ops for glue);
paired alternating rounds × ≥3 reps with per-round median delta + CV; a rebuild → same-binary flag-OFF
control (`tp8k6fo`) before comparing rows; gate-first in every boot; no csrc/tree edits during the L1
window (`.so` frozen at `66b8fb13` → then the single integration rebuild `a721d9e7`); no engine boot
during the L1 lanes.

**T4's calibration correction matters for the ledger**: `norm_elem 3.39 ms / 811 calls` is profiler
kernel duration, not recoverable launch time — the in-graph marginal of a glue launch is 1.96 µs
(dense mixed graph), so the c1 glue stream is ≈1.6 ms and only ≈0.9 ms is epilogue-able → **the
"811 × 4.2 µs" arithmetic in `notes/37` §7② overstates the recoverable share ~2×**; do not fund
glue epilogues; the c8 item is the HC 8-row/Q8 path.

---

## 2. T3 integration (csrc + rebuild, the only tree change in the window)

- **Diagnosis** (probe `scratch/k6_moe/w2_probe.cu`, `results/kernel/moe/k6-w2-20261215/`): w2 =
  weight-load 1.96 ms + compute/sync 1.81 ms; each expert's 261 KB w2 re-loaded **~10.9×/layer**
  (1.40 GB load volume vs 134 MB unique); K loop runs 4 dot calls for 3 real blocks (25 % padding).
- **Candidate** `moe_q8_0_expert_loop`: one block = 128-row tile × a chunk of token blocks of one
  expert; weight tile loaded once into the same LDS; only the 0.9 KB activation tile reloaded per
  token block; K loop stops at 3 blocks. Probe: two-phase 3.516 → CH16 2.166 ms/layer (−38.4 %, CV
  0.1–0.2 %), CH8 2.291, CH8 no-table 2.348; numerics bitwise 0/104,857,600.
- **In-engine op A/B** on the new binary (`_C a721d9e7`; `torch.ops._C.ggml_moe_a8`, w2 [512,2560,96]
  Q8_0, M=4096, topk=10, `MOE_TWO_PHASE=1` in both arms): **off 3905.2 µs/layer → CH8 2779.4
  (−28.8 %, −54.0 ms/48L) → CH16 2725.4 (−30.2 %, −56.6 ms/48L)**; min 2722.5 / max 2741.4; output
  sha256 `29b8c1449daafee9…` and sum −714241.0 identical for all three arms over 104.86M half
  elements → **bitwise identical**. Standard harness: w1 7088.6→7087.8 (untouched), w2 3909.1→2750.6,
  chain 11916.0→10755.3 = **−55.7 ms/48L** (W=8 chain −55.8).
- **Implementation**: `csrc/quantization/gguf/moe.cuh` (+180 lines, commit `807ee3a83a`): env
  `VLLM_GFX906_MOE_W2_LOOP=<chunk>` (default OFF; `std::getenv` in a function-local static — parsed
  once at first w2 dispatch, so it must be in the boot env; `=1` maps to chunk 4; unset = two-phase
  byte-for-byte); no new VRAM, LDS unchanged; w1 untouched; w1 still `VLLM_GFX906_MOE_TWO_PHASE=1`.
- **M gate** (`428a312ace`): `n_tokens >= 128` → the loop; M=5–8 (c8 decode) → old two-phase
  byte-for-byte. Reason: `_gguf_moe_use_mmq` → True for `num_tokens >= 5` → c8 decode takes the MMQ
  `ggml_moe_a8` path → the un-gated loop regressed c8 +2.08 ms; see §0/§3.
- **Rebuild** `logs/k6_moe_build.log` (`BUILD_EXIT=0`, 08:09:26) and `logs/k6_moe_build2.log`;
  new epochs: `_C a721d9e7b09441e7…` (131,504,616 B, 08:09:23), `_rocm_C 772de2534a7fbe7f…`,
  `_C_stable cde6c8baf7e97196…`, `_moe_C 024db51226457757…`; `vllm-0.1.dev12648+g30f077142…`;
  backup `scratch/_C.abi3.so.66b8fb13.bak` (rollback), `scratch/_C.abi3.so.a721d9e7.bak` for `b2`.
  **`bin_stale=1` in the attach row is a build-anchor artifact, not a content mismatch**: the build
  anchor is `30f0771429` (HEAD at link 08:09:23) while the built `moe.cuh` (mtime 08:03:09) was
  committed 2 min later as `807ee3a83a` → quick_probe sees a csrc commit in `anchor..HEAD`; content
  matches (0 csrc newer than `.so`, diff = `moe.cuh` only, new kernel proven by the op A/B).

---

## 3. Boot 1 configuration and the first-attempt pair

Boots: `tp8k6off` (control, 19-var `tp8gdn` env; created 08:19:15, tree `807ee3a83a`; T2's commit
`f5582a8af1` landed during load — the control imported the pre-T2 `qsa.py`, QSA flag absent; `.so`
identical for both boots) and `tp8k6` (treatment, 21 vars = 19 + `VLLM_GFX906_MOE_W2_LOOP=16` +
`VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`; created 08:30:21, tree `f5582a8af1`).

| cell | `tp8k6off` (control) | `tp8k6` (21 vars, un-gated loop) | Δ |
|---|---:|---:|---:|
| c1 ms / t/s | 17.991 / 55.6 | 18.005 / 55.6 | +0.014 (noise) |
| c8 ms / agg | 51.559 / 155.2 | 53.643 / 149.1 | **+2.08 (+4.1 %)** ← w2 loop at M=8 |
| TTFT@512 ms | 436.9 | 433.8 | −3.1 |
| attach prefill_4096 | 2162.0 t/s / 1894.4 ms | 1544.7 t/s / 2651.7 ms (cold) → **2267.8 t/s / 1806.1 ms (warm)** | **−88.3 ms** warm |
| S2 4096/256 | 1894.8/1895.6 → 1895.2 ms | 1810.2/1812.5 → 1811.35 ms | **−83.85 ms (−4.43 %)** |
| P1 131072/1 | 65 972.7/66 037.6 → 66 005.15 ms | 63 153.0/63 222.8 → 63 187.9 ms | **−2 817.3 ms (−4.27 %)** |
| gate | GREEN | GREEN (prompt_ppl 1.231880 identical; batch1 identical) | — |
| KV / env_sha / bin | 536,707 / 17f12669 / a721d9e7 | 536,707 / 56563a5d / a721d9e7 | — |

**JIT caveat**: the attach's `prefill_4096` cell in `tp8k6` is polluted by the **one-time Triton JIT
compile of `_qsa_ft_prefill_kernel`** (+757 ms) on the first >512-row prefill in a fresh process —
the gate only prefills ≤512-token prompts (narrow path); S2's discarded warmup absorbs it (rep0
1810.2 = rep1 1812.5). The warm re-attach (08:39:51) gives the clean 2267.8 t/s / 1806.1 ms. **A
fresh process's first >512-token prefill pays ≈0.76 s** (not warmed by `qwen_triton_warmup`); in the
matrix the S2/P1 cells are warm and the attach cell is warmed by a 1024-token request from boot 2 on.
**c8 +2.08 ms is the w2 loop at M=8 — not JIT** (it reproduced at 53.643 / 53.665 on the warm
re-attach). Op-level M=8 87.2 → 121.6 µs/layer = +34.4 µs × 48 = **+1.65 ms accounts for 79 % of the
+2.08 ms; the residual +0.43 ms is unallocated** — routing is *not* excluded: the b1 pair is also
control-pre-T2 vs treatment-post-T2 (T2's 3e-5 prefill numerics may change the decode stream/routing
and move the c8 cell ±1–2 ms — plausible, **not proven**), while the b2 pair (+0.09,
bitwise-identical decode) shows the gated config restores it. Fixed by the M gate. **Round-7
correction (`notes/38` §13.11):** the gate's batch-8 PPL set is stochastic across runs (same 21-var
env, greedy: `tp8k6f` vs `tp8k7fo` differ), so the "batch-8 set shift = QSA 3e-5" attribution below
is **withdrawn**; the deterministic checks are prompt_ppl + batch1, and the fulltail's numeric case
rests on the kernel-level maxabs 3.05e-5.

---

## 4. Final pair on `.so b2` (M-gated loop) — canonical `tp8k6f`

Boots on `428a312ace` + `.so b2` (`_C 45e121a97a8c4779…` 131,500,568 B 08:47:51, `_rocm_C
db821bb446dcf082…`, `_C_stable 8ac5b949149dffae…`, `_moe_C cc3d65da65eb432d…`; backup
`scratch/_C.abi3.so.45e121a9.bak`; build `logs/k6_moe_build2.log` `BUILD_EXIT=0` 08:48; version
`0.1.dev12651+g428a312ac.rocm714`; KV 536,707; model 20.95 GiB/rank; loads 160.4/160.7 s; a
4096-token warm-up prefill before the gate absorbed the QSA JIT; both rows `bin_stale=0`,
`csrc_dirty_since_build=0` — the b1 `bin_stale=1` anchor artifact is gone because the build anchor
(`428a312ace`) was committed before the build):

| cell | `tp8k6fo` control (19 vars) | **`tp8k6f` treatment (21 vars)** | Δ |
|---|---:|---:|---:|
| c1 ms / t/s | 17.971 / 55.6 | **17.942 / 55.7** | −0.03 |
| c8 ms / agg | 51.580 / 155.1 | **51.670 / 154.8** | +0.09 (noise; restored) |
| prefill_4096 t/s / TTFT@4096 | 2158.77 / 1897.38 | **2260.63 / 1811.88** | **+101.9 t/s (+4.72 %) / −85.5 ms** |
| TTFT@512 ms | 438.81 | **433.31** | −5.5 (T3 at M=512: op 664.5→620.6 µs/layer = −2.1 ms/48L, rest noise) |
| S2 4096/256 | 1897.1/1892.9 → 1895.0 | 1813.4/1813.1 → **1813.25 (2258.9 t/s)** | **−81.75 ms (−4.31 %)** |
| P1 131072/1 | 66 009.3/66 061.7 → 66 035.5 | 63 201.7/63 258.7 → **63 230.2 (2073.0 t/s)** | **−2 805.3 ms (−4.25 %)** |
| gate | GREEN 08:53:27 | GREEN 09:03:50 | prompt_ppl **1.2318803027669676 identical**; batch1 [1.1195,1.1195] identical; batch8 healthy (ctrl 1.072–1.251, treat 1.052–1.188 — **sets stochastic across runs**, notes/38 §13.11: ctrl/treat set difference is *not* attributable to QSA); D ctrl 4–61 / treat 4–29; coherent 8/8 |
| env_sha / bin / sha | 17f12669 / 45e121a9 / 428a312ace | 56563a5d / 45e121a9 / 428a312ace | — |

**Acceptance (pre-registered, same binary): ΔS2 ≤ −55 ms ✓ (−81.75); |Δc8| ≤ 0.3 ms ✓ (+0.09); ΔP1 ≤
−1500 ms ✓ (−2805) → ADOPT BOTH → canonical `tp8k6f`**. **Pre-registration provenance:** the 3-leg
rule was stated in the lead briefs at 08:19–08:20 (the comparator `scratch/k6_moe/k6_compare.py` was
created 08:14:32 and already carried the 3-leg acceptance in port-moe's 08:19 report; it was last
edited 09:07:47, after the row, for the final compare) — i.e. **before the treatment boot at
08:30:21**: `ΔS2 ≤ −55 → adopt both; (−55, −30] → adopt T3 only; > −30 → investigate`, plus
`|Δc8| ≤ 0.3 ms` and `ΔP1 ≤ −1500 ms`; T2's L1 gate miss (−22.2 vs −25 ms) was recorded as a miss
and adopted on the S2 arm, not as an L1 pass. (Retro-5 audit correction: the earlier wording
"encoded in k6_compare.py (mtime 08:18)" was wrong — the file's modify time is 09:07:47.) **Canonical `tp8k6f`** = 21-var env (19-var `tp8gdn` FINAL_ENV +
`VLLM_GFX906_MOE_W2_LOOP=16` + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`), `.so b2` `45e121a9…`, tree
`428a312ace`, KV 536,707 (2.05×), env_sha `56563a5d`.

**vs the preceding canonical `tp8gdn`** (66b8fb13): prefill 2160.07 → 2260.63 (+4.65 %); TTFT@4096
1896.24 → 1811.88 (−84.4 ms); S2 1895.6 → 1813.25 (−82.35 ms, −4.34 %); P1 66 009.6 → 63 230.2
(−2 779.4 ms, −4.21 %); c1 17.957 → 17.942 (−0.02); c8 51.532 → 51.670 (+0.14 = noise); agg 155.24 →
154.8 (−0.3 % = noise). **vs `tp8final`**: prefill 2004.7 → 2260.6 (+12.77 %); TTFT@4096 2043.2 →
1811.9 (−231.3 ms); S2 2039.0 → 1813.25 (−225.75 ms); P1 70 887 → 63 230 (−7.66 s); c1 17.867 →
17.942 (+0.4 %); c8 52.195 → 51.67 (−1.0 %).

**Parity vs llama.cpp — prefill parity CROSSED**: attach **2260.63 / 2190 = 1.032×**; S2
**2258.9 / 2190 = 1.031×**; **P1 2073.0 / 1728 = 1.20×**; pp512 1181.6 / 857 = 1.38×; decode c1
55.7/46.2 = 1.21×, 32k 1.29×, 128k 1.42× (`tp8final` basis); c8 agg 154.8 vs llama 8-stream 141.5 =
1.09× (2/4/8-stream 75.8/119.5/141.5, `tp8final` matrix). Progression: tp8repack 0.955× → tp8hc
0.968× → tp8moe 0.976× → tp8gdn 0.986×/0.987× → **tp8k6f 1.032×/1.031×**.

**Transfer**: T3 −56.6 + T2 −22.2 = −78.8 ms expected; measured −81.75 ms S2 / −85.5 ms prefill_4096
→ ~104–108 %; T2's e2e share ≈ −25…−27 ms vs L1 −22.2 (≥100 %, incl. 3–5 ms interaction). **c1/c8
unchanged within noise** — the whole round-6 gain is prefill-only, as designed.

---

## 5. What remains (round 7 order)

1. **w1 expert-loop** — same pattern as w2 (weight-tile reuse / token-block batching / K-fix); w1 =
   7.09 ms/layer = 340 ms/48L at 64 % of byte roof, useful-bytes 48 %; expected **−50…−77 ms/48L**
   (needs a separate kernel: w1 row-tile 320 KB > LDS). Not prototyped yet. **The w2 round-6 result
   (bitwise, −30 % at M=4096, M-gated) is the template.**
2. **QSA hand-written HIP** — the 296 ms trace family at 0.78 TF useful (3–4 % of peak); T2 got
   1.18–1.19× in Triton and hit the critical-path wall (needs ≤128 VGPR / 8 programs per CU or
   warp-private operand staging) → **residual ≈121 ms/12L on the narrow 143 ms basis** (143 − 22.2);
   the **−220 ms class** only if the 296 ms trace family is replaced wholesale — the biggest single
   prefill item left.
3. **HC 8-row/Q8 path** — the c8 4-row HC-chunk rejoin (`torch.cat` 329 calls, 1.56 ms raw; 2× HC
   kernel calls) + `_hc_gemv_wide` (notes/42 §9) → **c8 ≈ −1.5…−2.0 ms** (−0.9…−1.0 c1) — the c8
   decode item T4 pointed at.
4. **HC epilogue GEMM fusions** — gate_mix→up-GEMM ≈18 ms, combine_norm→down-GEMM ≈21 ms (needs a
   GEMM beating rocBLAS 13.2/19.4 TF).
5. **GDN chunk_h** — deprioritized: HIP ceiling −6.5…−10.4 ms/36L at 1.5–2 h; only if nothing bigger
   is left.
6. **Warmup tooling** — add a >512-row prefill to `qwen_triton_warmup` (or a warmup flag in
   quick_probe) so the QSA fulltail JIT is not charged to the first request (`notes/38` §13.8).
   **`--check` is re-pinned to `tp8k6f`** (09:10; c1 17.942 ±2.5 %, c8 band 50.8–53.0, prefill
   2260.634 ±2.5 %, TTFT 433.310 ±2.5 %; `notes/38` §4/§12; `tp8k6fo`/`tp8gdn`/`tp8moe`/… fail
   prefill by design; `tp8k6` passes prefill 2267.8 warm but fails the c8 band 53.64). c8 cell
   routing sensitivity: the c8 step depends on the routed experts — a decode-stream change can shift
   it ±1–2 ms (plausible, unproven for the b1 +0.43 ms residual; the b2 pair's c8 +0.09 with
   bitwise-identical decode shows the gated config restores it — see §4). **Round-7 correction:**
   the gate's batch-8 PPL set is stochastic across runs, so the "set shift = QSA 3e-5" reading is
   **withdrawn** (`notes/38` §13.11); deterministic anchors = prompt_ppl 1.2318803027669676 +
   batch1 [1.119467, 1.119467]; QSA's numeric case = kernel maxabs 3.05e-5.

---

## 6. Artifacts

- T1: `scratch/k6_chunkh/{result.md,chunkh_probe.py,chunkh_probe2.py}`, `results/kernel/moe/gdn-r6-chunkh-20261215-0800/`
- T2: `scratch/k6_qsa/{result.md,integration.md,qsa_ft_shared2.py,probe.py,l1_round*.csv}`; engine `f5582a8af1` (`qsa.py` +246/−68; `notes/49` §8.1); env `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`
- T3: `scratch/k6_moe/{result.md,w2_probe.cu,arms.csv,probe.log,inengine_w2_bitwise.py,tp8k6_measure.sh,k6_compare.py}`; `results/kernel/moe/k6-w2-20261215/`; engine `807ee3a83a` + `428a312ace` (`moe.cuh`); logs `logs/k6_moe_build.log`, `logs/k6_moe_build2.log`
- T4: `scratch/k6_glue/{result.md,for_report.md,census.csv,census.py,cat_q8.cu,probe.py,probe_c8.log}`
- Boots: `logs/tp8k6off/`, `logs/tp8k6/`, `logs/tp8k6fo/`, `logs/tp8k6f/`, `logs/ab/server-tp8k6*-8100.log*`, `logs/reval2/{tokens-k6*,numerics-k6*,numerics_gate-k6*}.json`; scoreboard rows `tp8k6off`, `tp8k6`, `tp8k6fo`, `tp8k6f`.

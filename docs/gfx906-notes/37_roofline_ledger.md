# 37 — The per-component roofline ledger for the shipped TP8 configuration

Owner: `roofline-model` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Scope: **CPU-only analysis**. No GPU was touched (§ `notes/34_gpu_queue.md`: `reval2` owns the
8-card board for the cliff re-validation; `profile-decode` is next in the queue).
Deliverable of the phase: *rank every remaining optimisation by the gap it closes, against the
HBM roof this configuration actually has.*

**Rev 3 — 2026-12-15 00:40.** Folds in the post-draft measurements: `wide-gemv`'s L1 on the real
TP8 shard mix (`notes/43` §9), `hc-opt`'s HC decode/prefill numbers (`notes/42` + lead hand-off),
the shipped `VLLM_GFX906_Q8_MULTIVEC=1`, and the HIP-graph node cost. **Lever ① is restated: the
dense weight-sharing lever is exhausted by MULTIVEC; only the HC 8-row Q8 path remains.** See
Appendix A.5 for the folded table.

**Rev 4 — 2026-12-15 01:20 (final).** Reconciliation pass:
* **Canonical shipped base** is the `kfusion-gdn` row: **c1 21.433 ms, c8 55.58 ms, agg 143.9 tok/s**
  (`Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` adopted; §1, §5, §8 updated from
  21.95/57.1). *(Rev 5.10: c1 21.433 is coherent/valid; **c8 55.58 / 143.9 are build#2 timings
  on a corrupt-output base — VOID as a c8 baseline**; see the rev-5.10 block above. **Retired
  in rev 5.14 — the shipped row is `tp8final` (17.867 / 52.195 / 153.27).**)*
* **Lever ① is now CLOSED**: `hc-opt`'s final result is −0.10 ms at M=4 / −1.91 ms at c8 — below
  the land gate, **default-OFF** (`notes/42`); the whole batch-5–8 weight-sharing family is
  closed (dense banked by MULTIVEC, wide kernel no-go, HC Q8 below gate).
* **④ prefill rewritten to the measured ledger** (`notes/33` §8.4b: expert MoE 601 ms = 24.5 %,
  HC fp16 335.9 ms = 13.7 %, Q8 dense ~240 ms = 9.8 %, fills ~15 ms = 0.6 %, residual ~51 %
  pending P4); the wide-token-tile MoE kernel is a measured negative; the dense two-plane repack
  is **available +3.57 % but default-OFF, not in the canonical env**; MoE bandwidth recovery is a
  ~+14 % ceiling never attempted.
* **⑤ fills retracted**: the "220 fills × 0.326 ms = 72 ms" trace is the `/tmp/p8d`
  `qwen4exp-dummy` 2-layer model, not the real 48-layer arch; real-path fills are **~15 ms =
  0.6 %** (`notes/33` §3.4/§8.4).
* **Collectives**: **97** ARs in the graph (96 + 1 PLE AR) + 1 logits all-gather outside →
  budget line **3.6 / 4.8 / 7.8 ms** @c1/c4/c8 *(rev-4 static-map draft; superseded by the rev-5
  trace: 6.07 / 7.23 / 11.51 ms, and by the rev-5.2 census: **98 ARs + 1 AG** = 96 layer ARs +
  embedding AR at idx 0 + PLE AR + logits AG)*; `ar-fuse`'s push-8 is **pending** (L1 invalid;
  env-ON boot is the decider, `notes/45` §7/§8).
* **②**: `GDN_GROUPED_MMVQ=1` is the one banked kernel-fusion win (−0.54 ms @c1 / −1.29 ms @c8
  e2e; L1 predicted −0.51/−1.93); grouping is otherwise exhausted (`notes/46`: only one dense
  group exists, MoE 144→96 dropped) — what remains is per-kernel execution efficiency.

**Rev 5 — 2026-12-15 01:35 (final).** `profile-decode`'s **FULL-graph trace** (01:11;
`/tmp/pd/adjust_B{1,4,8}.txt`; 99 nccl nodes/step; provisional family map) supersedes the 23:55
96-AR chain L1 as the *real-step* collective budget:
* collective bucket (skew-corrected): **6.07 ms @c1 (26.6 % of busy_adj), 7.23 @c4 (20.3 %),
  11.51 @c8 (19.6 %)**; 99 nccl nodes (98 untagged + the logits AG, last node 87.7/158.4/275.4 µs),
  per-node median **46.6 / 58.1 / 97.9 µs**; early nodes inflated, steady c1 42–50 µs.
* the chain L1 (3.53/4.63/7.57 ms) is the **transfer-only lower bound**; the real step adds
  ~10–19 µs/call of peer-arrival/compute skew. "The original 6.5 ms was close at c1 and
  understated c8." **AR-constrained ceilings: c1 103 t/s, c8 427 t/s aggregate** (was 140 / 540
  on the chain).
* **§5 is rewritten around the trace family map** (c1/c4/c8): collective 6.07 / gemm_dense 6.09 /
  norm_elem 3.42 / hc 3.18 / moe_expert 1.27 / gdn 0.69 / attention 0.93 / other 0.84 / fill
  0.24 / ple 0.03 at c1; c8: collective 11.51 / gemm_dense 12.44 / hc 11.50 / moe_expert 7.95 /
  norm_elem 5.32 / gdn 4.26 / attention 2.75. HC is **1.9×** its c1 byte roof (not 7–9×); routed
  experts 2.6×. A **36-call fp16 rocBLAS `Cijk` GEMM at 3.78–3.97 ms fixed across batch** is the
  largest non-collective kernel at c1/c4 — attribution pending, flagged as the top ② candidate.
  The c8 "~38.7 ms unknown" is resolved into families.

**Rev 5.1 — 2026-12-15 02:05.** 99-node read aligned with `ar-fuse`/`profile-decode`.
Transport-vs-skew split added (§5/§7③): trace collective = transfer floor 3.53 / 4.63 / 7.57 +
**skew 2.54 / 2.60 / 3.94 ms**; a faster collective removes only ~2.2 ms @c1 / ~5.3 ms @c8 of
transfer — the skew is a separate stream-ordering / replay-alignment lever, not transport.
`ar-fuse`'s `notes/45` agrees on the c8 byte set (9.22 ms), so both notes carry the same budget
(34.85 residual).

**Rev 5.2 — 2026-12-15 02:20 (census correction, `ar-fuse` + `profile-decode` readout 01:23;
`notes/45` `007aec0b48`).** The extra non-grid node is **not** a post-model collective — it is
the **embedding all-reduce at idx 0** (`VocabParallelEmbedding.forward`,
`vocab_parallel_embedding.py:596`, vocab-sharded `token_embd`): the first collective of the step,
which carries the **13.3 / 17.6 / 13.5 ms** launch skew (removed as `skew` by the trace). **PLE
is at `model.layers.1.ple` (layer 1), not layer 0** — corrected throughout (earlier revs' "layer
0" was a 0-based index slip). Census: **99 = 96 layer ARs + embedding AR (idx 0) + PLE AR (layer
1) + logits all-gather (idx 98, grid `[2,1,1]`) = 98 ARs + 1 AG**. Per-index medians: **steady
idx 31–97 = 46.2 / 56.8 / 97.2 µs; early idx 1–30 = 75.0 / 90.9 / 125.2 µs** (c1 only ~+29 µs;
c4/c8 heavier tails, multi-ms residual skew on nodes 1–2 in some steps); all-node median
46.6 / 58.1 / 97.9 µs. Optimistic push ceiling if a one-shot push also shortens early-node flag
propagation: **~3.1 ms @c1 / ~6.5–7.7 ms @c8** (transport-only stays ~2.2 / 5.3 ms; peer
compute/launch skew remains) — folded into §7③/§8.

**Rev 5.3 — 2026-12-15 02:05 (prefill + attribution pass).** Two notes landed that change the
ledger's open items:
* **P4 prefill trace** (`profile-decode`; `notes/33` §9, `notes/35`): the "65 % unknown" is now a
  measured family table — expert MoE **630 ms (25.8 %)**, rocBLAS fp16 GEMMs **610 ms (25.0 %)**
  incl. **HC down+inject 354.7 ms (engine call form 3.66 vs L1 2.12 ms/mix → ~147 ms reclaimable
  with no new kernel)**, QSA attention **313 ms (12.8 %; sparse splitk 295.8 = 12.1 %)**, Q8 dense
  **313 ms (12.8 %)**, all-reduce **222 ms honest (9.1 %; raw 560.6 is skew)**, GDN chunked
  **213 ms (8.7 %)**, HC elementwise 94, fills 19 (0.8 %); total **2444 ms** honest device time
  (unprofiled TTFT control 2452.8). §7④ rewritten with the measured levers; §0.6/§9 updated.
* **QSA FLOP correction** (`prefill-attn`): the sparse-attention row is **19.34 GFLOP/rank/layer
  useful (25.8 all-pairs) = 0.78 TF useful / 1.08 TF padded/GPU = 3–4 % of the 26.4 TF fp16
  roof — ~3–4× headroom, not ~30×**. The old `notes/33` §9.3 figure (0.52 TF / 1–2 %) dropped the
  PV dot and used the 8-rank upper bound; corrected in `notes/33` §9 (synced to the fork) and
  here; full L1/disassembly in `notes/49_prefill_attn.md` (final `e49d5de655`).
* **`Cijk` 36-call GEMM attributed** (`gdn-outproj`, `notes/47` draft): it is the **GDN
  `out_proj`**, kept on `x @ w.T` (37 GB/s) by a **stale shape allowlist** in `gguf.py:1155`
  (accepts TP2/unsharded `(2560,3072)/(2048,4096)`, misses TP8 `(2560,768)`). Fix = fp16
  row-GEMV behind `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV`, expected **−3.4…−3.5 ms at c1 and c8**
  (→ c1 ~18.0 ms, c8 ~52.1 ms); L1/e2e pending. Folded into §5.1/§7②/§9.

**Rev 5.4 — 2026-12-15 02:25 (`gdn-outproj` L1 row; e2e still pending).** Kernel-level L1, real
weights, 36-call chain of distinct `ssm_out` tensors, CUDA-graph replay: rocBLAS fp16 (current)
**3.571 / 3.572 / 3.571 / 3.573 ms/step** at M=1/2/4/8 (99.2 µs/call — matches the trace's
3.78/3.97 ms; the L1 36-chain is 0.94×@c1 / 0.90×@c8 of in-engine), **`_hc_gemv` 1-warp (chosen)
0.325 / 0.343 / 0.418 / 0.565 ms/step** (9.0/9.5/11.6/15.7 µs/call); the default 4-warp ladder
is 0.390/0.398/0.496/**1.566** (its M=8 wide kernel is 2.8× slower → shape-keyed 1-warp override
for `(2560,768)`); Q8 block-permuted MMVQ **rejected** (0.291/0.405/0.471/**1.052**; only wins
M=1 by 0.3 µs/call, loses M=8 29.2 vs 15.7 µs/call, and relL2 5.3–5.5e-3 vs 2.1e-4 = 26×
worse). Numerics: `_hc_gemv` ≡ rocBLAS (hc-vs-rocblas relL2 7e-6…1.6e-5, cos 1.00000000).
**Ledger model: out_proj 3.78 → 0.33 ms @c1 and 3.97 → 0.57 ms @c8 → −3.45 ms c1 / −3.40 ms c8
→ expected c1 17.98 ms (55.6 t/s), c8 52.18 ms (153.3 t/s aggregate)**; ±0.15 ms until the
env-ON boot (gate c1 ≤18.5, c8 ≤52.5). §5.1/§7②/§8/§9/A.5 updated.

**Rev 5.5 — 2026-12-15 02:35 (`prefill-attn` QSA launch-config L1; combined prefill boot running).**
QSA row corrected to: **1.99× launch-config ceiling; ~1.99× achieved on the kernel (L1), e2e
pending** — narrow `block_n=16, num_warps=1` **+ `amdgpu-sched-strategy=iterative-ilp`** gives
**11.92 ms/layer, 1.62 TF, 557 GB/s** vs 23.9 ms base (−47.8 %; second run 23.43 → 11.93 = 1.96×).
Expected e2e saving **−141…−149 ms = 5.8–6.1 %** → if run alone prefill_4096 **1666 → ~1765–1775
t/s**; remaining headroom (up to ~100–190 ms) is the multi-row masked kernel (`notes/49` §7), not
launch config. HC call-form: use **moerepack's A/B −124 ms** (`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`;
0.84× of the P4/L1 −147 ms ceiling). QM folded `VLLM_GFX906_QSA_PREFILL_NARROW=1` +
`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` + `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` into the combined prefill
boot: e2e delta = **combined HC+QSA (+MMQ if it helps prefill)**, attributed additively from L1:
**−124 + −141…−149 ms → predicted prefill ≈ 2185 ms → ~1870 t/s (range 1830–1880)**; c1 unchanged,
c8 = MMQ arm only (QSA/HC rules are prefill-gated by construction). §0.6/§7④/§9/A.5 updated.

**Rev 5.6 — 2026-12-15 02:45 (combined prefill boot MEASURED: `hc-mmq` row).**
`hc-mmq` (two-flag + QSA narrow + HC prefill layout + FLA chunk_h + MMQ arm): **prefill_4096
2017.1 t/s, TTFT@4096 2030.6 ms** vs control 1666.5 / 2457.8 → **+21.0 %, −427.2 ms** (`sha
77f688818c`, `.so b4fe2226cb37`, `env_sha 0f74af27`, dirty 0; prefill-attn 02:29).
**QSA is confirmed inside the combined arm:** HC −124 (A/B) + QSA −141…−149 (L1) + FLA −125
(A/B) = −390…−398; measured **−427 ms = 29–37 ms better than additive → no masking**, so QSA's
−141…−149 ms share stands. (Rev 5.8: the 29–37 ms excess is HC/FLA/QSA conservatism/interaction,
**not MMQ** — the MMQ arm measured no-gain for prefill, `notes/35` §10.) **QSA-alone e2e was not separately booted** — quote "L1 −141…−149 ms;
combined-boot prefill −427 ms with additive attribution". **Decode caveat (not QSA):** the
combined arm shows c1 **23.213 (+1.78)**, c8 55.847 (+0.27), TTFT@512 528.9 (+36.3); the QSA
flag is inert for `base_programs ≤ 512` (c1/c8 rows ≤ 8; T=512 = exactly 512), so the
regressions are **attributed by exclusion to non-QSA flags** (HC prefill layout / FLA chunk_h /
MMQ arm / E grid) — isolation pending; expected QSA-alone c1/c8/TTFT@512 = control. The shipped
base stays `kfusion-gdn` (21.433 / 55.580 / 143.94). §1/§0.6/§7④/§9/A.5 updated; the earlier
"predicted 2185 ms / ~1870 t/s" is replaced by the measured 2030.6 ms anchor.

**Rev 5.7 — 2026-12-15 02:55 (push-8 final: no row; AR stays trace-based).** `ar-fuse`: the
push-8 custom AR is **built, default-OFF, commit `87b5262313`, e2e NOT viable as-is** — the warm
retry (02:16–02:21; prewarm verified `Cached` 196–197 GB) engaged the custom path at init but
never loaded: first weight-load phase **178–185 s vs 30–31 s** in three flag-OFF warm boots
(`kfusion-gdn`, `pdprof`, `hc-mmq`; full load 54–78 s), 0/8 `Model loading took` at the 5-min
cut. The "cold cache, not the flag" attribution is **retracted — the flag itself slows the host
load ~6× even warm; mechanism unidentified**. No AR kernel ran in-engine; **L1 timing invalid**
(5 KB eager RCCL jumped 95.9 µs → 851 ms after `import vllm`; in-graph one-rank spin); operator
correctness order-exact / 8-rank-identical / ≤1 ULP. **No A/B row exists, so §7③/§8/A.5 keep the
AR line trace-based (6.07 / 7.23 / 11.51 ms; floor 3.53 / 4.63 / 7.57 ms)**; the potential
ceilings (transport 2.2 / 5.3 ms; optimistic 3.1 / 6.5–7.7 ms) remain **potential only**.
`notes/45` final `d01ec75b65` (§8 rewritten with retry #2, §9 updated).

**Rev 5.8 — 2026-12-15 03:00 (`notes/49` final; attribution/basis closed).** `prefill-attn`:
`notes/49_prefill_attn.md` is final — `9cad80af02` (code+test+note), docs-only `bb56248d27`
(§5 dispatch check + §6.1 e2e), `e49d5de655` (wording). Two corrections folded:
* **The 29–37 ms by which the measured −427 ms beats the additive sum (−390…−398) is NOT the MMQ
  arm** — the MMQ arm measured **no-gain** for prefill (`notes/35` §10); the excess is
  **HC/FLA/QSA conservatism/interaction**. The combined arm is **not adopted as the shipped
  base**; base stays `kfusion-gdn`.
* **Basis confirmed**: 12.1 % = **295.8 / 2444 ms** honest device time (same as this note);
  e2e deltas on the **unprofiled TTFT control 2457.80 ms** (`kfusion-gdn`) → −427.16 ms =
  **−17.38 %**; QSA share −141…−149 ms = **5.7–6.1 % of 2457.80** (5.8–6.1 % of 2444).
* **Isolation**: no isolation boot as of 02:35; the `hc-mmq` row is unchanged and is the row
  quoted; a future boot would only name the non-QSA c1/TTFT@512 culprit (QSA inert at ≤512
  tokens) and would update `notes/49` §6.1 only if it changes the combined row. §1/§9/A.5 are
  not held. `notes/49` references below updated from "(in progress)" to final `e49d5de655`.

**Rev 5.9 — 2026-12-15 03:05 (`gdn-outproj` e2e row MEASURED; the ② headline is now banked).** **(c8 / agg rows in this block are VOID — see rev 5.10; c1 17.952 stands.)**
Arm boot (two-flag base + `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`, canonical `[1..8]` grid, HEAD
`08cccc14e9`, `.so b4fe2226cb37`, `env_sha 935ef39f`, KV 588,160, dirty 0; 1 boot, row
`gdn-outproj` in `results/scoreboard.csv`; attach replicate 17.954 / 52.292):
**c1 17.952 ms (−3.48, −16.2 %), c8 52.314 ms (−3.27, −5.9 %), agg 152.92 t/s (+9.0, +6.2 %)**;
prefill 1664.6 t/s and TTFT 493.5 unchanged; **L1→e2e mask 1.01 @c1 / 0.96 @c8** (c1 lands on
the 17.98 model; c8 0.14 ms short of 52.18 because the isolated 36-chain under-prices
in-engine out_proj at 0.90× — L1 3.573 vs trace 3.971; trace-bounded model −3.40 vs measured
−3.27). **Numerics bit-identical**: prompt PPL 1.2318803027669676, forced NLL 0.16043566408468535
(0.00 % rel); hc-vs-rocblas relL2 7.4e-6…1.6e-5, cos 1.00000000, max_abs ≤4.9e-4.
**c1 kernel block 9.17 → 5.69 ms (486 GB/s), c8 32.05 → 28.78 ms (246 GB/s).** Adopt recommended
(`notes/47` `a5bf2da72e`, engine `6cf14c8377`: `gguf.py` gate+helper, `envs.py` flag default 0,
`low_latency_gemm.py` `_THIN_GEMV_WARPS={(2560,768):1}`). **Also resolved:** `hc-mmq`'s decode
regression (c1 23.19, TTFT@512 +36) was the **HC-layout flag leaking into decode**, fixed by
hc-opt's M-gate `e0098e0562` — **not** the `[1..8]` grid; the clean base+grid arm at 17.952
proves it. The canonical base row in `results/scoreboard.csv` is still `kfusion-gdn`; this note
quotes the with-fix row as a measured arm (adopt recommended). §0/§1/§5/§5.1/§7②/§7④/§8/§9/A.5
updated.

**Rev 5.10 — 2026-12-15 03:15 (c8 VOID: batch-8 corruption on the build#2 base; ② c1 banked, c8
pending fixed-base control).** `gdn-outproj`/`profile-decode`/`kernel-fusion`/`lead` (`notes/46`
§8, `notes/99`, `notes/47` `acca6ffce1`/`dc2ee21166`): **every two-flag-base boot on build#2
(`.so b4fe2226cb37`, csrc `f81b1bc04b`) produced garbage batch-8 decode** (batch8 PPL 1.7–92,
degenerate texts) while **c1–c4 and prompt PPL were bit-clean**; the pre-build#2 `.so`
(`7d9d98fe`) is coherent at c8. Build#2 two-flag boots affected: `hc-mmq`, `gdn-outproj`,
`qsa-maxm` (no out_proj/MMQ/HC flags), `iso-legacy` (legacy `[1,2,4,8]` grid), `iso-fix`,
`iso-nogdn` (build#2 + MULTIVEC only) — which exonerates the `[1..8]` grid, the out_proj flag
and `GDN_GROUPED` alone. **Root cause** (`d8c175c0f0` + `notes/99`): the build#2 csrc
grouped-multivec arm is shared with the grouped/sharded-same-type dispatch and **ignores
`dst_stride`/`row_offset`** → rows 5–8 of the GDN in-proj are scrambled, env-independent; the
kernel arithmetic is fine (isolated check bit-identical), the defect is in the model-path output
handling. **Fix: csrc revert `d8c175c0f0` + rebuild (in progress)**; the earlier Python-only
`95bee55420` was necessary but not sufficient.
**Consequences for this ledger — c8 numbers, not c1:**
* **VALID (coherent):** **c1 17.952 ms (−3.48, −16.2 %)** with the out_proj arm (attach 17.954);
  prefill 1664.6 t/s / TTFT 493.5; L1 warps=1 numerics (hc-vs-rocBLAS relL2 5.9e-7 @M=1 /
  8.0e-6 @M=8, cos 1.00000000); dispatch gate; **c4** timings (rows 1–4 coherent in every boot).
* **VOID pending fixed-base control:** the arm's **c8 52.314 (−3.27)** and **agg 152.92 (+9.0)**;
  the c8 kernel block 28.78 / 246 GB/s; the "c8 arm 0.19 ms margin"; **and the control c8
  55.580 itself** — `kfusion-gdn` (`kfusion-gdn` was `.so b4fe2226cb37`, build#2) and the
  01:11 FULL-graph trace's **c8 column** (same `.so`, `notes/35`) were timing-only on a
  corrupt-output base. **All measured c8 anchors in this note are timing-only; c8 latency
  comparisons against 55.580 are not admissible until the fixed-base control exists.** (c8
  *byte* arithmetic — 5.570 / 7.094 GB, 9.22 ms roof, 1105 HBM-only — is unaffected; the c8
  ceilings 427 / 386 / ~350–360 stand as arithmetic on the byte set + collective line, with the
  measured anchor pending.)
* **Expected on the fixed base** (`notes/47` §6.6): control c8 ≈**56.2–58 ms** (note 46 §8
  guard-only ≈56.2–56.4; `gdn-outproj` ≈57.4–58 with grouped GDN rows 5–8 disabled ≈ +1.9 ms and
  the buggy dispatch arm removed), out_proj arm ≈**54.1–54.7 ms** → **c8 delta ≈ −3.3 ms** (L1
  trace-bounded −3.40) **if** the batch-8 numerics come back clean; the 52.5 gate is re-based.
  `gdn-outproj` sends the fixed-base c8 row (arm + control, coherent) for re-banking.
  **② is now: c1 17.952 banked; c8 VOID pending fixed-base control.**

**Rev 5.11 — 2026-12-15 03:20 (fixed-base control measured: batch-8 corruption FIXED; control c8
56.66; 56.2–58 range collapses).** `gdn-outproj`: `iso-revert` boot — HEAD `60e6e66ce5`, `.so
ff25938d2c7d` (csrc revert `d8c175c0f0` + rebuild), two-flag base + `[1..8]`, no extra env,
`env_sha 9f208440`, KV 584,168, dirty 0: **batch-8 output coherent** (`batch8_ppl` [1.11, 1.14,
1.13, 1.27, 1.23, 1.15, 1.16, 1.18], coherent English c8 texts; prompt PPL 1.23188, b1 1.17;
`logs/reval2/numerics-iso-revert.json`). **Fixed-base control: c1 21.478 (attach 21.484), c8
56.66 (attach 56.642), agg 141.19, prefill 1665.0, TTFT@512 493.2.** The corrupt-base
`kfusion-gdn` row is **retired** (c1 21.433 valid timing; c8 55.580 +1.08 ms below the fixed
base). `gdn-outproj` arm on the fixed build: **expected c8 ≈53.3–53.4** (56.66 − 3.27…−3.40;
trace-bounded −3.40 → 53.26), **c1 ≈17.95–18.0** (old arm 17.952 was on the same rows-1 path),
**agg ≈149–150 t/s** — **pending the fixed-build arm row + batch-8 numerics gate** (matrix or
their boot; exact row + env_sha/sha to come). c8 trace/family map: the 01:11 trace is build#2, so
the c8 column stays timing-only; the +1.08 ms fixed-base shift lands in the c8 kernel block
(anchor 32.05 → ≈33.1 on the same decomposition) and a re-trace is optional — **the delta vs the
fixed control is the robust number**. §0/§1/§5/§5.1/§7②/§8/§9/A.5 updated.

**Rev 5.12 — 2026-12-15 03:30 (final-bundle batch-8 numerics GREEN on the fixed build; only the
timing row is pending).** `gdn-outproj`: matrix attempt-1 stopped at 03:25 on a **harness path
bug** (`reval2_numerics` writes `logs/reval2/numerics-final.json`; the gate looked in
`logs/tp8final/`) — **not numerics**; re-running `numerics_gate.py` on the actual data is
**GREEN**: prompt_ppl **1.2318803027669676** (identical to reference), batch-1 decode PPL
**[1.1195, 1.1195]** (= the old arm's 1.11947), **batch-8 decode PPL [1.072, 1.251, 1.214, 1.18,
1.218, 1.133, 1.15, 1.118] ×2** — all inside 1.00–1.35 (healthy control 1.07–1.31; corrupt
2.5–93), first divergence [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61] (3–64 ✓), coherence 8/8;
bench/ppl.py b1 1.3732, b8 1.3119–1.3732 (inside the gate-F bands; ppl.py's own hardcoded
llama.cpp 4.22–25 `FAIL` print is ignored by the gate). **Bundle** = fixed binary `ff25938d` +
out_proj rows 1–8 + `SMALL_M=8` (shared-weight small-M GEMV to 8 rows) + `HC_PREFILL` +
`QSA_PREFILL` + `FLA` + two-flag base, `[1..8]`. So **the c8 corruption is gone and `_hc_gemv`
at rows 5–8 on a correct base produces coherent output** — the out_proj rows-5–8 c8 claim is
**numerically validated e2e**; **only the timing row is pending** (attempt 2 relaunched 03:26;
archived `logs/tp8final/boot1-gatepath-bug/`). Expected when the timing lands: bundle c8 ≈
**52.3–52.4 ms** (control 56.66 − out_proj ≈3.3 − SMALL_M ≈1.0), **agg ≈153 t/s**; attribution
(out_proj vs SMALL_M) from the measured row. §1/§5/§7②/§8/§9/A.5 updated; c1 17.952 remains
banked, c8 re-bank pending the bundle row.

**Rev 5.13 — 2026-12-15 03:35 (EARLY bundle timing from the running matrix attempt 2; canonical
quick_probe attach row still pending ~04:05–04:10).** Gate **GREEN** at 03:31:27 (path fix
worked; numerics as rev 5.12). **Ladder** (S1 512/256, 2 reps): **c1 tpot 17.97 / 17.89 ms
(median 17.93)**; **c8 tpot 52.92 / 52.86 ms (median 52.89)**; c8 agg in ladder 130.5 t/s
(tokens/wall metric; the quick_probe formula 8/c8_ms gives **≈151 t/s** expected). **Churn
b1..b8 (2 reps): b1 17.9, b2 24.3, b3 27.5, b4 31.0, b5 41.2, b6 43.6, b7 49.5, b8 50.7 ms**
(pure-decode 8-stream step; old corrupt base sched-E b8 ≈55.7–55.9, b1 ≈21.8). **vs fixed-base
control (`iso-revert` 21.478 / 56.66): c1 −3.55 ms (−16.5 %); c8 −3.77 ms (−6.7 %).**
Attribution: **out_proj ≈ −3.4 ms** (trace-bounded 3.971 → 0.565; in-engine/L1 factor) +
**SMALL_M ≈ −0.37 ms** (residual; on the corrupt base qsa-maxm-vs-kfusion-gdn showed −1.0, so
SMALL_M's contribution is smaller on the fixed base / in the bundle); **the c8 delta −3.77 ms is
the robust attribution-free number**. Ladder numbers are **early bookkeeping** — the canonical
quick_probe attach row (c1_ms / c8_ms / agg; expect c8_ms ≈52.8–52.9 → agg ≈151 t/s, c1_ms
≈17.9) + `notes/47` §6.6 fill + commit SHA land ~04:05–04:10, then ② is re-banked. §0/§1/§5/
§7②/§8/§9/A.5 updated; expected ranges replaced by early measured (attach-pending) values.

**Rev 5.14 — 2026-12-15 04:20 (FINAL bundle attach row banked; ② closed).** `gdn-outproj`'s
`tp8final` `quick_probe` attach row (04:12:17; HEAD `551bce3909b0`, `env_sha a9cee315`, `.so
ff25938d2c7d`, engine `d8c175c0f0` + Python `95bee55420`, dirty 0, bin_stale 0, csrc_newer 0,
KV 589,491, capture `[1..8]`, allreduce `[]`, probe_s 14.2; `results/quick_probe/
20261214T201217816499-attach-551bce3909b0.json`; scoreboard row `tp8final`):
**c1 17.867 ms · c8 52.195 ms · agg 153.271 t/s · prefill_4096 2004.677 t/s · TTFT@512 462.017 ms
· TTFT@4096 2043.222 ms.**
Fixed control `iso-revert` attach (03:16:12, HEAD `60e6e66ce5`, `env_sha 9f208440`, `.so
ff25938d2c7d`): c1 21.484 (boot 21.478), c8 56.642 (56.66), agg 141.238 (141.193), prefill
1668.265 (1664.996), TTFT@512 491.314 (493.17), TTFT@4096 2455.246 (2460.065).
**Deltas (attach vs attach): c1 −3.617 ms (−16.8 %), c8 −4.447 ms (−7.9 %), agg +12.03 t/s
(+8.5 %), prefill +336.4 t/s (+20.2 %), TTFT@512 −29.3 ms, TTFT@4096 −412.0 ms** (boot-vs-boot
−3.611 / −4.465 / +12.08 / +339.7 / −31.2 / −416.8). Both old absolute bands met (c1 17.87 ≤
18.5 ✓, c8 52.20 ≤ 52.5 ✓); the meaningful fixed-binary comparison is **−3.62 / −4.45 ms**.
**Numerics GREEN** (gate 03:31:27; `logs/tp8final/numerics_gate-final.json`,
`logs/reval2/numerics-final.json`): prompt_ppl 1.2318803027669676, b1 [1.1195, 1.1195], b8
[1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118]×2, first_div [4,4,4,4,4,4,24,24,27,27,
27,27,27,27,61,61], coherence 8/8; ppl b1 1.3732, b8 1.3119–1.3732. **Attribution: c8 −4.45 =
out_proj ≈ −3.4** (trace-bounded 3.971 → 0.565; L1 36×99.3 → 15.7 µs = −3.01 isolated; in-engine
/L1 0.90) **+ SMALL_M ≈ −1.05** (matches corrupt-base qsa-maxm−kfusion-gdn −1.01); **c1 −3.62 =
out_proj −3.48 + residual −0.14** (fixed control 21.484 vs old `kfusion-gdn` 21.433 = +0.05).
Prefill/TTFT deltas belong to HC_PREFILL + QSA_PREFILL + FLA (not out_proj/SMALL_M). **Budget:
c1 kernel block 21.484 → 17.867: 9.21 → 5.59–5.60 ms (≈494 GB/s); c8 kernel block 33.13 →
≈28.7 ms (≈248 GB/s, fixed-base decomposition); agg 141.2 → 153.3.** Note 47 final `9af9aa1094`
(parent `98ab805454`; §6.6 full table, §7 adopt rows 1–8; workspace == docs). Commit chain:
engine `6cf14c8377` → `a303164a7b` → `a5bf2da72e` → `acca6ffce1` → `dc2ee21166` → `9af9aa1094`.
`kfusion-gdn` c8 55.580 stays retired (+1.08 ms lands in the c8 kernel block). Only pending
item: server teardown (QM). **② is closed: c1 17.867 / c8 52.195 / agg 153.27 banked.**

**Rev 5.15 — 2026-12-15 04:35 (coherent final-binary trace `tp8prof`; the c8 column is no longer
build#2).** `profile-decode`: boot `tp8prof` 04:18:07–04:20:27, `.so ff25938d2c7d`, engine
`95bee55420`/csrc `d8c175c0f0`, final adopted ENV + `[1..8]` grid + CUDA-only profiler, KV
592,596, capture 2/2+8/8, teardown clean 04:23:36; artifacts `logs/tp8final/trace/`, full
tables in `notes/35` §11, `notes/99` §18. **Workload: 128-token identical prompts** (16 output
for traces, 32 for controls). **Unprofiled controls (same boot): c1 17.858 / 18.115 (mean
17.986); c8 50.441 / 50.494 (mean 50.468, agg 158.5).** F1 **1996** kernels/step; F8 **3003**
(+216 vs build#2 — GDN in-proj ungrouped at M>1).
**Trace (skew-corrected medians):** c1 busy_adj **19.05** (AR 5.93, noncol 13.20; +1.06 over
control); c8 busy_adj **51.83** (F8b 51.96; AR 11.22, noncol 40.50; +1.36).
**Family map, coherent final binary (ms/step; c1 share / c8 share):** collective 5.93 (31.1 %)
/ 11.22 (21.6 %); hc 3.17 (16.6 %) / **11.48** (22.1 %); gemm_dense **2.71** (14.2 %) / **9.24**
(17.8 %); norm_elem 3.39 (17.8 %) / 5.75 (11.1 %); moe_expert 1.26 (6.6 %) / **5.28** (10.2 %);
gdn 0.68 (3.6 %) / 4.23 (8.2 %); attention 0.88 (4.6 %) / 2.67 (5.2 %); other 0.83 / 0.77;
fill 0.23 / 0.62; moe_route 0 / 0.38; ple 0.03 / 0.04.
**Budgets (128-prompt; byte set unchanged, 7.094 GB → 9.22 ms, 2.766 GB → 3.60 ms):**
* **c8: 50.47 = 11.22 AR + 9.22 HBM + 3.78 nodes (3003×1.26 µs) + 26.24 kernel block (270 GB/s)**
  (trace noncol 40.50 → noncol−HBM−nodes 27.49; busy_adj 51.83 = +1.36 profiler residual).
* **c1: 17.99 = 5.93 AR + 3.60 HBM + 2.51 nodes + 5.95 kernel block (465 GB/s)** (busy_adj
  19.05 = +1.06).
* Build#2 map (c8 timing void): c8 kernel block **32.05 ms / 221 GB/s → 26.24 ms / 270 GB/s
  (−5.81)**; c1 kernel block 9.17 → 5.95.
* vs `iso-revert` control 21.478 / 56.66: c1 **−3.49**, c8 **−6.19**. Decomposition (trace,
  128-prompt): c1 −3.48 = out_proj (Cijk 3.78 → `_hc_gemv` 0.30; `_hc_gemv_kernel` 98→134
  calls); c8 = kernel block −5.81: **out_proj −3.19** (3.97 → ≈0.78 inside `_hc_gemv_wide`
  98→134 calls, 21.7 µs/call), **indexer −1.19** (`triton_matmul` 12×112.3 µs →
  `_small_m_gemv` 12×~13 µs), **GDN in-proj ungroup at M>1 +2.08** (`grouped_multivec`
  48×1.83 gone; `multivec` 110→254 calls, 3.19→5.27), **norm_elem +0.43** (quantize
  158→266), **MoE routing −2.67** (7.95 → 5.28; per-call 108.9→74.4 / 48.7→26.8 µs),
  **median-basis residual −1.27** (terms sum −4.54 vs kernel-block Δ −5.81; on the
  trace-noncol basis 46.12→40.50 = −5.62 the residual is −1.08 — family-median
  non-additivity, both true on their own bases), then **AR −0.29, nodes +0.98, − fixed-base
  shift 1.08** (56.66 vs 55.58) → **−5.81 −0.29 +0.98 −1.08 = −6.20 ≈ −6.19** ✓
  (55.58 −5.81 −0.29 +0.98 = 50.46; 56.66 −6.19 = 50.47).
* Matrix headline **stays attach c1 17.867 / c8 52.195** (512-in/128-out); the trace's c1
  matches (17.86–18.11 ≈ 17.89) but **c8 50.47 is 1.7 ms lower because μ**.
**Caveat — c8 MoE is routing-dependent (do not quote 5.28 as a lever):** with coherent,
identical 128-token prompts all 8 streams decode the same tokens and coalesce onto one expert
set (`moe_q8_0<true/false>` 48+48 calls at 74.4/26.8 µs vs 108.9/48.7 on the corrupt-dispersed
build#2 trace). The matrix 512-prompt c8 cells (52.20–52.97) sit **1.7–2.5 ms above the
128-prompt T8 (50.47)**; that spread is routing/prompt-dependent MoE (+ possible minor context
term), not a lever. A heterogeneous real 8-stream batch should approach the old 7–8 ms MoE.
**Do not mix the 128-prompt trace arithmetic with the 512-prompt attach/ladder rows in one
cell**: headline = attach 17.867 / 52.195; family map/arithmetic = 128-prompt (c1 matches; c8
−1.7 ms routing; on the attach row the kernel block is 52.195 − 11.22 − 9.22 − 3.78 ≈ **28.0 ms
/ 254 GB/s**; fixed control 56.642 → 32.42 ms / 219 GB/s on the same AR/nodes).
**Ceilings re-based on the final trace's AR 11.22:** ideal byte set 8/(7.24+11.22) = **433**
(was 427 with 11.51); shipped dense set 8/(9.22+11.22) = **391** (was 386); dense at measured
floor ≈ **355–363** (was ~350–360). The difference is +1.5 %; the tables keep the build#2
11.51 figures as conservative and the re-based numbers are quoted in §5.2/§8. §0/§5/§5.1/§5.2/
§7②/§8/§9/A.5 updated.

**Rev 5.16 — 2026-12-15 04:50 (final AR line 5.93 / 7.23 / 11.22; note 49 final; fixed-control
prefill additive check).**
* **Final AR line (ar-fuse / `profile-decode`; `notes/45` `a2d40aa544`, `notes/35` §11): c1
  5.93 / c4 7.23 / c8 11.22 ms.** Only c1 and c8 were re-traced on the coherent final binary
  (`tp8prof`); **c4 7.23 is unchanged** — the build#2 batch-8 corruption touched rows 5–8
  only, so the B4 (4-row) trace was already coherent and there is no c4 re-take. The build#2
  two-flag trace **6.07 / 7.23 / 11.51** is kept as the historical map. 99 nodes unchanged
  (96 layer AR + embedding AR idx 0 + PLE AR `model.layers.1.ple` + logits AG); steady-node
  medians 46.2 / 56.8 / 97.2 µs unchanged. **Skew: 5.93 − 3.53 = 2.40 @c1, 7.23 − 4.63 = 2.60
  @c4, 11.22 − 7.57 = 3.65 @c8** (was 2.54 / 2.60 / 3.94). Transfer floor 3.53 / 4.63 / 7.57
  and transport-only savings 2.2 / 5.3 ms unchanged. **AR share: 31.1 % of busy_adj at c1 /
  21.6 % at c8 (≈33 % / ≈22 % of the unprofiled step) → AR is now the largest single family
  at c1 (5.93 vs norm_elem 3.39, hc 3.17, gemm_dense 2.71) and second at c8 (hc 11.48 > AR
  11.22 > gemm_dense 9.24).** Push-8: **never tested on `ff25938d2c7d`**; the host-load
  regression was on `b4fe2226cb37`; any retry must be on the final config vs `tp8final`;
  **still no A/B row** → the AR line stays measured/trace-based and the transport/optimistic
  savings remain potential only.
* **`notes/49` final SHA = `5914530fad`** (parent `e36af44271`), after `bca89f2361` (parent
  `d617fcf30c`), `bb56248d27`, `e49d5de655`; workspace == docs. §7④/§9 refs now cite
  `5914530fad`; historical rev-5.8/5.11 rows keep `e49d5de655` as the then-current SHA.
* **Fixed-control prefill additive check** (`notes/49` §6.2): HC −124 (A/B) + QSA −141…−149
  (L1) + FLA −125 (A/B) = −390…−398 predicted vs **−412.0 ms measured** (TTFT@4096 2455.25 →
  2043.22, attach-vs-attach) → **14–22 ms better than the sum → no masking**; QSA share
  unchanged −141…−149 ms (5.8–6.1 % of 2444; 5.7–6.1 % of 2457.8). The `hc-mmq` row (2017.1
  t/s / 2030.6 ms, −427.2 ms boot) stays the earlier combined measurement; the ~15 ms spread
  is the fixed binary + HC M-gate, QSA flag identical. `hc-mmq`'s c1/TTFT anomaly = the
  build#2 `.so` batch-8 defect (`notes/33` §13, `notes/99` §19), not the prefill flags.
  §7④ re-based to the final bundle: **prefill_4096 2004.68 t/s / TTFT@4096 2043.22 ms** vs
  control 1668.27 / 2455.25 → **+336.4 t/s (+20.2 %), −412.0 ms**; parity with llama.cpp
  (1870 ms) needs **−173 ms**: dense repack −88 (measured) + ~45 % of the GDN-chunked
  ceiling, or ~91 % of GDN alone; both ceilings → 1765 ms → **~2320 t/s**.

**Rev 5.17 — 2026-12-15 05:05 (close-out symmetry: c1 ceiling on the final AR; note 45 re-based).**
`ar-fuse` re-based `notes/45`'s ceilings on the final AR line too (`47c3075b9f`, docs-only):
**433 ideal / 391 shipped-MULTIVEC / ~355–363 dense-floor** (was 427 / 386 / ~350–360 on 11.51;
+1.5 %), plus **c1 1/(3.60 + 5.93) = 105 tok/s on the final line** (was 103 on 6.07). This note
now states both: the tables keep the conservative build#2-11.51 figures (427 / 386 / ~350–360;
c1 103) and §5.2/§8 quote the re-based **433 / 391 / ~355–363** and **c1 105**. Nothing else
moved; `notes/45` final `47c3075b9f` (on `a2d40aa544`), 37 ↔ 45 agree on every number. The only
trigger for any future change is a diagnosed push-8 host-load interaction + a final-config A/B
row (never tested on `ff25938d2c7d`; regression was on `b4fe2226cb37`); until then AR stays
measured/trace-based and 37 is final.

**Rev 5.18 — 2026-12-15 05:20 (arithmetic fix in the c8 decomposition; no measured number
moved).** `profile-decode` caught that the listed c8 terms summed to −4.93, not −6.19: the
kernel-block decomposition (out_proj −3.19, indexer −1.19, GDN ungroup +2.08, norm_elem +0.43,
MoE −2.67) sums to **−4.54** vs the stated kernel-block Δ **−5.81** → **median-basis residual
−1.27**; on the trace-noncol basis (46.12 → 40.50 = −5.62) the residual is −1.08 —
family-median non-additivity, both true on their own bases. The −1.08 written in the old
sentence was the **fixed-base shift** (55.58 → 56.66), not a residual. **Clean sum: −6.19 =
−5.81 (kernel block) − 0.29 (AR) + 0.98 (nodes) − 1.08 (fixed-base shift) → −6.20 ✓**;
build#2-map basis 55.58 − 5.81 − 0.29 + 0.98 = **50.46** ✓; 56.66 − 6.19 = **50.47** ✓. Fixed in
the rev-5.15 header, §0.6②, §7② and the A.5 rev-5.15 row. **No measured number moves** (AR
5.93/7.23/11.22, controls 17.99/50.47, kernel 5.95/26.24, families, budgets, routing caveat
unchanged).

**Rev 5.19 — 2026-12-15 05:25 (round 3: dense two-plane repack ADOPTED; `tp8repack` is the new
canonical row; prefill parity re-based).** `tp8repack` boot: venue FINAL_ENV +
**`VLLM_GFX906_Q8_REPACK_MMQ=1`**, FINAL_FLAGS, `.so ff25938d…`, tree `84dc14db80` (docs), **gate
GREEN** (prompt 1.23188, batch1 repeat True, batch8_med 1.1646, 8/8 coherent), `env_sha
fc6b76ea`, startup witness "gfx906 Q8_0 prefill GEMM: two-plane repacked layout + 64x128 dp4a
tile (dense; decode keeps the canonical layout)"; scoreboard row `tp8repack` (gate GREEN, utc
2026-12-14T21:09:45Z = 05:09:45 +08).

| | `tp8repack` (canonical) | `tp8final` | Δ |
|---|---:|---:|---:|
| prefill_4096 (attach) | **2090.69 t/s / 1959.16 ms** | 2004.68 / 2043.22 | **+4.3 % / −84.1 ms** |
| S2 4096/256 TTFT | **1957.0 / 1958.8 ms** (prefill 2093 t/s) | 2039.0 / 2039.9 | **−81 ms** |
| TTFT@512 | **447.91 ms** (512-prefill 1143 vs 1102 t/s) | 462.02 | −14.1 ms |
| c1 | 17.956 ms / 55.7 t/s | 17.867 / 56.0 | +0.09 ms (noise) |
| c8 | 52.382 ms / 152.7 t/s | 52.195 / 153.3 | +0.19 ms (noise) |
| S2 decode | 54.8 / 54.6 t/s | 54.53 | unchanged |

**Decode/c8 side unchanged** (repack is dense prefill only; decode keeps the canonical layout):
c1 17.956 / c8 52.382 / agg 152.7 vs 17.867 / 52.195 / 153.27 = +0.09 / +0.19 ms = noise; c8
budget/AR 11.22/kernel 26.24 and ceilings 433/391/~355–363 unchanged; c4 unchanged.
**Parity re-based**: pp4096 2093 t/s vs llama.cpp 2190 → **0.955×** (was 0.92×); gap to the
1902 ms yardstick: **S2 1957 ms → ~55 ms**, attach 1959.2 ms → ~57 ms. Remaining levers:
**QSA multi-row** (open; bound −65…−105 ms on the current 12×11.92 = 143 ms → parity crossed if
it lands), other pinned FLA `chunk_o`/`kkt`/`solve_tril` **~27 ms at stake** *(rev 5.20:
**measured away — not a lever**; see below)*, **GDN chunked**
(re-stated: the old −190 ms ceiling was on the 213 ms base including the 149 ms `chunk_h` that
the FLA pin already fixed; current GDN chunked ≈86 ms *(rev 5.21: **config ceiling ≈ −3.3 ms
only**; the remaining ~80 ms is kernel-redesign territory, not a ×36 config lever — the "~−60 ms"
figure is withdrawn)*),
MoE ≤+14 % (not attempted). The old "2453 − (147+148+190+88) = 1880 → ~2180 t/s" arithmetic and
the "2039 − (190+88) ≈ 1760 → ~2330 t/s" form are **superseded** by the measured **1957 ms
anchor − ~55 ms** (report §18.3 wording). **B (QSA multi-row)**: L1 shot running (hard stop
06:45); if ≥1.25× → e2e boot ~07:00–07:15; for this rev **B is open with the bound unchanged**.
**P1 row pending** (reval2 confirm); `tp8final` remains the decode-basis/round-2 row.
§0/§1/§5/§5.2/§7④/§8/§9/A.5 updated.

**Rev 5.20 — 2026-12-15 05:40 (pinned-FLA lever measured away: the "~27 ms" line is retracted;
`kkt`/`merge64`/`solve16` closed).** `moerepack` (`notes/33` §15, docs mirror `eced184dd7`; raw
`results/kernel/moe/gdn-sweep-20261215-0526/` + `-0527/`): sweep of the gfx906-pinned FLA
chunk-prefill kernels at the TP8 prefill shape (T=4096, H=6, Hg=2, K=V=128, BT=64; 1 GPU, two
runs). **`chunk_o`** pinned `BK=32,BV=32,w=2,ns=2` → best `BK=64,BV=64,w=4,ns=2`: chain
`chunk_gated_delta_rule_fwd` **1.664 → 1.575 ms/layer** (−0.089…−0.095, reproduced in both
runs); kernel **0.486 → 0.39 ms/layer (1.23×)**; ×36 = **−3.3 ms per 4096-token prefill**
(+0.16 %, 2004.7 → ~2008 t/s), **bitwise identical outputs** → **below e2e row noise; NOT
adopted, no boot spent** (override recipe in `notes/33` §15). **`kkt`**: pinned `BK=32,w=2` is
already best (all 5 alternatives slower, +0.09…+0.61 ms/layer). **`merge64`**: pinned `w=2` best
(w4 +0.27, w8 +0.39; changes accumulation 3.8e-6). **`solve16`**: w1/w2/w4/w8 identical (kernel
≈0 time). → **`kkt`/`merge64`/`solve16` already optimal — closed.** **`chunk_h` confirmation**:
reverting to pinned `BV=32,w=2` costs **+3.80 ms/layer in chain context → +125–137 ms** (vs
16x4); the −125 ms `chunk_h` win is the only large pinned-FLA item. *(Caveat: the first baseline
in a process is 1.91–1.97 ms/layer, CV 4–8 %, vs steady repeat 1.664/1.721 ms, CV 0.1 % — use
the steady baseline.)* **Consequence for the round-3 parity lane (~55 ms gap):** with the
pinned-FLA "~27 ms" measured away, the only pinned-config-class lever left is **QSA multi-row**
(open; −65…−105 ms on the current 143 ms → parity crossed if it lands). **GDN chunked is NOT a
config lever** (rev 5.21): after the `chunk_h` fix it is ≈86 ms, and **config tuning recovers
only −3.3 ms** (`chunk_o`, not adopted; `recompute_w_u` autotunes 9 configs, BV=64/w=4;
`kkt`/`merge64`/`solve16` optimal); the remaining ~80 ms sits in `recompute_w_u` 28.2 ms
(~0.7 TF), `chunk_o` ~14 ms (~2.9 TF) and `chunk_h` ~22 ms (2.4–2.8 TF) = **kernel-redesign
territory** (like the QSA multi-row rewrite), not a pinned-config/×36 arithmetic lever. MoE
≤+14 % on top. §0.6④/§7④/§8/A.5 updated; the earlier "other pinned FLA ~27 ms" is retracted;
the "**~−60 ms** GDN-chunked ceiling" is **withdrawn** as a config claim.

**Rev 5.21 — 2026-12-15 05:55 (GDN-chunked calibration: the "~−60 ms config ceiling" is
withdrawn; config tuning recovers −3.3 ms only — the other ~80 ms is kernel-redesign
territory).** `moerepack` (05:50; `notes/33` §15): after the `chunk_h` fix, the remaining GDN
chunked prefill time is **≈86 ms** = `chunk_h` 16x4 **22.2** + `recompute_w_u` **28.2** +
`chunk_fwd_o` **17.5** + `merge64` 5.2 + `kkt` 4.6 + `scalar_sigmoid_mul` 6.3 + cumsum 0.3 +
~2 misc. **Config tuning recovers only −3.3 ms of it**: `chunk_o` best config = −0.095 ms/layer
→ −3.3 ms total (1.23×, bit-identical, **not adopted** — §15); `kkt`/`merge64`/`solve16` pinned
already optimal (§15); `chunk_h` is now at BV=16/w=4 (~22 ms of the 86; 0.6 ms/layer at
~2.4–2.8 TF = 9–10 % of roof); **`recompute_w_u` is NOT pinned** — it autotunes over 9 configs
and picks BV=64/w=4, so there is no pinned-config lever there. `chunk_o`'s 36-config space was
swept, so its config headroom is gone too. **Honest framing: GDN-chunked config ceiling ≈ −3.3
ms; the remaining ~80 ms sits in `recompute_w_u` (28.2 ms, 0.78 ms/layer ≈ 0.69 TF), `chunk_o`
(~14 ms after best config, ≈2.9 TF) and `chunk_h` (~22 ms, 2.4–2.8 TF) at 1–3 TF — kernel-
redesign territory, not a pinned-config/×36 arithmetic lever.** If the "~−60 ms to parity"
arithmetic assumed same-kernels-better-configs, **it does not hold**; it would need new/retuned
kernels for those three (like the QSA multi-row rewrite). **Consequence for the round-3 parity
lane (~55 ms gap):** with pinned-FLA measured away and GDN chunked not a config lever, the
**only pinned-config-class lever is QSA multi-row** (open; −65…−105 ms → parity crossed if it
lands); a GDN win needs a kernel redesign (up to ~80 ms at stake); MoE ≤+14 % on top. The
"~−60 ms GDN-chunked ceiling" is **withdrawn**; "GDN chunked ~−60" is replaced by "GDN chunked
config ceiling ≈ −3.3 ms; ~80 ms kernel-redesign headroom". §0.6④/§7④/§8/A.5 updated.

**Rev 5.22 — 2026-12-15 06:10 (FINAL: P1 row folded; QSA multi-row closed negative; parity statement
final; the book is closed).**
* **P1 131072/1 on `tp8repack`**: TTFT **68 119.2 / 68 156.7 ms → mean 68 137.96 ms** (−2 730.6 ms,
  −3.85 % vs `tp8final` P1 70 887 ms); prefill **1924.2 / 1923.1 → 1923.63 t/s (+4.03 %)** (`tp8final`
  P1 1849.0 t/s). **pp131072 1923.6 vs llama.cpp 1728 = 1.11×** (was 1.07×).
* **B — QSA multi-row masked prefill: MEASURED 1.02×, NOT adopted, CLOSED** (`notes/49` §7.1,
  `182dde67dd`): 30+ shapes at the exact TP8 4096 shape (baseline re-measured each run: narrow
  11.92–11.95 ms/layer; old 23.2–24.0); **best `rows=10, BN=32, 4 warps, ilp` = 11.16 ms attention
  + 0.50 ms mask build = 11.67 ms/layer = 1.02×** (1.25× needs ≤9.54); next 10,32,4 1.01×,
  5,64,4 / 5,16,4 0.96×, 21,16,4 0.94×; rows 2/4/8 0.5–0.8×; 8-warp 0.37–0.69×; num_stages 2/3
  0.55–0.92×; dense single-row 13.3 ms (0.88×). **Mechanism:** dense scan has 2.2× fewer wave-instr
  per M-token (130 vs 279) but **17 % vs 36 % issue efficiency** (CU-cycles/M-token 46.5 vs 48.8 =
  identical); the 4-warp FMA-dot layout holds q replicated (~128 VGPR/lane → 235–256 VGPR → 1
  program/CU) and pays 7 `s_barrier` + 14 `s_waitcnt lgkmcnt(0)`/tile; DIAG=1/2 unchanged → not
  memory/mask/gather; the 1.33× FLOP overhead is inherent to dense scanning. Numerics fine (BN=16
  bit-identical; BN=32 ≤1.22e-4 vs old). **The +100–190 ms bound does not materialize; +100–190 ms
  is not reachable with Triton's FMA-dot lowering; not adopted; closed — needs a hand-written
  HIP/asm flash-attention kernel (warp-private LDS, no cross-warp barriers) or a different
  sparse-pattern-aware algorithm (4–8 TF on the dense 25.8 GFLOP = 3.2–6.5 ms/layer = 39–78
  ms/12 layers). No engine flag added, no e2e boot.** `notes/49` final ref → `182dde67dd`.
* **Final parity statement (matches report `049f4ab821`):** S2 4096/256 **1957.0 / 1958.8 ms (mean
  1957.9 → 2092.0 t/s) = 0.955×** vs llama.cpp 2190 (attach 2090.69 t/s / 1959.16 ms → ~57 ms);
  **~55 ms gap with NO remaining config/tile-class lever in the measured set** — QSA multi-row
  1.02× closed; pinned-FLA measured away (chunk_o −3.3 ms, not adopted; kkt/merge64/solve16
  optimal); GDN chunked config ceiling ≈ −3.3 ms (~80 ms at 1–3 TF = kernel redesign); **only MoE
  two-phase (≤+14 %, untested) left**. Parity **0.955× stands unless a kernel redesign lands**.
  P1 **1923.6 = 1.11×**; pp512 **1143 = 1.33×**; decode unchanged (`tp8final` basis).
* **Canonical row: `tp8repack`** (c1 17.956 / c8 52.382 / agg 152.7 / prefill 2090.69 t/s / 1959.16
  ms attach / S2 1957.9 ms / TTFT@512 447.91 ms / P1 68.14 s / 1923.6 t/s). **Closed-lead list:**
  HC Q8 (below gate/default-OFF), fills (0.6–0.8 %), dense weight-sharing (MULTIVEC, banked),
  GDN out_proj (banked), push-8 (not viable as-is; never tested on `ff25938d2c7d`; no row),
  c8 corruption incident (resolved, `d8c175c0f0`), QSA multi-row (1.02×, closed), pinned FLA
  chunk_o/kkt/merge64/solve16 (measured away/optimal), GDN-chunked config ceiling (≈ −3.3 ms; ~80
  ms = kernel redesign); **open: none in the ledger** — parity / further prefill gains need a
  kernel redesign (QSA hand-written 39–78 ms, GDN ~80 ms at 1–3 TF) or the untested MoE two-phase
  (≤+14 %). Report at `049f4ab821`; this is the last ledger rev of the night.

**Rev 5.23 — 2026-12-15 06:25 (round 4 re-opened the last two prefill items; L1 only — e2e
`tp8hc`/`tp8moe` pending; measured parity stays 0.955×; L1 projection crosses parity if both
confirm).** *SUPERSEDED by rev 5.24: the standalone probe baseline was slow (w1 8.57–8.75 vs
engine 7.59 ms); the in-engine op A/B gives −28.4 ms and e2e gives 0.976×. The −76 ms / −60…−80 /
0.99–1.00× / 1.007× projections in this rev are **withdrawn**.*
* **MoE two-phase loader** (`moerepack`; `notes/33` §16; raw `results/kernel/moe/moe-two-phase-
  20261215-0601/`; probe `scratch/moe_two_phase/moe_tp_probe.cu`): `moe_q8_0` = 8 tokens × 128
  rows, 256 threads; `load_tiles_q8_0` is **single-phase** VRAM→LDS inside the K loop, serialized
  with dp4a; **loader-only = 50 % (w1) / 54 % (w2)** of kernel time. Padded byte accounting: w1
  actually reads ~3.7 GB/layer → ~489 GB/s ≈ **64 %** of the 769 roof (48 % is useful-bytes only:
  367 GB/s); w2 1.40 GB → 349 GB/s = 45 %. **Two-phase** (VRAM→regs for chunk n+1 issued before
  dp4a of chunk n; regs→LDS next iter — mmq_mi50 pipeline; real w1 [512,192,2560] / w2
  [512,2560,96] Q8_0, M=4096 topk=10, grids 2×5354 / 20×5354, 5 reps, 2 runs): **w1 8.57–8.75 →
  6.90–7.05 ms/layer (−1.83 ms, −19.4…−21.0 %); w2 3.685 → 3.52 ms/layer (−0.167…−0.170,
  −4.5…−4.6 %); pair −15.0 %; bitwise identical** (0/7.86M, 0/104.86M); vs dequant ref max rel
  4.8e-4 / 4.4e-4. w2 has one K chunk (K=96 → register staging only → −4.5 %); w1's lookahead
  hides ~40 % of its load time (−1.83 of 4.33 ms). **Projection (trace-normalized 7.30×0.79 +
  3.65×0.955 = 9.26 vs 10.95 → −1.69 ms/layer → −81 ms/48L; probe-absolute −89…−96; conservative
  −72): planning −76 ms, band −60…−80 → prefill 2090.7 → ~2174–2182 t/s (+3.9–4.4 %), 0.99–1.00×
  llama.cpp; S2 1957.9 → ~1882 ms; P1 68 138 → ~68 062 ms.** Residual after two-phase: w1
  ~8.4 ms-equivalent ≈ 55 % of raw-byte roof; w2 per-block-latency/tile-sized → further MoE win
  needs a w2 token-loop/persistent-block or wider-tile redesign, not the loader. Engine patch
  staged `scratch/moe_two_phase/engine/moe.cuh.patch` (csrc-only, `moe.cuh`, +233 lines;
  `moe_q8_0_twophase` behind `VLLM_GFX906_MOE_TWO_PHASE=1`, default OFF, 0 VRAM; c1 unchanged,
  c8 bitwise identical/equal-faster); adoption needs `_C` rebuild + new `.so` + boot `tp8moe`
  (FINAL_ENV + HC flag + MOE flag), gate first, S2/P1 vs `tp8repack` and `tp8hc`. **Caveat:**
  in-probe `current` w1 8.57–8.75 vs engine trace 7.30 (w2 matches 3.69 vs 3.65) → relative delta
  same-probe → band. **e2e `tp8moe` pending.**
* **HC `combine_norm_fast`** (`hc-opt`; commit `8ff8970557`; **Triton-only, no `_C` rebuild**;
  default-OFF `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST`): shipped `_hc_combine_norm` launches
  grid=(T, HC) → each of the 4 stream programs re-reads the whole block_output row (4×21 MB =
  84 MB vs 21 MB at T=4096), 536 GB/s (70 % of roof); new `_hc_combine_norm_fast_kernel`
  grid=(T,) loads block_output once and loops the streams with the same fp32 combine/RMSNorm
  math + same two-axis reduction tree → **out and y bit-exact (measured)**, 749 GB/s (97 % of
  roof), **0.627 → 0.364 ms/call, −24.9 ms per 4096-token prefill (chain 84.8 → 59.8 ms)**;
  dispatch requires rows ≥ 128 → decode keeps the shipped 4×N grid; also registers existing
  `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT` in envs.py. **e2e `tp8hc` boot running; row pending.**
* **Parity projection (NOT yet measured; rev 5.23):** measured today **2092.0 t/s (S2 1957.9 ms)
  = 0.955×**; MoE two-phase alone at planning −76 ms → S2 ~1882 ms → **~2176 t/s = 0.994×**; HC
  combine_norm alone (−24.9 ms) → 1933 ms → ~2119 t/s = 0.968×; **both → 1957.9 − 76 − 24.9 =
  1857 ms → ~2206 t/s = 1.007× → parity crossed** (band: MoE −60 + HC → 1873 ms → ~2187 t/s =
  0.999×). L1/projection only; e2e `tp8hc`/`tp8moe` rows will decide. §7④/§8/§0.6④/A.5 updated.

**Rev 5.24 — 2026-12-15 06:55 (URGENT correction: the rev-5.23 MoE L1 projection was overstated;
in-engine op A/B = −28.4 ms, e2e `tp8moe` measured; HC `tp8hc` adopted; final parity 0.976×).**
* **Probe baseline error, corrected** (`notes/33` §16.1): the standalone probe's *current-kernel
  copy* ran w1 8.57–8.75 ms, but **the engine's actual current kernel runs w1 7.59 ms** (its
  two-phase in-engine 7.08 ms ≈ probe two-phase 6.90–7.05); w2 the opposite sign (probe 3.69 vs
  engine 3.98). So the probe's "w1 −19.4 %, w2 −4.5 %, pair −15 %" was **inflated by a slow
  baseline**. **Authoritative in-engine op A/B** (`prefill_tile_probe.py --dev 0 --m 4096 --tiles 0
  --reps 3 --routing uniform`, same binary `66b8fb133cef`, flag 0 vs 1, 1 GPU): OFF w1 7592.8 /
  w2 3983.4 / chain 12462.5 µs → 48L 598.2 ms; ON **w1 7082.7 (−510.1, −6.7 %), w2 3903.0 (−80.4,
  −2.0 %), chain 11870.7 (−591.8, −4.75 %) → 48L 569.8 ms = −28.4 ms per 4096-token prefill**;
  bitwise identical. **The −76 ms planning / −60…−80 band / 7.30×0.79 trace-normalized projection
  (0.994–1.007×) is WITHDRAWN**; the hardware ceiling of this lever is ≈ **−28 ms**.
* **`tp8hc` — HC `combine_norm_fast` ADOPTED** (`hc-opt`; `notes/42` §12, `e621d34947`; Triton-only,
  no `_C` rebuild; `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`; `.so ff25938d`, tree `8ff8970557`, KV
  536,707, gate GREEN, attach 06:09:55): **c1 17.890 / c8 52.476 (152.5 agg) / prefill 2118.711 t/s
  / TTFT@4096 1933.25 ms / TTFT@512 445.60 / S2 1927.4 ms (2125 t/s) / P1 67 115.1 ms (1953 t/s)**
  — vs `tp8repack`: prefill **+1.34 % (+28.0 t/s), TTFT@4096 −25.9 ms, S2 −30.5 ms (−1.56 %), P1
  −1022.9 ms (−1.50 %), TTFT@512 −2.3 ms**; c1 −0.07 / c8 +0.09 (noise; flag is prefill-only M≥128,
  bit-exact). **Adopted into FINAL_ENV**; intermediate canonical row `tp8hc` (then `tp8moe` on
  top); parity **0.968×**.
* **`tp8moe` e2e (HC+MoE) — ADOPTED as final canonical** (lead decision 06:35; hairline acceptance
  miss waived; `notes/33` §16.2; attach 06:23:45; 17-var env = 15-var repack env + HC + MOE
  flags; FINAL_FLAGS; HEAD `e621d34947`; built from `a1b7c9e9da` = `8ff8970557` + `moe.cuh` only;
  `.so _C 66b8fb133cef…` / `_rocm_C ff928eb5…` (full editable rebuild not bit-reproducible,
  `_rocm_C` sources unchanged); env_sha `bf1e8d4a`; KV 536,707; model 20.95 GiB/rank; gate
  GREEN: prompt 1.231880, batch1
  repeat-identical, batch8 1.072–1.251 median 1.1646, 8/8 coherent): **c1 17.915 / c8 51.633 (154.94
  agg) / prefill 2137.908 t/s / TTFT@4096 1915.892 ms / TTFT@512 438.727 / S2 1915.1/1913.2 =
  1914.15 ms / P1 66 552.6/66 603.0 = 66 577.8 ms**; vs `tp8hc`: **+19.2 t/s (+0.91 %), TTFT@4096
  −17.36 ms, S2 −13.25 ms, P1 −537.3 ms (−0.80 %), TTFT@512 −6.9 ms**; c1 +0.02, c8 −0.84
  (noise/rebuild — **c8 MoE is tiny**: ~144 w1 + ~1440 w2 blocks ≈ 10–20 µs expected, not
  two-phase); vs `tp8repack`: +47.2 t/s (+2.26 %), TTFT@4096 −43.3 ms, S2 −43.8 ms, P1 −1560 ms.
  **Acceptance** (pre-registered `prefill_4096 ≥ 2140` or `S2 ≤ 1905`): **missed by a hair (2137.91
  / 1914.15)** — **lead waived the hairline miss and adopted `tp8moe` as the final canonical row**
  (the gate was set on the inflated L1 projection; the real gain is consistent across TTFT/S2/P1,
  bitwise identical, gate GREEN, c1 flat, 0 VRAM, binary/tree/env aligned; reverting to strict
  `tp8hc` would need a revert + rebuild + re-verify boot). Caveat: `tp8hc` on old `.so ff25938d` vs
  `tp8moe` on rebuilt `66b8fb13` (sources = same + `moe.cuh` only; full rebuild not
  bit-reproducible) → the row delta mixes flag + rebuild drift; flag-only op delta = −28.4 ms; e2e
  transfer ≈ 50–60 % of the op-level delta.
* **Final parity: S2 1914.15 ms = 2140.0 t/s → 0.977×** vs llama.cpp 2190; attach 2137.91 t/s =
  **0.976×** (**NOT 0.994× / 1.007×; parity NOT crossed**); `tp8hc` 0.968×; `tp8repack` 0.955×;
  gap **~50 ms** to the 1902 ms yardstick; **P1 66 577.8 ms = 1969.3 t/s vs 1728 = 1.14×**;
  **pp512 ~1167 vs 857 = 1.36×**; **decode c1 55.8 vs 46.2 = 1.21×** (decode unchanged on the
  `tp8final` basis). **No further measured lever closes it** — GDN ~80 ms at 1–3 TF, QSA
  hand-written HIP/asm 39–78 ms/12L and a **MoE w2 redesign** (per-block latency / single-K-chunk /
  8-token tile) are kernel redesigns; MoE two-phase is now adopted (was "untested").
  **L1-probe-baseline lesson:** a probe's copied "current" baseline must be the engine binary's own
  op (`torch.ops._C`) — the standalone probe's current w1 ran 8.57–8.75 ms vs the engine's 7.59 ms
  (~13 % slow), inflating the apparent win; the authoritative delta is the same-binary in-engine
  A/B (−6.7 % w1 / −2.0 % w2 / −4.75 % chain / −28.4 ms/48L), e2e transfer ≈ 50–60 % of op-level.
  HC's L1 (−24.9 ms) → e2e S2 −30.5 ms (transfer >100 %, i.e. conservative). **Closed-lead list:**
  add **MoE two-phase adopted** (−28.4 ms op-level; e2e +0.9 % prefill / −17.4 ms TTFT@4096 /
  −537 ms P1); QSA multi-row 1.02×; pinned-FLA −3.3 ms; GDN-chunked config ceiling withdrawn.
  §0/§7④/§8/§9/A.5 updated; rev-5.23 L1 projections flagged withdrawn.

**Rev 5.25 — 2026-12-15 07:40 (FINAL: round 5 — GDN pinned-tile overrides ADOPTED; canonical
`tp8gdn`; parity 0.986× attach / 0.987× S2).**
* **`tp8gdn` boot**: 19-var env = `tp8moe` 17 + `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` +
  `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4`; **Python-only override commit `07f9ce3d1c`, `.so
  66b8fb13` UNCHANGED (no rebuild drift)**; env_sha `17f12669`; tree `07f9ce3d1c`; KV 539,812;
  **dedicated gate GREEN 07:21:07** (D 4–61); attach auto-gate attempt-1 D-only upper-bound flake
  (66 vs 64; min 4; no 1–3; A/B/C/E/G green) waived by lead, retry GREEN 07:21:53; row gate=GREEN;
  attach **07:22:52**: **c1 17.957 / c8 51.532 (155.24
  agg) / prefill_4096 2160.066 t/s / TTFT@512 438.257 / TTFT@4096 1896.239 ms; S2 1895.6 ms =
  2160.8 t/s; P1 66 009.6 ms = 1985.7 t/s.**
* **vs `tp8moe`** (17.915 / 51.633 / 2137.908 / 1915.892 / S2 1914.15 / 66 577.8): prefill
  **+22.16 t/s (+1.04 %) / −19.65 ms TTFT@4096**; S2 **−18.55 ms**; P1 **−568.2 ms**; c1/c8 noise.
* **L1 (moerepack, paired A/B ×36 GDN layers; `notes/33` §17, raw
  `results/kernel/moe/gdn-r5-20261215-0720/`)**: `recompute_w_u` BK=BV=32,w4,s2 **−8.27 ms** +
  `chunk_o` BK=64,BV=64,w4,s2 **−3.66 ms** = **−12.06 ms/prefill** (additive −11.93 ≈ −12.06;
  round-CV 1 %), **bitwise identical** (0/3.15M, 0/98k); direct recompute 0.357 → 0.191 ms/layer;
  config space swept (w2/w8, BK/BV 128×64…32×64 all worse; chunk_o 128/w8/s1/3 worse; chunk_h only
  BV=16/w=4/ns2; kkt/merge64/solve16 no win). **L1→e2e transfer band 1.0–1.5× (not a point):**
  this lever −12.06 → e2e −18.55/−19.65 = **~150 %** (no rebuild drift → clean flag effect); HC
  −24.9 → S2 −30.5 = 123 %; MoE −28.4/48L → e2e −13…−17 = 50–60 %; ×48 label corrected to **×36
  GDN layers**. **D-band:** `scratch/numerics_gate.py` D criterion changed (fail only if
  first-div <3; >64 = recorded late-tie-flip warning; 66/69 seen in healthy boots; `notes/38`
  §11 + round-5 block `960ac17b4a`); corrupt `iso-fix`/`iso-nogdn` still RED on D-low + C/E.
* **Mechanism — pinned-tile overrides**: `recompute_w_u`'s BK/BV are **hardcoded call args** (the
  autotuner only varies warps×stages, picks 4 warps); `chunk_o`'s pinned first config was
  BK=32,BV=32,w=2 → overridden via `_OVERRIDES` to 64x64x4; the recompute env also pins
  `Config({}, w=4, ns=2)` to skip a 9-config autotune on the new key. Python-only: `wy_fast.py`
  reads `VLLM_GFX906_FLA_RECOMPUTE_TILE`; `gfx906_pin.py` `_OVERRIDES` generalized with
  `VLLM_GFX906_FLA_CHUNK_O_TILE`; startup witness "gfx906: FLA pin overrides active"; CPU parser
  19/19; unset = byte-for-byte current behaviour.
* **Reconciliation with rev 5.21/5.24 "GDN config ceiling ≈ −3.3 ms / kernel-redesign only"**: that
  ceiling was for **autotuner configs** (the autotuner's picked config was not the best);
  **call-arg/tile overrides are a third path** — −12.06 ms L1 → −18.55 ms S2 e2e, bitwise
  identical. So "GDN chunked is not a config lever" is **narrowed**: autotune ≠ override; the
  residual **≈86 − 12.06 ≈ 74 ms** at 1–3 TF (recompute_w_u ~20, chunk_o ~14, chunk_h ~22, rest
  ~17) is still kernel-redesign territory (no further config win in the swept spaces).
* **Final parity (state both bases):** attach **2160.066 vs 2190 = 0.986×** (~30 t/s / 1.4 % on
  the attach-4096 cell; 1896.2 vs 1870.3 ms); S2 **1895.6 ms vs 4096/2190 = 1870.3 ms → 0.987×**;
  **vs the older 1902 ms yardstick → 1.003× (6.4 ms faster — S2 parity crossed vs that basis)**;
  `tp8moe` 0.976×/0.977×; `tp8hc` 0.968×; `tp8repack` 0.955×; **pp512 1168 vs 857 = 1.36×**;
  **pp131072 1986 vs 1728 = 1.15×**; **decode 1.21 / 1.29 / 1.42×** (`tp8final` basis; c1 17.957 /
  c8 51.532 = flat/noise vs `tp8moe` +0.04 / −0.10).
* **Rows chain**: `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → **`tp8gdn`** (canonical).
* **Remaining prefill levers** (no config/tile path left): GDN chunk_h/recompute remainder ~74 ms
  at 1–3 TF; hand-written QSA HIP/asm (39–78 ms/12L); MoE w2/w1 redesign; HC epilogue fusions
  (~18–21 ms each, need custom GEMMs). §0/§7④/§8/§9/A.5 updated; `tp8final` decode-basis stands.

**Rev 5.26 — 2026-12-15 09:10 (FINAL: round 6 — MoE w2 expert-loop + QSA fulltail adopted;
canonical `tp8k6f`; PREFILL PARITY CROSSED).** `tp8k6f` = 21-var env (19-var `tp8gdn` +
`VLLM_GFX906_MOE_W2_LOOP=16` + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`); **`.so _C 45e121a9…` (b2)**
131,500,568 B 08:47:51, `_rocm_C db821bb4…`, `_C_stable 8ac5b949…`, `_moe_C cc3d65da…`; tree
`428a312ace` (M-gate ← `f5582a8af1` QSA ← `807ee3a83a` w2 loop); env_sha `56563a5d`; KV 536,707;
gate GREEN 09:03:50; bin_stale=0; attach: **c1 17.942 / c8 51.670 (154.829 agg) / prefill_4096
2260.634 t/s / TTFT@4096 1811.881 ms / TTFT@512 433.310; S2 1813.25 ms = 2258.9 t/s; P1 63 230.2
ms = 2073.0 t/s.**
* **Same-binary control `tp8k6fo`** (19-var, same `.so b2`): c1 17.971 / c8 51.580 / prefill
  2158.765 / TTFT@4096 1897.382 / S2 1895.0 / P1 66 035.5; gate GREEN; ≡ `tp8gdn` within ±0.1 %
  (**no rebuild drift**). **Δ: S2 −81.75 ms (−4.31 %), P1 −2 805.3 ms (−4.25 %), prefill +4.72 %
  (+102.0 t/s), c1 −0.03, c8 +0.09 (PASS — noise)**; vs `tp8gdn`: prefill **+4.66 % / −84.36 ms
  TTFT@4096**, S2 **−82.35 ms**, P1 **−2 779.4 ms**.
* **Parity CROSSED**: pp4096 **2260.6/2190 = 1.032×** (1811.9 vs 1870.3 ms = **58.4 ms FASTER**);
  S2 **1.031×**; **P1 2073.0/1728 = 1.20×**; pp512 **1181.6/857 = 1.38×**; decode **1.21 / 1.29 /
  1.42×** (`tp8final` basis). Progression `tp8repack 0.955× → tp8hc 0.968× → tp8moe 0.976× →
  tp8gdn 0.986×/0.987× → tp8k6f 1.032×/1.031×`.
* **T3 MoE w2 expert-loop** (`notes/50`; csrc `moe.cuh` +180 lines, `807ee3a83a`): one block loads
  the 128-row w2 tile once and walks `CHUNK` consecutive token blocks (reload only when
  `expert_ids` changes; dot loop stops at the real 3 K-blocks instead of the padded 4th). Probe
  3.516 → 2.166 ms/layer (−38.4 %); **op-level on b2 (same binary, `torch.ops._C.ggml_moe_a8`,
  real w2 [512,2560,96] Q8_0, M=4096, topk=10): 3905.4 → 2726.6 µs/layer = −30.2 % = −56.6
  ms/48L** (bitwise `29b8c144…` over 104.86M half); M=512 664.5 → 620.6 (−44 µs, −2.1 ms/48L,
  bitwise `f9e9f804…`); M=8 88.3 → 88.0 gated off (bitwise `2aeef882…`); gate `ncols_y ≥ 1280`
  ⇔ M≥128.
* **T2 QSA fulltail** (`f5582a8af1`, Python-only): `_qsa_ft_prefill_kernel` (unmasked K/V loads, no
  block-table gather, no validity clamps; 735 vs 1117 static instructions; 239 VGPR, 0 spills, 4
  programs/CU): 11.87–11.96 → 10.03–10.10 ms/layer = **−1.85 ms/layer = −22.2 ms/12L (1.18–1.19×)**;
  numerics max abs **3.05e-5** / mean 2e-9 (two unmasked steps bitwise).
* **L1 → e2e transfer**: T3 100 % (op-level −56.6 ms + T2 −22.2 = −78.8 ms sum → measured e2e
  −81.75 ms S2 / −85.5 ms prefill_4096 ≈ 104–108 % transfer); T2 ~100 %; additivity ~100 %.
* **c8 gate story**: first attempt `tp8k6` c8 53.64 (+2.10) = **un-gated w2 loop at M=8** (c8 decode
  takes the MMQ `ggml_moe_a8` path since `_gguf_moe_mmq_min_tokens()=5`; grid collapses to ~100
  programs → +34.4 µs/layer) → **fixed by `428a312ace` (gate `n_tokens ≥ 128`, prefill only;
  rebuild → `.so b2`)**; final pair c8 51.580 → 51.670 (+0.09 = noise), decode bitwise-identical.
  Batch8-PPL set differs — **not attributable** (stochastic at near-tie tokens; same 21-var env
  `tp8k6f` vs `tp8k7fo`; round-7 withdrawal, `notes/38` §13.11 / `notes/99` §19.2); deterministic
  anchors = prompt_ppl 1.2318803027669676 + batch1 [1.119467, 1.119467]; w2 bitwise at
  M=8/512/4096; QSA's numeric case = kernel max abs 3.05e-5.
* **JIT caveat**: a fresh process's first >512-token prefill pays ≈**757 ms** one-time Triton compile
  of `_qsa_ft_prefill_kernel` (first-attempt attach 1544.7 t/s polluted; warm 2267.8; final 2260.6);
  S2/P1 are warm; warm-up tooling fix queued (round 7).
* **T1 GDN `chunk_h` — NEGATIVE, closed**: 0.557–0.569 ms/layer (×36 = 20.1–20.5; trace 0.617/22.2),
  48 programs/60 CUs, 1 block/CU, 64 sequential chunks; every Triton config/rewrite neutral or
  slower (single-tile +0.031 → +1.1 ms ×36 bitwise; transposed +0.281 → +10.1; fp32 +0.51–1.31 →
  +18–47); **two dependent `tl.dot` chains ≈70 % of the kernel at ~4.1 TF = 15 % of the 26.4 TF
  fp16 peak**; two-level scan rejected (affine recurrence, K×K transitions ≥2× work vs 1.25× fill);
  HIP ceiling −6.5…−10.4 ms/36L → **deprioritized; GDN residual ≈74 ms kernel-redesign-only**.
* **T4 decode glue — NEGATIVE, closed**: census 76 rows (1996 c1 / 3003 c8); **in-graph glue-launch
  marginal 1.96 µs** (dense mixed graph; 1.81 back-to-back), NOT the 4.03–4.09 µs trace duration →
  **corrects §7②'s "811 × 4.2 µs" arithmetic (~2× overstatement)**; real c1 glue stream ≈**1.6 ms**
  (811 calls), epilogue-able c1 share ≈0.9 ms; best fused chain (cat2+Q8_1) 2.17 vs 5.39 µs/chain →
  **−0.405 ms c8 / 0 c1** (bitwise cat, byte-exact q8_1); best c1 epilogue ≈ −0.16 ms → **glue
  epilogues not funded**; only >1 ms c8 item = **4-row HC-chunk rejoin `torch.cat`** (328.9 calls,
  1.558 ms raw) → **HC 8-row template path** (`notes/42` §9), round-7 follow-up −0.9…−1.0 c1 /
  −1.5…−2.0 c8.
* **Round-7 order** (`notes/50` §5): w1 expert-loop (same pattern as w2; w1 7.09 ms/layer = 340
  ms/48L at 64 % byte roof / 48 % useful; expected −50…−77 ms/48L; needs a separate kernel — w1
  row-tile 320 KB > LDS); QSA hand-written HIP (~121 ms/12L remaining class); HC 8-row/Q8 path (c8);
  HC epilogue GEMM fusions (~18 + ~21 ms, need custom GEMMs beating rocBLAS 13.2/19.4 TF); GDN
  chunk_h deprioritized; `--check` re-pin to `tp8k6f` done 09:10; warm-up tooling follow-up.
* Rows chain `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → `tp8gdn` → **`tp8k6f`** (+ same-binary
  §0/§7②/§7④/§8/§9/A.5 updated; `tp8final` decode-basis stands; **canonical `tp8k6f`**.

**Rev 5.27 — 2026-12-15 11:20 (FINAL: round 7 — HC out-param ADOPTED; w1 withheld (op-level win
reverses in e2e); AR push not measured (boot hang); QSA HIP H2 conditional GO; canonical
`tp8k7hc`).** `tp8k7hc` = 22-var env (21-var `tp8k6f` + `VLLM_QWEN4EXP_HC_MIX_OUT=1`; HC out-param,
commit `5e73433462`, csrc `ops.h` +5 / `skinny_gemms_llmm1.cu` +51 / `torch_bindings.cpp` +4,
`hyperconnection.py` +38, `envs.py` +7; default-OFF; **bitwise**); **`.so b3 bf98202199a5c66e…`**
131,716,624 B 10:08:37 (`_rocm_C aff1dccc…`, `_C_stable 91d6dec6…`, `_moe_C dcf94f2b…`; build
`logs/k7_build.log` `BUILD_EXIT=0` 10:09:14, version `0.1.dev12670+g5e7343346.rocm714`); **tree at
boot `b34dc56dd8`** (docs-only 42 §13 on `5e73433462`); env_sha **836f9f04**; KV 537,151; gate
GREEN 10:48:49; bin_stale=0; attach: **c1 17.892 (55.9 t/s) / c8 49.889 / agg 160.356 /
prefill_4096 2260.342 t/s / TTFT@4096 1812.115 ms / TTFT@512 432.708 ms; S2 1811.9 ms = 2260.5
t/s; P1 63 184.95 ms = 2074.4 t/s.**
* **Same-binary control `tp8k7fo`** (21-var, same `.so b3`, tree `5e73433462`, env_sha `56563a5d`):
  c1 17.908 / c8 51.662 / agg 154.853 / prefill 2257.435 / TTFT@4096 1814.449 / S2 1811.95 /
  P1 63 149.25; gate GREEN; ≡ `tp8k6f` within ±0.5 % (**no rebuild drift**). **Δ: c1 −0.016 (flat);
  c8 −1.773 ms (−3.43 %), agg +5.503 (+3.55 %); prefill +0.13 %; TTFT@4096 −2.33 ms; S2 −0.05 ms;
  P1 +35.7 ms (noise) → HC leg PASS** (stronger than predicted −1.25 / w1-armed −1.415; boot spread
  ±0.35; attach-order caveat).
* **HC `HC_MIX_OUT` (ADOPTED)**: removes the 3 `torch.cat` per HC mix (96 mixes × 13.0 µs = **−1.25
  ms L1**) via an out-param; e2e c8 −1.415 (`tp8k7f`) / **−1.773** (`tp8k7hc`) = **113–142 %
  transfer**; zero-memory claim holds (KV 537,151 vs 536,707 = +0.08 %, within boot spread).
* **w1 expert-loop — WITHHELD (op-level win that reverses in e2e).** L1/op-level on b3: w1
  7105 → 5799 µs/layer at M=4096 uniform (**−18.1 %, −62.7 ms/48L**), skew64 6708 → 5034 (−25.0 %,
  −80.4 ms/48L), **bitwise**; 5 routings all −18…−25 % (uniform −18.1, skew64 −24.6, zipf −22.1,
  skew16 −25.4, skew128 −23.7); call shape/coverage identical (`ggml_moe_a8(x,w13,sid,eid,tpp,8,
  192,10,4096,block_size=0)`: ncols_x 2560 / nrows_x 192 / ncols_y 4096 / top_k 10 / tpp 44544;
  48 calls per prefill, 0 at M=512/c1/c8); nblocks max uniform 5355–5371; reload factor 1.5–2×
  not 8×. **Measured e2e `tp8k7f` (23-var = 21 + `MOE_W1_LOOP=8` + HC): prefill −30.75 t/s,
  TTFT@4096 +25.06 ms, S2 +29.05 ms (+1.60 %), P1 +836.55 ms (+1.32 %, 32×26.1) — WORSE.**
  Remaining hypothesis = **in-forward context effect** (26 KB un-pipelined per-expert-run
  weight-tile loads lose the two-phase baseline's register-prefetch latency hiding; forward w1
  overlaps the TP8 AR stream 560 ms/96 calls; op −1.29 ms/layer vs e2e +0.54 → ~+1.8 ms/layer
  unaccounted); round-8 decisive test = w1 kernel time in-forward via trace (5.8 ms → effect
  outside w1; 7.6–9 → in-context); fix = K-chunk register prefetch / expert-aligned chunks
  CH12/16. **`a96adcbbb3` stays in the tree default-OFF; not in any canonical boot; no revert/
  rebuild.**
* **AR push — NOT MEASURED (`tp8k7ar` 24-var = 21 + HC + `CUSTOM_AR_PUSH=1` +
  `CUSTOM_AR_PUSH_LAZY=1`): boot hung at capture; no row.** Load witness **CLEAN** (PLE 31–32 s vs
  178–185 s eager; loads 164.8–165.3 s cold; push one-shot + `Using ['CUSTOM']`; lazy line once
  10:57:30 TP0 only after all 8 loads 10:57:26); TP1–7 silent; no capture/KV; `shm_broadcast`
  60-s warnings 10:58:29→11:01:29; 420 s ready-timeout; tracebacks = benign `torchcodec` probes.
  **Mechanism: lazy init does 8-rank collectives/IPC-open but only TP0 reaches it at capture entry
  → deadlock.** **AR NOT MEASURED / NOT ADOPTED; push-8 stays default-OFF.** Round-8: all-rank
  lockstep init / P2P handle exchange / eager post-load + barrier.
* **QSA HIP scoping (prefill-attn) — H1 negative; H2 conditional GO.** H1 first cut: full 4096 rows
  13.23 vs Triton 10.07 ms/layer (**0.76×**) + numerics bug maxabs 8e-2 (512 rows 1.15×) →
  negative/unvalidated. ISA: 224 vs 256 dot2 (no-pad win real) but **80 global loads/lane/tile vs
  16** → 866 vs 735 instructions, latency-bound. Dominant item = sparse attention kernel **121
  ms/12L** fulltail. **H2 design** (8 lanes/token, q in 48 VGPR, 24 loads/tile, ~370–400 instr,
  ~100 VGPR → 8–10 warps/CU): expected **4–6 ms/layer (1.7–2.5×; −48…−72 ms/12L)**, band 4–8,
  kill >8.0 → **conditional GO for a 1.5–2 h round-8 prototype**; not worth: more Triton tuning,
  indexer, splitk.
* **Parity**: pp4096 **2260.342/2190 = 1.032×** (S2 2260.5/2190 = 1.032×); **P1 2074.4/1728 =
  1.20×**; **pp512 1183.25/857 = 1.38×**; decode **c1 55.9/46.2 = 1.21×**; **c8 agg 160.36/141.5 =
  1.13×** (was 1.09×). Rows chain `tp8final → tp8repack → tp8hc → tp8moe → tp8gdn → tp8k6f →
  tp8k7fo → tp8k7hc` (control/diag around).
* **c8 ceilings re-based**: c8 step **49.889** (was 51.532) → trace-AR 11.22 / HBM 9.22 / nodes
  3.78 / kernel 26.24 shares shift; HC mix cats removed (−1.25) → c8 aggregate 160.36 vs the
  350–433 ceilings: still **2.2–2.7× away**; remaining c8 lever = AR transport (11.22; push-8
  unmeasured) + kernel block (26.24: **hc ~10.2 now**, gemm_dense 9.24, norm 5.75, moe 5.28, gdn
  4.23, attn 2.67) + HBM 9.22 + nodes 3.78.
* **Corrections / rules (A.6)**: **batch-8 PPL set is stochastic across runs — rev-5.26's
  "set shift = QSA 3e-5" attribution is WITHDRAWN** (deterministic checks = prompt_ppl 1.231880 +
  batch1 [1.1195, 1.1195]; both sets healthy; no kernel attribution). **New rule §13.9: an
  op-level win must be confirmed in-e2e — a routing-shape/context-dependent kernel can reverse
  sign** (w1). **§13.10: deferred-init fixes must be validated at the later phase** (lazy AR init
  fixed the load but hung at capture). `--check` re-pinned to `tp8k7hc` (c1 17.892 ±2.5 %, c8
  49.2–50.9, agg 157.2–162.6, prefill 2260.342 ±2.5 %, TTFT 432.708 ±2.5 %).
* **Round-8 order**: QSA HIP H2 prototype (4–6 ms/layer; kill >8.0); MoE w1 in-forward trace +
  prefetch/aligned-chunk fix; HC 8-row/Q8 c8 path; AR push-8 capture-phase lockstep init; HC
  epilogue fusions; GDN deprioritized. **Canonical `tp8k7hc`.**

**Rev 5.28 — 2026-12-15 14:10 (FINAL: round 8 — w1 128+64 two-phase fix + HC decode fast kernels +
QSA-HIP all ADOPTED; canonical b6 `tp8k8qhipf`; C/A/B withheld on GPU memory fault).**
* **Canonical b6 `tp8k8qhipf`** = **25-var** = 22-var `tp8k7hc` env (21-var `tp8k6f` + `HC_MIX_OUT`)
  + `VLLM_GFX906_MOE_W1_LOOP=192` + `VLLM_QWEN4EXP_HC_MIX_FAST=1` + `VLLM_GFX906_QSA_PREFILL_HIP=1`;
  **b6 `_C ba42c70efd` / `_rocm_C 32862d7634`**, anchor `c2d3f60a7e`, tree at boot `92875c16ce`;
  env_sha **`b5a6ec11`**; KV 537,151; gate GREEN first attempt 14:00:14; prompt_ppl + batch1
  bitwise, E coherent; **HIP active ×8, fallback 0**; warm-up 4096 1707.1 ms / 2399.3 t/s;
  dirty=0/bin_stale=0/csrc_dirty=0: **c1 17.947 (55.72 t/s) / c8 44.911 / agg 178.13 / prefill_4096
  2436.795 t/s / TTFT@4096 1680.897 ms / TTFT@512 430.465 ms; S2 1683.15 ms (1679.8, 1686.5) = 2433.5
  t/s; P1 58 762.35 ms (58 717.8 / 58 806.9) = 2230.5 t/s.** Control `tp8k8qhipfo` (b6 24-var, env_sha
  `5d544910`): 17.922 / 45.009 / 177.742 / 2376.481 / 1723.557 / 429.71 / 1727.25 / 60 510.1 →
  **ΔTTFT@4096 −42.66 ms (−2.47 %); ΔS2 −44.10 ms (−2.55 %); ΔP1 −1 747.75 ms (−2.89 %);
  Δprefill +60.31 t/s (+2.54 %); Δc1 +0.025; Δc8 −0.098; Δt512 +0.75 ms (+0.18 %) → PASS**
  (op-level predicted −50.1 ms → e2e −42.66 = 85 %; prefill 2376.481 → 2436.795; S2 1727.25 →
  1683.15; P1 60 510.1 → 58 762.35; 32×44.1 = −1.41 s expected, P1 slightly larger; 4096/2437
  compare-rounded gives 1680.755 / −42.80; 1723.9-rounded gives −43.15 / −2.50 %).
* **b5 stage `tp8k8fast2`** = **24-var** = 22-var `tp8k7hc` env (21-var `tp8k6f` + `HC_MIX_OUT`)
  + `VLLM_GFX906_MOE_W1_LOOP=192` + `VLLM_QWEN4EXP_HC_MIX_FAST=1`; **`.so b5 b87f2ebbde25`**
  (`08a1f5cf5b5c` built 12:33:08, 24-var env); gate GREEN first attempt; **c1 17.920 (55.80 t/s) /
  c8 44.717 / agg 178.903 / prefill_4096 2372.242 t/s / TTFT@512 431.777 ms / S2 1728.4 ms /
  P1 60 473.75 ms.** Control `tp8k8df` (b5, 23-var = 22-var + `MOE_W1_LOOP=192`, HC_MIX_FAST off):
  17.903 / 50.609 / 158.075 / 2373.18 / 432.07 / 1729.3 / 60 444.05 → **Δ c8 −5.892 ms (−11.64 %),
  agg +13.18 % (+20.8 t/s), c1 +0.02, prefill −0.04 %, t512 −0.07 %, S2 −0.05 %, P1 +0.05 %**; KV
  identical 537,151. Corroborating `tp8k8fast` c8 45.484 (−5.13). Rows 1–4 **bitwise**, rows=8
  block_input rel 9.9e-5 / injection 4.9e-4.
* **w1 fix (ADOPTED): 128+64 two-phase split, `MOE_W1_LOOP=192`** (`76172037d4`, `moe.cuh`
  +173/−5; b4 `.so ca83e707` 131,757,272 B; 23-var `tp8k8w1f` = 22-var + `MOE_W1_LOOP=192`):
  **prefill 2261.0 → 2375.76 t/s (+5.09 %), TTFT@4096 1811.79 → 1724.08 ms (−87.7), S2 1811.8 →
  1728.5 (−83.3 ms, −4.60 %), P1 63.21 → 60.49 s (−4.30 %)** vs control `tp8k8w1fo` (22-var, b4:
  17.950 / 49.690 / 160.988 / 2261.0 / 434.26 / 1811.8 / 63 207.8; env_sha `836f9f04`; `tp8k8w1f`
  env_sha `5d997c40`); c8 +0.35 (noise; w1 not executed at c8 — gate). **In-forward trace** (b3
  pair `tp8k8trc`/`tp8k8trw`): w1-loop **7.65 ms/layer in-forward vs 6.85 ms/layer** two-phase
  (op 5.82 vs 7.11) → **in-forward latency confirmed**; a single 192-row tile spilled 31.1
  ms/layer → rejected; the 128+64 split (rows 0..127 via `moe_q8_0_twophase<false>` + rows 128..191
  via `moe_q8_0_w1_tp64`, same K-chunk register-prefetch loop, 8 rows/thread, 1 scale/thread,
  LDS 10.5 KB, 0.75× dot work + 0.75× bytes, **bitwise identical**) keeps the prefetch loop; w1
  in-forward **~5.0–5.15 ms/layer → ~250 ms/48L** (was 340). Op A/B b4: M=4096 uniform 6883.3 →
  5155.1 µs/layer (**−25.1 %, −83.0 ms/48L**), skew64 −24.8 %, M=2048 −24.3 %; **gate M≥2048**
  (M=512 +7 % split arm gated out; M=8/512/1024 byte-for-byte old path).
* **HC decode fast kernels (ADOPTED): `VLLM_QWEN4EXP_HC_MIX_FAST=1`** (`ad93e09ac2`, parent
  `30279a0e0b`; rows==8 single call): norm 8.5 + down 31.2 (2-row/CTA half2 chain; was 98.5
  spill / 55.0) + up 28.9 (2-col/CTA, 3-step 8-lane shfl; was 71.3 / 55.6) = **68.5 µs/mix vs
  120**; op A/B **117.74 → 58.58 (−5.68)**; c8 50.61 → 44.72 (**−5.89 ms**), agg 158.1 → 178.9
  (**+13.2 %**); c1 bitwise; prefill untouched; zero extra memory. Together with round-7 P1
  (`HC_MIX_OUT`) c8 HC traffic 11.5 → ~5.7 ms (97 mixes × ~59 µs) at the same weights (~150 → ~300
  GB/s effective; still below the 606–772 read roof; remaining gap = shfl/epilogue in up + 2-row ×
  re-read in down).
* **c8 ceilings re-base**: **c8 44.72 = AR 11.22 + hc ~3.8–4.9** (11.48 → 10.23 after P1 cats
  −1.25 → ~4.3 after fast −5.89) **+ gemm_dense 9.24 + norm 5.75 + moe 5.28 + gdn 4.23 + attn
  2.67**; vs 350–433 → **2.0–2.4×**; **agg 178.90 = 1.264× llama (141.5)**; c8 batch-8 spread
  44.7–45.5 (boots), control spread 49.69–50.61.
* **Withheld — C/A/B decode flags (`GDN_DEC_V2_T8`, `GDN_GROUPED_MV`, `QSA_QKV_MV`)**: `tp8k8dall`
  (27-var, QSA inert): **c8 45.719 / agg 174.98 (−4.89 ms / −9.66 %, +10.7 %) — decode leg
  measured**; then `tp8k8cmvf` (26-var) **GPU memory fault**: `fused_sigmoid_gating_delta_rule_
  gfx906_mtp_v2_kernel<c10::Half,float,int>` grid [1536,6] → HSA memory aperture violation →
  EngineDeadError → **withheld pending round-9 audit** (T=5/6/7 + engine geometry + stress +
  single-flag bisect). C in-engine: T=8 89.74 → 11.57 µs/layer (−2.81 ms/step), T=2 −2.30, T=4
  −2.31; A −0.745 ms; B −0.360; total op ≈ −3.9…−4.2 → e2e −4.89.
* **QSA-HIP — ADOPTED (PASS; `VLLM_GFX906_QSA_PREFILL_HIP=1`)**: H2 5.77 vs 10.08 ms/layer
  (**1.75×**); in-engine op A/B synthetic geometry 10.061 → 5.812 (**1.731×, −4.249 ms/layer**,
  maxabs 4.657e-5 vs ref = Triton); 32-bit token bases crashed at the real pooled KV (1199×448 →
  3.5e9) → **int64 fix `130a16aefd`**; engine-geometry probe **H 5.807 vs T 10.029 = 1.727×**, H
  vs T 1.22e-4, vs ref 7.04e-5. **Pair PASS**: treatment `tp8k8qhipf` (b6 25-var; `_C ba42c70efd`
  131,919,304 B 13:45:44 / `_rocm_C 32862d7634` 41,578,432 B 13:43:36; anchor `c2d3f60a7e`; env_sha
  `b5a6ec11`; gate GREEN first attempt 14:00:14; **HIP active 8/8 (`rows=4096
  k_strides=(2924544,512,256,1)`), fallback 0, JIT fulltail warn 0**; load 158.76 s; attach UTC
  2026-12-15T06:01:08Z; warm-up 1707.1 ms): **c1 17.947 /
  c8 44.911 / agg 178.13 / prefill_4096 2436.795 / TTFT@4096 1680.897 / TTFT@512 430.465 / S2 1683.15
  (1679.8, 1686.5) / P1 58 762.35 ms** vs control `tp8k8qhipfo` (b6 24-var, env_sha `5d544910`):
  17.922 / 45.009 / 177.742 / 2376.481 / 1723.557 / 429.71 / 1727.25 / 60 510.1 → **ΔTTFT@4096
  −42.66 ms (−2.47 %); ΔS2 −44.10 ms (−2.55 %); ΔP1 −1 747.75 ms (−2.89 %); Δprefill +60.31 t/s
  (+2.54 %); Δc1 +0.025; Δc8 −0.098; Δt512 +0.75 ms (+0.18 %) → PASS** (op-level predicted −50.1
  ms → e2e 85 %; prefill 2376.481 → 2436.795; S2 1727.25 → 1683.15; P1 60 510.1 → 58 762.35). **Canonical → 25-var `tp8k8qhipf`; QSA 121 → ~70 ms/12L
  (10.03 → 5.81 ms/layer ×12); prefill ~2437.**
* **Parity at final canonical `tp8k8qhipf`**: prefill **2436.8/2190 = 1.113×**; S2 **2433.5/2190 =
  1.111×**; P1 **2230.5/1728 = 1.291×**; c1 **55.72/46.2 = 1.206×**; c8 agg **178.13/141.5 =
  1.259×**; pp512 **1189.4/857 = 1.388×**; TTFT@4096 **1902/1680.90 = 1.132×** (like-for-like 1870.3/1680.90 = 1.113×); TTFT@512 **~1.40×**. At the b5
  stage (`tp8k8fast2`): prefill 1.083×, S2 1.082×, P1 1.254×, c1 1.21×, c8 agg 1.264×, pp512
  1.38×, TTFT@4096 1.10×.
* **Other**: **MTP c8 closed negative** (verify cliff: dense 65.2 ms = 374 MMQ launches ×0.2;
  non-dense 156; even dense→0 = 110 t/s < 160.4; c1/c2 profile 74.9/78.2, c2 90.3 = `tp8k8mtp` row
  if a slot; **canonical unchanged**). **AR parked** (3 hangs; push kernel never ran; CA-IPC init
  side effect; round-9 bisect).
* **Lessons §13.12–13.16**: 13.12 E-coherence probabilistic (E red → re-run gate same boot; GREEN
  → pass with note; twice red → reject); 13.13 `hasattr` on an implicitly-imported extension =
  false-negative trap (lazy `import vllm._rocm_C` + log witness); 13.14 limit/overflow checks and
  op A/Bs must be exercised at **engine-max geometry**; 13.15 op harness must sweep all dispatch T
  + mixed-batch stress — one memory fault = disqualified; 13.16 env witness must print the full
  sorted `VLLM_*` + hash and reconcile with `env_sha`; don't edit tracked files during measurement.
* **Round-9 queue** (order): **C/A/B fix** (T-sweep + engine geometry + stress + single-flag
  bisect; expected c8 **~40.4–40.6 / agg ~197 = 1.39×**) → **E/N=20 b4-vs-b5 stress** → **AR
  bisect** (lockstep init) → **MTP c1/c2 profile** → **HC epilogue fusions / c1 norm** → HC P4
  memory-trade decision (q8 fast, KV −9.7 %) → GDN deprioritized → w1 leftovers. `--check` pin:
  **c1 17.95 ±2.5 %; c8 43.8–45.6; agg 175.4–182.6; prefill_4096 2437 ±2.0 % (2388–2486; QSA-off
  rows fail by design); t512 430.5 ±2.5 %**. **Canonical `tp8k8qhipf`.**

Evidence base:
* exact weight bytes from the GGUF headers (`scratch/_dump_q8_tensors.txt`, 1224 tensors,
  175.3 GiB; cross-checked with `scratch/gguf_inventory.json` and the real-payload TP8 check in
  `notes/23` §6);
* HBM read roof **769 GB/s** (measured, `notes/01` §9.1; copy roof 803, add 1317);
* **measured shipped-config latency — round-8 FINAL canonical b6 `tp8k8qhipf`** (`results/scoreboard.csv`
  row 38; 25-var = 22-var `tp8k7hc` env + `MOE_W1_LOOP=192` + `HC_MIX_FAST=1` + `QSA_PREFILL_HIP=1`;
  `.so b6 _C ba42c70efd` 131,919,304 B 13:45:44 / `_rocm_C 32862d7634`, anchor `c2d3f60a7e`, tree at
  boot `92875c16ce`, env_sha `b5a6ec11`, KV 537,151, gate GREEN first attempt 14:00:14, HIP active
  8/8 fallback 0): **c1 17.947 ms · c8 44.911 ms (178.13 t/s agg) · prefill_4096 2436.795 t/s / 1680.897
  ms · TTFT@512 430.465 ms · S2 1683.15 ms (2433.5 t/s; 1679.8, 1686.5) · P1 58 762.35 ms (2230.5
  t/s; 58 717.8, 58 806.9)**; control `tp8k8qhipfo` (b6 24-var, env_sha `5d544910`): 17.922 / 45.009
  / 177.742 / 2376.481 / 1723.557 / 429.71 / 1727.25 / 60 510.1 → **ΔTTFT@4096 −42.66, ΔS2 −44.10,
  ΔP1 −1 747.75, Δprefill +60.31 t/s (+2.54 %), Δc1 +0.03, Δc8 −0.10 → QSA PASS**; b5 stage
  `tp8k8fast2` 17.920 / 44.717 / 178.90 / 2372.24 / 1726.64 / 1728.4 / 60 473.75; b5 control
  `tp8k8df` 17.903 / 50.609 / 158.08 / 2373.18 / 1725.95 / 1729.3 / 60 444.05; b4 w1 pair
  `tp8k8w1fo` 22-var 17.950 / 49.690 / 160.988 / 2261.0 / 1811.79 / 1811.8 / 63 207.8 vs `tp8k8w1f`
  23-var 17.980 / 50.041 / 159.9 / 2376.0 / 1724.08 / 1728.5 / 60 489.5; `tp8k8dall` 27-var c8
  45.719 / agg 174.98; `tp8k8cmvf` fault (no row); rows chain `tp8final` 17.867 / 52.195 / 153.27 /
  2004.68 / 2043.22 / 2039.0 / 462.02 → `tp8repack` 17.956 / 52.382 / 152.7 / 2090.69 / 1959.16 /
  1957.9 / 447.91 → `tp8hc` 17.890 / 52.476 / 152.5 / 2118.71 / 1933.25 / 1927.4 / 445.60 → `tp8moe`
  17.915 / 51.633 / 154.94 / 2137.91 / 1915.89 / 1914.15 / 438.73 → `tp8gdn` 17.957 / 51.532 / 155.24
  / 2160.07 / 1896.24 / 1895.6 / 438.26 → `tp8k6f` 17.942 / 51.670 / 154.83 / 2260.63 / 1811.88 /
  1813.25 / 433.31 → `tp8k7fo` 17.908 / 51.662 / 154.85 / 2257.44 / 1814.45 / 1811.95 / 432.85 →
  `tp8k7hc` 17.892 / 49.889 / 160.36 / 2260.34 / 1812.12 / 1811.9 / 432.71 → `tp8k8w1f` 17.980 /
  50.041 / 159.9 / 2376.0 / 1724.08 / 1728.5 / 433.4 → `tp8k8fast2` 17.920 / 44.717 / 178.90 /
  2372.24 / 1726.64 / 1728.4 / 431.78 → `tp8k8qhipfo` 17.922 / 45.009 / 177.74 / 2376.48 / 1723.56 /
  1727.25 / 429.71 → **`tp8k8qhipf`** 17.947 / 44.911 / 178.13 / 2436.795 / 1680.897 / 1683.15 / 430.465;
  fixed control `iso-revert` 21.484 / 56.642 / 141.23 / 1668.3 / 2455.2 (`notes/47` `9af9aa1094`,
  `notes/99`, `notes/42` §14, `notes/51` §5.3, `notes/49` §10, `notes/33` §20.2, `notes/38`
  §13.12–13.16); `kfusion-gdn` retired (c8 55.580 / 143.94 void, +1.08 ms shift);

* earlier ladder (historical, pre-GDN-grouped)

  `a7bd9ce491`: S1 at concurrency 1..8 = **21.95 / 28.86 / 33.99 / 34.53 / 57.59 / 58.23 / — /
  59.72 ms**; c4 has not been re-measured since and is used as **34.53**;
* depth series from `notes/29` §A.1 (arm B, pre-MULTIVEC): 21.99 / 22.44 / 22.78 / 23.93 ms at
  512 / 4 k / 32 k / 128 k;
* prefill ledger from `moerepack` (`notes/33` §8.4b); HC decode/prefill from `hc-opt`
  (`notes/42`); kernel-fusion / launch inventory from `notes/46`; collective map and push-8
  status from `ar-fuse` (`notes/45`);
* the only per-component decode trace in existence: eager TP8 `VLLM_GFX906_WEDGE_TRACE=1`
  segments at c4, `notes/31` §9.5;
* L1 kernel bandwidths from `notes/08` §3 (Q8 GEMV 468–660 GB/s, HC `up` 176 / `down` 359,
  MoE 531–545 GB/s at TP1 shapes);
* **all-reduce, corrected 2026-12-14 23:55 by `ar-fuse`** (8-GPU in-graph L1, real RCCL TP
  group, `scratch/ar_fuse_l1.py`; data `/tmp/pd/ar_fuse_l1.json` → `results/2026-12-14/`,
  write-up `notes/45_ar_fuse.md`): inside a captured HIP graph a 5 KB all-reduce costs
  **36.8 µs**, not the ~68–89 µs eager/standalone figure. Chains of 96 back-to-back ARs:
  **3.53 ms @c1 (96×5 KB)**, **4.63 ms @c4 (96×20 KB)**, **7.57 ms @c8 (96×40 KB)** —
  `notes/30` §2's "6.5 ms" overstates c1 by ~1.8× and *understates* c8, because 40 KB RCCL is
  disproportionately slow (78.9 µs vs 36.8 µs at 5 KB). See Appendix A.4.

---

## 0. TL;DR — what the ledger says

1. **The shipped per-rank read set is 2.766 GB/token = 2637 MiB, not the 1889 MiB the old TP4
   ledger assumed** (`notes/16` §2). At the 769 GB/s roof that is **3.60 ms/token**, so the
   measured **21.48 ms** fixed-base control step is **6.0× the HBM roof** and the **final
   bundle (17.87 ms) is 5.0×** — not 150×.
2. **HC (hyper-connections) is the largest single component: 1.303 GB = 47 % of all bytes**
   — because at TP8 the HC projections are *replicated in fp16 on every rank*
   (`ReplicatedLinear` / `disable_tp=True`), not Q8 and not TP-sharded. The old ledger counted
   163 MiB for HC; the truth is 1243 MiB. The routed MoE experts are only 13.6 %.
3. **The 21.43 ms step decomposes (FULL-graph trace, `profile-decode` 01:11) as ≈ 6.07 ms
   collectives + 3.60 ms HBM-at-roof + ~2.6 ms HIP-graph node floor + ~9.2 ms of inefficient
   kernels** (kernel block at **~209–300 GB/s effective**, 27–39 % of the read roof). The engine
   is **kernel-execution- and collective-bound, not launch-bound**: 99 nccl nodes and ≈1.2–1.5 k
   kernel launches. The 23:55 96-AR chain L1 (3.53 ms @c1 / 7.57 @c8) is the **transfer-only
   floor**; the real step pays 46.6 / 58.1 / 97.9 µs per collective node (6.07 / 7.23 / 11.51 ms
   at c1/c4/c8) because of peer-arrival skew and inflated early nodes. Split: trace = transfer
   floor (3.53 / 4.63 / 7.57) + **skew 2.54 / 2.60 / 3.94 ms** — the **embedding AR at idx 0**
   alone carries the **13.3 / 17.6 / 13.5 ms** launch skew; steady nodes (idx 31–97) are
   **46.2 / 56.8 / 97.2 µs**, early nodes (idx 1–30) **75.0 / 90.9 / 125.2 µs**. A faster
   collective removes only ~2.2 / ~5.3 ms of transfer; the skew is a stream-ordering /
   replay-alignment lever. **Coherent final-binary trace (rev 5.15; `tp8prof`, 128-token
   prompt): c1 17.99 = 5.93 collective + 3.60 HBM + 2.51 nodes + 5.95 kernel (465 GB/s);
   c8 50.47 = 11.22 + 9.22 + 3.78 + 26.24 (270 GB/s)**; the 512-prompt attach rows are
   17.867 / 52.195 — the c8 +1.7 ms is prompt/routing-dependent MoE; c4 stays 34.53 (19.42
   kernel). The 01:11 build#2 trace (6.07 / 3.60 / 2.6 / 9.17) is historical; its c8 column
   was void.
4. **The batch-5–8 weight-sharing family is closed — all of it.** Dense: `Q8_MULTIVEC=1` is
   shipped (L1 c8 **9.38 → 5.07 ms**, best wide 4.78, fork 4.60; ≤0.5 ms e2e left, 82 % of bytes
   in N ≤ 1536 shards at 192–384 waves). HC: `hc-opt`'s final Q8 chain is **−0.10 ms at M=4 /
   −1.91 ms at c8** (down-proj 1.98×, up-gate geometry-bound) — **below the land gate,
   default-OFF**. The committed wide-token MoE tile is a measured negative (1.11–1.43× slower).
   **Canonical today = round-8 b6 `tp8k8qhipf`** (25-var = 22-var `tp8k7hc` env + `MOE_W1_LOOP=192`
   + `HC_MIX_FAST=1` + `QSA_PREFILL_HIP=1`; b6 `_C ba42c70efd` / `_rocm_C 32862d7634`, anchor
   `c2d3f60a7e`, tree at boot `92875c16ce`; env_sha `b5a6ec11`; KV 537,151; gate GREEN first attempt
   14:00:14; HIP active ×8, fallback 0): **c1 17.947 ms (55.72 t/s), c8 44.911 ms (178.13 t/s agg),
   prefill_4096 2436.795 t/s (TTFT@4096 1680.897 ms), TTFT@512 430.465 ms, S2 1683.15 ms (2433.5 t/s), P1
   58 762.35 ms (2230.5 t/s)**; control `tp8k8qhipfo` (b6 24-var, env_sha `5d544910`): 17.922 / 45.009
   / 177.742 / 2376.481 / 1723.557 / 429.71 / 1727.25 / 60 510.1 → **ΔTTFT@4096 −42.66 ms, ΔS2
   −44.10 ms (−2.55 %), Δc1 +0.025, Δc8 −0.098, Δt512 +0.75 ms (+0.18 %) → PASS**; **b5 stage `tp8k8fast2`**
   (24-var): 17.920 / 44.717 / 178.903 / 2372.242 / 1726.64 / 431.777 / 1728.4 / 60 473.75; `tp8k8w1f`
   (b4, w1 fix): 17.980 / 50.041 / 159.9 / 2376.0 / 1724.08 / 1728.5 / 60 489.5; `tp8final` remains
   the decode-basis/trace env (decode c1 17.87–17.97, c8 44.72–52.48 across rows = run/rebuild
   noise). Control `iso-revert`: 21.484 / 56.642 / 141.24 / 1668.3 / 2455.2. Pre-fix rows
   (`kfusion-gdn` 21.433/55.58/143.9; old arm 52.31/152.9) retired.
5. **Honest HBM-only ceiling at batch 8 = 1105 tok/s aggregate** (all dense weights read once,
   74 distinct expert routes, activations ×8), **427 tok/s** with the real-step collective line
   (build#2 trace 11.51 ms @c8; **final-config AR 11.22 → 433 ideal / 391 shipped dense /
   ~355–363 dense-floor**; the 96-chain transfer floor 7.57 ms would say 540, which is not the
   real-step cost), and **~350–360 tok/s** once the dense term is charged at its measured kernel
   floor (4.6–5.1 ms). The *weights-fully-shared* upper bound (1948 tok/s) is not physical for
   top-10 routing. **Measured (final canonical `tp8k8qhipf`, attach row): c1 17.947 ms, c8 44.911 ms
   (178.13 t/s agg), prefill_4096 2436.795 t/s / TTFT@4096 1680.897 ms, S2 4096/256 1683.15 ms (2433.5
   t/s), TTFT@512 430.465 ms, P1 58 762.35 ms (2230.5 t/s).** Decode c1 unchanged (17.87–17.97 across
   rows); c8 44.72–52.48 across rows (HC fast 44.72–45.01, round-7 49.89–51.67, pre-HC 52.48 =
   run/rebuild noise). vs fixed control (`iso-revert` 21.484 / 56.642 / 141.24 / 1668.3 / 2455.2):
   c1 −3.53 / c8 −7.73 ms, prefill **+46.1 % / −795 ms**. vs `tp8k8fast2` (b5 stage: 17.920 / 44.717
   / 178.903 / 2372.242 / 1726.64 / 1728.4 / 60 473.75): c8 +0.19, agg −0.8, c1 +0.03, prefill
   **+64.6 t/s / +2.72 %**, S2 **−45.25 ms**, P1 **−1 711 ms**. vs `tp8k7hc` (17.892 / 49.889 /
   160.36 / 2260.342 / 1811.9 / 63 184.95): c8 **−4.98 ms**, agg **+11.1 %**, prefill **+7.81 % /
   −131.2 ms**, S2 **−128.75 ms**, P1 **−4 423 ms**. **Parity at final canonical: prefill
   2437/2190 = 1.113×; S2 2433.5/2190 = 1.111×; P1 2230.5/1728 = 1.291×; c1 55.72/46.2 = 1.206×;
   c8 agg 178.13/141.5 = 1.259×; pp512 1189.4/857 = 1.388×; TTFT@4096 1902/1680.90 = 1.132×; TTFT@512 ~1.40×.**
   Remaining = audit + kernel redesign: C/A/B fix (c8 ~40.4–40.6 / agg ~197 = 1.39×), E/N=20
   stress, AR bisect, MTP c1/c2, HC epilogue/c1 norm, HC P4 memory trade, GDN deprioritized.
   **`tp8k8qhipf` canonical (final).** Build#2 rows (`kfusion-gdn` 55.58 / 143.9 and the old arm
   52.31 / 152.9) are
   **retired** (corrupt-output base; +1.08 ms fixed-base c8 shift). 45.6 at 1 (AR-constrained
   c1 ceiling **103 / 105 tok/s** conservative / final-AR).
6. **Ranked levers** (§7, rev 5.7 — nothing large left, and the report should say so):
   ① **closed** (HC Q8 below gate/default-OFF; dense banked by MULTIVEC; wide kernel negative;
   fp16 ROWS8 slower) ② **per-kernel execution efficiency** — the only multi-ms decode headroom:
   the 11.8 ms (c1) / 35.9 ms (c8) residual block at 84–359 GB/s; grouping is now largely
   exhausted (GDN grouped adopted; MoE dropped; only one dense group exists), so the remaining
   work is kernel geometry. The trace names the targets: **GDN `out_proj` 3.78–3.97 ms fixed
   across batch** (attributed by `gdn-outproj`, `notes/47`: 36 fp16 rocBLAS calls kept off the
   row-GEMV by a stale shape allowlist; L1 3.571 → 0.325 ms @c1 / 3.573 → 0.565 ms @c8; **e2e measured (final bundle `tp8final`): c1 17.867 ms (−3.62, −16.8 %), c8 52.195 ms
   (−4.45, −7.9 %), agg 153.27 t/s (+12.0, +8.5 %) — banked.** Attribution: **c8 −4.45 =
   out_proj ≈ −3.4** (trace-bounded 3.971 → 0.565; L1 36×99.3 → 15.7 µs = −3.01 isolated;
   in-engine/L1 0.90) **+ SMALL_M ≈ −1.05** (matches corrupt-base qsa-maxm−kfusion-gdn −1.01);
   **c1 −3.62 = out_proj −3.48 + residual −0.14** (fixed control 21.484 vs old `kfusion-gdn`
   21.433 = +0.05). **c1 kernel block 9.21 → 5.60 ms (494 GB/s), c8 33.13 → ≈28.7 ms
   (≈248 GB/s)**; batch-8 numerics GREEN; adopt rows 1–8 + bundle (`notes/47` `9af9aa1094`,
   `tp8final`); **coherent `tp8prof` trace decomposition (128-prompt): c1 −3.49 = out_proj
   −3.48; c8 −6.19 vs fixed control = kernel block −5.81 (out_proj −3.19, indexer −1.19, GDN
   ungroup +2.08, norm_elem +0.43, MoE routing −2.67, median-basis residual −1.27) + AR −0.29 +
   nodes +0.98 − fixed-base shift 1.08 (56.66 vs 55.58; −5.81−0.29+0.98−1.08 = −6.20 ✓);
   c8 MoE 5.28
   is homogeneous-128-prompt (routing-dependent) — matrix 512-prompt c8 52.20–52.97 carries
   +1.7–2.5 ms in MoE**),
   **norm_elem 3.42 ms** (811 latency-floor nodes), **hc 3.18 ms** (1.9× its roof), plus the
   unshipped `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` (MoE at ≥5 rows = 7.95 ms @c8) and the QSA
   native path (own phase); the out_proj fix alone is **16 % of c1**
   ③ **collectives** — final-config AR **5.93 ms @c1 / 7.23 @c4 / 11.22 @c8** (build#2 two-flag
   trace 6.07 / 7.23 / 11.51; c4 unchanged — rows 1–4 were coherent, no c4 re-take); chain
   floor 3.53 / 4.63 / 7.57; skew 2.40 / 2.60 / 3.65; AR 31.1 % / 21.6 % of busy_adj (≈33 % /
   ≈22 % of the step) — **now the largest single family at c1** (5.93 vs norm_elem 3.39, hc
   3.17, gemm_dense 2.71) and second at c8 (hc 11.48 > AR 11.22 > gemm 9.24). concat dead,
   Tree closed, a faster collective removes only the transfer part (~2.2 ms @c1 / ~5.3 ms @c8
   ceiling); the **push-8 custom AR is not viable as-is** (built default-OFF; **never tested on
   `ff25938d2c7d`** — the host-load regression was on `b4fe2226cb37`; no A/B row — AR line
   stays measured/trace-based, any retry on the final config vs `tp8final`; potential ceilings
   only)
   ④ **prefill** — P4-measured family map (expert MoE 25.8 %, rocBLAS/HC fp16 25.0 %, QSA
   12.8 %, Q8 dense 12.8 %, AR 9.1 % honest, GDN chunked 8.7 %, fills 0.8 %); **round-3: dense
   two-plane repack LANDED/adopted** — prefill_4096 2090.7 t/s / 1959.2 ms (attach), S2
   4096/256 1957.0 ms / 2093 t/s, TTFT@512 447.9 ms → **+4.3 % / −84.1 ms** vs `tp8final`,
   S2 −81 ms; **parity 0.955×** (2093 vs 2190), gap to the 1902 ms yardstick **~55 ms**.
   **Final measured (rev 5.28).** **Round-8: w1 128+64 two-phase fix ADOPTED** (`MOE_W1_LOOP=192`;
   prefill 2261.0 → 2375.76 (+5.09 %), TTFT@4096 −87.7 ms, S2 −83.3 ms (−4.60 %), P1 −4.30 %;
   in-forward trace 7.65 vs 6.85 ms/layer → in-forward latency confirmed; 192-row single tile
   spilled 31.1 ms/layer → rejected; w1 in-forward ~5.0–5.15 ms/layer → ~250 ms/48L, was 340).
   **HC decode fast kernels ADOPTED** (`HC_MIX_FAST`; 68.5 vs 120 µs/mix; op 117.74 → 58.58) →
   **c8 −5.892 ms (−11.64 %), agg +13.18 %**; c1 bitwise, prefill untouched, zero memory.
   **QSA-HIP H2 ADOPTED (PASS)**: 1.73–1.75× kernel; op A/B 10.061 → 5.812 (−4.249 ms/layer,
   4.657e-5); real pooled KV 3.5e9 bases → int64 fix `130a16aefd`; **pair `tp8k8qhipf` vs
   `tp8k8qhipfo`: ΔTTFT@4096 −42.66 ms (−2.47 %), ΔS2 −44.10 ms (−2.55 %), Δc1
   +0.025, Δc8 −0.098, Δt512 +0.75 ms (+0.18 %), Δprefill +60.31 t/s (+2.54 %), ΔP1 −1 747.75 ms
   (−2.89 %) → PASS** (op-level predicted −50.1 → e2e 85 %; prefill **2376.481 → 2436.795 (+2.54 %)**;
   S2 **1727.25 → 1683.15**; P1 60 510.1 → 58 762.35); **canonical → 25-var `tp8k8qhipf`**
   (b6; `_C ba42c70efd` 131,919,304 B 13:45:44 / `_rocm_C 32862d7634`; env_sha `b5a6ec11`; HIP active
   8/8, fallback 0, JIT fulltail warn 0; load 158.76 s). **Withheld C/A/B**: `tp8k8dall` decode leg
   measured (c8 45.719, −4.89 ms, agg 174.98), then `tp8k8cmvf` GPU memory fault (HSA aperture
   violation, `mtp_v2` grid [1536,6]) → round-9 fix/audit. **MTP c8 closed negative**; **AR parked**
   (3 hangs; push kernel never ran; CA-IPC init side effect). **Parity at canonical: prefill
   1.113×, S2 1.111×, P1 1.291×, c1 1.206×, c8 agg 1.259×, pp512 1.388×, TTFT@4096 1.132×, t512
   ~1.40×**. **c8 44.911 = AR 11.22 + hc ~3.8–4.9 + gemm_dense 9.24 + norm 5.75 + moe 5.28 + gdn
   4.23 + attn 2.67; vs 350–433 = 2.0–2.4×**. Rules §13.12–13.16 (E-coherence retry; `hasattr`
   false-negative; engine-max geometry; T-sweep/stress; env witness). **Round-9 order**: **b7 = b6 + C T8 fix** (eager all-9 `[cu,na]` tables at the first non-capturing decode call (`cudaStreamIsCapturing` guard) + T8 `tables_ready` gate + narrow `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8 + `GDN_DEC_V2_T8_DEBUG=1` budgeted per-T D2H dump, safe skip on D2H failure); csrc/mamba/gfx906_decode_kernels.cu only, kernel untouched; **root cause OPEN** — persistent graph-pool reuse REFUTED by probe (`notes/46` §12 `c969232dcd`, CLOBBERED=False; port-moe amended 33/38/51 in `7fc7157382`); candidates: (1) profiling throwaway pool — `profile_cudagraph_memory` captures the 2 largest FULL graphs (T=8/T=7) into a throwaway pool freed before real KV alloc/capture → lazily-created per-T tables created during the profiling capture would dangle (T=8 healthy, T=7 untested); (2) a T<8-specific engine input anomaly; decisive = b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5) + stress/T-sweep/bisect (expected c8 ~40.4–40.6 / agg ~197 = 1.39×) → E/N=20 b4-vs-b5 stress → AR bisect → MTP c1/c2 profile → HC epilogue/c1 norm → HC P4 memory trade → GDN deprioritized. QSA-HIP DONE. `--check` pin: c1
   17.95 ±2.5 %; c8 43.8–45.6; agg 175.4–182.6; prefill 2437 ±2.0 % (2388–2486; QSA-off rows fail
   by design); t512 430.5 ±2.5 %. The old "2453 − (147+148+190+88)" / "2039 − (190+88)"
   projections are superseded by the measured **S2 1957.9 → 1914.15 → 1895.6 → 1813.25 → 1811.9 →
   1728.4 → 1683.15 ms**.
   rev-3 "59–62 tok/s" target is **withdrawn** with ①.

---

## 1. Configuration the ledger describes

| field | value |
|---|---|
| model | Qwen3.8-Flash-Next Q8_0 GGUF (Q8_0: 34 B / 32 weights = **1.0625 B/param**) |
| shape | 48 layers = **12 QSA** (full attention) + **36 GDN** (linear attention); hidden 2560; 24 q heads / 2 KV heads × 256; 512 experts top-10; expert FFN 640; shared FFN 640; vocab 248320; HC lowrank 320, 4 injections, hyper-hidden 10240 |
| deployment | **TP8 × PP1**, 8 GPUs, **zero expert offload**, PLE on host; `Model loading took 20.31 GiB`/rank |
| per-rank expert layout | `inter 640/8 = 80` padded to **96** columns per rank (`VLLM_GFX906_MOE_PAD_INTER=1`, `notes/23`): rank r holds checkpoint columns `[96r, 96r+96)`, rank 6 = 64 real, **rank 7 = 0 real** |
| KV / state | QSA: 12 layers × 1 KV head (replica group of 4 ranks) × 256 × (k,v) × 2 B = **12 KiB/token/rank**; GDN recurrent state **14.2 MB/rank/sequence** (fp32, 6 value heads/rank) |
| prefill arm `hc-mmq` (combined; **not adopted as base**) | prefill_4096 **2017.1 t/s**, TTFT@4096 **2030.6 ms** (control 1666.5 / 2457.8 → **−427.2 ms, +21.0 %**; valid — prefill rows coherent); decode c1 **23.213** (+1.78, timing on the corrupt-output base; attributed to the HC-layout leak, fixed by hc-opt M-gate `e0098e0562`, not the `[1..8]` grid; clean base+grid arm c1 17.952 proves base+grid clean), **c8 55.847 / agg 143.25 — VOID (build#2 corrupt-output timings)**, TTFT@512 528.9 (+36.3 — timing on the corrupt base; leak-attributed); QSA flag inert at ≤512 tokens (`prefill-attn` 02:29; sha `77f688818c`, env_sha `0f74af27`; `gdn-outproj` 03:07) |
| fixed-base control (`iso-revert`; control for the final matrix) | **c1 21.484 ms (boot 21.478) · c8 56.642 ms (boot 56.66) · agg 141.238 tok/s (boot 141.193)** — batch-8 coherent (`batch8_ppl` [1.11, 1.14, 1.13, 1.27, 1.23, 1.15, 1.16, 1.18], prompt PPL 1.23188, b1 1.17); prefill_4096 1668.265 t/s (boot 1664.996), TTFT@512 491.314 ms (493.17), TTFT@4096 2455.246 ms (2460.065), KV 584,168; HEAD `60e6e66ce5`, `.so ff25938d2c7d`, `env_sha 9f208440`, dirty 0, `[1..8]`; attach 03:16:12 (`gdn-outproj` 04:15; `notes/47`; `notes/99`). **Predecessor `kfusion-gdn` row (build#2, corrupt-output base) is retired**: c1 21.433 valid timing, c8 55.580 / agg 143.94 void (+1.08 ms vs fixed base) |
| **round-3 canonical `tp8repack`** — **SHIPPED** (`tp8final` + `VLLM_GFX906_Q8_REPACK_MMQ=1`; FINAL_ENV + FINAL_FLAGS; `.so ff25938d`, tree `84dc14db80`, env_sha `fc6b76ea`; gate GREEN: prompt 1.23188, batch1 repeat True, batch8_med 1.1646, 8/8 coherent; startup witness two-plane repacked layout + 64x128 dp4a tile) | **c1 17.956 ms (55.7 t/s) · c8 52.382 ms (152.7 t/s agg) · prefill_4096 2090.69 t/s / 1959.16 ms (attach) · S2 4096/256 1957.0 / 1958.8 ms (2093 t/s) · TTFT@512 447.91 ms** — vs `tp8final` 17.867 / 52.195 / 153.27 / 2004.68 / 2043.22 / 2039.0 / 462.02: **decode +0.09 / +0.19 ms = noise (repack is prefill-only; decode keeps the canonical layout); prefill +4.3 % / −84.1 ms (attach), S2 −81 ms, TTFT@512 −14.1 ms**; vs fixed control `iso-revert`: c1 −3.53 / c8 −4.26 ms, prefill **+25.3 % / −496 ms**; **parity 0.955×** (2093 vs 2190); scoreboard row `tp8repack`, gate GREEN, utc 2026-12-14T21:09:45Z = 05:09:45 +08 (`lead` 05:20) |
| **final bundle `tp8final`** — **round-2 bundle; decode-basis row** (fixed binary `ff25938d` + out_proj rows 1–8 + `SMALL_M=8` + HC/QSA/FLA prefill flags + two-flag base, `[1..8]`) | **c1 17.867 ms · c8 52.195 ms · agg 153.271 t/s · prefill_4096 2004.677 t/s · TTFT@512 462.017 ms · TTFT@4096 2043.222 ms** — **deltas vs fixed control (attach-vs-attach): c1 −3.617 ms (−16.8 %), c8 −4.447 ms (−7.9 %), agg +12.03 t/s (+8.5 %), prefill +336.4 t/s (+20.2 %), TTFT@512 −29.3 ms, TTFT@4096 −412.0 ms** (boot-vs-boot −3.611 / −4.465 / +12.08 / +339.7 / −31.2 / −416.8); **batch-8 numerics GREEN** (prompt_ppl 1.2318803027669676, b1 [1.1195, 1.1195], b8 [1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118] ×2, first_div [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61], coherence 8/8); edges: c1 17.87 ≤ 18.5 ✓, c8 52.20 ≤ 52.5 ✓; provenance: attach 04:12:17, HEAD `551bce3909b0`, `env_sha a9cee315`, `.so ff25938d2c7d`, KV 589,491, dirty 0, bin_stale 0, csrc_newer 0, capture `[1..8]`, allreduce `[]`, probe_s 14.2; `results/quick_probe/20261214T201217816499-attach-551bce3909b0.json`, scoreboard row `tp8final`; **attribution: c8 −4.45 = out_proj ≈ −3.4 + SMALL_M ≈ −1.05; c1 −3.62 = out_proj −3.48 + residual −0.14; prefill/TTFT = HC_PREFILL+QSA_PREFILL+FLA** (`gdn-outproj` 04:15; `notes/47` `9af9aa1094`; `notes/33` §12–14; `notes/42` §11.6) |
| history — numerics evidence for the bundle (superseded by `tp8final` attach row) | batch-8 numerics GREEN: prompt_ppl 1.2318803027669676, b1 [1.1195, 1.1195], b8 [1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118] ×2, first_div [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61], coherence 8/8; gate 03:31:27; attempt-1 harness path bug (`logs/reval2/numerics-final.json` vs `logs/tp8final/`) not numerics | `gdn-outproj` 03:28 |
| history — early ladder/churn (superseded by `tp8final` attach row) | ladder: c1 17.97/17.89 (med 17.93), c8 52.92/52.86 (med 52.89); churn b1..b8 17.9/24.3/27.5/31.0/41.2/43.6/49.5/50.7 ms; M2 tpot 173.84/167.22/167.40, M8 499.73/500.19/500.79, M4 453.16 (1 rep), S4 TTFT 70.64–70.68 s, P1 70.74–70.90 s; initial attribution out_proj ≈ −3.4 + SMALL_M ≈ −0.37 was superseded by the attach-row decomposition (SMALL_M ≈ −1.05) | `gdn-outproj` 03:35/04:15 |
| decode kernel set | `VLLM_GFX906_Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` (both adopted 2026-12-15 00:27–00:51); HC remains **fp16** (Q8 default-OFF, below gate), 4-row-chunked above 4 rows; MoE grouped-MMQ crossover at ≥5 rows (`VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5`, **not overridden**); dense two-plane repack **default-OFF, not in the canonical env** |

**Why TP8 ≠ half of TP4 per rank.** TP8 halves the *sharded* tensors (experts, GDN, QSA,
lm_head) but **doubles the replicated ones** relative to the TP4 arithmetic: shared expert ×2,
PCA/HC unchanged-absolute (so ×2 relative), router unchanged-absolute. Net: 2.77 GB/rank/token
at TP8 vs a corrected 3.47 GB/rank/token at TP4 — only **17 % less**, which is exactly why
"8-way sharding doubles the bandwidth" never materialised. (Old note/16 ledger for TP4 was
1889 MiB; the corrected number is 3306 MiB — see §Appendix A.2.)

**The 20.31 GiB/rank cross-check** (this is what pins the sharding assumptions; sums to
20.15 GiB, 0.8 % below the boot line):

| item | GiB/rank | why |
|---|---:|---|
| routed experts, padded 96-col | 17.93 | `notes/23` §3, measured on the real payload |
| HC (48 layers + final), fp16, replicated | 1.213 | `ReplicatedLinear`/`disable_tp=True`, `quant_config=None` → dequantised fp16 |
| shared expert, replicated | 0.233 | `notes/23` §5a (640/8 = 2.5 GGML blocks is not loadable) |
| GDN Q8 sharded | 0.258 | 36 layers |
| QSA Q8 sharded | 0.086 | 12 layers |
| indexer qk proj BF16 replicated | 0.037 | `ReplicatedLinear` |
| lm_head / token_embd, vocab-sharded 1/8 | 0.079 / 0.079 | `ParallelLMHead` / `VocabParallelEmbedding` |
| router F32, replicated | 0.234 | `GateLinear(ReplicatedLinear)`, all 512 logits on every rank |
| norms/conv (F32) | ~0.005 | |
| **total** | **20.15** | boot says **20.31** |

---

## 2. The ledger — one decode token, per rank, TP8, depth 512

"Must read" = bytes the shipped kernels actually stream for one M=1 token at D=512.
`ms@769` = bytes / 769 GB/s. `measured` = the only per-component decomposition that exists,
the **eager c4** wedge-trace segment (`notes/31` §9.5) — it is at c4, so it includes 4 rows of
activation and (a) ~1.66× launch-gap inflation over the graph step and (b) the all-reduces that
fall inside that segment. It is an **upper bound**, not a graph-mode measurement (the graph-mode
kernel profile is `profile-decode`'s queued run).

| # | component | bytes/token/rank | MiB | ms@769 | share | measured (eager c4 segment) | ratio measured/roof |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **HC mixes** (48 L + final; up 320×10240 + down+inject 10240×336, **fp16 replicated**) | 1,302,855,680 | 1242.5 | **1.694** | **47.1 %** | 15.62 (hc_attn 8.06 + hc_mlp 7.56) | **7.2–9.2×** |
| 2 | **MoE routed experts** (48 L × top-10 × 96-col Q8 shard, 192×2560 w13 + 2560×96 w2) | 376,012,800 | 358.6 | **0.489** | 13.6 % | 15.18 (moe.experts_post) | **5.2–7.8×** |
| 3 | **GDN projections** (36 L: in_qkv 1280, z 768, ssm_out 768, alpha/beta 6 rows) | 276,917,760 | 264.1 | 0.360 | 10.0 % | 4.36 (proj_done) + 5.88 (out_proj) + 2.90 (norm) | 16–35× (launch-bound) |
| 4 | **router** (48 L, 512×2560 **F32 replicated**) | 251,658,240 | 240.0 | 0.327 | 9.1 % | inside moe.experts_pre 4.70 | ~9× |
| 5 | **MoE shared expert** (48 L, 640-wide, replicated at TP8) | 250,675,200 | 239.1 | 0.326 | 9.1 % | inside moe_done (not marked) | n/a |
| 6 | **QSA projections** (12 L: q+gate 1536, k 256, v 256, o 768 rows) | 91,914,240 | 87.7 | 0.120 | 3.3 % | inside attn_done 3.66 | ~30× (launch-bound) |
| 7 | **lm_head** (vocab-sharded 1/8) | 84,428,800 | 80.5 | 0.110 | 3.1 % | not marked | n/a |
| 8 | **indexer qk proj** (12 L, **BF16 replicated**) | 39,321,600 | 37.5 | 0.051 | 1.4 % | inside attn_done | n/a |
| 9 | **PLE kv_proj** (single PLE layer at `model.layers.1.ple`; 12800×2560, `disable_tp` → replicated) | 34,816,000 | 33.2 | 0.045 | 1.3 % | ple_done 0.21 | 3.8× |
| 10 | **GDN recurrent state** (36 L, fp32, read+write) | 29,417,472 | 28.1 | 0.038 | 1.1 % | inside out_proj | n/a |
| 11 | **QSA sparse-attn gather** (12 L × 2048-token budget, depth-flat) | 25,165,824 | 24.0 | 0.033 | 0.9 % | inside attn_done | n/a |
| 12 | **indexer cache read @D=512** (3 KB/context-token) | 1,572,864 | 1.5 | 0.002 | 0.1 % | — | — |
| 13 | GDN conv1d + norms (F32) | 755,712 | 0.7 | 0.001 | — | inside segments | — |
| 14 | QSA KV-cache write (12 L, 1 head) | 12,288 | 0.0 | 0.000 | — | — | — |
| 15 | token_embd (1 gathered row) | 2,720 | 0.0 | 0.000 | — | — | — |
| | **TOTAL** | **2,765,527,200** | **2637.4** | **3.596** | 100 % | **eager c4 total 57.1** (graph c4 = 34.5) | **6.0×** (vs canonical graph 21.43 ms @c1; 21.95 gave 6.1×) |

Reading the ratio column: **only components 1 and 2 have a genuine bandwidth gap** (7–9×,
4–8×). Everything from 3 down is small-byte and its huge eager ratio is launch overhead — it
cannot be closed by bandwidth work, only by fewer/better kernels (§7 lever ②). The honest
"furthest from its own roof" ranking is therefore **HC ≫ routed experts > router > shared
expert**, and *not* GDN/QSA despite their scary rows.

**Collective count:** the FULL decode graph has **99 nccl nodes**, aligned with `ar-fuse` and
`profile-decode`'s readout (`notes/45` `007aec0b48`): **96 layer ARs** (2 per layer) + **1
embedding AR at idx 0** (`VocabParallelEmbedding.forward`, `vocab_parallel_embedding.py:596`,
vocab-sharded `token_embd`; the first collective of the step, **13.3 / 17.6 / 13.5 ms** raw —
the launch skew) + **1 PLE AR at `model.layers.1.ple`** (`common/ngram_embedding.py:182`; 5 KB
@c1 / 40 KB @c8) + **1 logits all-gather** (idx 98, grid `[2,1,1]`; 87.8 / 159.5 / 273.6 µs;
62 KB/rank in, 496 KB out @c1, `logits_processor.py:134`) = **98 ARs + 1 AG**. The trace's
skew-corrected collective bucket is **6.07 / 7.23 / 11.51 ms** at c1/c4/c8 (§5) = transfer
floor (3.53 / 4.63 / 7.57) + skew (2.54 / 2.60 / 3.94).

**FULL-graph trace update (supersedes the eager column as a ratio basis).** `profile-decode`'s
trace gives real graph-mode per-family time at c1/c4/c8 (§5.1). Mapped to this table:
* **HC = 3.18 ms vs 1.694 ms → 1.9×**, not the 7–9× the eager segment suggested; **routed
  experts = 1.27 ms vs 0.489 ms → 2.6×**; the eager ratios were launch overhead.
* `gemm_dense` 6.09 ms bundles GDN in-proj grouped (0.62), the Q8 GEMVs (QSA/lm_head/shexp/…),
  and a **36-call fp16 rocBLAS `Cijk` GEMM at 3.78 ms** (attribution pending — see §5.1).
* `norm_elem` 3.42 ms (811 calls × 4.2 µs), `gdn` 0.69, `attention` 0.93, `other` 0.84 (incl.
  router top-k 0.76), `fill` 0.24, `ple` 0.03, `moe_route` — at c8.
The measured/roof ratios for the *weight-traffic* components are therefore **HC 1.9×, routed
experts 2.6×**, and the remaining gaps are kernel-execution families, not bandwidth.

---

## 3. The ledger at batch 8 — what is still bytes, and what is not

At batch 8 vLLM pads every 5–8-stream step to the captured `[8]` graph, so all 8 rows execute.
What changed in the ledger after the 2026-12-14 night:

* **Dense weights are read once** — `VLLM_GFX906_Q8_MULTIVEC=1` is shipped. Measured L1 on the
  real TP8 shard mix (`notes/43` §9.2): pre-MULTIVEC dense **9.38 ms → 5.07 ms**; that set is
  0.739 GB/token (0.96 ms at the byte roof) but **no kernel geometry reaches that roof** — the
  best measured read-once floor over the real shards is **4.60–5.10 ms** (fork 4.60, wide 4.78,
  multivec 5.07) because 82 % of the bytes sit in N ≤ 1536 shards that launch only 192–384
  waves. MULTIVEC is within 0.3–0.5 ms of the best kernel → **dense weight-sharing is exhausted**.
  `GDN_GROUPED_MMVQ=1` (adopted) then took the e2e c8 step **57.1 → 55.58 ms (−1.29 ms)** by
  merging the four GDN in-projections into one grouped launch (L1 predicted −1.93).
* **HC is still read twice** — the fused HC op is templated 1..4 rows, so at c8 it runs as
  2×4-row chunks: **2.606 GB and 582 launches**, measured L1 **11.837 ms = 220 GB/s = 29 % of
  its 3.39 ms roof** (`notes/42`). `hc-opt`'s Q8 fix is **measured below the land gate**
  (−0.10 ms at M=4, −1.91 ms at c8; `notes/42` §0/§10.5) and **default-OFF**; Q8 would cut the
  c8 bytes to **0.692 GB** (4.66× less than the 2-pass fp16 set) and the down projection is
  1.98× faster, but the up-gate is geometry-bound (fp16 25.2 µs vs Q8 33.1/35.7), so the chain
  cannot bank a win. The fp16 8-row template is 1.34× *slower* by register spill → ROWS8 only
  ever with Q8.
* **Routed experts**: 8 tokens × top-10 = **80 routes/layer**, each re-reading its own shard;
  weight sharing does not apply (~74 distinct of 80). At ≥5 rows the MoE *also* switches to the
  grouped-MMQ prefill path (default `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=5`, **not overridden** in the
  canonical env), whose 128-row tile is ~6 % row-utilised at 8 rows — the biggest **unmeasured**
  block of the c8 step (§5, §9).
* **router** is one batched GEMM for 8 rows → read once; **attention/gather/state** are per token
  → ×8.

| case | per-rank bytes/step | ms@769 | note |
|---|---:|---:|---|
| **shipped today** (MULTIVEC dense ×1, HC ×2, experts ×8, router ×1) | **7.094 GB** | 9.22 | the shipped byte set |
| pre-MULTIVEC (dense ×8) | 12.545 GB | 16.31 | history, until 23:5x |
| ideal (dense **and** HC once, 74 distinct expert routes, act ×8) | 5.570 GB | 7.24 | needs an 8-row **Q8** HC kernel |
| upper bound if even the sparse experts were "free" (not physical) | 3.159 GB | 4.11 | — |

The byte ledger is a **minority of the c8 step**: **52.195 ms (final bundle) / 56.642 ms (fixed
control)** vs 9.22 ms byte roof (5.7–6.1×).
The two components with measured L1 anchors are dense **5.07 ms** (at the 4.60–5.10 ms read-once
kernel floor) and HC **11.84 ms = 29 %** of its byte roof; they sum to 16.9 ms, so **~38.7 ms of
the c8 step is MoE + attention + node floor + engine**, not dense bytes. The c8 problem is
kernel execution efficiency and the HC 2-pass, not re-streaming.

---

## 4. Attention / indexer growth with depth (it is small, as measured)

Only two terms in the ledger grow with context depth `D`:

| depth D | indexer cache read (3 KB × D × 12 L... = 3072·D B) | + sparse-attn gather (constant) | total depth-term | ms@769 added vs D=512 | measured TPOT (arm B) | Δ measured vs 512 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.57 MB | 25.17 MB | 26.7 MB | — | 21.99 ms | — |
| 4 096 | 12.58 MB | 25.17 MB | 37.8 MB | +0.015 | 22.44 ms | +0.45 |
| 32 768 | 100.7 MB | 25.17 MB | 125.8 MB | +0.129 | 22.78 ms | +0.79 |
| 131 072 | 402.7 MB | 25.17 MB | 427.8 MB | **+0.522** | **23.93 ms** | **+1.94** |
| 262 144 | 805.3 MB | 25.17 MB | 830.5 MB | +1.045 | (not measured) | (≤ +3 expected) |

* The QSA **sparse attention itself is depth-flat**: its 2048-token budget reads the same
  25.2 MB/token at any depth (0.033 ms) — the sparse path is being taken. GDN state is
  recurrent, constant.
* The **indexer is the only depth-scaling term**, and at the 128 k measurement it accounts for
  **0.52 ms of the observed +1.94 ms** at the HBM roof; the other ~1.4 ms is indexer
  scoring/top-k *compute* over D candidates, not bandwidth. This confirms the matrix's headline:
  **the depth-flatness is real and the remaining per-token cost is depth-independent** — the
  ledger adds +0.52 ms of HBM at 128 k against a 24.0 ms measured step (3.60 ms of
  depth-independent batch-1 traffic), i.e. **~2 %** of the step.

---

## 5. Reality check — where the step really goes (FULL-graph trace, rev 5)

**The real-step split now exists.** `profile-decode`'s FULL-graph trace (rank 0, 15 graph
launches each, 01:11; `/tmp/pd/adjust_B{1,4,8}.txt` + `.json`, `scratch/pd_adjust.py`; family
map **provisional** — the census is settled in rev 5.2: 98 ARs + 1 AG, §2) gives per-family
device time at c1/c4/c8. It supersedes the 23:55 96-AR chain L1 as the *real-step* collective
budget: the chain (96 back-to-back ARs in one graph: 36.8 / 48.2 / 78.9 µs → 3.53 / 4.63 /
7.57 ms) is the **pure-transfer lower bound**; in the real step each AR pays peer-arrival /
compute skew (+10–19 µs/call), the **idx-0 embedding AR carries the 13.3 / 17.6 / 13.5 ms launch
skew** (removed as `skew` in the trace), and early nodes (idx 1–30) run **75.0 / 90.9 / 125.2 µs**
median vs **46.2 / 56.8 / 97.2 µs** steady (idx 31–97). **Split of the bucket: transfer floor
3.53 / 4.63 / 7.57 + skew 2.54 / 2.60 / 3.94 ms** — the skew is peer-arrival / replay
alignment, *not* transport.

| budget line | c1 | c4 | c8 | source |
|---|---:|---:|---:|---|
| **unprofiled step — fixed-base control** (`iso-revert`) | **21.484** | **34.53** | **56.642** | attach row 03:16:12; boot 21.478 / 56.66; c4 = reval2; **batch-8 coherent**; `.so ff25938d2c7d` |
| **unprofiled step — round-3 canonical `tp8repack`** | **17.956** | — | **52.382** | attach 05:09:45; scoreboard row `tp8repack`, gate GREEN; **decode unchanged (+0.09/+0.19 ms = noise)**; prefill **2090.69 t/s / 1959.16 ms** (S2 1957.0 / 2093 t/s) |
| unprofiled step — round-2 `tp8final` (decode-basis & trace env) | **17.867** | — | **52.195** | attach row 04:12:17; scoreboard row `tp8final`; batch-8 numerics GREEN |
| **coherent final-binary trace** (`tp8prof`, 128-prompt; rev 5.15) | **19.05 busy_adj**; AR **5.93**, noncol 13.20; control **17.99**; kernel **5.95** (465 GB/s) | 7.23 (unchanged; no c4 re-take) | **51.83 busy_adj** (F8b 51.96); AR **11.22**, noncol 40.50; control **50.47**; kernel **26.24** (270 GB/s) | §5.2; `notes/35` §11; `notes/99` §18; F1 1996 / F8 3003 kernels; **final AR line 5.93 / 7.23 / 11.22** |
| old corrupt-base row `kfusion-gdn` (RETIRED) | 21.433 (valid timing) | — | 55.580 (void; **+1.08 ms** vs fixed base) | build#2 `.so b4fe2226cb37` corrupt-output base |
| history — build#2 out_proj arm boot (c1 valid; c8 void) | 17.952 (c1) | — | 52.314 (void) | build#2 corrupt-output base; superseded by `tp8final` |
| history — build#2 arm expectations (superseded) | ≈17.95–18.0 | — | ≈53.3–53.4 (expected then; superseded by `tp8final` 52.195) | was: 56.66 − 3.27…−3.40; trace-bounded −3.40 → 53.26 |
| history — early ladder (superseded) | 17.93 | — | 52.89 | ladder; gate GREEN 03:31:27; superseded by `tp8final` attach row |
| trace `busy_adj` (profiler on) | 22.83 | 35.56 | 58.73 (c8 = build#2 timing, void) | trace, median steady step (≈3–6 % above unprofiled); c1/c4 coherent |
| **collective bucket, skew-corrected** | **6.07** (26.6 %) | **7.23** (20.3 %) | **11.51** (19.6 %; **build#2 timing — void, re-trace pending**) | 99 nccl nodes = 96 layer AR + **embedding AR (idx 0, 13.3 / 17.6 / 13.5 ms raw)** + **PLE AR (layer 1)** + logits AG (idx 98, 87.8 / 159.5 / 273.6 µs); per-node median **steady idx 31–97 = 46.2 / 56.8 / 97.2 µs, early idx 1–30 = 75.0 / 90.9 / 125.2 µs** (all-node 46.6 / 58.1 / 97.9); = transfer floor + **skew 2.54 / 2.60 / 3.94 ms** |
| — 96-AR chain L1 (transfer-only floor) | 3.53 | 4.63 | 7.57 | `ar-fuse` 23:55, §A.4 |
| HBM at roof for the shipped byte set | 3.60 | 5.28 | 9.22 (MULTIVEC 7.094 GB) | §2 / §3 |
| HIP-graph node floor | 2.5–2.6 | 2.5–2.6 | 2.8 | 1.26–1.41 µs/node; ≈1.2–1.5 k / 1.5–1.8 k nodes; smallest real GEMV node 3.74 µs |
| **residual = unprofiled − trace collective − HBM roof** | **11.81** | **22.02** | **34.85** (c8 = build#2, void; fixed-base ≈35.9) | c1 fixed-base 21.478; ar-fuse's rev-5 table re-based on the shipped byte set |
| …of which node floor | 2.6 | 2.6 | 2.8 | |
| **kernel block** | **9.21 → 5.95** (attach 17.867 → 5.83) | **19.42** | **32.05 → 26.24** (128-prompt); attach ≈28.0 | c1: final trace 17.99 − 5.93 − 3.60 − 2.51 = 5.95 (465 GB/s; attach 474); c8: final trace 50.47 − 11.22 − 9.22 − 3.78 = 26.24 (270 GB/s); 512-prompt attach 52.195 − 11.22 − 9.22 − 3.78 ≈ 28.0 (254 GB/s); control 56.642 → 32.42 (219 GB/s) on same AR/nodes |
| implied effective bandwidth of the kernel block | **300 → 465–474 GB/s** | 209 GB/s | **221 → 270 GB/s (trace); 254 GB/s (attach)** | bytes / kernel block |

> **c8 status (rev 5.15, final).** The batch-8 corruption is **fixed on the reverted build**
> (`.so ff25938d2c7d`) and the **final bundle `tp8final` is measured and coherent**: c8
> **52.195 ms** (agg 153.27), c1 17.867, prefill 2004.7 t/s; fixed-base control `iso-revert`
> c8 **56.642** (boot 56.66), c1 21.484, agg 141.24; corrupt-base 55.580 retired (**+1.08 ms**).
> **A coherent final-binary trace now exists (`tp8prof`; §5.2, `notes/35` §11): c1 19.05
> busy_adj / c8 51.83; 128-prompt budgets c1 17.99 = 5.93 + 3.60 + 2.51 + 5.95 and c8
> 50.47 = 11.22 + 9.22 + 3.78 + 26.24 (270 GB/s); family map hc 11.48, gemm_dense 9.24,
> norm_elem 5.75, moe 5.28, gdn 4.23, attention 2.67.** The 01:11 build#2 trace below is
> **historical** (c8 timing-only); the row above ("coherent final-binary trace") supersedes
> it for the c8 family map/budget. **The 128-prompt trace c8 (50.47) is 1.7 ms below the
> 512-prompt attach row (52.195) because of routing-dependent MoE — quote attach 52.195 /
> 52.97 as the headline and the map as 128-prompt.** The c8 *byte* rows (9.22 ms roof, 1105
> HBM-only) and the 96-chain floor are arithmetic and unaffected; the c8 ceilings (427 / 386 /
> ~350–360 on the build#2 AR 11.51; **433 / 391 / ~355–363 re-based on the final AR 11.22**)
> are arithmetic on the byte set + trace collective and stand.

*No byte-set ambiguity at c8:* ar-fuse's revised table charges the **pre-MULTIVEC 12.545 GB set
(16.31 ms)** and gets 27.76 ms residual; the shipped config reads 7.094 GB (9.22 ms), so the
residual is 34.85 ms — the extra 7.1 ms is exactly the dense kernel inefficiency the trace shows
in `gemm_dense` (12.44 ms vs 5.07 ms L1 read-once).

### 5.1 The trace family map — build#2 trace, historical (c8 timing-only; coherent final-binary map in §5.2)

**c8 column caveat (rev 5.14): the 01:11 trace ran on `.so b4fe2226cb37` = build#2 (corrupt-output
base), so every c8 number below is a build#2 timing; the measured fixed-base control is **56.642
ms** (`iso-revert`) and the final bundle is **52.195 ms** (both coherent). The +1.08 ms control
shift vs the corrupt 55.58 lands in the c8 kernel block (32.05 → ≈33.13); the bundle's −4.45 ms
takes it to ≈28.7. A fixed-base re-trace is optional; **the delta vs the fixed control is the
robust number**. The c1 and c4 columns are coherent and valid.**

| family | c1 ms (%) | c4 ms (%) | c8 ms (%) | calls c1→c8 | read |
|---|---:|---:|---:|---:|---|
| collective | 6.07 (26.6) | 7.23 (20.3) | 11.51 (19.6) | 99 | 97 ARs (96 + PLE) + logits AG; §5 row above |
| gemm_dense | 6.09 (26.7) | 8.28 (23.3) | 12.44 (21.2) | 352→352 | GDN in-proj grouped (0.62→1.83), QSA/lm_head/shexp Q8 GEMVs, **+ 36-call fp16 rocBLAS `Cijk…HHS` at 105–110 µs = 3.78 / 3.77 / 3.97 ms (fixed across batch; attribution pending)**; c8 also 12-call `triton_matmul` 1.35 ms |
| hc | 3.18 (13.9) | 5.76 (16.2) | 11.50 (19.6) | 292→580 | HC mixes: **1.9×** its c1 byte roof (1.694 ms), **3.4×** at c8 (3.39 ms fp16 2-pass); 11.50 ms = the HC L1 11.837 ms ✓ |
| norm_elem | 3.42 (15.0) | 4.09 (11.5) | 5.32 (9.1) | 811→1171 | RMSNorm/residual/quantize elementwise; **4.2–4.5 µs/call = latency floor** |
| moe_expert | 1.27 (5.6) | 3.48 (9.8) | 7.95 (13.5) | 144 | routed experts: **2.6×** c1 roof (0.489 ms), **2.0×** c8 roof (3.91 ms for 80 routes); c8 `moe_q8_0` (48+48 calls) + weighted sum |
| gdn | 0.69 (3.0) | 3.99 (11.2) | 4.26 (7.3) | 72 | GDN core (conv/scan/recurrence) |
| attention | 0.93 (4.1) | 1.70 (4.8) | 2.75 (4.7) | 98 | QSA sparse attend + indexer |
| other | 0.84 (3.7) | 0.79 (2.2) | 0.83 (1.4) | 66 | incl. `topkRank` 0.759 ms (48 calls) |
| fill | 0.24 (1.0) | 0.23 (0.7) | 0.62 (1.1) | 57→152 | confirms fills negligible on decode |
| moe_route | — | — | 0.38 (0.7) | 48 | routing at c8 |
| ple | 0.03 | 0.04 | 0.04 | 5 | |
| **busy_adj total** | **22.83** | **35.56** | **58.73** | 1996→2787 kernels | trace ≈3–6 % above unprofiled step |

What the family map changes vs the eager wedge trace (§2):
* **HC is 1.9× its byte roof, not 7–9×** (3.18 vs 1.694 ms at c1); routed experts **2.6×** (1.27
  vs 0.489). The scary eager ratios were launch overhead.
* **The largest non-collective kernel at c1/c4 is a 36-call fp16 rocBLAS GEMM**
  (`Cijk_Alik_Bljk_HHS_BH_MT64x64x16…`, 105 µs/call: **3.78 / 3.77 / 3.97 ms @c1/c4/c8** —
  batch-independent) and at c8 a 12-call `triton_matmul` (1.35 ms). **Attributed by `gdn-outproj`
  (`notes/47`, draft): it is the GDN `out_proj`** — the adapter dequantises the Q8_0 `ssm_out`
  to fp16 for the value-head permutation, and the row-GEMV hook (`gguf.py:1155`) only accepts the
  TP2/unsharded shapes `(2560,3072)/(2048,4096)`, so at TP8 (`(2560,768)`) the layer stays on
  `x @ w.T` at **37 GB/s**. **L1 measured** (`gdn-outproj`, 36-call chain, real weights, graph
  replay): rocBLAS **3.571 / 3.572 / 3.571 / 3.573 ms/step** at M=1/2/4/8 (99.2 µs/call) →
  `_hc_gemv` 1-warp **0.325 / 0.343 / 0.418 / 0.565 ms/step**; the default 4-warp ladder is
  worse at M=8 (1.566 ms, 2.8× slower wide kernel) → shape-keyed 1-warp override for
  `(2560,768)`. Q8 block-permuted MMVQ is **rejected** (wins only M=1 by 0.3 µs/call, loses M=8
  29.2 vs 15.7 µs/call, 26× worse relL2). Numerics: `_hc_gemv` ≡ rocBLAS (relL2 7e-6…1.6e-5,
  cos 1.00000000). **e2e measured** (`GDN_OUTPROJ_GEMV=1` arm, 1 boot, HEAD `08cccc14e9`, `env_sha
  935ef39f`, dirty 0; `gdn-outproj` row): **c1 17.952 ms (−3.48, −16.2 %), c8 52.314 ms (−3.27,
  −5.9 %), agg 152.92 t/s (+9.0, +6.2 %)**; attach replicate 17.954 / 52.292; prefill 1664.6 and
  TTFT 493.5 unchanged; **L1→e2e mask 1.01 @c1 / 0.96 @c8** — c1 lands on the 17.98 model, c8 is
  0.14 ms short of the 52.18 model because the isolated 36-chain under-prices in-engine out_proj
  at 0.90× (L1 3.573 vs trace 3.971; trace-bounded model −3.40 vs measured −3.27). Numerics:
  prompt PPL 1.2318803027669676 and forced NLL 0.16043566408468535 **bit-identical to reference**
  (0.00 % rel); hc-vs-rocblas relL2 7.4e-6…1.6e-5, cos 1.00000000, max_abs ≤4.9e-4. **c1 kernel
  block 9.17 → 5.69 ms (486 GB/s), c8 32.05 → 28.78 ms (246 GB/s).** Adopt recommended
  (`notes/47`); flag default-OFF, engine commit `6cf14c8377`. It was the top lever-② item and
  ~16 % of the c1 step.
* `norm_elem` (3.42 ms over 811 calls at 4.2 µs) is the clearest *count* target left: 811
  latency-floor nodes, no weight traffic. **T4 calibration (rev 5.26; `notes/50` T4):** the
  "811 × 4.2 µs" arithmetic is a **~2× overstatement** — the in-graph glue-launch marginal is
  **1.96 µs** (dense mixed graph; 1.81 back-to-back), not the 4.03–4.09 µs trace duration → real
  c1 glue stream ≈**1.6 ms** (811 calls), epilogue-able c1 share ≈**0.9 ms**; best fused chain
  (cat2+Q8_1) 2.17 vs 5.39 µs/chain → **−0.405 ms c8 / 0 c1**; best c1 epilogue ≈ −0.16 ms →
  **glue epilogues not funded**. The >1 ms c8 glue item is the **4-row HC-chunk rejoin
  `torch.cat`** (328.9 calls, 1.558 ms raw) → **HC 8-row template path** (`notes/42` §9).
* The c8 step is **not** dominated by an unknown MoE block: MoE is 7.95 ms, HC 11.50, gemm_dense
  12.44, norm_elem 5.32, gdn 4.26, attention 2.75, collective 11.51.

**The one-line diagnosis (trace): at c1 the step is 28 % collectives + 17 % HBM + 12 % nodes +
43 % kernel execution (gemm_dense 27 %, norm_elem 15 %, hc 14 %, moe 6 % …); at c8 it is 21 %
collectives + 17 % HBM + 5 % nodes + 58 % kernel execution (gemm_dense 21 %, hc 20 %, moe 14 %,
norm_elem 9 %, gdn 7 %).**

### 5.2 Coherent final-binary trace and the final budget (rev 5.15; `tp8prof`, 128-token prompt)

Boot `tp8prof` 04:18:07–04:20:27 (`.so ff25938d2c7d`, engine `95bee55420`, csrc/build
`d8c175c0f0`, final adopted ENV + `[1..8]` grid + CUDA-only profiler; KV 592,596; capture
2/2+8/8; teardown 04:23:36 clean). Artifacts `logs/tp8final/trace/` (24 trace gz,
`summary_F1F8.md`, `breakdown_*`/`adjust_*`/`diff_F1F8.*`); full tables `notes/35` §11,
`notes/99` §18. **128-token identical prompts**, 16 output for traces / 32 for controls.

**Unprofiled controls (same boot):** c1 **17.858 / 18.115** (mean **17.986**); c8 **50.441 /
50.494** (mean **50.468**, agg 158.5). Matrix cells: attach `tp8final` c1 17.867 / c8 52.195;
ladder 17.89 / 52.97; churn b8 50.70.
**Final AR line: c1 5.93 / c4 7.23 / c8 11.22 ms** — only c1 and c8 were re-traced on the
coherent final binary; **c4 7.23 is unchanged** (the build#2 corruption touched rows 5–8 only;
the 4-row trace was coherent; no c4 re-take). 99 nodes unchanged (96 layer AR + embedding AR
idx 0 + PLE AR + logits AG); steady-node medians 46.2 / 56.8 / 97.2 µs unchanged; **skew 2.40
(c1) / 2.60 (c4) / 3.65 (c8) ms** (build#2: 2.54 / 2.60 / 3.94); transfer floor 3.53 / 4.63 /
7.57 and transport-only savings 2.2 / 5.3 ms unchanged. **AR share: 31.1 % of busy_adj at c1
(≈33 % of the step) / 21.6 % at c8 (≈22 %) → AR is the largest single family at c1** (5.93 vs
norm_elem 3.39, hc 3.17, gemm_dense 2.71) **and second at c8** (hc 11.48 > AR 11.22 >
gemm_dense 9.24).
**Kernels/step:** F1 **1996** (same as build#2); F8 **3003** (+216 — GDN in-proj ungrouped at
M>1). **busy_adj:** c1 **19.05** (AR 5.93, noncol 13.20; +1.06 over control); c8 **51.83**
(F8b 51.96; AR 11.22, noncol 40.50; +1.36).

| family | c1 ms | c1 share | c8 ms | c8 share | Δ c8−c1 |
|---|---:|---:|---:|---:|---:|
| collective | 5.93 | 31.1 % | 11.22 | 21.6 % | +5.29 |
| hc | 3.17 | 16.6 % | 11.48 | 22.1 % | +8.31 |
| gemm_dense | 2.71 | 14.2 % | 9.24 | 17.8 % | +6.54 |
| norm_elem | 3.39 | 17.8 % | 5.75 | 11.1 % | +2.36 |
| moe_expert | 1.26 | 6.6 % | 5.28 | 10.2 % | +4.01 |
| gdn | 0.68 | 3.6 % | 4.23 | 8.2 % | +3.54 |
| attention | 0.88 | 4.6 % | 2.67 | 5.2 % | +1.79 |
| other / fill / moe_route / ple | 0.83 / 0.23 / 0 / 0.03 | 4.3/1.2/0/0.2 % | 0.77 / 0.62 / 0.38 / 0.04 | 1.5/1.2/0.7/0.1 % | −0.05/+0.39/+0.38/+0.01 |

**Budget (128-prompt; byte set unchanged: c1 2.766 GB → 3.60 ms, c8 7.094 GB → 9.22 ms):**

| term | c1 | c8 |
|---|---:|---:|
| unprofiled step (ms) | **17.99** | **50.47** |
| AR, trace skew-corrected (c4 = 7.23, unchanged) | 5.93 | 11.22 |
| HBM floor, byte set @ 769 GB/s | 3.60 | 9.22 |
| node floor, 1.26 µs × kernels | 2.51 | 3.78 |
| **kernel block = step − AR − HBM − nodes** | **5.95** (465 GB/s) | **26.24** (270 GB/s) |
| trace noncol (busy_adj − AR) | 13.20 | 40.50 |
| trace noncol − HBM − nodes | 7.09 | 27.49 |
| trace busy_adj − control | +1.06 | +1.36 |

Build#2 map (c8 timing void): c8 kernel block **32.05 ms / 221 GB/s → 26.24 ms / 270 GB/s
(−5.81)**; c1 **9.17 → 5.95**. vs `iso-revert` control 21.478 / 56.66: **c1 −3.49, c8 −6.19**.

**What the adopted levers did (trace vs build#2 map):**
* **c1: gemm_dense 6.09 → 2.71 (−3.38).** The 36 `Cijk…HHS` GDN `out_proj` calls (3.78 ms) are
  gone; `_hc_gemv_kernel` grew 98 → 134 calls / 0.50 → 0.80 ms = HC lowrank 0.50 + GDN
  out_proj 36 calls ≈ **0.30 ms** (8.4 µs/call). Everything else within ±0.05 ms; AR
  6.07 → 5.93. Trace busy 22.83 → 19.05.
* **c8: gemm_dense 12.44 → 9.24 (−3.20).** out_proj 3.97 → ≈0.78 (inside `_hc_gemv_wide`
  98→134 calls, 1.91→2.69 = HC 1.91 + 36 out_proj ≈0.78 at 21.7 µs/call); QSA indexer
  `triton_matmul` 12×112.3 µs → `_small_m_gemv` 12×~13 µs (**−1.19**); `grouped_multivec`
  48×1.83 gone and `multivec` 110→254 calls / 3.19→5.27 (**+2.08**) as GDN in-proj is
  ungrouped at M>1; `grouped_same_type` 48→12 calls (0.83); norm_elem 5.32→5.75 (**+0.43**;
  quantize 158→266 calls). Kernels 2787→3003.
* **c8 MoE 7.95 → 5.28 — routing-dependent, not a lever.** Same kernel set; per-call
  108.9→74.4 / 48.7→26.8 µs. With coherent identical 128-token prompts all 8 streams decode
  the same tokens and coalesce onto one expert set; the old B8 trace's rows 5–8 were corrupt
  (dispersed routing). **The matrix 512-prompt c8 cells (52.20–52.97) sit 1.7–2.5 ms above the
  128-prompt T8 (50.47)** — that spread is routing/prompt-dependent MoE (+ possible minor
  context term); a heterogeneous real 8-stream batch should approach the old 7–8 ms MoE.
* hc 11.50→11.48, gdn 4.26→4.23, attention 2.75→2.67, fill 0.62→0.62 unchanged (HC prefill
  layout is M-gated ≥2048 rows → no decode effect); AR 11.51→11.22.

**Round-3 note (rev 5.19):** the trace above was taken on `tp8final`'s env (repack off). Repack
is dense prefill only — `tp8repack` decode is 17.956 / 52.382 (+0.09 / +0.19 ms = noise vs
`tp8final` 17.867 / 52.195), so this decode map and its budget remain the basis for the
canonical row too; c8 side unchanged (AR 11.22, kernel 26.24, ceilings 433/391/~355–363).

**Caveat (do not mix cells):** *for 37, the headline stays attach 17.867 / 52.195; the family
map and arithmetic above are 128-prompt* (c1 matches 17.86–18.11 ≈ 17.89; c8 −1.7 ms routing).
On the attach row with the final-trace AR/nodes, the c8 kernel block is 52.195 − 11.22 − 9.22
− 3.78 ≈ **28.0 ms / 254 GB/s** (fixed control 56.642 → 32.42 ms / 219 GB/s). **Ceilings
re-based on the final AR 11.22:** ideal byte set 8/(7.24+11.22) = **433** (427 with 11.51);
shipped dense set 8/(9.22+11.22) = **391** (386); dense at measured floor ≈ **355–363**
(~350–360). The tables keep the build#2 11.51 figures as conservative; the difference is
+1.5 % and changes no conclusion. **c1 on the final AR line: 1/(3.60 + 5.93) = 105 tok/s** (the
tables' 103 uses 6.07; re-based +1.9 %).

---

## 6. What the ledger *rules out*

| candidate | arithmetic from the ledger | verdict |
|---|---|---|
| long-context indexer / QSA | depth term = 0.52 ms HBM at 128 k vs a 24.0 ms measured step | **not a lever** (~2 % of step at 128 k; the +1.94 ms measured growth is 1.4 ms of top-k compute, still ≤9 %) |
| HBM bandwidth in general | roof is 3.60 ms of a 21.43 ms step | **not a lever at batch 1**; *is* a lever at batch ≥5 because re-streaming makes bytes 2.25× |
| expert offload / PCIe streaming | zero offload, all expert bytes in HBM; 376 MB/token | **closed** |
| PLE host table | one PLE layer (`model.layers.1.ple`); 33 MB weights + a few host rows | **closed** |
| bf16 / dtype | fp16 already; bf16 is 1.96× slower | **closed** |
| MoE kernel efficiency at M=1 | 376 MB at 531–545 GB/s = 0.69–0.71 ms; measured segment ≈10 ms at c4 includes 40 routes + AR + launch | **secondary** — worth ≤0.2 ms at c1 |
| single-stream GEMV efficiency | the whole dense Q8 set is 743 MB → 0.97–1.6 ms at 468–660 GB/s | **secondary** (≤0.6 ms) |

---

## 7. Ranked open levers, with arithmetic

Ranking metric: **expected end-to-end gain on the shipped config**, then effort/risk.
"Pure" numbers are graph-mode step time. **Rev 4** folds `hc-opt`'s final result (`notes/42`),
`kernel-fusion`'s adopted GDN grouped MMVQ (`notes/46`, `kfusion-gdn` row), `ar-fuse`'s
collective map (`notes/45`), and `moerepack`'s measured prefill ledger (`notes/33` §8.4b): the
entire **batch-5–8 weight-sharing family is closed**, and the only multi-ms decode headroom left
is **per-kernel execution efficiency** in the residual block — not launch count, not weight bytes.

### ① HC / batch-5–8 weight-sharing family — **CLOSED: measured, below the gate, default-OFF**
The family's last candidate was the HC Q8 chain. `hc-opt`'s final L1 (`notes/42` §0/§10.5):
* Q8 **down** projection halves exactly: **27.9 → 14.1 µs (1.98×)**.
* Q8 **up-gate** is **geometry-bound**, not ALU-bound: fp16 25.2 µs, v1 scalar 33.1, v2 dp4a
  35.7 µs (2560 CTAs × 1 output column). The chain is therefore only **−0.10 ms at M=4** (fails
  the 1.5 ms c1 gate) and **−1.91 ms at a padded width of 8** (just at the c8 gate) → **default-
  OFF, not banked**. Quality is not the obstacle (activation-quant error 3.3–3.5e-4); a fix path
  needs one more build (split down/up + 8-row template, `notes/42` §10.5).
* Q8 HC is **0.692 GB/step at c8** (Q8_0 = 1.0625 B/param incl. pad) vs **2.606 GB** fp16 2-pass —
  the ledger's 1.303→0.652 "halves" was 6 % optimistic; the real reduction is **4.66×**.
* The 8-row template only pays **with Q8** (fp16 ROWS8 is 1.34× slower by register spill), worth
  −0.6…−1.3 ms @c8 on its own (launch-only).
* Independently useful for a future build: the 1.98× down projection and the 8-row template for
  b ≥ 5. **HC prefill stays fp16** (335.9 ms at 60 % of the fp16 roof; Q8 MMQ reroute 595 ms,
  1.77× slower → decode-only).
* The rest of the family is already closed: **dense** → banked by `Q8_MULTIVEC=1` (9.38 → 5.07 ms
  at c8; best wide 4.78 / fork 4.60; ≤0.5 ms e2e left, `notes/43` §9.4); the **wide-token MoE
  tile** → measured negative 1.11–1.43× slower, bitwise identical, no e2e boot (`notes/33` §4).
* **No lever ① remains to budget.** The HC fp16 2-pass at c8 (2.606 GB, 582 launches, 11.84 ms
  = 29 % of its roof) is a known *cost*, not an open lever: its Q8 fix measured below gate.

### ② Per-kernel execution efficiency in the kernel block — **the only multi-ms decode headroom left**
The trace (rev 5) puts the kernel block at **9.21 ms @c1 (fixed-base) / 19.4 @c4 / ≈33.1 @c8
(fixed-base est.; build#2 trace 32.1)** (after trace
collectives, HBM roof and node floor). What the 00:00 phase settled and what the trace adds:
* **Launch count / grouping is largely exhausted** (`notes/46` §0.5): the current tree has
  **≈1.2–1.5 k launches at c1 / 1.5–1.8 k at c8**; the smallest real GEMV node is **3.74 µs**;
  grouping pays only where it raises waves or removes latency-floor nodes. The four
  same-activation GDN in-projections are the **only** dense group left; grouping them + the
  6-row `b`/`a` guard measured **−0.51 / −1.93 ms** L1 and **−0.54 / −1.29 ms e2e** — **adopted**
  (`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`, `kfusion-gdn`). MoE 144→96 dropped (0.06–0.18 ms);
  expert de-dup dropped (0.41 ms).
* **Where the kernel block actually is (trace, c1 → c8; §5.1):**
  * **gemm_dense 6.09 → 12.44 ms** — includes the **36-call fp16 rocBLAS `Cijk…HHS` at
    3.78 → 3.97 ms, fixed across batch** (≈18 % of c1) and at c8 a 12-call `triton_matmul`
    (1.35 ms). **Attributed (`notes/47`, draft): the 36-call GEMM is the GDN `out_proj`**,
    stuck on `x @ w.T` (37 GB/s) by the stale TP2-shaped allowlist in `gguf.py:1155`; the
    adapter dequantises `ssm_out` to fp16 for the value-head permutation. Fix = fp16 row-GEMV
    behind `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV`: **L1 measured** rocBLAS 3.571 → `_hc_gemv` 1-warp
    0.325 ms @c1 (M=1) and 3.573 → 0.565 ms @c8 (M=8); default 4-warp ladder is 1.566 ms at M=8
    (2.8× slower wide kernel) → **shape-keyed 1-warp override**; Q8 block-permuted MMVQ is
    rejected (M=8 29.2 vs 15.7 µs/call, 26× worse relL2). **e2e measured — c1 VALID, c8 VOID:**
    arm boot (two-flag base + `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`, `[1..8]` grid, HEAD
    `08cccc14e9`, `env_sha 935ef39f`, dirty 0): **c1 17.952 ms (−3.48, −16.2 %; attach 17.954) —
    coherent c1 output, banked** (on the fixed build c1 expected ≈17.95–18.0; control 21.478).
    **c8 on the fixed build is now measured in the final bundle (52.195, −4.45); the arm-only
    expectation (≈53.3–53.4; trace-bounded −3.40 → 53.26) was superseded by the bundle.** The old arm c8
    52.314 / agg 152.92 (+ its 0.19 ms margin) and the corrupt-base 55.580 are retired (build#2
    corrupt-output base; +1.08 ms fixed-base shift). Prefill 1664.6, TTFT 493.5 unchanged;
    numerics bit-identical to reference (PPL 1.2318803027669676, forced NLL 0.16043566408468535);
    L1 warps=1 hc-vs-rocBLAS relL2 5.9e-7 @M=1 / 8.0e-6 @M=8, cos 1.00000000. **c1 kernel block
    9.21 → 5.69 ms (486 GB/s)**; fixed-base c8 kernel block est. ≈33.1 (arm est. ≈29.7–29.9);
    prefill GDN out_proj stays rocBLAS fp16 (40.8 ms = 1.7 % of prefill). **Adopt c1, hold c8
    (`notes/47` `acca6ffce1`/`dc2ee21166`); re-bank c8 on the fixed-build arm row.** **Rev 5.12:
    the out_proj rows-5–8 c8 path is now numerically validated e2e** — the final bundle (fixed
    binary + out_proj rows 1–8 + `SMALL_M=8` + prefill flags) has batch-8 PPL [1.072, 1.251,
    1.214, 1.18, 1.218, 1.133, 1.15, 1.118] ×2, coherence 8/8, prompt PPL 1.2318803027669676,
    b1 1.1195 = the old arm's value (so `_hc_gemv` at rows 5–8 on a correct base is coherent);
    **FINAL measured (`tp8final` attach row, 04:12:17): c1 17.867 ms (−3.62, −16.8 %), c8
    52.195 ms (−4.45, −7.9 %), agg 153.27 t/s (+12.0, +8.5 %)** vs fixed control attach
    21.484 / 56.642 / 141.24; boot-vs-boot −3.61 / −4.47 / +12.1. **Attribution: c8 −4.45 =
    out_proj ≈ −3.4** (trace-bounded 3.971 → 0.565; L1 36×99.3 → 15.7 µs = −3.01 isolated;
    in-engine/L1 0.90) **+ SMALL_M ≈ −1.05** (matches corrupt-base qsa-maxm−kfusion-gdn −1.01);
    c1 −3.62 = out_proj −3.48 + residual −0.14 (fixed control 21.484 vs old `kfusion-gdn`
    21.433 = +0.05). **Banked; adopt rows 1–8 + bundle (`notes/47` `9af9aa1094`)**; batch-8
    numerics GREEN (b8 PPL [1.072…1.251] ×2, coherence 8/8, prompt PPL 1.2318803027669676);
    c1 kernel block 9.21 → 5.59–5.60 ms (≈494 GB/s), c8 33.13 → ≈28.7 ms (≈248 GB/s); churn
    b1..b8 17.9/24.3/27.5/31.0/41.2/43.6/49.5/50.7. This was the first >1.5 ms single-stream
    candidate left — now banked. **Coherent `tp8prof` trace decomposition (rev 5.15;
    128-prompt; §5.2):** c1 −3.49 vs control = **out_proj −3.48** (Cijk 3.78 → 0.30);
    c8 −6.19 = kernel block **−5.81** (**out_proj −3.19** (3.97 → ≈0.78 in `_hc_gemv_wide`
    98→134 calls), **indexer −1.19** (`triton_matmul` 12×112.3 µs → `_small_m_gemv` 12×~13 µs),
    **GDN ungroup +2.08** (`grouped_multivec` 48×1.83 gone; `multivec` 110→254 calls),
    **norm_elem +0.43** (quantize 158→266), **MoE routing −2.67** (7.95 → 5.28),
    **median-basis residual −1.27**) + AR −0.29 + nodes +0.98 **− fixed-base shift 1.08**
    (56.66 vs 55.58) → −5.81−0.29+0.98−1.08 = −6.20 ≈ −6.19 ✓ (55.58−5.81−0.29+0.98 = 50.46;
    56.66−6.19 = 50.47). **The c8 MoE 5.28 is homogeneous-128-prompt; the 512-prompt
    matrix c8 52.20–52.97 carries +1.7–2.5 ms in MoE.**
  * **hc 3.18 → 11.50 ms** — 1.9× its c1 byte roof (1.694 ms), 3.4× at c8 (fp16 2-pass); the Q8
    fix measured below gate (lever ①), so this is geometry (down 176–385 GB/s; up-gate
    2560 CTAs × 1 output column).
  * **norm_elem 3.42 → 5.32 ms** — 811 → 1171 calls at 4.2–4.5 µs = **latency-floor nodes**; the
    clearest count/fusion target with no weight traffic.
  * **moe_expert 1.27 → 7.95 ms** — 2.6× / 2.0× its byte roof; at c8 `moe_q8_0` (48+48 calls) +
    weighted sum. `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` (route ≥5 rows to the per-route path) is
    **not overridden** in the canonical env — cheap test, re-price on the current tree.
  * **gdn 0.69 → 4.26 ms** (core), **attention 0.93 → 2.75 ms**, **other 0.84** (top-k 0.76),
    **moe_route 0.38** @c8. QSA native fused path: retracted as a c8 fallback (`notes/46` §0.7);
    needs its own phase.
* Arithmetic: halving gemm_dense + norm_elem at c1 = **−4.8 ms → 16.6 ms (60 tok/s)**; a 25 %
  improvement across the whole block = **−2.3 ms → 19.1 ms (52 tok/s)**. **No single known fusion
  is worth >1.5 ms @c1 any more**; the `Cijk` attribution is the one item that could still be
  large.

### ③ Collectives — **6.07 ms @c1 (28 %), 7.23 @c4 (21 %), 11.51 @c8 (21 %); transfer floor 3.53/4.63/7.57; no lever landed; push-8 not viable as-is**
`profile-decode`'s FULL-graph trace (rev 5, §5): **99 nccl nodes/step = 98 ARs + 1 AG** — **96
layer ARs** (2 per layer) + **1 embedding AR at idx 0** (`VocabParallelEmbedding.forward`,
`vocab_parallel_embedding.py:596`; first collective of the step, **13.3 / 17.6 / 13.5 ms** raw —
the launch skew) + **1 PLE AR at `model.layers.1.ple`** (`common/ngram_embedding.py:182`; 5 KB
@c1 / 40 KB @c8) + **1 logits all-gather** (idx 98, grid `[2,1,1]`; 87.8 / 159.5 / 273.6 µs;
62 KB/rank in, 496 KB out @c1, `logits_processor.py:134`). Per-index medians: **steady idx
31–97 = 46.2 / 56.8 / 97.2 µs; early idx 1–30 = 75.0 / 90.9 / 125.2 µs** (c1 only ~+29 µs; c4/c8
heavier tails, multi-ms residual skew on nodes 1–2 in some steps); all-node median
46.6 / 58.1 / 97.9 µs. Skew-corrected bucket **6.07 / 7.23 / 11.51 ms** (26.6 / 20.3 / 19.6 % of
`busy_adj`). The 23:55 96-AR chain L1 (3.53 / 4.63 / 7.57 ms) is the **pure-transfer floor**:
the real step adds ~10–19 µs/call of peer-arrival / compute skew plus the early-node inflation
and the idx-0 skew. "The original 6.5 ms was close at c1 and understated c8."
* 96→48 concat: **dead** — attn AR → HC `combine_and_mix` → MoE AR is strictly serial, so the
  payloads are not independent; concatenating would feed the MoE an unreduced attention output
  (different math). Its hypothetical price at the real per-node cost: 48 × 46.6 ≈ **2.2 ms @c1**
  / 48 × 97.9 ≈ **4.7 ms @c8** — still not implementable. `NCCL_ALGO=Tree` closed (83.5 vs
  83.8 µs @5 KB; worse ≥10 KB); `Simple` 137 µs @5 KB.
* **Transport vs skew**: the bucket = transfer floor (3.53 / 4.63 / 7.57) + **skew
  2.54 / 2.60 / 3.94 ms** (peer-arrival / replay alignment, incl. the idx-0 launch skew). A
  faster collective removes only the transfer part — **transport-only ~2.2 ms @c1 / ~5.3 ms
  @c8**; **optimistically, if a one-shot push also shortens early-node flag propagation:
  ~3.1 ms @c1 / ~6.5–7.7 ms @c8** (peer compute/launch skew remains). The skew itself is a
  separate **stream-ordering / replay-alignment** lever (not transport; the prefill tail is the
  same story, per the lead's P4). Chasing transport alone is therefore worth at most ~2.2 ms
  @c1 / ~5.3 ms @c8.
* **Push-8 custom AR — built, default-OFF, commit `87b5262313`, e2e NOT viable as-is; no A/B
  row.** The warm retry (02:16–02:21, prewarm `Cached` 196–197 GB) engaged the custom path at
  init but never loaded: first weight-load phase **178–185 s vs 30–31 s** in three flag-OFF
  warm boots (`kfusion-gdn`, `pdprof`, `hc-mmq`; full load 54–78 s), 0/8 `Model loading took` at
  the 5-min cut. "Cold cache, not the flag" is **retracted — the flag itself slows the host load
  ~6× even warm; mechanism open**. L1 timing invalid (5 KB eager RCCL 95.9 µs → 851 ms after
  `import vllm`; in-graph one-rank spin); operator correctness order-exact / 8-rank-identical /
  ≤1 ULP. **AR stays default-OFF and the trace line (6.07 / 11.51 ms; floor 3.53 / 7.57) is the
  budget**; the transport/optimistic savings below remain potential only. `notes/45` final
  `d01ec75b65`.

### ④ Prefill — the P4-measured ledger; the levers it ranked
**Round-3 canonical `tp8repack`** (FINAL_ENV + `VLLM_GFX906_Q8_REPACK_MMQ=1`; dense two-plane
repack, bit-exact permutation, decode keeps the canonical layout): **prefill_4096 2090.69 t/s /
1959.16 ms** (attach), **S2 4096/256 1957.0 ms / 2093 t/s**, TTFT@512 447.91 ms — vs `tp8final`
2004.68 / 2043.22 / 2039.0 / 462.02 → **+4.3 % / −84.1 ms attach, S2 −81 ms, TTFT@512 −14.1
ms**; vs fixed control 1668.27 / 2455.25 → **+25.3 % / −496 ms**. llama.cpp 2190 t/s ⇒
**0.955×** (2093 vs 2190; was 0.92×); gap to the 1902 ms yardstick **~55 ms** (S2) / ~57 ms
(attach). (The **P4 trace** was taken on the pre-bundle env — one 4096-token prefill, rank 0;
unprofiled TTFT control **2452.8 ms**; 3519 kernels on one stream; skew-corrected honest device
time **2444 ms** — and remains the attribution vehicle for the prefill budget, `notes/33` §9,
`notes/35` §9.)

| family | honest ms | share | read |
|---|---:|---:|---|
| **expert MoE** (w1/w2/silu/reduce/align) | **630** | **25.8 %** | 45–48 % of its byte roof; the wide-token tile is a measured negative; L1 601 ms |
| **rocBLAS fp16 GEMMs** | **610** | **25.0 %** | **HC down+inject 354.7 + up 145.1 = 499.8 (20.4 %)**; router 46.3 (11.1 TF); GDN out_proj 40.8; shared-expert fp16 23.1 |
| **QSA attention** | **313** | **12.8 %** | sparse splitk **295.8 (12.1 %)** + mqa rows 12.4 + indexer/prepare ~4.5; **0.78 TF useful / 1.08 TF padded = 3–4 % of the 26.4 TF fp16 roof**, issue efficiency ~17 %, spill/latency-bound (256 VGPR, 968 B spill, 32 KB LDS) |
| **Q8 dense MMQ** | **313** | **12.8 %** | ~12.6 TF = 73–84 % of the measured 15–17 TF MMQ → near its own roof |
| **all-reduce** | **222** | **9.1 %** | 99 collectives × 21 MB; the raw 560.6 ms is peer-arrival skew (2.24 ms-median replacement reproduces the unprofiled TTFT to 0.4 %) |
| **GDN chunked** | **213** | **8.7 %** | `chunk_gated_delta_rule_fwd_kernel_h` 36×4.14 = 149.0 + recompute 28.2 + fwd_o 17.5; **~0.4 TF/GPU ≈ 1 % of peak — second-worst efficiency** |
| HC elementwise | 94 | 3.8 % | combine_norm ~480 GB/s (62 % roof) |
| fill / elementwise / conv / PLE / norms | ~49 | 2.0 % | fills **19 ms = 0.8 %** (retracts the 2.9 % estimate) |
| **total** | **2444** | 100 % | |

Corrections this table carries:
* **QSA sparse attention is 12.1 % of prefill at 3–4 % of the fp16 roof → ~3–4× headroom**, not
  the ~30× the old `notes/33` §9.3 FLOP figure implied (it dropped the PV dot and used the
  8-rank upper bound; correct = 19.34 GFLOP/rank/layer useful, 25.8 all-pairs, 232/310
  GFLOP/rank/prefill; full L1/disassembly in `notes/49_prefill_attn.md`, final `182dde67dd`).
* **HC fp16 GEMMs are 20.4 % of prefill**, not the L1-probe 13.7 %: the engine's
  `F.linear(xn, W[336,10240])` runs down+inject at **3.66 ms/mix vs 2.12 ms/mix in the L1 probe**
  (13.3 TF, 50 % of roof) — a call-form/layout gap with a **−147 ms P4/L1 ceiling**; **moerepack's
  A/B measured −124 ms** (`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`, 0.84× of ceiling). `up` is near
  its L1 best (1.51 vs 1.38).
* The MoE family reconciles with the L1 probe (630 vs 601 ms, +5 %); fills 19 vs 15 ms; both
  measured.

**Ranked prefill levers (measured headroom):**
1. **HC down+inject call form** — P4 3.66 → L1 2.12 ms/mix (ceiling −147 ms); **moerepack's A/B
   measured −124 ms** (`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`; 0.84× of the ceiling). No new kernel;
   folded into the combined prefill boot.
2. **QSA sparse-attention kernel** (owner: `prefill-attn`) — **1.99× launch-config ceiling;
   ~1.99× achieved on the kernel (L1). QSA-alone e2e not separately booted; combined-boot prefill
   −427 ms with additive attribution.** Narrow `block_n=16, num_warps=1` **+ `amdgpu-sched-
   strategy=iterative-ilp`** → **11.92 ms/layer, 1.62 TF, 557 GB/s** vs 23.9 ms base (−47.8 %;
   second run 23.43 → 11.93 = 1.96×); real-entry dispatch check: env 0 = 23.905 ms/layer
   bit-identical to base, env 1 = 11.962 ms/layer; **the flag is inert for `base_programs ≤ 512`**
   (prefill ≥513 only). Attribution: HC −124 (A/B) + QSA −141…−149 (L1) + FLA −125 (A/B) =
   −390…−398 vs **measured −427 ms (hc-mmq boot) → 29–37 ms better, no masking**; **on the fixed
   control the same sum predicts −390…−398 vs measured −412.0 ms → 14–22 ms better, no
   masking** (`notes/49` §6.2). QSA's share = **−141…−149 ms = 5.7–6.1 % of the 2457.80 ms
   control (5.8–6.1 % of the 2444 ms honest time)**. The excess is **HC/FLA/QSA
   conservatism/interaction, not MMQ** (the MMQ arm measured no-gain for prefill, `notes/35`
   §10). Remaining headroom was the **multi-row masked kernel** — **measured 1.02×, closed**
   (rev 5.22; `notes/49` §7.1, `182dde67dd`) (`notes/49`
   §7), a closed lead, not launch config.
3. **GDN chunked** — 213 ms at ~0.4 TF; up to **−190 ms (−7.7 %)**.
4. **MoE bandwidth recovery** — 45–48 % of roof → **≤ +14 % (+~350 ms ceiling)**, not attempted;
   the committed wide-token tile is a measured negative (1.11–1.43× slower).
5. **Dense two-plane repack** — **+3.57 % measured (+~88 ms)**, **available but default-OFF**, not
   in the canonical `MATRIX_ENV`/`env_delta`.
6. The prefill all-reduce (222 ms, 9.1 %) is structural (99 × 21 MB); its raw trace 560.6 ms is
   skew, not transport.
**Combined prefill boot — MEASURED (`hc-mmq`; two-flag base + `VLLM_GFX906_QSA_PREFILL_NARROW=1`
+ `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` + FLA chunk_h + `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64`; sha
`77f688818c`, `.so b4fe2226cb37`, `env_sha 0f74af27`, dirty 0; **MMQ arm measured no-gain,
`notes/35` §10**):**

| row | c1 ms | c8 ms | agg t/s | prefill_4096 t/s | TTFT@4096 ms | TTFT@512 ms |
|---|---:|---:|---:|---:|---:|---:|
| control `kfusion-gdn` | 21.433 | 55.580 | 143.94 | 1666.53 | 2457.80 | 492.57 |
| **`hc-mmq` combined** | 23.213 | 55.847 | 143.25 | **2017.10** | **2030.64** | 528.90 |
| Δ | **+1.78** | +0.27 | −0.69 | **+350.6 (+21.0 %)** | **−427.16 ms (−17.38 %)** | +36.3 |

* **QSA confirmed in the combined arm at −427 ms.** Additive: HC −124 (A/B) + QSA −141…−149
  (L1) + FLA −125 (A/B) = −390…−398; measured −427 = **29–37 ms better → no masking**, so QSA's
  −141…−149 ms share is consistent and kept. (The 29–37 ms excess is HC/FLA/QSA
  conservatism/interaction, **not MMQ** — MMQ measured no-gain for prefill, `notes/35` §10.)
* **QSA-alone e2e is not separately measured** (folded into the combined boot by QM/lead):
  quote "L1 −141…−149 ms; combined-boot prefill −427 ms with additive attribution; QSA-alone
  e2e not separately measured". By construction the QSA flag only changes `base_programs > 512`
  (fp16 gs 3/6) — prefill ≥513 tokens only.
* **Decode caveat, not QSA:** c1 **+1.78 ms**, TTFT@512 **+36.3 ms**, c8 +0.27 in the combined
  arm. The QSA flag is inert for `base_programs ≤ 512` (c1/c8 rows ≤ 8; T=512 = exactly 512), so
  these come from the other combined flags — **identified (rev 5.9): the HC-layout flag
  leaking into decode, fixed by hc-opt's M-gate `e0098e0562`; not the `[1..8]` grid** (the clean
  base+grid arm at 17.952, with no HC prefill layout, proves base+grid is clean; `hc-mmq`'s
  23.19 was the leak). The QSA flag is inert at ≤512 tokens. **Rev 5.10: the whole `hc-mmq` row
  (and all c8 cells above) are build#2 timings on a batch-8-corrupt-output base — the c8/agg
  cells are VOID as baselines; the c1 23.213 is a valid *timing* (c1 coherent) attributed to the
  HC-layout leak; the prefill row (2017.1 t/s, 2030.6 ms, −427 ms) is valid.** **The combined
  arm is not adopted; the shipped base stays `kfusion-gdn`** (c1 21.433 coherent; c8 55.580
  void — see rev 5.10).
* **Round-3 measured anchor (S2 4096/256 TTFT 1957.0 ms; 1902 ms = 2190 t/s yardstick ⇒ ~55 ms
  still needed):** measured pp4096 2093 t/s = **0.955×** (was 0.92×). Remaining levers:
  **QSA multi-row — MEASURED 1.02×, CLOSED, not adopted** (`notes/49` §7.1, `182dde67dd`; details
  in the bullet below), **other pinned FLA kernels — MEASURED, not a lever** (`notes/33` §15,
  `eced184dd7`): `chunk_o` best alternative `BK=64,BV=64,w=4,ns=2` = chain 1.664 → 1.575
  ms/layer, kernel 0.486 → 0.39 ms/layer (1.23×), ×36 = **−3.3 ms per 4096-token prefill**
  (+0.16 %, 2004.7 → ~2008 t/s), **bitwise identical** → below e2e row noise → **not adopted, no
  boot spent**; `kkt` (pinned `BK=32,w=2` already best; 5 alternatives +0.09…+0.61 ms/layer),
  `merge64` (w=2 best; w4 +0.27 / w8 +0.39, accumulation shift 3.8e-6) and `solve16` (w1…w8
  identical) are **already optimal — closed**; `chunk_h` reversion confirms **+3.80 ms/layer =
  +125–137 ms** (the −125 ms `chunk_h` win is the only large pinned-FLA item). *(Caveat: first
  baseline in a process 1.91–1.97 ms/layer CV 4–8 % vs steady repeat 1.664/1.721 ms CV 0.1 % —
  use the steady baseline.)* **GDN chunked — not an autotuner-config lever** (rev 5.21; *rev 5.25:
  **pinned-tile overrides recover −12.06 ms L1 → −18.55 ms S2 e2e** — see round-5 bullet; residual
  ~74 ms at 1–3 TF still kernel-redesign*;
  `moerepack` 05:50): after the `chunk_h` fix it is **≈86 ms** = `chunk_h` 16x4 ~22.2 +
  `recompute_w_u` 28.2 + `chunk_fwd_o` 17.5 + `merge64` 5.2 + `kkt` 4.6 + `scalar_sigmoid_mul`
  6.3 + cumsum 0.3 + ~2 misc; **config tuning recovers only −3.3 ms** (`chunk_o` best config
  −0.095 ms/layer, bit-identical, not adopted; `kkt`/`merge64`/`solve16` pinned-optimal;
  `chunk_h` already at BV=16/w=4 ~22 ms at 2.4–2.8 TF = 9–10 % of roof; **`recompute_w_u` is
  not pinned** — it autotunes over 9 configs and picks BV=64/w=4, no pinned-config lever; and
  `chunk_o`'s 36-config space was swept). The remaining **~80 ms sits at 1–3 TF** in
  `recompute_w_u` (28.2 ms, 0.78 ms/layer ≈ 0.69 TF), `chunk_o` (~14 ms after best config
  ≈ 2.9 TF) and `chunk_h` (~22 ms) = **kernel-redesign territory**, not a pinned-config/×36
  arithmetic lever. **So the "~−60 ms" GDN-chunked ceiling is withdrawn as a config claim** (for
  autotuner configs): with pinned-FLA measured away, the only pinned-config-class lever for the
  ~55 ms is **QSA multi-row** (measured 1.02×, closed) — while **pinned-tile overrides** (round 5,
  `tp8gdn`) are a third path: −12.06 ms L1 → −18.55 ms S2 e2e, bitwise identical; the residual
  ~74 ms at 1–3 TF remains kernel-redesign territory (`recompute_w_u` ~20, `chunk_o` ~14,
  `chunk_h` ~22, rest ~17). MoE
  ≤+14 % *(rev 5.24: **in-engine op A/B −28.4 ms; e2e `tp8moe` +0.91 % prefill / −17.4 ms
  TTFT@4096; adopted; parity 0.977× S2 / 0.976× attach; hairline miss waived**)*. The old "2453 − (147+148+190+88) = 1880 → ~2180 t/s" arithmetic and
  the "2039 − (190+88) ≈ 1760 → ~2330 t/s" form are **superseded** by the measured **1957.9 ms
  anchor − ~55 ms** (report §18.3, `049f4ab821`). **B (QSA multi-row)**: **CLOSED NEGATIVE —
  best 1.02×** (see the two bullets below); **no config/tile-class lever remains** (pinned-tile
  overrides now exhausted too — round 5); parity **0.987× (S2) / 0.986× (attach)** measured
  (`tp8gdn`, adopted; `tp8moe` 0.977×/0.976×; `tp8hc` 0.968×; `tp8repack` 0.955×); gap ~30 t/s / 1.4 % attach
  (S2 0.987×; vs older 1902 ms yardstick 1.003×; 1896.2 vs 1870.3 ms); round-4 L1 projections withdrawn; **`tp8gdn` is the canonical row**.
* **Round-3 P1 (131072/1, `tp8repack`)**: **68 119.2 / 68 156.7 ms → mean 68 137.96 ms** (−2 730.6
  ms, **−3.85 %** vs `tp8final` P1 70 887 ms); **prefill 1924.2 / 1923.1 → 1923.63 t/s (+4.03 %**
  vs `tp8final` 1849.0); **pp131072 1923.6 vs llama.cpp 1728 = 1.11×** (was 1.07×); pp512 **1143 =
  1.33×**; S2 **1957.0 / 1958.8 ms (mean 1957.9 → 2092.0 t/s) = 0.955×** vs 2190; attach 2090.69
  t/s / 1959.16 ms.
* **QSA multi-row — MEASURED 1.02×, closed, not adopted** (`notes/49` §7.1, `182dde67dd`): 30+
  shapes at the exact TP8 4096 shape (baseline re-measured each run: narrow 11.92–11.95 ms/layer;
  old 23.2–24.0). **Best `rows=10, BN=32, 4 warps, ilp` = 11.16 ms attention + 0.50 ms mask build
  = 11.67 ms/layer = 1.02×** (need ≤9.54 ms for 1.25×); next 10,32,4 11.53/11.78 (1.01×), 5,64,4
  12.10/12.39 (0.96×), 5,16,4 12.22/12.38 (0.96×), 21,16,4 12.51/12.72 (0.94×); rows 2/4/8
  0.5–0.8×; 8 warps 0.37–0.69×; num_stages 2/3 0.55–0.92×; dense single-row (1,16,1) 13.3 ms
  (0.88×). Mask build 0.23–0.27 ms/layer (3.3 ms/12 layers), `[32,4096]` int32 = 512 KB transient.
  **Mechanism:** dense scan executes 2.2× fewer wave-instr per M-token (130 vs 279) but runs at
  **17 % vs 36 % issue efficiency** → CU-cycles/M-token 46.5 vs 48.8 = identical; the 4-warp
  FMA-dot layout holds q replicated (~128 VGPR/lane → 235–256 VGPR → 1 program/CU) and pays 7
  `s_barrier` + 14 `s_waitcnt lgkmcnt(0)` per tile + a 128-deep serial QK `v_dot2` chain; narrow
  is 1 warp/program, 0 barriers, 4 programs/CU. DIAG=1/2 unchanged (12.07/12.08 vs 12.18) →
  not memory/mask/gather; single-row dense (697 instr/tile vs narrow 1117, 0 barriers) still
  13.3 ms; the 1.33× FLOP overhead (8.39M vs 6.30M pairs) is inherent to dense scanning. Numerics
  fine: BN=16 bit-identical to narrow (max abs 0.00e+00); BN=32 ≤1.22e-4 vs old / 2.44e-4 vs
  narrow / 3.77e-4 fp32-ref. **The +100–190 ms bound does not materialize; not adopted; closed —
  not reachable with Triton's FMA-dot lowering; needs a hand-written HIP/asm flash-attention
  kernel (warp-private LDS, no cross-warp barriers) or a different sparse-pattern-aware algorithm
  (4–8 TF on the dense 25.8 GFLOP = 3.2–6.5 ms/layer = 39–78 ms/12 layers). No engine flag
  added, no e2e boot; QSA prefill lever = adopted narrow tile (11.92 ms/layer, −141…−149 ms);
  report stands at `fb8b75fff2` / `tp8repack` canonical.**
* **Round-4 — HC `combine_norm_fast` (ADOPTED; `tp8hc`)** (`hc-opt`; commit `8ff8970557`;
  Triton-only, no `_C` rebuild; `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`): shipped `_hc_combine_norm`
  grid=(T, HC) → 4 stream programs each re-read `block_output` (4×21 MB = 84 MB vs 21 MB at
  T=4096), 536 GB/s (70 % roof); new `_hc_combine_norm_fast_kernel` grid=(T,) loads once + loops
  streams, same fp32 math/two-axis tree → **out and y bit-exact**, 749 GB/s (97 % roof), **0.627 →
  0.364 ms/call, −24.9 ms per 4096-token prefill** (chain 84.8 → 59.8 ms); rows ≥ 128 only →
  decode keeps the shipped 4×N grid. **E2E `tp8hc`** (FINAL_ENV 15 vars + HC flag, FINAL_FLAGS,
  `.so ff25938d2c7d`, tree `8ff8970557`, KV 536,707, gate GREEN, attach 06:09:55): **c1 17.890 /
  c8 52.476 (152.5 agg) / prefill 2118.711 t/s / TTFT@4096 1933.25 ms / TTFT@512 445.60 / S2
  1927.4 ms (2125 t/s) / P1 67 115.1 ms (1953 t/s)** — vs `tp8repack`: **prefill +1.34 % (+28.0
  t/s), TTFT@4096 −25.9 ms, S2 −30.5 ms (−1.56 %), P1 −1022.9 ms (−1.50 %), c1 −0.07 / c8 +0.09
  (noise)**; batch-8 gate GREEN. **Adopted into FINAL_ENV** (`notes/42` §12, `e621d34947`);
  intermediate canonical row `tp8hc` (then `tp8moe` on top of it).
* **Round-4 — MoE two-phase loader (measured; decision pending)** (`moerepack`; `notes/33` §16;
  `a1b7c9e9da`; bin `66b8fb133cef`): `moe_q8_0` 8 tok × 128 rows / 256 threads; `load_tiles_q8_0`
  single-phase → **loader 50 %/54 % of kernel time** (w1/w2); padded w1 ~3.7 GB/layer → ~489 GB/s
  ≈ 64 % roof (useful 367 GB/s = 48 %), w2 1.40 GB → 349 GB/s = 45 %. **Authoritative in-engine op
  A/B** (`prefill_tile_probe.py --m 4096`, same binary, flag 0 vs 1, 1 GPU): OFF w1 7592.8 / w2
  3983.4 / chain 12462.5 µs → 48L 598.2 ms; ON **w1 7082.7 (−510.1, −6.7 %), w2 3903.0 (−80.4,
  −2.0 %), chain 11870.7 (−591.8, −4.75 %) → 48L 569.8 ms = −28.4 ms/4096-token prefill**; bitwise
  identical. **Probe correction:** the standalone probe's current-kernel copy ran w1 8.57–8.75 ms
  vs the engine's 7.59 ms (two-phase absolute agrees: probe 6.90–7.05 ≈ engine 7.08; w2 opposite
  sign: probe 3.69 vs engine 3.98) → the probe's "w1 −19.4 % / w2 −4.5 % / pair −15 %" was
  **inflated by a slow baseline**; **the −76 ms / −60…−80 band / 7.30×0.79 trace-normalized
  projection in rev 5.23 is withdrawn**; the hardware ceiling of this lever ≈ **−28 ms**. Residual:
  w1 ~8.4 ms-equiv (after two-phase) ≈ 55 % raw-byte roof; w2 per-block-latency → further MoE win
  needs a w2 token-loop/persistent-block or wider-tile redesign. **E2E `tp8moe`** (16-var `tp8hc`
  env + `VLLM_GFX906_MOE_TWO_PHASE=1` = 17 vars, FINAL_FLAGS, HEAD `e621d34947`, bin
  `66b8fb133cef`, env_sha `bf1e8d4a`, KV 536,707, gate GREEN, attach 06:23:45): **c1 17.915 / c8
  51.633 (154.94 agg) / prefill 2137.908 t/s / TTFT@4096 1915.892 ms / TTFT@512 438.727 / S2
  1915.1/1913.2 = 1914.15 ms / P1 66 552.6/66 603.0 = 66 577.8 ms**; vs `tp8hc`: **+19.2 t/s
  (+0.91 %), TTFT@4096 −17.36 ms, S2 −13.25 ms, P1 −537.3 ms (−0.80 %), TTFT@512 −6.9 ms**; c1
  +0.02, c8 −0.84 (noise/rebuild — **c8 MoE is tiny**: ~144 w1 + ~1440 w2 blocks ≈ 10–20 µs
  expected, not two-phase); vs `tp8repack`: +47.2 t/s (+2.26 %), TTFT@4096 −43.3 ms, S2 −43.8 ms,
  P1 −1560 ms. **Acceptance** (pre-registered prefill ≥2140 or S2 ≤1905): **missed by a hair
  (2137.91 / 1914.15)** — **lead waived the hairline miss and adopted `tp8moe` as final canonical**
  (gate set on the inflated projection; real gain consistent across TTFT/S2/P1, bitwise identical,
  gate GREEN, c1 flat, 0 VRAM, binary/tree/env aligned; reverting to strict `tp8hc` would need a
  revert + rebuild + re-verify boot). **Caveat:** `tp8hc` was measured on old `.so ff25938d` while
  `tp8moe` is on rebuilt `66b8fb13` (sources = same + `moe.cuh` only; full rebuild not
  bit-reproducible) → the row delta mixes flag + rebuild drift; flag-only op delta = −28.4 ms; e2e
  transfer ≈ 50–60 % of the op-level delta. **Residual MoE bandwidth:** w1 ~7.08 ms ≈ **51 %
  useful-byte roof** (395 GB/s of 769), w2 3.90 ms ≈ 47 % (358 GB/s); w2 = per-block latency /
  single-K-chunk / 8-token tile → further win needs a **w2 token-loop/persistent-block or
  wider-tile redesign**, not loader pipelining; the "up to +14 % / ~350 ms at the byte-roof
  ceiling" row-5 headroom is now measured — −28.4 ms recovered in-engine (e2e −17 ms), the
  remainder is kernel-redesign only. **L1-baseline lesson:** a probe's copied current baseline must
  be the engine binary's own op (`torch.ops._C`); the standalone probe's current w1 ran 8.57–8.75
  ms vs engine 7.59 ms (~13 % slow) → inflated win; use same-binary A/B.
* **Round-4 parity (measured):** `tp8repack` **0.955×** → `tp8hc` **0.968×** (2118.71; S2 1927.4)
  → `tp8moe` **0.976× / 0.977×** (2137.91 / S2 1914.15; adopted, hairline miss waived) — gap
  ~52 t/s; no further autotuner/config lever.
* **Round-5 — GDN pinned-tile overrides (ADOPTED; `tp8gdn`)** (`moerepack`; `notes/33` §17; raw
  `results/kernel/moe/gdn-r5-20261215-0720/`; **Python-only commit `07f9ce3d1c`, `.so 66b8fb13`
  unchanged — no rebuild drift**; 19-var env = `tp8moe` 17 + `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32`
  + `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4`; env_sha `17f12669`; tree `07f9ce3d1c`; KV 539,812;
  gate dedicated GREEN 07:21:07 (D 4–61), attach D-only flake waived, retry GREEN 07:21:53): paired A/B ×36 GDN layers —
  `recompute_w_u` BK=BV=32,w4,s2 **−8.27 ms** + `chunk_o` BK=64,BV=64,w4,s2 **−3.66 ms** =
  **−12.06 ms/prefill** (additive −11.93 ≈ −12.06; round-CV 1 %), **bitwise identical** (0/3.15M,
  0/98k); direct recompute 0.357 → 0.191 ms/layer; config space swept (w2/w8, BK/BV
  128×64…32×64, chunk_o 128/w8/s1/3, chunk_h BV8/32/w2/w8/s1 all worse; kkt/merge64/solve16 no
  win). **Mechanism:** `recompute_w_u`'s BK/BV are **hardcoded call args** (the autotuner only
  varies warps×stages, picks 4 warps); `chunk_o`'s pinned first config was BK=32,BV=32,w=2 →
  `_OVERRIDES` 64x64x4; recompute env also pins `Config({}, w=4, ns=2)`; startup witness "gfx906:
  FLA pin overrides active"; CPU parser 19/19; unset = byte-for-byte current. **E2E `tp8gdn`**
  (attach 07:22:52): **c1 17.957 / c8 51.532 (155.24 agg) / prefill_4096 2160.066 t/s / TTFT@512
  438.257 / TTFT@4096 1896.239 / S2 1895.6 ms (2160.8 t/s) / P1 66 009.6 ms (1985.7 t/s)** — vs
  `tp8moe` **+22.16 t/s (+1.04 %) / −19.65 ms TTFT@4096 / −18.55 ms S2 / −568.2 ms P1**; c1/c8
  noise. **Reconciliation with rev 5.21/5.24:** the "GDN config ceiling ≈ −3.3 ms / kernel-redesign
  only" was for **autotuner configs**; **call-arg/tile overrides are a third path** → −12.06 ms
  L1 / −18.55 ms S2, bitwise identical; residual **≈86 − 12.06 ≈ 74 ms** at 1–3 TF
  (`recompute_w_u` ~20, `chunk_o` ~14, `chunk_h` ~22, rest ~17) is still kernel-redesign; no
  further config win in the swept spaces.
* **Round-5 parity (measured):** pp4096 **2160.066 vs 2190 = 0.986×** (~30 t/s / 1.4 % attach;
  1896.2 vs 1870.3 ms); S2 **2160.8 vs 2190 = 0.987×** (1895.6 ms; vs older 1902 ms yardstick
  **1.003×**, 6.4 ms faster); `tp8moe` 0.976×/0.977×; `tp8hc` 0.968×; `tp8repack` 0.955×; pp512
  **1168 vs 857 = 1.36×**; pp131072 **1986 vs 1728 = 1.15×**; decode **1.21 / 1.29 / 1.42×**
  (`tp8final` basis).
* **Round-6 — MoE w2 expert-loop + QSA fulltail (ADOPTED; `tp8k6f`)** (`notes/50`; 21-var env;
  `.so _C 45e121a9…` (b2); tree `428a312ace`; KV 536,707; env_sha `56563a5d`; gate GREEN 09:03:50;
  bin_stale=0): **c1 17.942 / c8 51.670 (154.83 agg) / prefill_4096 2260.634 t/s / TTFT@4096
  1811.881 ms / TTFT@512 433.310 / S2 1813.25 ms (2258.9 t/s) / P1 63 230.2 ms (2073.0 t/s)**;
  same-binary control `tp8k6fo` (19 vars) 17.971 / 51.580 / 2158.765 / 1897.382 / S2 1895.0 /
  P1 66 035.5 (≡ `tp8gdn` ±0.1 %, no rebuild drift) → **Δ S2 −81.75 ms (−4.31 %), P1 −2 805.3 ms
  (−4.25 %), prefill +4.72 %, c1 −0.03, c8 +0.09 (noise)**; vs `tp8gdn` prefill **+4.66 % /
  −84.36 ms**, S2 **−82.35 ms**, P1 **−2 779.4 ms**. **T3 w2**: op-level on b2 (same binary, real
  w2 [512,2560,96] Q8_0, M=4096, topk=10) **3905.4 → 2726.6 µs/layer = −30.2 % = −56.6 ms/48L**,
  bitwise `29b8c144…`; M=512 664.5 → 620.6 (−2.1 ms/48L, bitwise); M=8 88.3 → 88.0 gated off
  (bitwise); gate `ncols_y ≥ 1280` ⇔ M≥128. **T2 QSA fulltail** (`f5582a8af1`, Python-only):
  `_qsa_ft_prefill_kernel` (735 vs 1117 static instructions; 239 VGPR, 0 spills, 4 programs/CU):
  11.87–11.96 → 10.03–10.10 ms/layer = **−22.2 ms/12L (1.18–1.19×)**, max abs 3.05e-5 / mean 2e-9.
  **Transfer: T3 100 % (op-level −56.6 + T2 −22.2 = −78.8 → e2e −81.75 S2 / −85.5 prefill =
  104–108 %); T2 ~100 %; additivity ~100 %.** **c8 gate story:** first attempt `tp8k6` c8 53.64
  (+2.10) = un-gated w2 loop at M=8 (c8 decode takes MMQ `ggml_moe_a8` since
  `_gguf_moe_mmq_min_tokens()=5`; grid ~100 → +34.4 µs/layer) → **`428a312ace` gate `n_tokens ≥
  128`** → rebuild `.so b2` → final c8 51.580 → 51.670 (+0.09 noise), decode bitwise-identical;
  batch8-PPL set differs — **not attributable** (stochastic at near-tie tokens; round-7 withdrawal, `notes/38` §13.11 / `notes/99` §19.2); deterministic anchors = prompt_ppl 1.2318803027669676 + batch1 [1.119467, 1.119467]; w2 bitwise; QSA's numeric case = kernel max abs 3.05e-5. **JIT caveat:** first >512-token
  prefill per fresh process pays ≈757 ms one-time Triton compile (S2/P1 warm; attach warmed;
  tooling fix queued).
* **Round-6 parity — CROSSED:** pp4096 **2260.6/2190 = 1.032×** (1811.9 vs 1870.3 ms = **58.4 ms
  FASTER**); S2 **1.031×**; **P1 2073.0/1728 = 1.20×**; pp512 **1181.6/857 = 1.38×**; decode
  **1.21 / 1.29 / 1.42×** (`tp8final` basis). vs `tp8final`: prefill **+12.77 %**, TTFT@4096
  **−231.3 ms**, S2 **−225.75 ms**, P1 **−7.66 s**, c1 +0.4 %, c8 −1.0 %. **T1 GDN chunk_h
  negative/closed** (0.557–0.569 ms/layer; two dependent `tl.dot` chains ≈70 % at ~4.1 TF = 15 %
  of 26.4 TF fp16 peak; single-tile +0.031, transposed +0.281, fp32 +0.51–1.31 ms/layer; two-level
  scan rejected; HIP ceiling −6.5…−10.4 ms/36L → GDN ≈74 ms kernel-redesign-only, deprioritized).
  **T4 glue negative/closed** (in-graph marginal 1.96 µs, not 4.1–4.5; c1 glue ≈1.6 ms real;
  best fusion −0.405 ms c8 / 0 c1; c8 item = 4-row HC-chunk rejoin `torch.cat` 328.9/1.558 ms →
  HC 8-row path). **Remaining (round-7):** MoE w1 expert-loop ~50–77 ms/48L; QSA hand-written HIP
  ~121 ms/12L; HC 8-row/Q8 c8 path; HC epilogue fusions ~18–21 ms; GDN deprioritized; warmup
  tooling + re-pin `quick_probe --check`. **No config/tile lever left.**
* **Round-7 — HC out-param (ADOPTED; `tp8k7hc`)** (`notes/51` §5; `HC_MIX_OUT=1`, commit
  `5e73433462`; `.so b3 bf98202199a5…`; tree `b34dc56dd8`; KV 537,151; env_sha `836f9f04`; gate
  GREEN 10:48:49; bin_stale=0): **c1 17.892 / c8 49.889 / agg 160.356 / prefill_4096 2260.342 /
  TTFT@4096 1812.115 / TTFT@512 432.708; S2 1811.9 ms (2260.5 t/s); P1 63 184.95 ms (2074.4
  t/s)**; same-binary control `tp8k7fo` (21 vars) 17.908 / 51.662 / 154.853 / 2257.435 / 1814.449
  / S2 1811.95 / P1 63 149.25 (≡ `tp8k6f` ±0.5 %, no rebuild drift) → **Δ c8 −1.773 ms (−3.43 %),
  agg +5.503 (+3.55 %), c1 −0.016, prefill +0.13 %, S2 −0.05, P1 +35.7 (noise)**. HC removes 3
  `torch.cat`/mix (96 mixes × 13.0 µs = **−1.25 ms L1**) via an out-param; e2e −1.415 (`tp8k7f`) /
  −1.773 (`tp8k7hc`) = **113–142 % transfer**; zero-memory claim holds (KV +0.08 %, within boot
  spread); c8 agg **160.36 = 1.13×** (was 1.09×).
* **Round-7 — w1 expert-loop WITHHELD (op-level win reverses in e2e)** (`notes/51` §5; `tp8k7f`
  23-var diagnostic): op-level on b3 **w1 7105 → 5799 µs/layer at M=4096 uniform (−18.1 %, −62.7
  ms/48L), skew64 6708 → 5034 (−25.0 %, −80.4), bitwise**; 5 routings all −18…−25 % (uniform
  −18.1, skew64 −24.6, zipf −22.1, skew16 −25.4, skew128 −23.7); call shape/coverage identical
  (ncols_x 2560 / nrows_x 192 / ncols_y 4096 / top_k 10 / tpp 44544; 48 calls per prefill, 0 at
  M=512/c1/c8); nblocks max uniform 5355–5371; reload factor 1.5–2× not 8×. **Measured e2e:
  prefill −30.75 t/s, TTFT@4096 +25.06 ms, S2 +29.05 ms (+1.60 %), P1 +836.55 ms (+1.32 %,
  32×26.1) — WORSE.** Hypothesis = **in-forward context effect** (26 KB un-pipelined
  per-expert-run weight-tile loads lose the two-phase baseline's register-prefetch latency hiding;
  forward w1 overlaps the TP8 AR stream 560 ms/96 calls; op −1.29 ms/layer vs e2e +0.54 → ~+1.8
  ms/layer unaccounted); round-8 decisive test = w1 kernel time in-forward via trace (5.8 ms →
  effect outside w1; 7.6–9 → in-context); fix = K-chunk register prefetch / expert-aligned chunks
  CH12/16. **`a96adcbbb3` stays default-OFF; no revert/rebuild.**
* **Round-7 — AR push NOT MEASURED** (`tp8k7ar` 24-var): **boot hung at capture; no row.** Load
  witness CLEAN (PLE 31–32 s vs 178–185 s eager; loads 164.8–165.3 s cold; push one-shot +
  `Using ['CUSTOM']`; lazy line once 10:57:30 TP0 only after all 8 loads 10:57:26); TP1–7 silent;
  no capture/KV; `shm_broadcast` 60-s warnings 10:58:29→11:01:29; 420 s ready-timeout; tracebacks
  benign `torchcodec` probes. **Mechanism: lazy init does 8-rank collectives/IPC-open but only TP0
  reaches it at capture entry → deadlock.** AR NOT MEASURED / NOT ADOPTED; push-8 default-OFF;
  round-8: all-rank lockstep init / P2P handle exchange / eager post-load + barrier.
* **Round-7 — QSA HIP scoping (H1 negative, H2 conditional GO)**: H1 first cut 13.23 vs Triton
  10.07 ms/layer at full 4096 rows (**0.76×**) + numerics bug maxabs 8e-2 (512 rows 1.15×) →
  negative/unvalidated; ISA 224 vs 256 dot2 (no-pad win real) but **80 global loads/lane/tile vs
  16** → 866 vs 735 instr, latency-bound. Dominant item = sparse attention kernel **121 ms/12L**
  fulltail. **H2 design** (8 lanes/token, q in 48 VGPR, 24 loads/tile, ~370–400 instr, ~100 VGPR →
  8–10 warps/CU): **4–6 ms/layer (1.7–2.5×; −48…−72 ms/12L)**, band 4–8, kill >8.0 → **conditional
  GO for a 1.5–2 h round-8 prototype**; not worth: more Triton tuning, indexer, splitk.
* **Round-7 parity**: pp4096 **2260.342/2190 = 1.032×** (S2 2260.5/2190 = 1.032×); **P1 1.20×**;
  **pp512 1.38×**; decode **c1 1.21×**; **c8 agg 160.36/141.5 = 1.13×** (was 1.09×). **c8 ceilings
  re-based** (step 49.889; shares AR 11.22 / HBM 9.22 / nodes 3.78 / kernel 26.24; HC cats −1.25)
  → aggregate 160.36 vs 350–433 = **2.2–2.7× away**; remaining c8 lever = AR transport (push-8
  unmeasured) + kernel block (hc ~10.2, gemm_dense 9.24, norm 5.75, moe 5.28, gdn 4.23, attn 2.67)
  + HBM + nodes. **Correction: batch-8 PPL set is stochastic across runs — the rev-5.26 "QSA 3e-5
  set shift" attribution is WITHDRAWN** (deterministic checks = prompt_ppl + batch1; both sets
  healthy). **Rules**: §13.9 op-level win must be confirmed in-e2e (routing/context can reverse
  sign); §13.10 deferred-init fixes must be validated at the later phase (lazy AR init). `--check`
  re-pinned to `tp8k7hc` (c1 17.892 ±2.5 %, c8 49.2–50.9, agg 157.2–162.6, prefill 2260.342 ±2.5 %,
  TTFT 432.708 ±2.5 %). **Round-8 order**: QSA HIP H2 → w1 in-forward fix → AR capture init → HC
  8-row/Q8 → HC epilogue → GDN deprioritized.
* **Round-8 — w1 128+64 two-phase fix (ADOPTED; `MOE_W1_LOOP=192`)** (`notes/51` §5.3;
  `notes/33` §20.2; `76172037d4`, `moe.cuh` +173/−5; b4 `.so ca83e707` 131,757,272 B): in-forward
  trace (b3 pair `tp8k8trc`/`tp8k8trw`): loop **7.65 ms/layer vs two-phase 6.85** (op 5.82 vs
  7.11) → in-forward latency confirmed; 192-row single tile spilled 31.1 ms/layer → rejected; fix =
  rows 0..127 via `moe_q8_0_twophase<false>` + rows 128..191 via `moe_q8_0_w1_tp64` (K-chunk
  register-prefetch loop, 8 rows/thread, 1 scale/thread, LDS 10.5 KB, 0.75× dot/bytes, **bitwise**);
  op A/B b4 M=4096 uniform 6883.3 → 5155.1 µs/layer (**−25.1 %, −83.0 ms/48L**), skew64 −24.8 %,
  M=2048 −24.3 %; gate M≥2048 (M=512 +7 % arm gated out; M=8/512/1024 bitwise old path). E2E pair
  b4: control `tp8k8w1fo` 22-var 17.950 / 49.690 / 160.988 / 2261.0 / 434.26 / 1811.8 / 63 207.8;
  treatment `tp8k8w1f` 23-var 17.980 / 50.041 / 159.9 / **2376.0 / 1724.08 / 1728.5 / 60 489.5** →
  **prefill +5.09 %, TTFT@4096 −87.7 ms, S2 −83.3 ms (−4.60 %), P1 −4.30 %**; c8 +0.35 noise
  (w1 not executed at c8); w1 in-forward **~5.0–5.15 ms/layer → ~250 ms/48L** (was 340).
* **Round-8 — HC decode fast kernels (ADOPTED; `HC_MIX_FAST=1`)** (`notes/42` §14; `ad93e09ac2`,
  parent `30279a0e0b`; rows==8 single call): norm 8.5 + down 31.2 (2-row/CTA half2 chain; was 98.5
  spill / 55.0) + up 28.9 (2-col/CTA, 3-step 8-lane shfl; was 71.3 / 55.6) = **68.5 µs/mix vs
  120**; op A/B **117.74 → 58.58 (−5.68)**; c8 50.61 → 44.72 (**−5.89 ms, −11.64 %**), agg 158.1 →
  178.9 (**+13.2 %**); c1 bitwise; prefill untouched; zero extra memory. b5 pair: control
  `tp8k8df` 23-var 17.903 / 50.609 / 158.075 / 2373.18 / 432.07 / 1729.3 / 60 444.05 vs treatment
  `tp8k8fast2` 24-var **17.920 / 44.717 / 178.903 / 2372.242 / 431.777 / 1728.4 / 60 473.75**; KV
  identical 537,151; corroborating `tp8k8fast` c8 45.484 (−5.13); rows 1–4 bitwise, rows=8
  block_input rel 9.9e-5 / injection 4.9e-4. HC traffic 11.5 → ~5.7 ms (97×~59 µs), ~150 → ~300
  GB/s effective.
* **Round-8 — C/A/B withheld (GPU memory fault)** (`notes/46` §11; `notes/38` §13.15):
  `tp8k8dall` 27-var (QSA inert): **c8 45.719 / agg 174.98 (−4.89 ms, −9.66 %, +10.7 %) — decode
  leg measured**; then `tp8k8cmvf` 26-var **GPU memory fault**: `fused_sigmoid_gating_delta_rule_
  gfx906_mtp_v2_kernel<c10::Half,float,int>` grid [1536,6] → HSA memory aperture violation →
  EngineDeadError → withheld pending round-9 audit (T=5/6/7 + engine geometry + stress +
  single-flag bisect). C in-engine: T=8 89.74 → 11.57 µs/layer (−2.81 ms/step), T=2 −2.30, T=4
  −2.31; A −0.745 ms; B −0.360; total op ≈ −3.9…−4.2 → e2e −4.89 (at `tp8k8dall`).
* **Round-8 — QSA-HIP ADOPTED (PASS; `VLLM_GFX906_QSA_PREFILL_HIP=1`)** (`notes/49` §10): H2 5.77
  vs 10.08 ms/layer (**1.75×**); in-engine op A/B synthetic geometry 10.061 → 5.812 (**1.731×,
  −4.249 ms/layer**, maxabs 4.657e-5); real pooled KV 1199×448 → 3.5e9 bases > int32 → **int64 fix
  `130a16aefd`**; engine-geometry probe **H 5.807 vs T 10.029 = 1.727×**, H vs T 1.22e-4, vs ref
  7.04e-5. **Pair `tp8k8qhipf` (25-var) vs `tp8k8qhipfo` (24-var) on b6: PASS** — ΔTTFT@4096
  **−42.66 ms (−2.47 %)**; ΔS2 **−44.10 ms (−2.55 %)**; ΔP1 **−1 747.75 ms
  (−2.89 %)**; Δprefill **+60.31 t/s (+2.54 %)**; Δc1 +0.025; Δc8 −0.098; Δt512 +0.75 ms (+0.18 %);
  gates GREEN; prompt_ppl + batch1 bitwise; HIP active 8/8, fallback 0, JIT fulltail warn 0.
  op-level predicted −50.1 ms → e2e −42.66 = 85 %; QSA 121 → ~70 ms/12L (10.03 → 5.81 ms/layer ×12).
  **b6 `_C ba42c70efd` / `_rocm_C 32862d7634`, anchor `c2d3f60a7e`, tree at boot `92875c16ce`,
  env_sha `b5a6ec11`, KV 537,151; warm-up 4096 1707.1 ms.**
* **Round-8 parity at final canonical `tp8k8qhipf`**: prefill **2436.8/2190 = 1.113×**; S2
  **2433.5/2190 = 1.111×**; P1 **2230.5/1728 = 1.291×**; c1 **55.72/46.2 = 1.206×**; c8 agg
  **178.13/141.5 = 1.259×**; pp512 **1189.4/857 = 1.388×**; TTFT@4096 **1902/1680.90 = 1.132×** (like-for-like 1870.3/1680.90 = 1.113×);
  TTFT@512 **~1.40×**. At the b5 stage (`tp8k8fast2`): 1.083× / 1.082× / 1.254× / 1.21× / 1.264× /
  1.38× / 1.10×. **c8 ceilings re-base** (c8 ~44.9): 44.911 = AR 11.22 + hc ~3.8–4.9 + gemm_dense
  9.24 + norm 5.75 + moe 5.28 + gdn 4.23 + attn 2.67; vs 350–433 = **2.0–2.4×**; agg 178.13 = 1.259×
  llama (141.5); c8 batch-8 spread 44.7–45.1 (boots), control 49.69–50.61. **MTP c8 closed
  negative** (dense 65.2 ms = 374 MMQ launches ×0.2; non-dense 156; even dense→0 = 110 t/s < 160.4;
  `tp8k8mtp` = profile row only: c1/c2 ~74.9/78.2, c8 negative, no scoreboard row, `notes/41` §8 /
  `notes/99`; `mtpwt` not run). **AR parked** (3 hangs; push kernel never ran; CA-IPC init side
  effect). **Rules §13.12–13.16** (E-coherence retry; `hasattr` false-negative; engine-max
  geometry; T-sweep/stress; env witness). `--check` pin: **c1 17.95 ±2.5 %; c8 43.8–45.6; agg
  175.4–182.6; prefill_4096 2437 ±2.0 % (2388.3–2485.7; QSA-off rows fail by design); t512 430.5
  ±2.5 %**. **Round-9 order**: **b7 = b6 + C T8 fix** (eager all-9 `[cu,na]` tables at the first non-capturing decode call (`cudaStreamIsCapturing` guard) + T8 `tables_ready` gate + narrow `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8 + `GDN_DEC_V2_T8_DEBUG=1` budgeted per-T D2H dump, safe skip on D2H failure); csrc/mamba/gfx906_decode_kernels.cu only, kernel untouched; **root cause OPEN** — persistent graph-pool reuse REFUTED by probe (`notes/46` §12 `c969232dcd`, CLOBBERED=False; port-moe amended 33/38/51 in `7fc7157382`); candidates: (1) profiling throwaway pool — `profile_cudagraph_memory` captures the 2 largest FULL graphs (T=8/T=7) into a throwaway pool freed before real KV alloc/capture → lazily-created per-T tables created during the profiling capture would dangle (T=8 healthy, T=7 untested); (2) a T<8-specific engine input anomaly; decisive = b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5) +
  stress/T-sweep/bisect (expected c8 **~40.4–40.6 / agg ~197 = 1.39×**) → E/N=20 b4-vs-b5 stress
  → AR bisect (lockstep init) → MTP c1/c2 profile → HC epilogue/c1 norm → HC P4 memory trade →
  GDN deprioritized; **QSA-HIP DONE**.

### ⑤ Memory fills — **CLOSED: 19 ms = 0.8 % of prefill (P4; L1 15 ms); the "fills dominate" trace is retracted**
The earlier sub-budget here ("220 fills × 0.326 ms = 72 ms = 2.9 %") is **retracted**: it cited
`notes/27` §6's trace as "TP2 real 48-layer arch", but that trace is the `/tmp/p8d`
**`qwen4exp-dummy` model** (2 layers, hidden 256, 4 experts, `--load-format dummy`, TP2,
`max-num-batched-tokens 512`); its 268 MB × 244 `FillFunc<int>` bursts cannot be real-model
buffers, and the **real-model traces on disk (`/tmp/prof`, TP1×PP8, 48-layer config) contain zero
`FillFunc` kernels** (`notes/33` §5).
* **Real-path fills are ~15–19 ms = 0.6–0.8 %** of the prefill step: L1 measurement of the two
  `Y.zero_()` in the MoE op (~15 ms, `notes/33` §3.4/§8.4) and the P4 trace's `FillFunctor<half>`
  470×39 µs = **19.1 ms (0.8 %)** with no big `FillFunc<int>` (`notes/33` §9.2).
* On decode the FULL-graph trace measures **fill = 0.24 / 0.23 / 0.62 ms** (57 → 152 calls at
  4.1 µs) — ~1 % of the step, confirming the estimate. **Not a lever at either stage; do not
  fund.**

### ⑥ Concurrency plateau / prefill admission — **not a hardware lever; it is ② + scheduler**
* The **4-stream point is expected**: c4 = 34.5 ms vs 5.28 ms byte-roof + 4.8 ms collective =
  10.1 ms. Its gap is ②, not a separate limit. c4 aggregate is already **2.16× llama.cpp**
  (reval2).
* **The c5/c6/c8 plateau is the padding signature** (5/6/7 requests replay the `[8]` graph):
  c8 = **55.58 ms → 143.9 t/s** canonical; c5/c6 were 55.5/56.2 ms with MULTIVEC only. Reading
  the ladder as a hardware limit is wrong; the fix is capture-size/scheduler (`notes/36`).
* The **cold-prefill cell** numbers (`notes/29` §A.4: M4 wall aggregate 2.855 t/s) are a
  **scheduler admission** artefact — one 131 k prefill at a time — worth ~4× on burst workloads
  with staggered arrivals, zero effect on single-stream TTFT or the ladder. `sched-throughput`
  owns it; the ledger only says: it is not bandwidth and must not be ranked against ②–③.

## 8. The honest ceiling

Question: *with weights shared across a batch of 8, what is the maximum aggregate decode
throughput if only HBM bandwidth mattered?*

**Answer: 1105 tok/s aggregate** (per rank: 5.570 GB/step ÷ 769 GB/s = 7.24 ms; 8 tokens /
7.24 ms). That figure already charges the sparse MoE honestly:

| assumption | bytes/step/rank | ms | aggregate tok/s | attainability |
|---|---:|---:|---:|---|
| all dense weights + HC read once, **74 distinct expert routes**, activations ×8 | 5.570 GB | 7.24 | **1105** | **partly unreachable**: dense charged at 0.96 ms vs 4.6–5.1 ms measured floor (+3.6–4.1 ms); HC-once needs an 8-row Q8 kernel (fp16 spills; the Q8 fix measured below gate) |
| + 96-AR chain transfer floor (7.57 ms) | 5.570 GB | 14.81 | 540 | transfer-only lower bound — not the real-step cost |
| + **real-step trace collective** (11.51 ms) | 5.570 GB | 18.75 | **427** | the wall of the current collective structure |
| + read-once dense only, HC ×2 (today's byte set), trace collective | 7.094 GB | 20.73 | 386 | today's kernel set, byte-roof only |
| weights *fully* shared incl. experts (not physical for top-10) | 3.159 GB | 4.11 | 1948 | not reachable (see below) |
| batch 1 equivalent | 2.766 GB | 3.60 | 278 | + trace collective 6.07 → **103** |

So the project's "接近理论上限" target should be stated as: **≈1.1 ktok/s aggregate at batch 8 is
the HBM-only wall; 427 tok/s with the real-step collective line on the ideal byte set** (540 is
the 96-chain transfer floor; the trace shows the device actually spends 6.07 / 7.23 / 11.51 ms
on collectives; **386 tok/s on the shipped MULTIVEC dense set**, 8/(9.22+11.51) — the row
below);
**~350–360 tok/s** once the dense term is charged at its measured kernel floor (4.6–5.1 ms).
**Final measured state — round-8 canonical b6 `tp8k8qhipf` (HC + MoE two-phase + GDN overrides + MoE
w2 expert-loop + QSA fulltail + HC out-param + w1 128+64 fix + HC decode fast kernels + QSA-HIP)**:
**c1 17.947 ms (55.72 t/s), c8 44.911 ms (178.13 t/s agg), prefill_4096 2436.795 t/s / 1680.897 ms
TTFT@4096 (attach), S2 4096/256 1683.15 ms (2433.5 t/s), TTFT@512 430.465 ms, P1 58 762.35 ms
(2230.5 t/s)** — vs same-binary control `tp8k8qhipfo` (b6 24-var) 17.922 / 45.009 / 177.742 /
2376.481 / 1723.557 / 429.71 / 1727.25 / 60 510.1 → **ΔTTFT@4096 −42.66 ms (−2.47 %), ΔS2 −44.10 ms
(−2.55 %), ΔP1 −1 747.75 ms (−2.89 %), Δprefill +60.31 t/s (+2.54 %), Δc1 +0.025, Δc8 −0.098, Δt512
+0.8 ms → QSA PASS**; vs b5 stage `tp8k8fast2` (17.920 / 44.717 / 178.903 / 2372.242 / 1726.64 /
1728.4 / 60 473.75): prefill **+64.6 t/s / +2.72 %**, S2 **−45.25 ms**, P1 **−1 711 ms**, c8 +0.19,
agg −0.8; vs `tp8k7hc` (17.892 / 49.889 / 160.36 / 2260.342 / 1811.9 / 63 184.95): c8 **−4.98 ms**,
agg **+11.1 %**, prefill **+7.81 % / −131.2 ms**, S2 **−128.75 ms**, P1 **−4 423 ms**; vs fixed
control (`iso-revert`) 21.484 / 56.642 / 141.24 / 1668.3 / 2455.2 → **c1 −3.53 / c8 −7.73 ms,
prefill +46.1 % / −795 ms**; gate GREEN first attempt; prompt_ppl + batch1 bitwise; HIP active 8/8,
fallback 0. **Parity at canonical: prefill 2437/2190 = 1.113×; S2 2433.5/2190 = 1.111×; P1
2230.5/1728 = 1.291×; c1 55.72/46.2 = 1.206×; c8 agg 178.13/141.5 = 1.259×; pp512 1189.4/857 =
1.388×; TTFT@4096 1902/1680.90 = 1.132×; TTFT@512 ~1.40×.** **Round-8:** w1 128+64 two-phase fix
— in-forward trace 7.65 vs 6.85 ms/layer (op 5.82 vs 7.11) → in-forward latency confirmed; 192-row
single tile spilled 31.1 ms/layer → rejected; **prefill 2261.0 → 2375.76 (+5.09 %), TTFT@4096
−87.7 ms, S2 −83.3 ms (−4.60 %), P1 −4.30 %**; w1 in-forward ~5.0–5.15 ms/layer → ~250 ms/48L
(was 340); gate M≥2048. **HC decode fast kernels**: 68.5 vs 120 µs/mix; op 117.74 → 58.58; **c8
−5.892 ms (−11.64 %), agg +13.18 %**; c1 bitwise, prefill untouched, zero memory. **QSA-HIP H2
ADOPTED**: 1.73–1.75× kernel; op 10.061 → 5.812 (−4.249 ms/layer, 4.657e-5); int64 fix
`130a16aefd`; **ΔTTFT@4096 −42.66 ms, ΔS2 −44.10 ms (−2.55 %), ΔP1 −1 747.75 ms (−2.89 %),
Δprefill +60.31 t/s (+2.54 %) → PASS** (op-level predicted −50.1 → e2e 85 %). **Withheld C/A/B**:
`tp8k8dall` decode leg measured (c8 45.719, −4.89 ms, agg 174.98), then `tp8k8cmvf` GPU memory
fault (HSA aperture violation, `mtp_v2` grid [1536,6]) → round-9 **b7 = b6 + C T8 fix** (eager all-9 `[cu,na]` tables at the first non-capturing decode call (`cudaStreamIsCapturing` guard) + T8 `tables_ready` gate + narrow `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8 + `GDN_DEC_V2_T8_DEBUG=1` budgeted per-T D2H dump, safe skip on D2H failure); csrc/mamba/gfx906_decode_kernels.cu only, kernel untouched; **root cause OPEN** — persistent graph-pool reuse REFUTED by probe (`notes/46` §12 `c969232dcd`, CLOBBERED=False; port-moe amended 33/38/51 in `7fc7157382`); candidates: (1) profiling throwaway pool — `profile_cudagraph_memory` captures the 2 largest FULL graphs (T=8/T=7) into a throwaway pool freed before real KV alloc/capture → lazily-created per-T tables created during the profiling capture would dangle (T=8 healthy, T=7 untested); (2) a T<8-specific engine input anomaly; decisive = b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5) + stress/T-sweep/bisect. **MTP c8 closed negative**; **AR parked** (3 hangs;
push kernel never ran; CA-IPC init side effect). **c8 ceilings re-base**: 44.911 = AR 11.22 + hc
~3.8–4.9 + gemm_dense 9.24 + norm 5.75 + moe 5.28 + gdn 4.23 + attn 2.67; vs 350–433 = **2.0–2.4×**;
c8 batch-8 spread 44.7–45.1 (control 49.69–50.61). **Rules §13.12–13.16**: E-coherence retry;
`hasattr` false-negative; engine-max geometry; T-sweep/stress; env witness. **Round-9 order**:
b7 C T8 fix + stress/T-sweep/bisect (expected c8 **~40.4–40.6 / agg ~197 = 1.39×**) → E/N=20
b4-vs-b5 stress → AR bisect → MTP c1/c2 profile → HC epilogue/c1 norm → HC P4 memory trade → GDN
deprioritized; QSA-HIP DONE. `--check` pin: **c1 17.95 ±2.5 %; c8 43.8–45.6; agg 175.4–182.6;
prefill_4096 2437 ±2.0 % (2388.3–2485.7; QSA-off rows fail by design); t512 430.5 ±2.5 %**. **Rows
chain `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → `tp8gdn` → `tp8k6f` → `tp8k7fo` → `tp8k7hc` →
`tp8k8w1f` (b4) → `tp8k8fast2` (b5) → `tp8k8qhipfo` (b6 control) → `tp8k8qhipf` (b6, canonical).
Open: C/A/B fix + audit + kernel redesigns.**
nodes + **5.95 kernel (465 GB/s)**; c8 50.47 = 11.22 AR + 9.22 HBM + 3.78 nodes + **26.24
kernel (270 GB/s)**; build#2 map's c8 kernel block 32.05 (221 GB/s) → 26.24 (270 GB/s, −5.81);
coherent family map: **hc 11.48, gemm_dense 9.24, norm_elem 5.75, moe 5.28 (routing-dependent),
gdn 4.23, attention 2.67**. With ~350–360 tok/s as the practical wall, the gap is ~**2.3×**,
carried by the **26.2–28.0 ms c8 kernel block** (128-prompt trace 26.24 / 270 GB/s; attach row
≈28.0 / 254 GB/s on the final-trace AR/nodes; +1.7 ms of MoE routing on 512-prompt), the 21 %
collective share and the unreachable dense byte-roof term. **Ceilings re-based on the final
trace's AR 11.22: 433 ideal byte set, 391 shipped dense set, ~355–363 with the dense term at
its measured floor** (the tables' 427 / 386 / ~350–360 use the build#2 11.51 and remain
conservative; +1.5 %; **c1 1/(3.60 + 5.93) = 105** on the final line vs 103 on 6.07). Note that even a perfect engine cannot reach the 1948 figure, because
top-10 routing makes expert reads per-token; any plan quoting 1948 as "the ceiling" would be
wrong.

**Push-8 did not land** (§7③): e2e is not viable as-is (the flag slows host load ~6× even warm;
no A/B row exists), so the ceilings above stand on the trace line. For the record, *if* a faster
collective were available, transport-only saving ~2.2 ms @c1 / ~5.3 ms @c8 would move the
ideal-byte-set ceiling to **c1 134 t/s, c8 595 t/s**, and optimistically (also shortening
early-node flag propagation, ~3.1 ms @c1 / ~6.5–7.7 ms @c8) **c1 152 t/s, c8 ~650–725 t/s** —
**potential only**, not a plan item.

For reference, the same ledger at **batch 1** says 278 tok/s HBM-only, **103 tok/s** with the
trace collective (3.60 + 6.07 = 9.67 ms; the 96-chain floor would say 140), **45.6 tok/s**
measured — a 2.3× gap. With the trace families the c1 step is 6.07 collective + 3.60 HBM +
2.6 nodes + 9.21 kernels. The **final bundle** (`notes/47`, `tp8final`) is measured at c1 **17.867 ms (56.0 tok/s)**,
c8 **52.195 ms (153.3 t/s aggregate)** — −3.62 / −4.45 ms vs the fixed control; c1 kernel block
**5.60 ms (494 GB/s)**. Removing the stale-allowlist GEMM plus halving `norm_elem` (3.42 →
~1.7 ms at c1) would approach **~16.2 ms (61–62 tok/s)**. At **batch 4** the arithmetic gives 4.06 GB → 5.28 ms + 7.23 ms trace collective =
12.5 ms → **~320 tok/s** roof vs 116 measured.

---

## 9. Uncertainty, and what to measure next

| claim | confidence | how it could be wrong | how to settle it (needs the board) |
|---|---|---|---|
| per-rank weight bytes (ledger table) | **high** — GGUF headers + sharding code read directly; 20.15 vs 20.31 GiB boot cross-check | a tensor could be replicated that I assumed sharded (or vice versa) by ≤0.3 GiB | one dump of `named_parameters()` shapes per rank, or the profile-decode trace grids |
| HC is fp16-replicated (1.303 GB) | **high** — `ReplicatedLinear`/`disable_tp=True`, `quant_config=None`, required to make 20.15 GiB add up | HC could already be Q8 (then 0.65 GB and the step 0.8 ms faster) | worker-log param dtype/shape (`notes/30` "FP16 HC GEMV"; `notes/42` §7) |
| **`tp8hc` — round-4 intermediate (HC only)** = c1 17.890 / c8 52.476 / agg 152.5 / prefill 2118.71 (attach 1933.25 ms) / S2 1927.4 ms (2125 t/s) / TTFT@512 445.60 / P1 67 115.1 ms (1953 t/s) — **HC combine_norm_fast adopted** | **high** — `results/scoreboard.csv` row `tp8hc` (gate GREEN, utc 2026-12-14T22:09:55Z = 06:09:55 +08), env_sha `a9c70667`, `.so ff25938d`, tree `8ff8970557`, KV 536,707; FINAL_ENV 15 vars + `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`; vs `tp8repack`: prefill **+1.34 % / −25.9 ms**, S2 **−30.5 ms**, P1 **−1022.9 ms (−1.50 %)**, c1 −0.07 / c8 +0.09 (noise); vs `iso-revert`: c1 −3.59 / c8 −4.17, prefill +27.0 % / −522 ms; **parity 0.968×** | **decode/c8 unchanged** (HC flag is prefill-only M≥128, bit-exact; c8 52.476 ≈ 52.382 noise); c8 52.195/52.382/52.476, AR 11.22, kernel 26.24, ceilings 433/391/~355–363; **P1 67 115.1 ms / 1953 t/s (pp131072 1.13×)**; **`tp8moe` measured, decision pending**; **B closed negative** | `hc-opt` `e621d34947`; `notes/42` §12; `lead` 06:10 |
| **round-4 `tp8moe` (HC + MoE two-phase)** = c1 17.915 (55.8 t/s) / c8 51.633 (154.94 agg) / prefill **2137.908** (attach 1915.892 ms) / S2 **1914.15 ms** (2140.0 t/s) / TTFT@512 438.727 / P1 **66 577.8 ms** (1969.3 t/s) | **high** — `results/scoreboard.csv` row `tp8moe`, attach 06:23:45, gate GREEN, 17-var env, `.so _C 66b8fb133cef…` / `_rocm_C ff928eb5…` built from `a1b7c9e9da`,`d83cfd6d74`; vs `tp8hc`: prefill **+0.91 % (+19.2 t/s)**, TTFT@4096 **−17.36 ms**, S2 **−13.25 ms**, P1 **−537.3 ms (−0.80 %)**; c1 +0.02 / c8 −0.84 (rebuild noise); vs `tp8repack`: +2.26 % / −43.3 ms, S2 −43.8 ms, P1 −1560 ms | round-4 canonical; **superseded by `tp8gdn`** for prefill (decode basis unchanged); parity **0.977× S2 / 0.976× attach**; hairline miss waived; caveat old-vs-rebuilt `.so` | `moerepack` 06:30; `notes/33` §16.1–16.2; `notes/42` §12; `lead` 06:35 |
| **round-8 canonical b6 `tp8k8qhipf`** = c1 **17.947** (55.72 t/s) / c8 **44.911** (agg 178.13) / prefill **2436.795** (TTFT@4096 1680.897) / TTFT@512 **430.465** / S2 **1683.15 ms** (2433.5 t/s; 1679.8, 1686.5) / P1 **58 762.35 ms** (2230.5 t/s; 58 717.8, 58 806.9) — **ADOPTED; FINAL canonical** | **high** — `results/scoreboard.csv` row `tp8k8qhipf` (row 38), gate GREEN first attempt 14:00:14; 25-var = 22-var `tp8k7hc` env + `MOE_W1_LOOP=192` + `HC_MIX_FAST=1` + `QSA_PREFILL_HIP=1`; `.so b6 _C ba42c70efd` 131,919,304 B 13:45:44 / `_rocm_C 32862d7634` 41,578,432 B 13:43:36; anchor `c2d3f60a7e`; tree at boot `92875c16ce`; env_sha `b5a6ec11`; KV 537,151; load 158.76 s; warm-up 4096 1707.1 ms / 2399.3 t/s; dirty=0/bin_stale=0/csrc_dirty=0; prompt_ppl 1.2318803027669676 + batch1 [1.119467,1.119467] bitwise; E coherent; **HIP active 8/8 (`rows=4096 k_strides=(2924544,512,256,1)`), fallback 0, JIT fulltail warn 0**; vs control `tp8k8qhipfo`: **ΔTTFT@4096 −42.66 ms (−2.47 %), ΔS2 −44.10 ms (−2.55 %), ΔP1 −1 747.75 ms (−2.89 %), Δprefill +60.31 t/s (+2.54 %), Δc1 +0.025, Δc8 −0.098, Δt512 +0.75 ms (+0.18 %) → QSA PASS** | QSA-HIP H2 L1 5.77 vs 10.08 ms/layer (1.75×), op A/B 10.061→5.812 (1.731×, −4.249 ms/layer, maxabs 4.657e-5), int64 `130a16aefd`, engine-geom probe 5.807 vs 10.029 = 1.727×; op-level predicted −50.1 ms → e2e −42.66 = 85 %; QSA 121 → ~70 ms/12L; **parity 1.113× prefill / 1.111× S2 / 1.291× P1 / 1.206× c1 / 1.259× c8 agg / 1.388× pp512 / 1.132× TTFT@4096**; **`--check` pin c1 17.95 ±2.5 %, c8 43.8–45.6, agg 175.4–182.6, prefill 2437 ±2.0 % (2388.3–2485.7), t512 430.5 ±2.5 %** | `notes/49` §10; `lead` 14:02; QM 14:15; scoreboard row `tp8k8qhipf` (38) |
| **round-8a `tp8k8fast2` — b5 stage (24-var)** = c1 17.920 (55.80 t/s) / c8 **44.717** (178.90 agg) / prefill **2372.242** (TTFT@4096 1726.64) / TTFT@512 431.777 / S2 **1728.4 ms** (2370 t/s) / P1 **60 473.75 ms** (2167.4 t/s) — **b5 stage; superseded** | **high** — `results/scoreboard.csv` rows `tp8k8fast2` / `tp8k8df`, gate GREEN first attempt; 24-var = 22-var `tp8k7hc` env + `MOE_W1_LOOP=192` + `HC_MIX_FAST=1`; `.so b5 b87f2ebbde25` (`08a1f5cf5b5c` 12:33:08, fast symbols 5/5); KV 537,151; vs control `tp8k8df`: **c8 −5.892 ms (−11.64 %), agg +13.18 %, c1 +0.02, prefill −0.04 %, t512 −0.07 %, S2 −0.05 %, P1 +0.05 %**; bin_stale=1 note (tree ahead with unbuilt default-OFF csrc; both arms same b5 binary) | HC fast L1 68.5 vs 120 µs/mix, op 117.74→58.58 (−5.68); rows 1–4 bitwise; corroborating `tp8k8fast` c8 45.484; **b5 stage parity 1.083× prefill / 1.082× S2 / 1.254× P1 / 1.21× c1 / 1.264× c8 agg**; superseded by `tp8k8qhipf` (QSA adds prefill +2.55 %) | `notes/42` §14; `notes/51` §5.3; `lead` 13:39; QM 13:45; `lead` 14:02 |
| **`tp8k8qhipfo` — b6 control for the QSA-HIP pair (24-var, no QSA flag)** = c1 17.922 / c8 **45.009** (agg 177.742) / prefill **2376.481** (TTFT@4096 1723.557) / TTFT@512 429.71 / S2 **1727.25** (1728.4, 1726.1) / P1 **60 510.10** — **control row for the QSA pair; b6 = b5 + `130a16aefd` (int64 token bases)** | **high** — `.so b6 ba42c70e` / `_rocm_C 32862d76`; tree at boot `ec447350fe`; env_sha `5d544910`; bin_stale=0 csrc_dirty=0 dirty=0; KV 537,151; gate GREEN first attempt (E coherent — no E-red/retry; row-37 note's policy phrase is boilerplate, §13.12); vs `tp8k8fast2` (b5): c1 −0.002, c8 +0.292 (+0.65 %, inside 44.7–45.5 boot spread), prefill +4.24 t/s (+0.18 %), TTFT@4096 −3.08 ms (−0.18 %), t512 −2.07 ms (−0.48 %), S2 −1.15 ms (−0.07 %) → **no b5→b6 drift** | control row (no QSA flag); not adopted | `notes/49` §10; `moerepack` 14:50; QM 14:55; scoreboard row 37 (`tp8k8qhipfo`) |
| **`tp8k8df` — b5 same-binary control (23 vars)** = 17.903 / 50.609 / agg 158.075 / prefill 2373.18 / TTFT@512 432.07 / S2 1729.3 / P1 60 444.05 — **control, gate GREEN** | **high** — same `.so b5`, 22-var `tp8k7hc` env + `MOE_W1_LOOP=192` (HC_MIX_FAST off); b5 rebuild of the b4 w1 fix (≡ `tp8k8w1f` 2376.0 / 1723.9 / 1728.5 / 60 489.5 within ±0.15 % → no b5 drift) | control row; E-coherence red once → retry GREEN (with note, §13.12) | `notes/42` §14.5; `notes/51` §5.3; QM 13:45 |
| **`tp8k8w1f` — b4 23-var (w1 fix only)** = 17.980 / 50.041 / agg 159.9 / prefill **2376.0** (TTFT@4096 1724.08) / TTFT@512 433.4 / S2 **1728.5** / P1 **60 489.5** — **w1 fix ADOPTED (round-8a canonical)** | **high** — `.so b4 ca83e707` 131,757,272 B; commit `76172037d4`; env_sha `5d997c40`; gate GREEN; vs `tp8k8w1fo` (22-var b4: 17.950 / 49.690 / 160.988 / 2261.0 / 434.26 / 1811.8 / 63 207.8; env_sha `836f9f04`): **prefill +5.09 % (+115.0 t/s), TTFT@4096 −87.7 ms, S2 −83.3 ms (−4.60 %), P1 −2 718.3 ms (−4.30 %)**; c8 +0.35 noise (w1 not executed at c8) | 128+64 two-phase split; in-forward trace w1-loop 7.65 vs two-phase 6.85 ms/layer (op 5.82 vs 7.11) → in-forward latency confirmed; 192-row single tile spilled 31.1 ms/layer → rejected; op A/B b4 M=4096 6883.3→5155.1 µs/layer (−25.1 %, −83.0 ms/48L); gate M≥2048; w1 in-forward ~5.0–5.15 ms/layer → ~250 ms/48L (was 340); bin_stale=1 noted (tree ahead) | `notes/51` §5.3; `notes/33` §20.2; `lead` 13:39 |
| **`tp8k8w1fo` — b4 22-var control** = 17.950 / 49.690 / agg 160.988 / prefill 2261.0 / TTFT@512 434.26 / S2 1811.8 / P1 63 207.8 — **control for the w1 pair** | **high** — same `.so b4`, 22-var `tp8k7hc` env only; env_sha `836f9f04`; ≡ `tp8k7hc` ±0.4 % (no b4 drift); first control attach polluted by concurrent CPU compiles → discarded re-run | control row; not adopted | `notes/51` §5.3 |
| **`tp8k8dall` / `tp8k8cmvf` — C/A/B withheld (GDN_DEC_V2_T8, GDN_GROUPED_MV, QSA_QKV_MV)** — `tp8k8dall` 27-var: c8 **45.719** / agg 174.98 (−4.89 ms, −9.66 %, +10.7 %) decode leg measured; `tp8k8cmvf` 26-var: **GPU memory fault** | **high** — `tp8k8cmvf`: `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half,float,int>` grid [1536,6] → HSA memory aperture violation → EngineDeadError → **withheld**; C in-engine T=8 89.74→11.57 µs/layer (−2.81 ms/step), T=2 −2.30, T=4 −2.31; A −0.745 ms; B −0.360; total op ≈ −3.9…−4.2 → e2e −4.89 (tp8k8dall) | **NOT ADOPTED**; round-9 audit: T=5/6/7 + engine geometry + stress + single-flag bisect (§13.15) | `notes/46` §11; `notes/49` §10.5; `notes/38` §13.15; `lead` 13:39 |
| **round-7 `tp8k7hc`** = c1 17.892 (55.9 t/s) / c8 **49.889** (160.36 agg) / prefill **2260.342** (attach 1812.115 ms) / S2 **1811.9 ms** (2260.5 t/s) / TTFT@512 432.708 / P1 **63 184.95 ms** (2074.4 t/s) — **round-7 canonical; superseded** | **high** — `.so b3 bf98202199a5…`; 22-var = 21-var `tp8k6f` + `HC_MIX_OUT`; tree `b34dc56dd8`; env_sha `836f9f04`; KV 537,151; gate GREEN 10:48:49; HC c8 −1.773 ms vs `tp8k7fo` | superseded by `tp8k8w1f` (b4) → `tp8k8fast2` (b5) for c8/prefill; parity 1.032×/1.032×; c8 agg 1.13× | `notes/51` §5; `lead` 11:04; QM 11:20 |
| **`tp8k7fo` — same-binary control (21 vars)** = c1 17.908 / c8 51.662 / agg 154.853 / prefill 2257.435 / TTFT@4096 1814.449 / S2 1811.95 / P1 63 149.25 — **control, gate GREEN** | **high** — same `.so b3`, tree `5e73433462`, env_sha `56563a5d`; ≡ `tp8k6f` ±0.5 % → no rebuild drift | control row; not adopted (21-var) | `notes/51` §5; QM 11:20 |
| **`tp8k7f` — w1 diagnostic (23 vars = 21 + `MOE_W1_LOOP=8` + HC)** = c1 17.927 / c8 50.247 / agg 159.213 / prefill 2226.686 / TTFT@4096 1839.505 / S2 1841.0 / P1 63 985.8 — **w1 WITHHELD** | **high** — env_sha `e414c066`, gate GREEN; w1 op-level −61.8…−79.0 ms/48L (bitwise; 5 routings −18…−25 %) **reversed in e2e**: prefill −30.75 t/s, TTFT@4096 +25.06 ms, S2 +29.05 ms, P1 +836.55 ms (worse); HC c8 −1.415 (confirms HC) | **w1 NOT adopted** (`a96adcbbb3` stays default-OFF, no revert/rebuild); diagnostic row kept; round-8 in-forward trace | `notes/51` §5; `notes/33` §20/§20.1 |
| **`tp8k7ar` — AR push (24 vars = 21 + HC + `CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1`)** — **boot hung at capture; NO ROW** | **high** — load witness CLEAN (PLE 31–32 s vs 178–185 s eager; loads 164.8–165.3 s cold; lazy line once 10:57:30 TP0 after loads); TP1–7 silent; no capture/KV; `shm_broadcast` 60-s warnings 10:58:29→11:01:29; 420 s timeout; tracebacks benign torchcodec probes; mechanism = lazy 8-rank init only TP0 reaches at capture entry → deadlock | **AR NOT MEASURED / NOT ADOPTED**; push-8 stays default-OFF; round-8 all-rank lockstep init / P2P handle exchange / eager post-load+barrier | `notes/45` §11.7/§11.8; `logs/ab/server-tp8k7ar-8100.log`; QM 11:20 |
| **round-6 `tp8k6f`** = c1 17.942 / c8 51.670 (154.83 agg) / prefill **2260.634** (attach 1811.881 ms) / S2 **1813.25 ms** / P1 **63 230.2 ms** — **round-6 canonical; superseded** | **high** — `.so b2 45e121a9…`; 21-var env; tree `428a312ace`; env_sha `56563a5d`; gate GREEN 09:03:50; T3 w2 −56.6 ms/48L (bitwise) + T2 QSA −22.2 ms/12L = −78.8 → e2e −81.75 S2 (104–108 %); c8 protected by M≥128 gate | superseded by `tp8k7hc` for c8/HC; parity 1.032×/1.031× | `notes/50`; `lead` 09:08; QM 09:12 |
| **`tp8k6fo` — same-binary control (19 vars)** = c1 17.971 / c8 51.580 / prefill 2158.765 / TTFT@4096 1897.382 / S2 1895.0 / P1 66 035.5 — **control, gate GREEN** | **high** — same `.so b2`, 19-var `tp8gdn` env; ≡ `tp8gdn` within ±0.1 % → **no rebuild drift**; used for the clean same-binary Δ (above) | **control row**; not adopted (19-var env) | `notes/50` §3–§4; QM 09:12 |
| **round-5 `tp8gdn`** = c1 17.957 / c8 51.532 (155.24 agg) / prefill **2160.066** (attach 1896.239 ms) / S2 **1895.6 ms** (2160.8 t/s) / TTFT@512 438.257 / P1 **66 009.6 ms** (1985.7 t/s) — **round-5 canonical; superseded** | **high** — `results/scoreboard.csv` row 20; Python-only `07f9ce3d1c`, `.so 66b8fb13` unchanged; env_sha `17f12669`; KV 539,812; gate dedicated GREEN 07:21:07, attach D-only flake waived, retry GREEN 07:21:53; GDN pinned-tile overrides −12.06 ms L1 / −18.55 ms S2 (bitwise); vs `tp8moe`: prefill **+22.16 t/s (+1.04 %) / −19.65 ms TTFT@4096**, S2 −18.55 ms, P1 −568.2 ms | **decode/c8 unchanged**; c8 52.195/52.382/52.476/51.532/51.670 across rows = rebuild/run noise; **parity 0.986×/0.987×**; superseded by `tp8k6f` for prefill | `moerepack` 07:20; `notes/33` §17; `notes/29` §Q; `lead` 07:26 |
| **round-5 L1 — GDN pinned-tile overrides** | `recompute_w_u` BK=BV=32,w4,s2 **−8.27 ms** + `chunk_o` BK=64,BV=64,w4,s2 **−3.66 ms** = **−12.06 ms/×36 GDN layers** (additive −11.93 ≈ −12.06; round-CV 1 %), **bitwise identical** (0/3.15M, 0/98k); direct recompute 0.357 → 0.191 ms/layer; config space swept — w2/w8, BK/BV 128×64…32×64, chunk_o 128/w8/s1/3, chunk_h BV8/32/w2/w8/s1 all worse; kkt/merge64/solve16 no win | **high** — paired A/B 8 rounds × 3 reps (`scratch/gdn_r5/`), raw `results/kernel/moe/gdn-r5-20261215-0720/`; `notes/33` §17 (`07f9ce3d1c`); Python-only (`wy_fast.py` + `gfx906_pin.py` `_OVERRIDES`, startup witness "gfx906: FLA pin overrides active"); unset = byte-for-byte current | **adopted via `tp8gdn`**; mechanism = hardcoded call-arg BK/BV + pinned-first-config override, not autotuner search | `moerepack` 07:20; `notes/33` §17 |
| dense weight-sharing is exhausted | **high** — `wide-gemv` L1 on the real shard mix: 9.38 → 5.07 ms (MULTIVEC), best wide 4.78, fork 4.60; e2e ≤0.5 ms after masking (`notes/43` §9) | a fused *grouped* GEMV could beat the read-once single-shape floor by raising waves (that is lever ②, not ①) | grouped-GEMV L1 then one e2e boot |
| HC Q8 lever is closed (below gate, default-OFF) | **high** — `hc-opt` measured down 1.98×, up geometry-bound, chain −0.10 ms M=4 / −1.91 ms c8; below the 1.5/2 ms gates (`notes/42` §0/§10.5) | a fix path (split down/up + 8-row template, one more build) could reach −2.5…−4.5 ms; not attempted | `notes/42` §10.5 build + e2e |
| prefill ledger (P4 trace, 4096 tok) | **high** — P4 family table (`notes/33` §9): expert 630 (25.8 %), rocBLAS fp16 610 (25.0 %, incl. HC down+inject 354.7 vs 203 L1), QSA 313 (12.8 %), Q8 dense 313 (12.8 %), all-reduce 222 honest (9.1 %), GDN chunked 213 (8.7 %), HC elementwise 94, fills 19 (0.8 %); total 2444 ms honest device time (control 2452.8) | QSA FLOPs: the old notes/33 §9.3 figure (0.52 TF / 1–2 %) was wrong — corrected to 0.78/1.08 TF = 3–4 % (19.34 GFLOP/rank/layer useful); HC 13.7 % was the L1 probe, the engine spends 20.4 %; residual shares are skew-corrected estimates | `notes/49_prefill_attn.md`; notes/33 §9/§10; P4 trace |
| **QSA multi-row prefill kernel — CLOSED NEGATIVE** | **1.02× best** (`rows=10, BN=32, 4 warps, ilp`: 11.16 ms attn + 0.50 mask build = **11.67 ms/layer** vs narrow 11.93; 1.25× needs ≤9.54); 30+ shapes at the exact TP8 4096 shape, baseline re-measured each run; next 10,32,4 1.01×, 5,64,4 / 5,16,4 0.96×, 21,16,4 0.94×; rows 2/4/8 0.5–0.8×, 8-warp 0.37–0.69× | **high** — `notes/49` §7.1 (`182dde67dd`); mechanism: 2.2× fewer wave-instr/M-token cancelled by **17 % vs 36 % issue efficiency** (CU-cycles/M-token 46.5 vs 48.8); 4-warp FMA-dot q-replicated ~235–256 VGPR → 1 program/CU; 7 `s_barrier` + 14 `s_waitcnt lgkmcnt(0)`/tile; DIAG=1/2 unchanged (not memory/mask/gather); 1.33× FLOP overhead inherent; numerics fine (BN=16 bit-identical; BN=32 ≤1.22e-4 vs old) | **+100–190 ms bound does not materialize; not adopted; closed** — needs hand-written HIP/asm flash-attention or a different algorithm (4–8 TF on dense 25.8 GFLOP = 3.2–6.5 ms/layer = 39–78 ms/12 layers); **no engine flag, no e2e boot; QSA prefill lever = adopted narrow tile (11.92 ms/layer, −141…−149 ms); report `fb8b75fff2` / `tp8repack` canonical**; **no config/tile-class lever remains; parity 0.955× stands unless a kernel redesign lands** | `prefill-attn` 06:00; `notes/49` §7.1 `182dde67dd`; `lead` 06:05 |

| **round-4 op/e2e — MoE two-phase loader + HC combine_norm_fast** | **HC `combine_norm_fast`**: 0.627 → 0.364 ms/call, 536 → 749 GB/s (97 % roof), **−24.9 ms** L1 (chain 84.8 → 59.8), **bit-exact**; e2e `tp8hc` **−30.5 ms S2 / −1022.9 ms P1** (+1.34 % prefill) — **ADOPTED**. **MoE two-phase**: in-engine op A/B on `66b8fb13` (flag 0 vs 1): OFF w1 7592.8 / w2 3983.4 / chain 12462.5 µs → 48L 598.2 ms; ON w1 7082.7 (−6.7 %), w2 3903.0 (−2.0 %), chain 11870.7 (−4.75 %) → **−28.4 ms/48L**, bitwise identical; **probe's −19.4 %/−4.5 % was a slow baseline → −76 ms / −60…−80 band / 0.99–1.00× projection WITHDRAWN**; e2e `tp8moe` **+0.91 % prefill / −17.4 ms TTFT@4096 / −13.3 ms S2 / −537 ms P1** — **ADOPTED (hairline miss waived); canonical `tp8moe`** | **high** — `notes/33` §16.1–16.2 (`d83cfd6d74`); `notes/42` §12 (`703d923c35`); `hc-opt` `8ff8970557`; `moerepack` `a1b7c9e9da`; build `logs/moe_build_061053.log`; manifest `scratch/build_manifest_a1b7c9e9da.txt` | **`tp8moe` adopted = final canonical** (HC + MoE two-phase both adopted); parity **0.977× (S2) / 0.976× (attach)** (`tp8hc` 0.968×; `tp8repack` 0.955×); gap ~50 ms; P1 1.14×; pp512 1.36×; decode c1 1.21×; **no further measured lever** — GDN redesign ~80 ms (1–3 TF), QSA hand-written 39–78 ms, MoE w2 redesign; **L1-probe-baseline lesson** recorded; caveat old-vs-rebuilt `.so` | `moerepack` 06:30; `hc-opt` 06:10; `lead` 06:35; §7④ |

| prefill e2e — combined `hc-mmq` (attribution vehicle) + **final bundle `tp8final`** | **bundle prefill**: prefill_4096 **2004.68 t/s**, TTFT@4096 **2043.22 ms** vs control attach 1668.27 / 2455.25 → **+336.4 t/s (+20.2 %), −412.0 ms** (boot-vs-boot +339.7 / −416.8); **hc-mmq** (build#2, attribution): prefill 2017.10 / 2030.64, −427.16 ms boot; decode c8 55.847 / agg 143.25 VOID, c1 23.213 timing valid (HC-layout leak, fixed `e0098e0562`), TTFT@512 528.90 timing on corrupt base; sha `77f688818c`, `.so b4fe2226cb37`, `env_sha 0f74af27` | QSA share **additive-attributed**: HC −124 A/B + QSA −141…−149 L1 + FLA −125 A/B = −390…−398 vs **hc-mmq −427 → 29–37 better** and vs **fixed control −412.0 → 14–22 better**, both → **no masking**; excess = HC/FLA/QSA conservatism/interaction, **not MMQ** — MMQ no-gain, `notes/35` §10; **QSA-alone e2e not separately booted**; bundle prefill/TTFT deltas belong to HC_PREFILL+QSA_PREFILL+FLA (not out_proj/SMALL_M); `hc-mmq` c1/TTFT anomaly = build#2 `.so` batch-8 defect (`notes/33` §13, `notes/99` §19), not prefill flags; QSA share unchanged −141…−149 ms; **`notes/49` final `5914530fad`**; `notes/33` §12–14; `notes/42` §11.6 | `prefill-attn` 02:29/03:00/04:45; `gdn-outproj` 04:15; `notes/47` `9af9aa1094`; `notes/49` `5914530fad` |
| dense repack is available, +3.57 %, default-OFF | **high** — arm measured (`notes/29` §5.2); flag absent from canonical env (`bench/quick_probe.py`, scoreboard env_sha) | a newer build could have changed the kernel; re-check `VLLM_GFX906_Q8_REPACK_MMQ` default | one `quick_probe` boot with the flag |
| MoE bandwidth recovery ≤ +14 % prefill | **medium** — 601 ms at 45–48 % of roof; the wide tile was negative, a two-phase load is untested | the PR #21698 pattern may not transfer to the MoE kernel | L1 probe of `load_tiles_q8_0` on `w1`/`w2` |
| collective line = **trace 6.07 / 7.23 / 11.51 ms**; **99 nodes = 98 ARs + 1 AG** (96 layer ARs + embedding AR idx 0 + PLE AR `model.layers.1.ple` + logits AG idx 98); steady idx 31–97 = 46.2/56.8/97.2 µs, early 1–30 = 75.0/90.9/125.2 µs, idx 0 = 13.3/17.6/13.5 ms raw; 96-chain L1 3.53/4.63/7.57 = transfer floor, skew 2.54/2.60/3.94 | **high** (census fixed by `profile-decode` 01:23 + `ar-fuse` `notes/45` `007aec0b48`); **medium** on the skew split (depends on the `skew` estimator; trace `busy_adj` 22.83/35.56/58.73 is 3–6 % above the unprofiled step) | the collective bucket includes some non-transfer wait, so 6.07 ms overstates pure transfer but is what the device spends; the skew/transport boundary is a modelling choice | push-8: built default-OFF, **e2e not viable as-is** (flag slows host load ~6× even warm, mechanism open), no row → **AR line stays trace-based** (`notes/45` `d01ec75b65`); the last-node census is settled (rev 5.2) |
| **coherent final-binary trace (`tp8prof`, 128-prompt; rev 5.15)** | **high** — boot 04:18:07–04:20:27, `.so ff25938d2c7d`, engine `95bee55420`, csrc `d8c175c0f0`, final ENV + `[1..8]`, KV 592,596, capture 2/2+8/8, teardown clean 04:23:36; F1 1996 / F8 3003 kernels; controls c1 17.986 / c8 50.468; **c1 19.05 busy_adj = 5.93 AR + 13.20 noncol; c8 51.83 = 11.22 AR + 40.50 noncol**; budgets c1 17.99 = 5.93+3.60+2.51+5.95 (465 GB/s), c8 50.47 = 11.22+9.22+3.78+26.24 (270 GB/s); family map hc 11.48, gemm_dense 9.24, norm_elem 5.75, moe 5.28, gdn 4.23, attention 2.67 | **c8 MoE 5.28 is routing-dependent** (identical 128-token prompts coalesce the 8 streams; matrix 512-prompt c8 52.20–52.97 = +1.7–2.5 ms MoE; old 7–8 ms MoE expected for heterogeneous batches); **do not mix 128-prompt trace cells with 512-prompt attach rows** — headline attach 17.867/52.195, map 128-prompt (c1 matches; c8 −1.7 ms routing); family attribution of the 128→512 gap not directly traced (attention +0.08 only); single profiled boot (+F8b repeat) | re-trace at 512-prompt if a heterogeneous/worst-case map is needed; direct route counts would confirm the MoE spread | `notes/35` §11; `notes/99` §18; `logs/tp8final/trace/summary_F1F8.md`; `profile-decode` 04:28 |
| trace family map, build#2 — historical (c1: gemm_dense 6.09, norm_elem 3.42, hc 3.18, moe 1.27, attention 0.93, other 0.84, gdn 0.69, fill 0.24, ple 0.03) |
| **c8 corruption incident (build#2) — RESOLVED; final bundle measured** | **fixed on the reverted build** — build#2 grouped-multivec arm ignored `dst_stride`/`row_offset` → rows 5–8; csrc revert `d8c175c0f0` + rebuild `.so ff25938d2c7d`; `iso-revert` batch-8 coherent (`batch8_ppl` [1.11…1.18]); **final bundle `tp8final`** batch-8 numerics GREEN (b8 PPL [1.072…1.251] ×2, coherence 8/8, prompt PPL 1.2318803027669676), measured c1 17.867 / c8 52.195 / agg 153.27; corrupt rows retired (+1.08 ms c8 shift) | `notes/46` §8; `notes/99`; `notes/47` `9af9aa1094`; `gdn-outproj` 04:15 | timing row now measured; batch-8 coherence gate stays mandatory; single boot per arm | `gdn-outproj`/QM; `notes/46` §8 |
| **final bundle `tp8final`** (attach 04:12:17; round-2 measured; decode-basis) | c1 **17.867**, c8 **52.195**, agg **153.271**, prefill 2004.677, TTFT@512 462.017, TTFT@4096 2043.222; vs control attach 21.484 / 56.642 / 141.238 / 1668.265 / 491.314 / 2455.246: **−3.617 / −4.447 ms, +12.03 t/s, +336.4 t/s, −29.3, −412.0 ms**; ladder c1 17.93 / c8 52.89; churn b1..b8 17.9/24.3/27.5/31.0/41.2/43.6/49.5/50.7; M2 173.84/167.22/167.40, M8 499.73/500.19/500.79, M4 453.16, S4 70.64–70.68 s, P1 70.74–70.90 s | fixed binary `ff25938d` + out_proj rows 1–8 + `SMALL_M=8` + HC/QSA/FLA + two-flag base, `[1..8]`; batch-8 numerics GREEN | **② closed; superseded as canonical by `tp8repack` for prefill; decode-basis/trace env**; attribution: c8 −4.45 = out_proj ≈ −3.4 + SMALL_M ≈ −1.05; c1 −3.62 = out_proj −3.48 + residual −0.14; prefill/TTFT = HC_PREFILL+QSA_PREFILL+FLA; c1 17.87 ≤ 18.5 ✓, c8 52.20 ≤ 52.5 ✓ | `gdn-outproj` 04:15; `notes/47` `9af9aa1094`; scoreboard row `tp8final` |
| **36-call fp16 rocBLAS `Cijk…HHS` = 3.78 / 3.77 / 3.97 ms @c1/c4/c8** (+ 12-call `triton_matmul` 1.35 ms @c8) **= GDN `out_proj`** | **closed / banked** — final bundle `tp8final`: **c1 17.867 ms (−3.62, −16.8 %), c8 52.195 ms (−4.45, −7.9 %), agg 153.27 (+12.03, +8.5 %)** vs fixed control attach 21.484 / 56.642 / 141.238; **attribution: c8 −4.45 = out_proj ≈ −3.4 + SMALL_M ≈ −1.05; c1 −3.62 = out_proj −3.48 + residual −0.14**; batch-8 numerics GREEN; rows-5–8 `_hc_gemv` coherent on a correct base; L1: rocBLAS 3.571 → `_hc_gemv` 1-warp 0.325 ms @c1 / 3.573 → 0.565 ms @c8 (36×99.3 → 15.7 µs = −3.01 isolated); Q8 rejected (26× worse relL2, loses M=8); L1 warps=1 hc-vs-rocBLAS relL2 5.9e-7 @M=1 / 8.0e-6 @M=8, cos 1.00000000; prompt PPL 1.2318803027669676 / forced NLL 0.16043566408468535 bit-identical; **c1 kernel block 9.21 → 5.59–5.60 ms (494 GB/s), c8 33.13 → ≈28.7 (248 GB/s)**; adopt rows 1–8 (`notes/47` `9af9aa1094`; engine `6cf14c8377`; flag default-OFF, bundle env-ON) | attribution is a decomposition, not a per-flag A/B (bundle delta robust); greedy canary not a valid gate here; `--check` applies to control; c8 mask not separately measured (c8 delta robust) | `gdn-outproj` 04:15; `notes/47` `9af9aa1094`; `tp8final` attach row; `notes/99` |
| the c8 step outside dense+HC (~33 ms fixed-control kernel block → ≈28.7 ms bundle) | **medium-high** — trace families (build#2 timing; fixed-base decomposition): gemm_dense 12.44 → ~9.0 after bundle (incl. GDN out_proj 0.57), hc 11.50, moe_expert 7.95, norm_elem 5.32, gdn 4.26, attention 2.75, other 0.83 | **MoE at 8 rows is 7.95 ms, not 20–30 ms** — so `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` is worth ≤~2 ms at c8, not a top lever; the real weight is gemm_dense/HC/norm_elem; c8 trace family map is build#2 (re-trace optional; delta vs fixed control robust) | one fixed-base re-trace if a measured c8 family map is wanted |
| fills closed | **high** — real-path **15 (L1) / 19.1 ms (P4) = 0.6–0.8 % prefill**; P4 sees `FillFunctor<half>` 470×39 µs and no big `FillFunc<int>`; decode trace fill = 0.24 / 0.23 / 0.62 ms (57→152 calls) | a future kernel might add a large fill | P4 trace counts fill bytes |


---

## Appendix A — arithmetic

### A.1 Exact per-rank byte formulas (Q8_0 = 34/32 B/param)

```
experts   = 48 L × 10 routes × (2·96·2560 + 2560·96) × 34/32        = 376,012,800 B
shexp     = 48 × (2·640·2560 + 2560·640) × 34/32                    = 250,675,200 B
gdn       = 36 × (1280·2560 + 768·2560 + 768·2560 + 2·6·2560) × 34/32 = 276,917,760 B
qsa       = 12 × (1536·2560 + 2·256·2560 + 768·2560) × 34/32        =  91,914,240 B
indexer   = 12 × 640·2560 × 2 (BF16)                                =  39,321,600 B
hc        = 48 × 2 × (320·10240 + 10240·336) × 2 B + 2·320·10240·2 B = 1,302,855,680 B
lm_head   = 248320/8 · 2560 × 34/32                                 =  84,428,800 B
router    = 48 × 512·2560 × 4 B (F32)                               = 251,658,240 B
ple       = 12800·2560 × 34/32 (one PLE layer, model.layers.1.ple)   =  34,816,000 B
attn      = 12 × 2048 × 256 × 2(K/V) × 2 B + 12·2·256·2 B           =  25,178,112 B
gdn_state = 2 × 36 × (6·128·128·4 + 3·1280·4)                       =  29,417,472 B
indexer_c = 3072 · D  (D=512 → 1,572,864 B)
TOTAL(D=512) = 2,765,527,200 B = 2637.4 MiB = 3.596 ms @ 769 GB/s
```
Sharding evidence: experts padded 96-col (`notes/23` §2/§6, real-payload L0.5 check);
`ReplicatedLinear` HC (`hyperconnection.py:232-262`), shared expert replicated
(`notes/23` §5a), router `GateLinear(ReplicatedLinear)` (`gate_linear.py:26`), indexer
`index_qk_proj = ReplicatedLinear`, PLE `kv_proj` `disable_tp=True`, lm_head
`ParallelLMHead`/token_embd `VocabParallelEmbedding`, QSA `QKVParallelLinear` with
`num_kv_head_replicas = 8/2 = 4` (`notes/18`), o_proj `RowParallelLinear`, GDN
`MergedColumnParallelLinear([2048,2048,6144])`/`ColumnParallelLinear` (`notes/18` §Residual risk).

### A.2 Correction of the `notes/16` ledger (this is why the old ceiling was wrong)

| component | old note/16 (TP4) | corrected TP4 | corrected **TP8 (shipped)** | what was wrong |
|---|---:|---:|---:|---|
| MoE routed experts | 597.7 | 626.7 | 376.0 MB | correct-ish (real top-k is **10**, not 11; TP4 had no pad) |
| GDN projections | 525.9 | 738.4 | 276.9 MB | TP4 should be 2× the TP8 shard |
| HC | 163.0 | **1289.7** | **1302.9 MB** | assumed Q8 **and** TP-sharded; actually **fp16 and replicated** |
| QSA + indexer | 160.8 | 223.1 | 131.2 MB | — |
| lm_head + token_embd | 322.0 | 168.9 | 84.4 MB | token_embd is one **row** at decode, not a full shard |
| router | 60.1 | **251.7** | 251.7 MB | F32 **replicated** on every rank, not sharded |
| shared expert | 59.9 | 62.7 | **250.7 MB** | replicated at TP8 (mid-block shard) |
| PLE | — | 8.7 | 34.8 MB | replicated `kv_proj` |
| attn gather/state/cache | — | 83.4 | 56.2 MB | depth-terms, not in the old ledger |
| **total** | **1889.4** | **3306** | **2637 MiB** | |
| **ms @ 769 GB/s** | 2.83 | 4.70 | **3.60** | |
| old note's ceiling claim | "353 tok/s @TP4", "~150× above roofline" | — | **278 tok/s @batch1, 1105 @batch8** | the 150× figure counted only 0.5 GB/rank |

The old 2.83 ms / 353 tok/s TP4 number understated the true TP4 ledger by **75 %** (3306 vs
1889 MiB), and the "decode is 150× above its roofline" claim rests on ~0.5 GB/rank instead of
the real 2.77 GB/rank: corrected, batch-1 decode is **6.1× above its HBM roof** and **2.2×
above its AR-constrained practical roof**. Still very far from optimal — but the gap is a
*known list of four levers*, not "everything".

### A.4 All-reduce correction (`ar-fuse`, 2026-12-14 23:55)

8-GPU L1 with the real RCCL TP group (`scratch/ar_fuse_l1.py`; raw `/tmp/pd/ar_fuse_l1.json` →
`results/2026-12-14/`; full write-up `notes/45_ar_fuse.md`). Eager/standalone per-call vs
in-graph chain (96 back-to-back ARs = the 48-layer × 2 decode count; fp16 sum exact, err = 0):

| payload | eager p50 | in-graph per-AR | 96-AR chain |
|---|---:|---:|---:|
| 5 KB (c1) | 88.9 µs | **36.8 µs** | **3.53 ms** |
| 10 KB | 84.1 µs | 37.7 µs | — |
| 20 KB (c4) | 95.2 µs | 48.2 µs | 4.63 ms |
| 40 KB (c8) | 136.6 µs | **78.9 µs** | **7.57 ms** |
| 80 KB | 137.4 µs | 80.3 µs | — |
| 10 MB | 941 µs | — | — |

`notes/30` §2's 96×~68 µs = 6.5 ms is the eager/standalone number: it **overstates c1**
(3.53 ms) and **understates c8** (7.57 ms), because 40 KB RCCL is disproportionately slow
(79 µs vs 37 µs at 5 KB). Consequences folded into §§0, 5, 7-④, 8:
* AR share = **16 % @c1**, 13 % @c4, 13 % @c8;
* non-AR/non-HBM residual = **14.8 / 24.6 / 35.8 ms** → implied effective bandwidth
  187 / 165 / 350 GB/s;
* the 96→48 concat idea is **not implementable** (serial through HC `combine_and_mix`);
  hypothetical 48×10 KB = 1.81 ms @c1, 48×80 KB = 3.86 ms @c8;
* `NCCL_ALGO=Tree` = 83.5 vs 83.8 µs @5 KB (neutral), worse ≥10 KB; `Simple` 137 µs @5 KB —
  **closed dead ends, do not re-test**;
* remaining AR levers: multi-stream overlap (≤3.5 ms @c1, untested) or a faster transport
  (none demonstrated).
**Collective count and real-step budget (`profile-decode` FULL trace, 01:11; `ar-fuse`;
census fixed in `notes/45` `007aec0b48`).**
The graph has **99 nccl nodes = 98 ARs + 1 AG**, aligned with `ar-fuse`: **96 layer ARs** (2 per
layer) + **1 embedding AR at idx 0** (`VocabParallelEmbedding.forward`,
`vocab_parallel_embedding.py:596`; vocab-sharded `token_embd`; the first collective of the step,
**13.3 / 17.6 / 13.5 ms** raw — the launch skew) + **1 PLE AR at `model.layers.1.ple`**
(`common/ngram_embedding.py:182`; 5 KB @c1 / 40 KB @c8) + **1 logits all-gather** (idx 98, grid
`[2,1,1]`, 87.8 / 159.5 / 273.6 µs; 62 KB/rank in, 496 KB out @c1, `logits_processor.py:134`).
(The rev-5 "one more post-model collective" was wrong; the earlier rev-4 static-map draft "97
ARs + 1 AG" omitted the embedding AR.) **The trace supersedes the chain L1 as the real-step AR
budget**: skew-corrected collective bucket **6.07 / 7.23 / 11.51 ms** at c1/c4/c8 (26.6 / 20.3 /
19.6 % of `busy_adj` 22.83 / 35.56 / 58.73), per-index medians **steady idx 31–97 = 46.2 / 56.8 /
97.2 µs; early idx 1–30 = 75.0 / 90.9 / 125.2 µs** (c1 only ~+29 µs over steady; c4/c8 heavier
tails, multi-ms residual skew on nodes 1–2 in some steps; all-node median 46.6 / 58.1 / 97.9 µs);
the first-node raw duration is the **embedding AR's 13.3 / 17.6 / 13.5 ms** launch skew, removed
by the trace's `skew` column. The 23:55 chain L1 (3.53 / 4.63 / 7.57 ms; 36.8 / 48.2 / 78.9 µs)
is therefore the **pure-transfer lower bound**, not the real-step cost: the real step adds
~10–19 µs/call of peer-arrival / compute skew plus the early-node inflation. "The original
6.5 ms was close at c1 and understated c8 (11.5 ms)." **Split: transfer floor + skew
2.54 / 2.60 / 3.94 ms.** Consequences: §5 budget line = 6.07 / 7.23 / 11.51 ms; AR-constrained
ceilings **103 / 320 / 427 tok/s** (c1/c4/c8; c8 386 on the shipped MULTIVEC dense set, and
~350–360 with the measured dense floor). A faster collective removes only the transfer part:
**transport-only ~2.2 ms @c1 / ~5.3 ms @c8**; **optimistically, if a one-shot push also shortens
early-node flag propagation: ~3.1 ms @c1 / ~6.5–7.7 ms @c8** (peer compute/launch skew remains) —
ceilings then **c1 134 / c8 595** (transport-only) and **c1 152 / c8 ~650–725** (optimistic). The
concat idea's hypothetical price at real per-node cost is 48 × 46.6 ≈ 2.2 ms @c1 / 48 × 97.9 ≈
4.7 ms @c8 — still dead (serial chain).

**Push-8 custom AR — built, default-OFF, e2e NOT viable as-is; no A/B row (do not quote a
row).** `notes/45` §5 extends the TP2 push one-shot to 4/6/8 PCIe ranks behind
`VLLM_GFX906_CUSTOM_AR_PUSH=1` (commit `87b5262313`). The warm retry (02:16–02:21) engaged the
custom path at init but the model never loaded: first weight-load phase **178–185 s vs 30–31 s**
in three flag-OFF warm boots, 0/8 `Model loading took` at the 5-min cut → **the flag itself
slows the host load ~6× even warm; mechanism unidentified**; the earlier "cold cache" attribution
is retracted. L1 timing invalid (5 KB eager RCCL 95.9 µs → 851 ms after `import vllm`; in-graph
one-rank spin); operator correctness order-exact / 8-rank-identical / ≤1 ULP. **AR stays
default-OFF; the trace line is the budget.** `notes/45` final `d01ec75b65`.

Caveat: the trace's collective bucket includes some non-transfer wait (peer-arrival skew), so
"6.07 / 11.51 ms" overstates pure kernel transfer but is what rank 0's device actually spends;
the family map is provisional until `ar-fuse`/`profile-decode` confirm the 99-node census.

### A.3 Reproduce

```
python3 notes/37_ledger.py          # (the ~90-line stdlib script that produced §2/§3/§8)
```
Inputs are all in-repo: `scratch/_dump_q8_tensors.txt`, `scratch/gguf_inventory.json`,
the measured constants at the top of this note. No GPU needed.

### A.5 Measurements folded in after the first ledger draft (rev 3, 2026-12-15 00:40)

| measurement | value | source |
|---|---|---|
| dense c8, shipped pre-MULTIVEC (8× re-stream) | 9.38 ms | `notes/43` §9.2, L1 on the real TP8 shard mix, commit `23ce1887bf` |
| dense c8 with `Q8_MULTIVEC=1` (**now shipped**) | **5.07 ms** (−4.31) | same |
| best wide kernel / fork-repacked reference | 4.78 / 4.60 ms | same; **e2e gain over MULTIVEC ≤0.5 ms** → do not land |
| read-once dense floor over the real shard mix | 4.6–5.1 ms (not `0.739 GB / 769 GB/s = 0.96 ms`) | `notes/43` §9.4 |
| why the floor is high | 82 % of dense bytes in N ≤ 1536 shards → 192–384 waves vs ~480 needed; measured 84–151 GB/s there | `notes/43` §9.3 |
| HC c8 path | **2.606 GB, 582 launches, 11.837 ms** (220 GB/s, 29 % of its 3.39 ms byte roof) | `notes/42` §5 |
| HC Q8, first (non-dp4a) kernel | c1 **5.678 → 5.252 ms**, c8 **11.837 → 9.933 ms** | `hc-opt` (lead hand-off) |
| HC Q8 dp4a (expected at rev 3) | −2.5 ms @c1 / −4.5 ms @c8 — **not realised**: final chain measured −0.10 ms M=4 / −1.91 ms c8, below gate (rev-4 table) | `hc-opt`; `notes/42` §10.5 |
| HC fp16 8-row template | **1.34× slower** than 2×4-row chunks (register spill) → ROWS8 only with Q8 | `hc-opt` |
| HC prefill | **335.9 ms = 13.7 %** of the 2455 ms step, fp16 at **60 % of roofline**; Q8 reroute **1.77× slower (595 ms)** → HC Q8 is **decode-only** | `hc-opt` |
| HIP graph node cost (MI50) | **1.26 µs/node (`fill_`), 1.41 (`add_`)** → ~2000 nodes = 2.5–2.8 ms floor | `hc-opt` / lead hand-off |
| `NCCL_ALGO=Tree` @5 KB | 83.5 vs 83.8 µs (neutral), worse ≥10 KB → **closed** | `ar-fuse` 00:15 |
| shipped ladder with MULTIVEC (rev 3) | c5/c6/c8 **55.5/56.2/57.1 ms → 140.1 tok/s** (pre: 57.8/58.4/60.0) — **superseded** by rev 4 `kfusion-gdn`: c8 **55.58 ms → 143.94 tok/s** | `notes/36` §1; `notes/38` |
| withdrawn pricing "12.545 → 7.09/5.57 GB → 316–413 t/s" | assumed dense read once **at the byte roof**; the measured read-once floor is 4.6–5.1 ms over the real shards, so the whole dense lever is ≤4.7 ms e2e and ~90 % is banked by MULTIVEC → **removed from lever ①** (kept here as provenance) | this note |

#### Rev 4 (2026-12-15 01:20) — reconciliation pass

| measurement | value | source |
|---|---|---|
| canonical shipped row (`kfusion-gdn`) | **c1 21.433 ms, c8 55.580 ms, agg 143.94 t/s**, prefill_4096 1666.5, TTFT@512 492.6, KV 584,612; env = `Q8_MULTIVEC=1` + `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` | `results/scoreboard.csv` row 5; `notes/38`; `notes/29` Annex B |
| GDN grouped MMVQ win | L1 −0.51 ms c1 / −1.93 ms c8; e2e **−0.54 / −1.29 ms**, agg 140.7→143.94 | `notes/46` §0; `notes/38` |
| grouping levers closed | only one same-activation dense group exists (4 GDN in-proj); MoE 144→96 dropped (0.06–0.18 ms); launch inventory ≈1.2–1.5 k c1 / 1.5–1.8 k c8; smallest real GEMV node 3.74 µs | `notes/46` §0.1/§0.5 |
| `hc-opt` final Q8 chain | down-proj **1.98×** (27.9→14.1 µs); up-gate geometry-bound (fp16 25.2 vs Q8 33.1/35.7 µs); chain **−0.10 ms M=4 / −1.91 ms c8** → below gate, **default-OFF**; Q8 c8 bytes 2.606→**0.692 GB** | `notes/42` §0/§10.5 |
| prefill ledger (2457.8 ms, 4096 tok) | expert MoE **601 ms = 24.5 %**; HC fp16 **335.9 ms = 13.7 %**; Q8 dense ~240 = 9.8 %; fills ~15 = 0.6 %; **residual ~1260 ms ≈ 51 %** pending P4 | `notes/33` §8.4b |
| wide-token-tile MoE kernel | measured negative **1.11–1.43× slower** at every M, bitwise identical, no e2e boot | `notes/33` §4 |
| dense two-plane repack | **+3.57 % prefill** (2454.7→2370.0 ms; P1 +3.03 %), **default-OFF**, `VLLM_GFX906_Q8_REPACK_MMQ` — **not in the canonical env** | `notes/29` §5.2; `bench/quick_probe.py` |
| MoE bandwidth recovery | 601 ms at 45–48 % of roof → **~350 ms / ≤ +14 % prefill** ceiling, **not attempted**; `w2` (K=96) 349 GB/s is the worse half | `notes/33` §6/§8.4 |
| fills | real-path **~15 ms = 0.6 %**; retraction: `/tmp/p8d` "220 fills × 0.326 ms" is the 2-layer dummy (`qwen4exp-dummy`), the real 48-layer trace has zero `FillFunc` | `notes/33` §3.4/§5/§8.4; `notes/27` §6 |
| collectives (rev-4 draft) | **97 ARs** (96 + PLE at layer 0) + **1 logits all-gather** outside → **3.6/4.8/7.8 ms** — static-map draft; **corrected in rev 5.2: 98 ARs + 1 AG** (adds the embedding AR at idx 0; PLE at `model.layers.1.ple`) | `notes/45` §0.1; `007aec0b48` |
| push-8 custom AR | **pending**; L1 invalid (eager 5 KB RCCL 95.9 µs → 851 ms after `import vllm`; in-graph one-rank spin); env-ON boot decides | `notes/45` §7/§8; lead hand-off 01:00 |

#### Rev 5 (2026-12-15 01:35) — FULL-graph trace supersedes the chain L1 as the real-step collective budget

| measurement | value | source |
|---|---|---|
| nccl nodes/step | **99 = 98 ARs + 1 AG** = 96 layer ARs + **embedding AR (idx 0, 13.3 / 17.6 / 13.5 ms raw)** + **PLE AR (`model.layers.1.ple`)** + logits all-gather (idx 98, grid `[2,1,1]`, 87.8 / 159.5 / 273.6 µs) — rev 5.2 correction; the "one more post-model collective" of rev 5 was the embedding AR | `profile-decode` 01:23; `ar-fuse` 02:15; `notes/45` `007aec0b48` |
| skew-corrected collective bucket | **6.07 ms @c1 (26.6 % of busy_adj 22.83 ms), 7.23 @c4 (20.3 %), 11.51 @c8 (19.6 %)** | same |
| per-index medians | **steady idx 31–97 = 46.2 / 56.8 / 97.2 µs; early idx 1–30 = 75.0 / 90.9 / 125.2 µs** (c1 only ~+29 µs; c4/c8 heavier tails, multi-ms residual skew on nodes 1–2); all-node 46.6 / 58.1 / 97.9 µs; **idx 0 embedding AR = 13.3 / 17.6 / 13.5 ms** (launch skew, removed) | `profile-decode` 01:23; `ar-fuse` 02:15 |
| chain L1 (96 ARs in one graph) | 3.53 / 4.63 / 7.57 ms; 36.8 / 48.2 / 78.9 µs — **transfer-only lower bound**, not the real-step cost | `ar-fuse` 23:55, §A.4 |
| transport vs skew | trace = transfer floor + **skew 2.54 / 2.60 / 3.94 ms**; faster collective removes only ~2.2 ms @c1 / ~5.3 ms @c8 of transfer; skew = separate stream-ordering/replay-alignment lever | `ar-fuse` `notes/45` §4/§9; this note §5/§7③ |
| trace family map @c1 | collective 6.07, gemm_dense 6.09, norm_elem 3.42, hc 3.18, moe_expert 1.27, attention 0.93, other 0.84, gdn 0.69, fill 0.24, ple 0.03 (sum 22.76 ≈ 22.83; 1996 kernels) | trace; provisional |
| trace family map @c4 | collective 7.23, gemm_dense 8.28, hc 5.76, norm_elem 4.09, gdn 3.99, moe_expert 3.48, attention 1.70, other 0.79, fill 0.23, ple 0.04 (2236 kernels) | trace; provisional |
| trace family map @c8 | collective 11.51, gemm_dense 12.44, hc 11.50, moe_expert 7.95, norm_elem 5.32, gdn 4.26, attention 2.75, other 0.83, fill 0.62, moe_route 0.38, ple 0.04 (2787 kernels) | trace; provisional |
| component ratios vs byte roof (trace, c1) | **HC 3.18 vs 1.694 = 1.9×**; **routed experts 1.27 vs 0.489 = 2.6×** — the eager 7–9× ratios were launch overhead | this note, §5.1 |
| 36-call fp16 rocBLAS `Cijk…HHS` | **3.78 / 3.77 / 3.97 ms** fixed across c1/c4/c8 (105–110 µs/call); + 12-call `triton_matmul` 1.35 ms @c8; 36/12 = GDN/QSA layer counts → likely o_proj/out_proj on fp16 rocBLAS; **attribution pending** | trace; `profile-decode` |
| revised budget | c1 21.433 = 6.07 + 3.60 + 2.6 + **9.17** (302 GB/s); c4 34.53 = 7.23 + 5.28 + 2.6 + **19.42** (209 GB/s); c8 55.58 = 11.51 + 9.22 + 2.8 + **32.05** (221 GB/s). ar-fuse's 27.76 c8 residual charges the pre-MULTIVEC 16.31 ms byte set; the shipped 7.094 GB → 9.22 ms → residual 34.85 | this note, §5 |
| AR-constrained ceilings | **c1 103 tok/s, c4 320, c8 427** on the ideal byte set; **386** on the shipped MULTIVEC dense set (8/(9.22+11.51)); ~350–360 with the measured dense floor (chain floor would say 140 / 404 / 540) | this note, §8 |
| push-8 custom AR | **NOT VIABLE as-is; no A/B row** — built default-OFF (`87b5262313`); warm retry 02:16–02:21 engaged the custom path but the first weight-load phase took **178–185 s vs 30–31 s** flag-OFF (0/8 loaded at 5-min cut); flag slows host load ~6× even warm, mechanism open; L1 invalid; operator correctness order-exact/8-rank-identical/≤1 ULP | `ar-fuse` 02:55; `notes/45` `d01ec75b65` |

#### Rev 5.2 (2026-12-15 02:20) — 99-node census corrected; per-index medians; optimistic push ceiling

| item | value | source |
|---|---|---|
| census | **99 = 96 layer ARs + embedding AR (idx 0) + PLE AR (`model.layers.1.ple`) + logits AG (idx 98, grid `[2,1,1]`) = 98 ARs + 1 AG** | `profile-decode` readout 01:23; `ar-fuse` 02:15; `notes/45` `007aec0b48` |
| what was wrong in rev 5 | "1 more post-model collective" is the **embedding AR at idx 0** (`VocabParallelEmbedding.forward`, `vocab_parallel_embedding.py:596`, vocab-sharded `token_embd`); PLE is at **`model.layers.1.ple` (layer 1)**, not layer 0; rev-4's "97 ARs + 1 AG" was a static-map draft that omitted the embedding AR | same |
| idx-0 skew | embedding AR raw = **13.3 / 17.6 / 13.5 ms** median @c1/c4/c8 — the launch skew removed by the trace's `skew` column | `profile-decode` 01:23 |
| per-index medians | steady **idx 31–97 = 46.2 / 56.8 / 97.2 µs**; early **idx 1–30 = 75.0 / 90.9 / 125.2 µs** (c1 only ~+29 µs; c4/c8 heavier tails, multi-ms residual skew on nodes 1–2 in some steps); all-node 46.6 / 58.1 / 97.9 µs | same |
| optimistic push ceiling | transport-only stays ~2.2 ms @c1 / ~5.3 ms @c8; **optimistic (one-shot push also shortens early-node flag propagation): ~3.1 ms @c1 / ~6.5–7.7 ms @c8**; peer compute/launch skew does not go away | `ar-fuse` 02:15; `notes/45` |
| ceilings if a faster collective existed | transport-only → **c1 134 t/s, c8 595 t/s** (ideal byte set); optimistic → **c1 152 t/s, c8 ~650–725 t/s** — **potential only** (push-8 not viable as-is, no row); the budget stays on the trace line | this note §7③/§8 |

#### Rev 5.3 (2026-12-15 02:05) — P4 prefill ledger, QSA FLOP correction, `Cijk` attributed

| item | value | source |
|---|---|---|
| P4 prefill family table | honest 2444 ms (control 2452.8): expert MoE **630 = 25.8 %**, rocBLAS fp16 **610 = 25.0 %** (HC down+inject 354.7 + up 145.1 = 499.8; router 46.3; GDN out_proj 40.8; shexp fp16 23.1), QSA **313 = 12.8 %**, Q8 dense **313 = 12.8 %**, all-reduce **222 = 9.1 % honest** (raw 560.6 skew), GDN chunked **213 = 8.7 %**, HC elementwise 94 = 3.8 %, fills 19 = 0.8 % | `profile-decode` P4, `notes/33` §9, `notes/35`; workspace synced to the fork |
| QSA sparse attention corrected | 19.34 GFLOP/rank/layer useful (25.8 all-pairs), 232/310 GFLOP/rank/prefill; **0.78 TF useful / 1.08 TF padded = 3–4 % of the 26.4 TF fp16 roof** (785/1080 GF/s), issue efficiency ~17 %, spill-bound; **295.8 ms = 12.1 %** of prefill; **rev 5.5: 1.99× launch-config ceiling, ~1.99× achieved on the kernel (L1); e2e: combined-boot −427 ms (rev 5.6), QSA-alone not separately booted** — 11.92 ms/layer @1.62 TF/557 GB/s vs 23.9 base; e2e −141…−149 ms = 5.8–6.1 % → ~1765–1775 t/s alone; remaining headroom ~100–190 ms = multi-row masked kernel (`notes/49` §7) | `prefill-attn` 02:00/02:35; `notes/49`; old `notes/33` §9.3 (0.52 TF / 1–2 %) was wrong — dropped the PV dot, used the 8-rank upper bound |
| HC down+inject call form | engine 3.66 ms/mix (rocBLAS `MT128x64x16`) vs L1 2.12 ms/mix (13.3 TF, 50 % roof) → **−147 ms P4/L1 ceiling**; **moerepack's A/B measured −124 ms** (`VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1`, 0.84× of ceiling); `up` 1.51 vs 1.38 | `notes/33` §9.4; P4 trace; moerepack A/B |
| `Cijk` 36-call GEMM attributed | **GDN `out_proj`**; cause = stale shape allowlist in `gguf.py:1155` (TP2/unsharded shapes only) so TP8 `(2560,768)` stays on `x @ w.T` at 37 GB/s; fix = fp16 row-GEMV behind `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV` (default-OFF); L1 row in rev 5.4; **e2e row in rev 5.9** | `gdn-outproj`, `notes/47` |
| prefill levers ceiling | **combined boot (running): HC −124 (A/B) + QSA −141…−149 (L1) → ≈ 2185 ms → ~1870 t/s (1830–1880)**; + GDN chunked −190 + dense repack +88 → ~1905 ms → **~2150 t/s (≈0.98× llama.cpp's 2190)**; MoE bandwidth (≤+14 %) on top; c1 unchanged, c8 = MMQ arm only | this note §7④; `prefill-attn`/QM 02:35 |

#### Rev 5.4 (2026-12-15 02:25) — GDN `out_proj` L1 row (`gdn-outproj`; e2e pending)

Kernel L1, real `blk.{0,1,2,4}.ssm_out` weights, 36-call chain of distinct tensors, CUDA-graph
replay, rank 0 (`bench/gdn_outproj_l1.py`):

| arm (ms/step) | M=1 | M=2 | M=4 | M=8 |
|---|---:|---:|---:|---:|
| rocBLAS fp16 (current engine path) | 3.571 | 3.572 | 3.571 | 3.573 |
| **`_hc_gemv` 1-warp (chosen)** | **0.325** | 0.343 | 0.418 | **0.565** |
| `_hc_gemv` default 4-warp ladder | 0.390 | 0.398 | 0.496 | 1.566 |
| Q8 block-permuted MMVQ (candidate a, **rejected**) | 0.291 | 0.405 | 0.471 | 1.052 |

* rocBLAS = 99.2 µs/call; matches the trace's 3.78/3.97 ms (L1 36-chain is 0.94×@c1 / 0.90×@c8
  of in-engine → no extra mask factor at c1).
* 4-warp M=8 wide kernel is 2.8× slower (1.566 vs 0.565) → **shape-keyed 1-warp override for
  `(2560,768)`**. Q8 loses at M=8 (29.2 vs 15.7 µs/call; MMVQ re-reads weight per row) and is
  26× worse on relL2 → rejected.
* Numerics vs fp64 gold: rocBLAS relL2 2.07–2.11e-4; `_hc_gemv` ≡ rocBLAS (hc-vs-rocblas relL2
  7e-6…1.6e-5, cos 1.00000000, max_abs ≤4.9e-4); Q8 relL2 5.3–5.5e-3 (26× worse).
* **Ledger model**: out_proj 3.78 → 0.33 ms @c1, 3.97 → 0.57 ms @c8 → **−3.45 ms c1 / −3.40 ms
  c8 → expected c1 17.98 ms (55.6 t/s), c8 52.18 ms (153.3 t/s aggregate)**; ±0.15 ms noise
  until the env-ON boot. Gate: c1 ≤18.5, c8 ≤52.5; PPL/NLL + `--check` in the boot row.
  Prefill GDN out_proj stays rocBLAS fp16 (40.8 ms = 1.7 % of prefill).

#### Rev 5.5 (2026-12-15 02:35) — QSA launch-config L1 (1.99×), combined prefill boot

| item | value | source |
|---|---|---|
| QSA launch-config L1 | narrow `block_n=16, num_warps=1` **+ `amdgpu-sched-strategy=iterative-ilp`**: **11.92 ms/layer, 1.62 TF, 557 GB/s** vs 23.9 ms base → **1.99× / −47.8 %** (second run 23.43 → 11.93 = 1.96×). **1.99× launch-config ceiling; ~1.99× achieved on the kernel (L1); e2e: combined-boot −427 ms (rev 5.6), QSA-alone not separately booted** | `prefill-attn` 02:35; `notes/49` §6–§7 |
| QSA expected e2e | **−141…−149 ms** (12 × 11.8–12.4) = **5.8–6.1 %** of the 2455 ms prefill; alone → prefill_4096 **1666 → ~1765–1775 t/s**; remaining headroom up to ~100–190 ms = multi-row masked kernel (`notes/49` §7), not launch config | same |
| HC call-form measured | moerepack A/B **−124 ms** with `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` (0.84× of the P4/L1 −147 ms ceiling) | moerepack A/B |
| combined prefill boot | two-flag base + `VLLM_GFX906_QSA_PREFILL_NARROW=1` + `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` + `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64`; e2e delta = combined HC+QSA (+MMQ if it helps prefill); additive-with-L1 attribution: HC −124 + QSA −141…−149 → **predicted ≈ 2185 ms → ~1870 t/s (range 1830–1880)**; c1 unchanged; c8 = MMQ arm only (QSA/HC rules prefill-gated by construction) | QM/`prefill-attn` 02:35 |
| with GDN chunked + dense repack | −190 (ceiling) + 88 → ~1905 ms → **~2150 t/s ≈ 0.98× llama.cpp's 2190**; MoE ≤+14 % on top | this note §7④ |

#### Rev 5.6 (2026-12-15 02:45) — combined prefill `hc-mmq` row measured

| item | value | source |
|---|---|---|
| `hc-mmq` combined row (attach 18:28:18 + 18:26:23; sha `77f688818c`, `.so b4fe2226cb37`, `env_sha 0f74af27`, dirty 0) | c1 **23.213**, c8 **55.847**, agg **143.25**, prefill_4096 **2017.10 t/s**, TTFT@4096 **2030.64 ms**, TTFT@512 **528.90** | `prefill-attn` 02:29 |
| control `kfusion-gdn` | 21.433 / 55.580 / 143.94 / 1666.53 / 2457.80 / 492.57 | scoreboard |
| Δ | c1 **+1.78**, c8 +0.27, agg −0.69, prefill **+350.6 t/s (+21.0 %)**, TTFT@4096 **−427.16 ms (−17.38 %)**, TTFT@512 +36.3 | same |
| additive check | HC −124 (A/B) + QSA −141…−149 (L1) + FLA −125 (A/B) = −390…−398; measured −427 → **29–37 ms better → no masking**; QSA share −141…−149 ms = 5.7–6.1 % of 2457.80 (5.8–6.1 % of 2444); **QSA-alone e2e not separately booted**; excess is HC/FLA/QSA conservatism/interaction, **not MMQ** (MMQ no-gain, `notes/35` §10) | same; `notes/49` `e49d5de655` |
| QSA flag boundary | `base_programs > 512` only (prefill ≥513 fp16 gs 3/6); real-entry dispatch: env 0 = 23.905 ms/layer bit-identical to base, env 1 = 11.962 ms/layer; inert at c1/c8 (≤8 rows) and T=512 | same; `notes/49` |
| decode caveat | combined-arm c1 +1.78 / TTFT@512 +36.3 / c8 +0.27 attributed **by exclusion** to non-QSA flags (HC prefill layout / FLA chunk_h / MMQ arm / E grid); isolation pending; expected QSA-alone c1/c8/TTFT@512 = control; **shipped base stays `kfusion-gdn`** | same |
| path to llama.cpp parity | 4096/2190 = 1870 ms ⇒ −160 ms from the 2030.6 ms anchor: repack (−88 measured) + ~38 % of GDN-chunked ceiling (−72) → parity; GDN alone at ~84 % of its −190 ms ceiling → parity; both ceilings → **1753 ms → 2337 t/s (1.07×)** | this note §7④ |

#### Rev 5.7 (2026-12-15 02:55) — push-8 final: no row, AR stays trace-based

| item | value | source |
|---|---|---|
| push-8 retry #2 | warm cache verified (`Cached` 196–197 GB); custom path engaged at init 02:17:02–03; **first weight-load phase 178–185 s vs 30–31 s** in three flag-OFF warm boots (`kfusion-gdn`, `pdprof`, `hc-mmq`); full load 54–78 s; 0/8 `Model loading took` at the 5-min cut | `ar-fuse` 02:55; `notes/45` `d01ec75b65` §8 |
| verdict | **e2e not viable as-is; AR stays default-OFF**; the flag itself slows host load ~6× even warm (mechanism unidentified); "cold cache, not the flag" retracted; L1 timing invalid; operator correctness order-exact / 8-rank-identical / ≤1 ULP; commit `87b5262313` | same |
| ledger consequence | **no A/B row → §7③/§8/A.5 keep the AR line trace-based** (6.07 / 7.23 / 11.51 ms; floor 3.53 / 4.63 / 7.57 ms; skew 2.54 / 2.60 / 3.94); potential ceilings (transport 2.2 / 5.3 ms; optimistic 3.1 / 6.5–7.7 ms) remain potential only; c8 427 / 386 / 350–360 and c1 103 unchanged | this note §7③/§8 |

#### Rev 5.8 (2026-12-15 03:00) — `notes/49` final; attribution, basis and isolation closed

| item | value | source |
|---|---|---|
| note 49 final | `9cad80af02` (code+test+note), docs-only `bb56248d27` (§5 dispatch check + §6.1 e2e), `e49d5de655` (wording); workspace == docs; tree clean; `git diff a154805d8d..HEAD -- csrc` empty | `prefill-attn` 03:00 |
| attribution correction | the **29–37 ms** by which measured −427 beats the additive −390…−398 is **HC/FLA/QSA conservatism/interaction, not MMQ** — the MMQ arm measured **no-gain** for prefill (`notes/35` §10). Additive check itself unchanged (HC −124 A/B + QSA −141…−149 L1 + FLA −125 A/B; no masking) | same |
| basis | 12.1 % = **295.8 / 2444 ms** honest device time; e2e deltas on the **unprofiled TTFT control 2457.80 ms**: −427.16 ms = **−17.38 %**; QSA −141…−149 ms = **5.7–6.1 % of 2457.80** (5.8–6.1 % of 2444) | same; `notes/35` §9 |
| isolation | **no isolation boot as of 02:35** (board moved to `gdn-outproj-boot` at 02:31:22); `hc-mmq` row unchanged and is the row quoted; a future boot only names the non-QSA c1/TTFT@512 culprit and updates `notes/49` §6.1 only if it changes the combined row; §1/§9/A.5 not held | same |
| base | combined arm **not adopted**; shipped base stays `kfusion-gdn` (21.433 / 55.580 / 143.94) | `notes/49` `e49d5de655` |

#### Rev 5.9 (2026-12-15 03:05) — GDN `out_proj` e2e measured (`gdn-outproj` row) — **c8/agg VOID per rev 5.10; c1 17.952 stands**

Arm boot: two-flag base + `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1`, canonical `[1..8]` grid, HEAD
`08cccc14e9`, `.so b4fe2226cb37`, `env_sha 935ef39f`, KV 588,160, dirty 0; 1 boot, row
`gdn-outproj` in `results/scoreboard.csv`; attach replicate in parentheses.

| quantity | `kfusion-gdn` control | **arm** | Δ |
|---|---:|---:|---:|
| step_c1_ms | 21.433 | **17.952** (17.954) | **−3.48 (−16.2 %)** |
| step_c8_ms | 55.580 | **52.314** (52.292) | **−3.27 (−5.9 %)** |
| agg_c8_tok_s | 143.94 | **152.92** (152.99) | +8.98 (+6.2 %) |
| prefill_4096_tok_s | 1666.5 | 1664.6 (1669.2) | unchanged |
| ttft_512_ms | 492.6 | 493.5 (499.2) | unchanged |

* **L1→e2e mask: 1.01 @c1, 0.96 @c8.** c1 lands on the 17.98 model; c8 is 0.14 ms short of the
  52.18 model because the isolated 36-chain under-prices in-engine out_proj at 0.90× (L1 rocBLAS
  3.573 vs trace 3.971) — trace-bounded saving 3.97→0.57 = −3.40 model vs −3.27 measured.
* **Budget after the fix**: kernel block **9.17 → 5.69 ms @c1** (486 GB/s), **32.05 → 28.78 ms @c8**
  (246 GB/s); step = 6.07 + 3.60 + 2.6 + 5.69 = 17.95 @c1; 11.51 + 9.22 + 2.8 + 28.78 = 52.31 @c8.
  Practical **c1 17.952 ms (55.7 t/s)**, **c8 52.314 ms (152.9 t/s aggregate)**. AR-constrained
  ceilings / byte floors do not move (427 / 386 / ~350–360; c1 103).
* **Numerics**: prompt PPL 1.2318803027669676 and forced NLL on A's canary 0.16043566408468535
  **bit-identical to reference** (0.00 % rel) → prefill / teacher-forced path unchanged; L1
  hc-vs-rocblas relL2 7.4e-6…1.6e-5, cos 1.00000000, max_abs ≤4.9e-4 (≈1 fp16 ulp).
* **Gate notes**: decode c1 greedy canary vs old-A first-div 49 (match 39.8 %) is not a valid gate
  here (old-A = old `.so` `7d9d98fe` + pre-GDN env); the only current-build canary (`hc-mmq`) is
  contaminated by the HC-layout decode leak (div 27); no clean-base canary was taken (isolation
  boot skipped). c8 intra-stream identical False = control A also False (diagnostic only,
  `notes/44` §2 gate 4). No second clean control boot: pre-registered borderline rule
  (c1 18.4–18.7 / c8 52.4–52.6) did not fire. `--check` is pinned to reference windows and is
  expected to fail on the lower-c1 arm (applies to control).
* **Attribution note**: `hc-mmq`'s c1 23.19 was the **HC-layout flag leaking into decode** (fixed
  by hc-opt M-gate `e0098e0562`), **not the `[1..8]` grid** — the clean base+grid arm at 17.952
  proves base+grid is clean.
* **Commits**: engine `6cf14c8377` (`gguf.py` gate+helper, `envs.py` flag default 0,
  `low_latency_gemm.py` `_THIN_GEMV_WARPS={(2560,768):1}`), note `a5bf2da72e` (docs +
  `notes/47`, parent `55ffcd75f5`); `notes/47` is synced workspace↔fork (502 lines) and carries
  the full mechanism / L0 / CPU / L1 / e2e tables + adopt recommendation.

#### Rev 5.10 (2026-12-15 03:15) — c8 VOID: batch-8 corruption on the build#2 base; ② c1 banked

| item | value | source |
|---|---|---|
| incident | every build#2 (`.so b4fe2226cb37`, csrc `f81b1bc04b`) two-flag-boot c8 decode = garbage (batch8 PPL 1.7–92, degenerate texts); c1–c4 and prompt PPL bit-clean; old-A (`.so 7d9d98fe`, pre-build#2) coherent at c8 | `notes/99`; `notes/46` §8; `notes/47` §6.4 |
| affected boots | `hc-mmq`, `gdn-outproj`, `qsa-maxm` (no out_proj/MMQ/HC flags), `iso-legacy` (legacy `[1,2,4,8]` grid), `iso-fix`, `iso-nogdn` (build#2 + MULTIVEC only) → exonerates `[1..8]` grid, out_proj flag, `GDN_GROUPED` alone | same; `gdn-outproj` 03:07 |
| root cause | build#2 csrc grouped-multivec arm is shared with the grouped/sharded-same-type dispatch and **ignores `dst_stride`/`row_offset`** → GDN in-proj rows 5–8 scrambled, env-independent; kernel arithmetic fine (isolated bit-identical), defect in the model-path output handling | `d8c175c0f0` + `notes/99` |
| fix | csrc revert `d8c175c0f0` + rebuild (in progress); earlier Python-only `95bee55420` necessary but not sufficient; batch-8 coherence gate mandatory from now on | `notes/46` §8; `gdn-outproj` 03:07 |
| **VALID** | **c1 17.952 ms (−3.48, −16.2 %; attach 17.954)**; prefill 1664.6 / TTFT 493.5; L1 warps=1 numerics hc-vs-rocBLAS relL2 5.9e-7 @M=1 / 8.0e-6 @M=8, cos 1.00000000; dispatch gate; **c4** | `gdn-outproj` 03:07; `notes/47` `acca6ffce1` |
| **VOID** | c8 52.314 (−3.27), agg 152.92 (+9.0), c8 kernel block 28.78 / 246 GB/s, "c8 arm 0.19 ms margin", **and control c8 55.580** (`kfusion-gdn`, build#2) + the 01:11 trace's c8 column (same `.so`) — all timing-only on a corrupt-output base; c8 latency comparisons vs 55.580 inadmissible until fixed-base control | same; `notes/35` |
| fixed-base expectation | control c8 ≈**56.2–58 ms** (note 46 §8 guard-only 56.2–56.4; `gdn-outproj` 57.4–58 with grouped GDN rows 5–8 disabled ≈ +1.9 ms and buggy dispatch arm removed); arm ≈**54.1–54.7 ms** → **c8 delta ≈ −3.3 ms** (L1-bounded −3.40) if batch-8 numerics clean; 52.5 gate re-based; fixed-base arm+control rows pending (`notes/47` §6.6) | `notes/47` §6.6; `notes/46` §8 |
| ② headline now | **c1 17.952 ms banked (coherent); c8 VOID pending fixed-base control**; adopt c1, hold c8 (`notes/47` `acca6ffce1`/`dc2ee21166`) | this note |

#### Rev 5.11 (2026-12-15 03:20) — fixed-base control measured: corruption FIXED; c8 56.66

| item | value | source |
|---|---|---|
| fixed-base control (`iso-revert`) | HEAD `60e6e66ce5`, `.so ff25938d2c7d`, `env_sha 9f208440`, KV 584,168, dirty 0, boot 03:05:29, `[1..8]`: **c1 21.478 (attach 21.484), c8 56.66 (attach 56.642), agg 141.19, prefill 1665.0, TTFT@512 493.2** | `gdn-outproj` 03:17; `results/scoreboard.csv` row `iso-revert` |
| batch-8 numerics | **coherent** — `batch8_ppl` [1.11, 1.14, 1.13, 1.27, 1.23, 1.15, 1.16, 1.18], coherent English c8 texts; prompt PPL 1.23188, b1 1.17 (`logs/reval2/numerics-iso-revert.json`) | same; `notes/99` |
| corrupt vs fixed | corrupt-base `kfusion-gdn` c8 55.580 **retired**; fixed-base 56.66 = **+1.08 ms**; c1 21.433 → 21.478 (same rows-1 path) | same |
| arm on fixed build (expected, pending row) | **c8 ≈53.3–53.4** (56.66 − 3.27…−3.40; trace-bounded −3.40 → 53.26), **c1 ≈17.95–18.0** (control 21.478; old 17.952 on same rows-1 path), **agg ≈149–150 t/s**, prefill/TTFT unchanged — pending fixed-build arm row + batch-8 numerics gate | `gdn-outproj` 03:17; `notes/47` §6.6 |
| c8 trace / family map | 01:11 trace is build#2 → c8 column timing-only; +1.08 ms lands in c8 kernel block (32.05 → ≈33.1 est.); **re-trace optional — delta vs fixed control is the robust number** | `notes/35`; this note §5 |
| ② status | **c1 17.952 banked (coherent); c8 re-bank pending the fixed-build arm row**; c8 control 56.66 measured, corruption fixed | this note |

#### Rev 5.12 (2026-12-15 03:30) — final-bundle batch-8 numerics GREEN; timing pending

| item | value | source |
|---|---|---|
| matrix attempt-1 | stopped 03:25 on a **harness path bug** (`reval2_numerics` → `logs/reval2/numerics-final.json`; gate looked in `logs/tp8final/`) — **not numerics**; archived `logs/tp8final/boot1-gatepath-bug/` | `gdn-outproj` 03:28 |
| numerics re-run on actual data (`numerics_gate.py`) | **GREEN** — prompt_ppl **1.2318803027669676** (identical to reference); batch-1 decode PPL **[1.1195, 1.1195]** (= old arm 1.11947); **batch-8 decode PPL [1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118] ×2** (healthy control 1.00–1.35; corrupt 2.5–93); first divergence [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61] (3–64 ✓); coherence 8/8; bench/ppl b1 1.3732, b8 1.3119–1.3732 | same |
| bundle | fixed binary `ff25938d` + out_proj rows 1–8 + `SMALL_M=8` (shared-weight small-M GEMV to 8 rows) + `HC_PREFILL` + `QSA_PREFILL` + `FLA` + two-flag base, `[1..8]` | same |
| what it validates | c8 corruption is gone; **`_hc_gemv` at rows 5–8 on a correct base is coherent** → the out_proj rows-5–8 c8 claim is **e2e-validated numerically**; only the **timing row** is pending | same |
| expected timing | bundle c8 ≈**52.3–52.4 ms** (control 56.66 − out_proj ≈3.3 − SMALL_M ≈1.0), **agg ≈153 t/s**; attribution (out_proj vs SMALL_M) from the measured row; attempt 2 relaunched 03:26 | same; `notes/47` §6.6 |

#### Rev 5.13 (2026-12-15 03:35) — early bundle timing (ladder/churn; attach row pending)

| item | value | source |
|---|---|---|
| gate | **GREEN** at 03:31:27 (path fix worked); numerics as rev 5.12 | `gdn-outproj` 03:35 |
| ladder (S1 512/256, 2 reps) | **c1 tpot 17.97 / 17.89 ms (median 17.93)**; **c8 tpot 52.92 / 52.86 ms (median 52.89)**; c8 agg ladder 130.5 t/s (tokens/wall) — quick_probe formula 8/c8_ms ≈ **151 t/s** expected | same |
| churn b1..b8 (2 reps) | **17.9 / 24.3 / 27.5 / 31.0 / 41.2 / 43.6 / 49.5 / 50.7 ms** (pure-decode 8-stream step; old corrupt sched-E b8 ≈55.7–55.9, b1 ≈21.8) | same |
| vs fixed control (`iso-revert` 21.478 / 56.66) | **c1 −3.55 ms (−16.5 %); c8 −3.77 ms (−6.7 %)** | same |
| attribution | **out_proj ≈ −3.4 ms** (trace-bounded 3.971 → 0.565; in-engine/L1 factor) + **SMALL_M ≈ −0.37 ms** (residual; corrupt-base qsa-maxm-vs-kfusion-gdn showed −1.0, so smaller on the fixed base/in the bundle); **c8 delta −3.77 ms is the robust attribution-free number** | same |
| budget (early, ladder) | c1 17.93 → kernel block **5.66 ms (489 GB/s)**; c8 52.89 → kernel block **29.36 ms (242 GB/s)** on the fixed-base decomposition (56.66 − 11.51 − 9.22 − 2.8 = 33.13; arm −3.77) | this note §5 |
| pending | **canonical quick_probe attach row** (c1_ms/c8_ms/agg; expect c8_ms ≈52.8–52.9 → agg ≈151 t/s, c1_ms ≈17.9) + **`notes/47` §6.6 fill + SHA**, ~04:05–04:10 → ② re-bank | `gdn-outproj` 03:35 |

#### Rev 5.14 (2026-12-15 04:20) — FINAL bundle `tp8final` measured; ② closed

| item | value | source |
|---|---|---|
| final bundle `tp8final` (attach 04:12:17; HEAD `551bce3909b0`, `env_sha a9cee315`, `.so ff25938d2c7d`, engine `d8c175c0f0` + Python `95bee55420`, dirty 0, bin_stale 0, csrc_newer 0, KV 589,491, capture `[1..8]`, allreduce `[]`, probe_s 14.2; `results/quick_probe/20261214T201217816499-attach-551bce3909b0.json`; scoreboard row `tp8final`) | **c1 17.867 ms · c8 52.195 ms · agg 153.271 t/s · prefill_4096 2004.677 t/s · TTFT@512 462.017 ms · TTFT@4096 2043.222 ms** | `gdn-outproj` 04:15 |
| fixed control `iso-revert` attach (03:16:12; HEAD `60e6e66ce5`, `env_sha 9f208440`, `.so ff25938d2c7d`) | c1 21.484 (boot 21.478), c8 56.642 (56.66), agg 141.238 (141.193), prefill 1668.265 (1664.996), TTFT@512 491.314 (493.17), TTFT@4096 2455.246 (2460.065); KV 584,168 | same |
| deltas (attach-vs-attach) | **c1 −3.617 ms (−16.8 %), c8 −4.447 ms (−7.9 %), agg +12.03 t/s (+8.5 %), prefill +336.4 t/s (+20.2 %), TTFT@512 −29.3 ms, TTFT@4096 −412.0 ms**; boot-vs-boot −3.611 / −4.465 / +12.08 / +339.7 / −31.2 / −416.8; bands c1 17.87 ≤ 18.5 ✓, c8 52.20 ≤ 52.5 ✓ | same |
| numerics | **GREEN** (gate 03:31:27; `logs/tp8final/numerics_gate-final.json`, `logs/reval2/numerics-final.json`): prompt_ppl 1.2318803027669676, b1 [1.1195, 1.1195], b8 [1.072, 1.251, 1.214, 1.18, 1.218, 1.133, 1.15, 1.118] ×2, first_div [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61], coherence 8/8; ppl b1 1.3732, b8 1.3119–1.3732 | same |
| attribution | **c8 −4.45 = out_proj ≈ −3.4** (trace-bounded 3.971 → 0.565; L1 36×99.3 → 15.7 µs = −3.01 isolated; in-engine/L1 0.90) **+ SMALL_M ≈ −1.05** (matches corrupt-base qsa-maxm−kfusion-gdn −1.01); **c1 −3.62 = out_proj −3.48 + residual −0.14** (fixed control 21.484 vs old `kfusion-gdn` 21.433 = +0.05); **prefill/TTFT deltas = HC_PREFILL+QSA_PREFILL+FLA** (not out_proj/SMALL_M) | same |
| budget | c1 kernel block 21.484 → 17.867: **9.21 → 5.59–5.60 ms (≈494 GB/s)**; c8 kernel block 33.13 → **≈28.7 ms (≈248 GB/s)** on the fixed-base decomposition; agg 141.2 → **153.3** | this note §5 |
| ladder/churn | ladder (S1 512/256): c1 tpot 17.97/17.89 (med 17.93), c8 tpot 52.92/52.86 (med 52.89; ladder agg 130.5 tokens/wall); churn b1..b8 17.9/24.3/27.5/31.0/41.2/43.6/49.5/50.7 ms; M2 173.84/167.22/167.40, M8 499.73/500.19/500.79, M4 453.16 (1 rep); S4 TTFT 70.64–70.68 s, P1 70.74–70.90 s | same |
| notes | note 47 final `9af9aa1094` (parent `98ab805454`; §6.6 full table, §7 adopt rows 1–8; workspace == docs); commit chain `6cf14c8377` → `a303164a7b` → `a5bf2da72e` → `acca6ffce1` → `dc2ee21166` → `9af9aa1094`; `kfusion-gdn` c8 55.580 stays retired (+1.08 ms in c8 kernel block); prefill notes/33 §12–14, notes/42 §11.6 | same |
| pending | only server teardown (`qwen38-ab-tp8final-8100` kept for profile-decode trace; QM tears down) — no ledger item pending | same |

#### Rev 5.15 (2026-12-15 04:35) — coherent final-binary trace (`tp8prof`); c8 column superseded

| item | value | source |
|---|---|---|
| boot/provenance | `tp8prof` 04:18:07–04:20:27, `.so ff25938d2c7d`, engine `95bee55420`, csrc/build `d8c175c0f0`, final adopted ENV + `[1..8]` grid + CUDA-only profiler, KV 592,596, capture 2/2+8/8, teardown clean 04:23:36; `logs/tp8final/trace/` | `profile-decode` 04:28; `notes/35` §11; `notes/99` §18 |
| workload + controls | **128-token identical prompts**, 16 out (trace) / 32 out (controls): c1 **17.858 / 18.115** (mean 17.986); c8 **50.441 / 50.494** (mean **50.468**, agg 158.5); matrix cells attach 17.867 / 52.195, ladder 17.89 / 52.97, churn b8 50.70 | same |
| kernels/step | F1 **1996** (same as build#2); F8 **3003** (+216 — GDN in-proj ungrouped at M>1) | same |
| trace busy | c1 **19.05** (AR 5.93, noncol 13.20; +1.06 over control); c8 **51.83** (F8b 51.96; AR 11.22, noncol 40.50; +1.36) | same |
| family map (ms) | c1 / c8: collective 5.93 / 11.22; hc 3.17 / 11.48; gemm_dense 2.71 / 9.24; norm_elem 3.39 / 5.75; moe_expert 1.26 / **5.28**; gdn 0.68 / 4.23; attention 0.88 / 2.67; other 0.83 / 0.77; fill 0.23 / 0.62; moe_route 0 / 0.38; ple 0.03 / 0.04 | same |
| budget (128-prompt) | **c1 17.99 = 5.93 + 3.60 + 2.51 + 5.95 kernel (465 GB/s)**; **c8 50.47 = 11.22 + 9.22 + 3.78 + 26.24 kernel (270 GB/s)**; trace noncol−HBM−nodes 7.09 / 27.49; busy_adj−control +1.06 / +1.36 | same |
| vs build#2 map | c8 kernel block **32.05 / 221 GB/s → 26.24 / 270 GB/s (−5.81)**; c1 9.17 → 5.95; vs `iso-revert` 21.478/56.66: **c1 −3.49, c8 −6.19** | same |
| decomposition | c1: out_proj (Cijk 3.78 → `_hc_gemv` 0.30; `_hc_gemv_kernel` 98→134). c8 kernel block −5.81: out_proj **−3.19** (3.97 → ≈0.78 in `_hc_gemv_wide`, 98→134), indexer **−1.19** (`triton_matmul` 12×112.3 µs → `_small_m_gemv` 12×~13 µs), GDN ungroup **+2.08** (`grouped_multivec` 48×1.83 gone; `multivec` 110→254, 3.19→5.27), norm_elem **+0.43** (quantize 158→266), MoE routing **−2.67** (7.95→5.28; 108.9→74.4 / 48.7→26.8 µs/call), **median-basis residual −1.27** (terms sum −4.54 vs kernel-block Δ −5.81; trace-noncol basis 46.12→40.50 = −5.62 → residual −1.08; family-median non-additivity); then **AR −0.29, nodes +0.98, − fixed-base shift 1.08** (56.66 vs 55.58) → −5.81−0.29+0.98−1.08 = −6.20 ≈ −6.19 ✓; 55.58−5.81−0.29+0.98 = 50.46; 56.66−6.19 = 50.47 | same; `profile-decode` 05:15 |
| routing caveat | c8 MoE 5.28 is **homogeneous-128-prompt**; matrix 512-prompt c8 (52.20–52.97) carries **+1.7–2.5 ms** MoE; heterogeneous real 8-stream batch should approach old 7–8 ms; **headline stays attach 17.867 / 52.195; map/arithmetic 128-prompt** (c1 matches; c8 −1.7 ms); attach-row kernel block on final-trace AR/nodes = **≈28.0 ms / 254 GB/s** (control 32.42 / 219) | same |
| ceilings re-based | AR 11.22: ideal byte set **433** (was 427), shipped dense **391** (386), dense at measured floor **~355–363** (~350–360); +1.5 %, tables keep 11.51 figures as conservative | this note §5.2/§8 |

#### Rev 5.16 (2026-12-15 04:50) — final AR line 5.93 / 7.23 / 11.22; note 49 final; fixed-control additive check

| item | value | source |
|---|---|---|
| final AR line | **c1 5.93 / c4 7.23 / c8 11.22 ms** — c1+c8 re-traced on the coherent final binary; **c4 unchanged** (rows 1–4 coherent on build#2; no c4 re-take); build#2 two-flag trace 6.07 / 7.23 / 11.51 kept as historical | `ar-fuse` 04:45; `notes/45` `a2d40aa544`; `notes/35` §11 |
| nodes / medians / skew | 99 nodes unchanged (96 layer AR + embedding AR idx 0 + PLE AR + logits AG); steady medians 46.2 / 56.8 / 97.2 µs; **skew 2.40 / 2.60 / 3.65 ms** (was 2.54 / 2.60 / 3.94); transfer floor 3.53 / 4.63 / 7.57 and transport-only 2.2 / 5.3 ms unchanged | same |
| AR share / ranking | **31.1 % of busy_adj at c1 / 21.6 % at c8** (≈33 % / ≈22 % of the unprofiled step); **AR is the largest single family at c1** (5.93 vs norm_elem 3.39, hc 3.17, gemm_dense 2.71), second at c8 (hc 11.48 > AR 11.22 > gemm_dense 9.24) | same; §5.2 |
| push-8 status | **never tested on `ff25938d2c7d`**; host-load regression was on `b4fe2226cb37`; any retry on the final config vs `tp8final`; still no A/B row → AR stays measured/trace-based; transport/optimistic savings potential only | `ar-fuse` 04:45; `notes/45` `a2d40aa544` |
| `notes/49` final | **`5914530fad`** (parent `e36af44271`), after `bca89f2361` (parent `d617fcf30c`), `bb56248d27`, `e49d5de655`; workspace == docs; §7④/§9 cite `5914530fad` | `prefill-attn` 04:45 |
| fixed-control additive check | HC −124 + QSA −141…−149 + FLA −125 = −390…−398 predicted vs **−412.0 ms measured** (TTFT@4096 2455.25 → 2043.22, attach-vs-attach) → **14–22 ms better → no masking**; QSA share unchanged −141…−149 ms; `hc-mmq` (−427.2, 2017.1 t/s) stays the earlier combined row; ~15 ms spread = fixed binary + HC M-gate | `notes/49` §6.2; `notes/33` §14 |
| prefill re-based + parity | final bundle prefill **2004.68 t/s / TTFT@4096 2043.22 ms** vs control 1668.27 / 2455.25 → **+336.4 t/s (+20.2 %), −412.0 ms**; parity (1870 ms) needs **−173 ms**: dense repack −88 (measured) + ~45 % of the GDN-chunked ceiling, or ~91 % of GDN alone; both ceilings → 1765 ms → **~2320 t/s (1.06×)** | this note §7④ |
| ceilings re-based | AR 11.22 → **433** ideal byte set / **391** shipped dense / **~355–363** dense-floor (tables keep 427 / 386 / ~350–360 on 11.51 as conservative; +1.5 %) | this note §5.2/§8 |

#### Rev 5.17 (2026-12-15 05:05) — close-out: c1 ceiling on the final AR; note 45 re-based

| item | value | source |
|---|---|---|
| note 45 re-based ceilings | **433 ideal / 391 shipped-MULTIVEC / ~355–363 dense-floor** (was 427 / 386 / ~350–360 on 11.51; +1.5 %); **c1 1/(3.60 + 5.93) = 105** (was 103 on 6.07) | `ar-fuse` 05:00; `notes/45` `47c3075b9f` (on `a2d40aa544`) |
| 37 treatment | tables keep conservative 427 / 386 / ~350–360 / 103 (build#2 AR 11.51 / 6.07); §5.2/§8 quote the re-based 433 / 391 / ~355–363 / 105; 37 ↔ 45 agree on every number | this note |
| close-out | no open ledger items; only trigger = diagnosed push-8 host-load interaction + final-config A/B row (never tested on `ff25938d2c7d`; regression on `b4fe2226cb37`) | `ar-fuse` 05:00 |

#### Rev 5.18 (2026-12-15 05:20) — c8 decomposition arithmetic fixed (no measured number moved)

| item | value | source |
|---|---|---|
| catch | listed c8 terms summed to −4.93, not −6.19; the old sentence conflated a residual with the fixed-base shift | `profile-decode` 05:15 |
| kernel-block decomposition | out_proj −3.19 + indexer −1.19 + GDN ungroup +2.08 + norm_elem +0.43 + MoE −2.67 = **−4.54** vs stated kernel-block Δ **−5.81** → **median-basis residual −1.27** (trace-noncol basis 46.12→40.50 = −5.62 → residual −1.08; family-median non-additivity; both true on their own bases) | same; `notes/35` §11 |
| fixed-base shift | **+1.08** = 55.58 (build#2 corrupt) → 56.66 (fixed control); it is NOT a residual | same |
| clean sum | **c8 −6.19 vs fixed control = −5.81 (kernel block) − 0.29 (AR) + 0.98 (nodes) − 1.08 (fixed-base shift) = −6.20 ✓**; build#2-map basis 55.58 − 5.81 − 0.29 + 0.98 = **50.46** ✓; 56.66 − 6.19 = **50.47** ✓ | this note |
| edits | rev-5.15 header, §0.6②, §7②, A.5 rev-5.15 row, rev-5.18 header; reproducer; **no measured number moves** | — |

#### Rev 5.19 (2026-12-15 05:25) — round 3: dense two-plane repack ADOPTED (`tp8repack` canonical)

| item | value | source |
|---|---|---|
| `tp8repack` boot | FINAL_ENV + `VLLM_GFX906_Q8_REPACK_MMQ=1`, FINAL_FLAGS, `.so ff25938d`, tree `84dc14db80` (docs), env_sha `fc6b76ea`; gate **GREEN** (prompt 1.23188, batch1 repeat True, batch8_med 1.1646, 8/8 coherent); startup witness "two-plane repacked layout + 64x128 dp4a tile (dense; decode keeps the canonical layout)"; scoreboard row `tp8repack` (gate GREEN, utc 2026-12-14T21:09:45Z = 05:09:45 +08) | `lead` 05:20 |
| prefill | **prefill_4096 2090.69 t/s / 1959.16 ms** (attach), **S2 4096/256 1957.0 / 1958.8 ms (2093 t/s)**, TTFT@512 447.91 ms — vs `tp8final` 2004.68 / 2043.22 / 2039.0 / 462.02 → **+4.3 % / −84.1 ms (attach), S2 −81 ms, TTFT@512 −14.1 ms**; vs `iso-revert` 1668.27 / 2455.25 → **+25.3 % / −496 ms** | same |
| decode | c1 **17.956** / c8 **52.382** / agg **152.7** vs `tp8final` 17.867 / 52.195 / 153.27 → **+0.09 / +0.19 ms = noise**; S2 decode 54.8/54.6 vs 54.53 unchanged | same |
| parity | **pp4096 2093 vs llama.cpp 2190 = 0.955×** (was 0.92×); gap to 1902 ms yardstick **~55 ms** (S2 1957) / ~57 ms (attach 1959.2); old "2453 − (147+148+190+88)" and "2039 − (190+88)" arithmetic **superseded** | same; `notes/99` §18.3 |
| remaining levers | *(rev 5.28 FINAL: canonical b6 `tp8k8qhipf` 25-var; prefill 1.113×, S2 1.111×, P1 1.291×, c1 1.206×, c8 agg 1.259×, pp512 1.388×, TTFT@4096 1.132×; w1 fix + HC fast + QSA-HIP all adopted; C/A/B withheld)* **round 8 adopted**: w1 128+64 two-phase fix (prefill −83 ms, TTFT@4096 −87.7) + HC decode fast kernels (c8 −5.89 ms, agg +13.2 %) + **QSA-HIP H2** (prefill +60.5 t/s / +2.54 %; TTFT@4096 −42.66 ms; S2 −44.10 ms; P1 −1.75 s); **round 7**: HC out-param; **round 6**: MoE w2 loop + QSA fulltail; **round 5**: GDN pinned-tile overrides; **round 4**: HC combine_norm + MoE two-phase; **withheld**: C/A/B (GPU memory fault → round-9 b7 = b6 + C T8 fix: eager all-9 `[cu,na]` tables at the first non-capturing decode call (`cudaStreamIsCapturing` guard) + T8 `tables_ready` gate + narrow `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8 + `GDN_DEC_V2_T8_DEBUG=1` budgeted per-T D2H dump, safe skip on D2H failure); csrc/mamba/gfx906_decode_kernels.cu only, kernel untouched; **root cause OPEN** — persistent graph-pool reuse REFUTED by probe (`notes/46` §12 `c969232dcd`, CLOBBERED=False; port-moe amended 33/38/51 in `7fc7157382`); candidates: (1) profiling throwaway pool — `profile_cudagraph_memory` captures the 2 largest FULL graphs (T=8/T=7) into a throwaway pool freed before real KV alloc/capture → lazily-created per-T tables created during the profiling capture would dangle (T=8 healthy, T=7 untested); (2) a T<8-specific engine input anomaly; decisive = b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5; expected c8 ~40.4–40.6 / agg ~197 = 1.39×), MTP c8 (negative; `tp8k8mtp` profile row only c1/c2 ~74.9/78.2), AR push (parked; 3 hangs; push kernel never ran); **round-9 queue**: b7 C T8 fix + stress/T-sweep/bisect → E/N=20 b4-vs-b5 stress → AR bisect (lockstep init) → MTP c1/c2 profile → HC epilogue/c1 norm → HC P4 memory trade → GDN deprioritized; **QSA-HIP DONE**; **c8 ceilings re-base**: 44.911 = AR 11.22 + hc ~3.8–4.9 + gemm_dense 9.24 + norm 5.75 + moe 5.28 + gdn 4.23 + attn 2.67; agg 178.13 = 1.259× llama; c8 vs 350–433 = 2.0–2.4× | `lead` 14:02; QM 14:15; `notes/42` §14; `notes/51` §5.3; `notes/49` §10; `notes/46` §11; `notes/33` §20.2; `notes/38` §13.12–13.16 |
| **rules/lessons (round 8)** | **§13.12** E-coherence is probabilistic: E red → re-run gate same boot; GREEN → pass with note; twice red → reject/diagnose (`tp8k8df` control E red once → retry GREEN, deterministic anchors bitwise; E-red frequency = 2 of 3 clean b5 boots (`tp8k8df`, `tp8k8fast`), 0 in 6 b4/b3 boots, `tp8k8fast2`/`tp8k8dall`/b6 `tp8k8qhipfo`/`tp8k8qhipf` clean first attempt → round-9 N=20 b4-vs-b5 stress warranted). **§13.13** `hasattr` on an implicitly-imported extension = false-negative trap (`torch.ops._rocm_C` absent in worker → gate silently fell back to Triton; fix: lazy `import vllm._rocm_C` + log witness on selection/fallback; grep boot log before judging; **HIP active 8/8, fallback 0** on `tp8k8qhipf`). **§13.14** limit/overflow checks + op A/Bs must be exercised at **engine-max geometry** (real pooled KV 1199×448 → bases 3.5e9 > int32; int64 fix `130a16aefd`). **§13.15** op harness must sweep all dispatch T + mixed-batch stress; one memory fault = disqualified (`tp8k8cmvf`). **§13.16** env witness prints full sorted `VLLM_*` + hash reconciled with `env_sha`; no tracked-file edits during measurement. `--check` pin: c1 17.95 ±2.5 %, c8 43.8–45.6, agg 175.4–182.6, prefill 2437 ±2.0 % (2388.3–2485.7; QSA-off rows fail by design), t512 430.5 ±2.5 % | `notes/38` §13.12–13.16; `notes/42` §14.5; `notes/49` §10.7; `notes/51` §5.3; QM 14:15 |
| **rules/lessons (round 8)** | **§13.12** E-coherence is probabilistic: E red → re-run gate same boot; GREEN → pass with note; twice red → reject/diagnose (`tp8k8df` control E red once → retry GREEN, deterministic anchors bitwise; E-red frequency = 2 of 3 clean b5 boots (`tp8k8df`, `tp8k8fast`), 0 in 6 b4/b3 boots, `tp8k8fast2`/`tp8k8dall`/b6 `tp8k8qhipfo` clean first attempt → round-9 N=20 b4-vs-b5 stress warranted). **§13.13** `hasattr` on an implicitly-imported extension = false-negative trap (`torch.ops._rocm_C` absent in worker → gate silently fell back to Triton; fix: lazy `import vllm._rocm_C` + log witness on selection/fallback; grep boot log before judging). **§13.14** limit/overflow checks + op A/Bs must be exercised at **engine-max geometry** (real pooled KV 1199×448 → bases 3.5e9 > int32; int64 fix `130a16aefd`). **§13.15** op harness must sweep all dispatch T + mixed-batch stress; one memory fault = disqualified (`tp8k8cmvf`). **§13.16** env witness prints full sorted `VLLM_*` + hash reconciled with `env_sha`; no tracked-file edits during measurement. `--check` pin: c8 43.8–45.6 / agg 175.4–182.6, c1 17.92, t512 431.8, prefill 2372 (or ~2435 if QSA) | `notes/38` §13.12–13.16; `notes/42` §14.5; `notes/49` §10.7; `notes/51` §5.3; QM 13:45 |
| **rules/lessons (round 7)** | **§13.9**: an op-level win must be confirmed **in-e2e** — a routing-shape/context-dependent kernel can reverse sign (w1: −61.8…−79.0 ms/48L op → +29.05 ms S2 / +836.6 ms P1 e2e). **§13.10**: a deferred-init fix must be validated **at the later phase** — lazy AR init fixed the load (PLE 31–32 s) but hung at capture (8-rank init only TP0 reaches). **Batch-8 PPL set is stochastic** across runs — the round-6 "QSA 3e-5 set shift" attribution is **withdrawn**; deterministic checks = prompt_ppl 1.231880 + batch1 [1.1195, 1.1195]. `--check` re-pinned to `tp8k7hc` (c1 17.892 ±2.5 %, c8 49.2–50.9, agg 157.2–162.6, prefill 2260.342 ±2.5 %, TTFT 432.708 ±2.5 %) | `notes/38` §13.9/§13.10; `notes/51` §5; QM 11:20 |
| c8 side | **unchanged** — repack is dense prefill only; decode keeps canonical layout: c8 52.195/52.382, AR 11.22, kernel 26.24, ceilings 433/391/~355–363; c1 unchanged | same; §5.2 |
| B (QSA multi-row) | **open with bound unchanged** in this rev; L1 shot running; e2e boot if ≥1.25× → row for rev 5.20 | `lead` 05:20 |
| pending | **P1 row** (reval2 confirm) | `lead` 05:20 |

#### Rev 5.20 (2026-12-15 05:40) — pinned-FLA lever measured away (`chunk_o` −3.3 ms, not adopted; `kkt`/`merge64`/`solve16` closed)

| item | value | source |
|---|---|---|
| sweep | gfx906-pinned FLA chunk-prefill kernels at the TP8 prefill shape (T=4096, H=6, Hg=2, K=V=128, BT=64; 1 GPU, two runs; raw `results/kernel/moe/gdn-sweep-20261215-0526/` + `-0527/`) | `moerepack` 05:30; `notes/33` §15 (`eced184dd7`) |
| `chunk_o` | pinned `BK=32,BV=32,w=2,ns=2` → best `BK=64,BV=64,w=4,ns=2`: chain 1.664 → 1.575 ms/layer (−0.089…−0.095, reproduced); kernel 0.486 → 0.39 ms/layer (**1.23×**); ×36 = **−3.3 ms per 4096-token prefill** (+0.16 %, 2004.7 → ~2008 t/s), **bitwise identical** → below e2e row noise → **NOT adopted, no boot spent** (override recipe in `notes/33` §15) | same |
| `kkt` / `merge64` / `solve16` | `kkt`: pinned `BK=32,w=2` already best (5 alternatives +0.09…+0.61 ms/layer); `merge64`: w=2 best (w4 +0.27, w8 +0.39; accumulation shift 3.8e-6); `solve16`: w1/w2/w4/w8 identical → **already optimal, closed** | same |
| `chunk_h` confirmation | reverting to pinned `BV=32,w=2` costs **+3.80 ms/layer in chain context → +125–137 ms**; the −125 ms `chunk_h` win is the only large pinned-FLA item | same |
| CV caveat | first baseline in a process: 1.91–1.97 ms/layer, CV 4–8 %; steady repeat: 1.664 / 1.721 ms, CV 0.1 % — use the steady baseline | same |
| consequence | the "other pinned FLA ~27 ms" line is **retracted**; with the round-3 anchor, the only pinned-config-class lever for the ~55 ms gap is **QSA multi-row** (open; −65…−105 ms → parity crossed if it lands); **GDN chunked is not a config lever** — ≈86 ms remaining, config ceiling ≈ −3.3 ms, ~80 ms at 1–3 TF = kernel-redesign territory (rev 5.21; "~−60 ms" withdrawn); MoE ≤+14 % on top | this note §7④/§8; `moerepack` 05:50 |

#### Rev 5.21 (2026-12-15 05:55) — GDN-chunked calibration: "~−60 ms config ceiling" withdrawn; config = −3.3 ms, ~80 ms is kernel-redesign

| item | value | source |
|---|---|---|
| remaining GDN chunked after `chunk_h` fix | **≈86 ms** = chunk_h 16x4 22.2 + recompute_w_u 28.2 + chunk_fwd_o 17.5 + merge64 5.2 + kkt 4.6 + scalar_sigmoid_mul 6.3 + cumsum 0.3 + ~2 misc | `moerepack` 05:50; `notes/33` §15 |
| config ceiling | **≈ −3.3 ms only**: `chunk_o` best config −0.095 ms/layer → −3.3 ms total (1.23×, bit-identical, not adopted); `kkt`/`merge64`/`solve16` pinned optimal; `chunk_h` already BV=16/w=4 (~22 ms, 0.6 ms/layer ≈ 2.4–2.8 TF = 9–10 % roof); **`recompute_w_u` not pinned** — autotunes 9 configs, picks BV=64/w=4; `chunk_o`'s 36-config space swept | same |
| remaining ~80 ms | `recompute_w_u` 28.2 ms (0.78 ms/layer ≈ **0.69 TF**), `chunk_o` ~14 ms after best config (**≈2.9 TF**), `chunk_h` ~22 ms (2.4–2.8 TF) → **1–3 TF kernel-redesign territory**, not a pinned-config/×36 arithmetic lever | same |
| parity consequence | **"~−60 ms GDN-chunked ceiling" withdrawn as a config claim**: with pinned-FLA measured away, the only pinned-config-class lever for the ~55 ms is **QSA multi-row** (open; −65…−105 → parity crossed if it lands); a GDN win needs new/retuned kernels for `recompute_w_u`/`chunk_o`/`chunk_h` (up to ~80 ms at stake); MoE ≤+14 % on top. A focused `recompute_w_u` L1 config sweep is offered if a slot opens (autotuner already searches 9 configs — low expectation) | `moerepack` 05:50; this note §7④/§8 |
| edits | rev-5.21 header; rev-5.19 "~−60" flagged; rev-5.20 consequence; §0.6④; §7④; §8; A.5 rev-5.19/5.20 cells + rev-5.21 table; reproducer. No measured number moved; c8/c1 unchanged; B open; P1 pending | — |

#### Rev 5.22 (2026-12-15 06:10) — FINAL: P1 row; QSA multi-row closed negative; parity statement final

| item | value | source |
|---|---|---|
| P1 131072/1 (`tp8repack`) | TTFT **68 119.2 / 68 156.7 ms → mean 68 137.96 ms** (−2 730.6 ms, **−3.85 %** vs `tp8final` P1 70 887 ms); prefill **1924.2 / 1923.1 → 1923.63 t/s (+4.03 %)** (`tp8final` 1849.0); **pp131072 1923.6 vs llama.cpp 1728 = 1.11×** (was 1.07×) | `lead` 06:05; report `049f4ab821` §1/§18.3 |
| QSA multi-row (B) | **measured 1.02×, NOT adopted, CLOSED** — best `rows=10, BN=32, 4 warps, ilp` = 11.16 ms attn + 0.50 mask build = **11.67 ms/layer** vs narrow 11.92–11.95 (1.25× needs ≤9.54); 30+ shapes at exact TP8 4096; next 1.01×/0.96×/0.94×; rows 2/4/8 0.5–0.8×; 8-warp 0.37–0.69×; num_stages 2/3 0.55–0.92×; dense single-row 13.3 ms (0.88×); mask build 0.23–0.27 ms/layer (3.3 ms/12) | `notes/49` §7.1 `182dde67dd`; `prefill-attn` 06:00 |
| mechanism | dense scan 2.2× fewer wave-instr/M-token (130 vs 279) cancelled by **17 % vs 36 % issue efficiency** (CU-cycles/M-token 46.5 vs 48.8 = identical); 4-warp FMA-dot q replicated (~128 VGPR/lane → 235–256 VGPR → 1 program/CU) + 7 `s_barrier` + 14 `s_waitcnt lgkmcnt(0)`/tile + 128-deep serial QK `v_dot2` chain; narrow = 1 warp/program, 0 barriers, 4 programs/CU; DIAG=1/2 unchanged → not memory/mask/gather; 1.33× FLOP overhead inherent; numerics fine (BN=16 bit-identical; BN=32 ≤1.22e-4 vs old) | same |
| closing statement | **+100–190 ms bound does not materialize**; not reachable with Triton's FMA-dot lowering; needs hand-written HIP/asm flash-attention (warp-private LDS, no cross-warp barriers) or a different sparse-pattern-aware algorithm (4–8 TF on dense 25.8 GFLOP = 3.2–6.5 ms/layer = 39–78 ms/12 layers); **no engine flag, no e2e boot; QSA prefill lever = adopted narrow tile (−141…−149 ms); report `fb8b75fff2` / `tp8repack` canonical** | same; `prefill-attn` 06:00 |
| final parity | **S2 1957.0 / 1958.8 ms (mean 1957.9 → 2092.0 t/s) = 0.955×** vs 2190; ~55 ms gap with **no remaining config/tile-class lever**; P1 **1923.6 = 1.11×**; pp512 **1143 = 1.33×**; decode unchanged (`tp8final` basis); **only MoE two-phase (≤+14 %, untested) left**; 0.955× stands unless a kernel redesign lands | report `049f4ab821` §1/§18.4/§20; this note §7④ |
| closing state | canonical `tp8repack`; closed: HC Q8, fills, dense weight-sharing (banked), GDN out_proj (banked), push-8 (not viable; untested on final `.so`), c8 incident (resolved), QSA multi-row (1.02×), pinned FLA (measured away/optimal), GDN-chunked config (≈ −3.3 ms; ~80 ms kernel redesign); **open: none in the ledger**; report `049f4ab821` | this note |
| note-49 lineage | `9cad80af02` (code) → `bb56248d27`, `e49d5de655`, `bca89f2361`, `5914530fad`, **`182dde67dd`** (§7.1 negative); workspace == docs | `prefill-attn` 06:00 |


#### Rev 5.23 (2026-12-15 06:25) — round-4 L1: MoE two-phase loader (−76 ms projected) + HC combine_norm_fast (−24.9 ms); e2e `tp8hc`/`tp8moe` pending

| item | value | source |
|---|---|---|
| MoE two-phase loader | `moe_q8_0` 8 tok × 128 rows, 256 threads; `load_tiles_q8_0` single-phase VRAM→LDS in K loop → loader 50 %/54 % (w1/w2) of kernel time; padded bytes w1 ~3.7 GB/layer → ~489 GB/s ≈ 64 % roof (useful 367 GB/s = 48 %), w2 1.40 GB → 349 GB/s = 45 %; **two-phase: w1 8.57–8.75 → 6.90–7.05 ms/layer (−1.83, −19.4…−21.0 %), w2 3.685 → 3.52 (−0.167, −4.5…−4.6 %), pair −15.0 %, bitwise identical** (0/7.86M, 0/104.86M; vs dequant 4.8e-4/4.4e-4); w2 one K chunk → register staging only; w1 lookahead hides ~40 % of load time | `moerepack` 06:05; `notes/33` §16; raw `results/kernel/moe/moe-two-phase-20261215-0601/` |
| MoE projection | trace-normalized 7.30×0.79 + 3.65×0.955 = 9.26 vs 10.95 → **−1.69 ms/layer → −81 ms/48L** (probe-absolute −89…−96; conservative −72); **planning −76 ms, band −60…−80** → prefill 2090.7 → **~2174–2182 t/s (+3.9–4.4 %), 0.99–1.00×**; S2 1957.9 → ~1882 ms; P1 68 138 → ~68 062 ms; residual w1 ~8.4 ms-equiv ≈ 55 % raw-byte roof, w2 per-block-latency → further win needs w2 token-loop/persistent-block or wider-tile redesign, not the loader; caveat in-probe w1 8.57–8.75 vs engine trace 7.30 (w2 matches 3.69 vs 3.65) → band | same |
| engine patch | staged `scratch/moe_two_phase/engine/moe.cuh.patch` (csrc-only, `moe.cuh`, +233 lines): `moe_q8_0_twophase<scalar_t, need_check>` behind `VLLM_GFX906_MOE_TWO_PHASE=1` (default OFF, legacy kernel), 0 VRAM, c1 unchanged, c8 bitwise identical/equal-faster; adoption needs `_C` rebuild + new `.so` + `tp8moe` boot (FINAL_ENV + HC flag + MOE flag), gate first, S2/P1 vs `tp8repack` and `tp8hc` | same |
| HC combine_norm_fast | `hc-opt` commit `8ff8970557` (Triton-only, no `_C` rebuild; default-OFF `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST`): shipped grid=(T, HC) re-reads block_output 4× (84 MB vs 21 MB at T=4096), 536 GB/s (70 % roof); new grid=(T,) reads once + loops streams, same fp32 math/two-axis tree → **out and y bit-exact**, 749 GB/s (97 % roof), **0.627 → 0.364 ms/call, −24.9 ms/prefill (chain 84.8 → 59.8 ms)**; rows ≥ 128 only → decode keeps 4×N; registers `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT` in envs.py | `hc-opt` 06:10; commit `8ff8970557` |
| parity projection | **measured stays 0.955×** (S2 1957.9 ms, 2092.0 t/s); L1 projection: MoE two-phase alone → ~2176 t/s (**0.994×**); HC alone → ~2119 t/s (0.968×); **both → 1957.9 − 76 − 24.9 = 1857 ms → ~2206 t/s (1.007×, parity crossed)**; band MoE −60 + HC → 1873 ms → ~2187 t/s (0.999×) — **e2e `tp8hc`/`tp8moe` pending** | this note §7④/§8 |
| status | round 4 = MoE two-phase (csrc, needs rebuild + `tp8moe`) + HC combine_norm_fast (Triton-only, `tp8hc` boot running); neither e2e-measured; measured canonical remains `tp8repack`; closed leads unchanged; no measured number moved | `moerepack` 06:05; `hc-opt` 06:10 |


#### Rev 5.24 (2026-12-15 06:55) — FINAL: MoE L1 projection withdrawn (slow probe baseline); in-engine op A/B −28.4 ms; e2e `tp8moe` adopted 0.977× S2 / 0.976× attach; HC + MoE two-phase both adopted; canonical `tp8moe`

| item | value | source |
|---|---|---|
| probe correction | standalone probe's current-kernel copy ran w1 8.57–8.75 ms vs **engine 7.59 ms** (two-phase absolute agrees: probe 6.90–7.05 ≈ engine 7.08; w2 opposite: probe 3.69 vs engine 3.98) → probe's "w1 −19.4 %, w2 −4.5 %, pair −15 %" inflated by a slow baseline; **−76 ms / −60…−80 / 7.30×0.79 / 0.99–1.00× / 0.994× / 1.007× projections WITHDRAWN**; lever ceiling ≈ −28 ms | `moerepack` 06:30; `notes/33` §16.1 |
| in-engine op A/B | `prefill_tile_probe.py --dev 0 --m 4096 --tiles 0 --reps 3 --routing uniform`, same binary `66b8fb133cef`, flag 0 vs 1: OFF w1 7592.8 / w2 3983.4 / chain 12462.5 µs → 48L 598.2 ms; ON **w1 7082.7 (−510.1, −6.7 %), w2 3903.0 (−80.4, −2.0 %), chain 11870.7 (−591.8, −4.75 %) → 48L 569.8 ms = −28.4 ms/4096-token prefill**; bitwise identical; w2 one K chunk → register staging only | same; raw `results/kernel/moe/…` (`notes/33` §16.1) |
| `tp8hc` (intermediate; HC adopted) | HC `combine_norm_fast` (Triton-only, `VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`, `.so ff25938d`, tree `8ff8970557`, KV 536,707, gate GREEN, attach 06:09:55, env_sha `a9c70667`): c1 17.890 / c8 52.476 (152.5 agg) / **prefill 2118.711 t/s / 1933.25 ms** / TTFT@512 445.60 / **S2 1927.4 ms (2125 t/s)** / **P1 67 115.1 ms (1953 t/s)** — vs `tp8repack`: **+1.34 % / −25.9 ms, S2 −30.5 ms (−1.56 %), P1 −1022.9 ms (−1.50 %)**, decode noise; **adopted into FINAL_ENV** (then `tp8moe` on top); parity **0.968×** | `hc-opt` `e621d34947`; `notes/42` §12; `lead` 06:10 |
| `tp8moe` — **ADOPTED, final canonical** | 17-var env (15-var repack + HC + `VLLM_GFX906_MOE_TWO_PHASE=1`), FINAL_FLAGS, `.so _C 66b8fb133cef…` / `_rocm_C ff928eb5…` built from `a1b7c9e9da` (csrc diff vs `d8c175c0f0` = `moe.cuh` only), boot HEAD `e621d34947`, env_sha `bf1e8d4a`, KV 536,707, model 20.95 GiB/rank, gate GREEN (prompt 1.231880, batch1 repeat-identical, batch8 1.072–1.251 median 1.1646, 8/8 coherent), attach 06:23:45: **c1 17.915 (55.8 t/s) / c8 51.633 (154.94 agg) / prefill 2137.908 t/s / TTFT@4096 1915.892 ms / TTFT@512 438.727 / S2 1914.15 ms (2140.0 t/s) / P1 66 577.8 ms (1969.3 t/s)**; vs `tp8hc`: **+19.2 t/s (+0.91 %), TTFT@4096 −17.36 ms, S2 −13.25 ms, P1 −537.3 ms (−0.80 %)**; c1 +0.02, c8 −0.84 (rebuild noise — c8 MoE tiny ~10–20 µs, **not** two-phase); vs `tp8repack`: +47.2 t/s (+2.26 %), TTFT −43.3 ms, S2 −43.8 ms, P1 −1560 ms; build `logs/moe_build_061053.log`, manifest `scratch/build_manifest_a1b7c9e9da.txt` | `moerepack` 06:30; `notes/33` §16 (`d83cfd6d74`); `notes/42` §12 (`703d923c35`); `lead` 06:35 |
| acceptance + waiver | pre-registered `prefill_4096 ≥ 2140` or `S2 ≤ 1905` → **missed by a hair (2137.91 / 1914.15)**; **lead waived 06:35 and adopted `tp8moe`** (gate set on the inflated projection; gain consistent across TTFT/S2/P1, bitwise identical, gate GREEN, c1 flat, 0 VRAM, binary/tree/env aligned; strict `tp8hc` would need revert + rebuild + re-verify boot) | `lead` 06:35; `notes/33` §16.2 |
| final parity | **S2 1914.15 ms = 2140.0 t/s → 0.977×**; **attach 2137.91 = 0.976×** (NOT 0.994× / 1.007×; parity **NOT** crossed); `tp8hc` 0.968×; `tp8repack` 0.955×; gap **~50 ms** to the 1902 ms yardstick; **P1 66 577.8 ms = 1969.3 t/s vs 1728 = 1.14×**; **pp512 ~1167 vs 857 = 1.36×**; **decode c1 55.8 vs 46.2 = 1.21×** (decode unchanged on `tp8final` basis); **no further measured lever** — GDN ~80 ms at 1–3 TF, QSA hand-written 39–78 ms/12L, MoE w2 redesign (per-block latency; w1 ~51 % useful-byte roof 395 GB/s, w2 ~47 % 358 GB/s) | report; this note §7④/§8 |
| L1-baseline lesson | a probe's copied "current" baseline must be the engine binary's own op (`torch.ops._C`): standalone probe current w1 8.57–8.75 ms vs engine 7.59 ms (~13 % slow) → −19.4 %/−4.5 %/−15 % and −76 ms projections inflated/withdrawn; authoritative same-binary in-engine A/B = −6.7 % w1 / −2.0 % w2 / −4.75 % chain / −28.4 ms/48L; e2e transfer ≈ 50–60 % of op-level (HC: L1 −24.9 → S2 −30.5, >100 %, conservative) | `notes/33` §16.1; this note §7④/§8 |
| caveat | `tp8hc` on old `.so ff25938d` vs `tp8moe` on rebuilt `66b8fb13` (sources = same + `moe.cuh` only; full rebuild not bit-reproducible) → row delta mixes flag + rebuild drift; flag-only op delta = −28.4 ms; e2e transfer ≈ 50–60 % of op-level delta | `notes/33` §16.2 |
| edits | rev-5.24 header; rev-5.23 header flagged superseded; §0 items 4/5/6④; §7④ round-4 bullets + parity clause; §8 final measured block; §9 `tp8hc` intermediate + `tp8moe` canonical + round-4 op/e2e row + remaining row; evidence-base bullet; A.5 rev-5.24; reproducer. `tp8final` decode-basis stands; **canonical → `tp8moe`**; all measured numbers from `tp8moe`/`tp8hc` rows as supplied | — |


#### Rev 5.25 (2026-12-15 07:40) — FINAL round 5: GDN pinned-tile overrides ADOPTED; canonical `tp8gdn`; parity 0.986×/0.987×

| item | value | source |
|---|---|---|
| `tp8gdn` boot | 19-var env = `tp8moe` 17 + `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` + `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4`; **Python-only commit `07f9ce3d1c`, `.so 66b8fb13` unchanged (no rebuild drift)**; env_sha `17f12669`; tree `07f9ce3d1c`; KV 539,812; gate dedicated GREEN 07:21:07 (D 4–61), attach D-only flake waived, retry GREEN 07:21:53; attach 07:21 | QM 07:26; `notes/33` §17; `notes/29` §Q |
| attach row | **c1 17.957 / c8 51.532 (155.24 agg) / prefill_4096 2160.066 t/s / TTFT@512 438.257 / TTFT@4096 1896.239 ms; S2 1895.6 ms = 2160.8 t/s; P1 66 009.6 ms = 1985.7 t/s** | same; `logs/tp8gdn/`, scoreboard row 20 |
| vs `tp8moe` | prefill **+22.16 t/s (+1.04 %) / −19.65 ms TTFT@4096**; S2 **−18.55 ms**; P1 **−568.2 ms**; c1/c8 noise (c1 17.957 vs 17.915; c8 51.532 vs 51.633) | same |
| L1 paired A/B (×36 GDN) | `recompute_w_u` BK=BV=32,w4,s2 **−8.27 ms** + `chunk_o` BK=64,BV=64,w4,s2 **−3.66 ms** = **−12.06 ms/prefill** (additive −11.93 ≈ −12.06; round-CV 1 %), **bitwise identical** (0/3.15M, 0/98k); direct recompute 0.357 → 0.191 ms/layer; config space swept — w2/w8, BK/BV 128×64…32×64, chunk_o 128/w8/s1/3, chunk_h BV8/32/w2/w8/s1 worse; kkt/merge64/solve16 no win | `moerepack` 07:20; `notes/33` §17; raw `results/kernel/moe/gdn-r5-20261215-0720/` |
| mechanism | **pinned-tile overrides**: `recompute_w_u`'s BK/BV are hardcoded call args (autotuner only varies warps×stages, picks 4 warps) → env sets BK/BV + pins `Config({}, w=4, ns=2)`; `chunk_o`'s pinned first config (BK=32,BV=32,w=2) overridden via `_OVERRIDES` to 64x64x4; Python-only `wy_fast.py` + `gfx906_pin.py`; startup witness "gfx906: FLA pin overrides active"; CPU parser 19/19; unset = byte-for-byte current | `notes/33` §17; `07f9ce3d1c` |
| reconciliation | rev-5.21/5.24 "GDN config ceiling ≈ −3.3 ms / kernel-redesign only" was for **autotuner configs**; **call-arg/tile overrides are a third path** → −12.06 ms L1 / −18.55 ms S2 e2e; residual **≈86 − 12.06 ≈ 74 ms** at 1–3 TF (`recompute_w_u` ~20, `chunk_o` ~14, `chunk_h` ~22, rest ~17) still kernel-redesign; no further config win in swept spaces | this note §7④/§8/§A.5 rev-5.21 |
| final parity | **pp4096 2160.066 vs 2190 = 0.986×** (~30 t/s / 1.4 % attach; 1896.2 vs 1870.3 ms); **S2 2160.8 vs 2190 = 0.987×** (1895.6 ms; vs older 1902 ms yardstick **1.003×**, 6.4 ms faster); `tp8moe` 0.976×/0.977×; `tp8hc` 0.968×; `tp8repack` 0.955×; **pp512 1168 vs 857 = 1.36×**; **pp131072 1986 vs 1728 = 1.15×**; **decode 1.21 / 1.29 / 1.42×** (`tp8final` basis) | QM 07:26; report; this note |
| rows chain | `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → **`tp8gdn`** (canonical) | report; §1/§9 |
| remaining | GDN chunk_h/recompute remainder ~74 ms at 1–3 TF; hand-written QSA HIP/asm (39–78 ms/12L); MoE w2/w1 redesign; HC epilogue fusions (~18–21 ms, custom GEMMs); **no config/tile path left** | this note §7④/§8 |
| edits | rev-5.25 header; §0 items 4/5/6④; §7④ GDN clause + round-4/5 parity bullets; §8 final measured block; §9 `tp8gdn` canonical + `tp8moe` round-4 + round-5 L1 row + remaining row; evidence-base bullet (rows chain); A.5 rev-5.25; reproducer ROUND 5 + remaining. `tp8final` decode-basis stands; canonical → `tp8gdn` | — |



#### Rev 5.26 (2026-12-15 09:10) — FINAL round 6: MoE w2 expert-loop + QSA fulltail adopted; canonical `tp8k6f`; prefill parity CROSSED

| item | value | source |
|---|---|---|
| `tp8k6f` boot | 21-var env = 19-var `tp8gdn` + `VLLM_GFX906_MOE_W2_LOOP=16` + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`; `.so _C 45e121a9…` (b2) 131,500,568 B 08:47:51, `_rocm_C db821bb4…`, `_C_stable 8ac5b949…`, `_moe_C cc3d65da…`; tree `428a312ace` (M-gate ← `f5582a8af1` QSA ← `807ee3a83a` w2 loop); env_sha `56563a5d`; KV 536,707; gate GREEN 09:03:50; bin_stale=0 | `lead` 09:08; QM 09:12; `notes/50` |
| attach row | **c1 17.942 (55.7 t/s) / c8 51.670 (154.83 agg) / prefill_4096 2260.634 t/s / TTFT@4096 1811.881 ms / TTFT@512 433.310; S2 1813.25 ms = 2258.9 t/s; P1 63 230.2 ms = 2073.0 t/s** | same; scoreboard row `tp8k6f` |
| control + Δ | `tp8k6fo` (same `.so b2`, 19 vars): 17.971 / 51.580 / 154.8 / 2158.765 / 1897.382 / S2 1895.0 / P1 66 035.5; gate GREEN; ≡ `tp8gdn` ±0.1 % (no rebuild drift) → **Δ S2 −81.75 ms (−4.31 %), P1 −2 805.3 ms (−4.25 %), prefill +4.72 %, c1 −0.03, c8 +0.09 (noise)**; vs `tp8gdn`: prefill +4.66 % / −84.36 ms, S2 −82.35 ms, P1 −2 779.4 ms | same |
| T3 MoE w2 expert-loop | one block loads the 128-row w2 tile once and walks `CHUNK` token blocks (reload on `expert_ids` change; dot loop stops at real 3 K-blocks); probe 3.516 → 2.166 ms/layer; **op-level b2 M=4096: 3905.4 → 2726.6 µs/layer = −30.2 % = −56.6 ms/48L** (bitwise `29b8c144…` over 104.86M half); M=512 664.5 → 620.6 (−2.1 ms/48L, bitwise); M=8 88.3 → 88.0 gated off (bitwise `2aeef882…`); gate `ncols_y ≥ 1280` ⇔ M≥128; csrc `moe.cuh` +180 lines `807ee3a83a` | `notes/50` §0/§2; QM 09:12 |
| T2 QSA fulltail | `_qsa_ft_prefill_kernel` (unmasked K/V loads, no block-table gather, no validity clamps; 735 vs 1117 static instructions; 239 VGPR, 0 spills, 4 programs/CU): 11.87–11.96 → 10.03–10.10 ms/layer = **−1.85 ms/layer = −22.2 ms/12L (1.18–1.19×)**; numerics max abs 3.05e-5 / mean 2e-9 (two unmasked steps bitwise); Python-only `f5582a8af1` | `notes/50` §0/§2; `notes/49` §8.2 |
| L1 → e2e transfer | T3 100 % (op-level −56.6) + T2 −22.2 = −78.8 ms sum → e2e **−81.75 ms (S2) / −85.5 ms (prefill_4096) = 104–108 % transfer**; additivity ~100 %; T2 ~100 % | `notes/50`; this note §7④/§8 |
| c8 gate story | first attempt `tp8k6` c8 53.64 (+2.10) = un-gated w2 loop at M=8 (c8 decode takes MMQ `ggml_moe_a8` since `_gguf_moe_mmq_min_tokens()=5`; grid ~100 → +34.4 µs/layer) → **fixed by `428a312ace` gate `n_tokens ≥ 128` (prefill only)**; rebuild → `.so b2`; final c8 51.580 → 51.670 (+0.09 noise), decode bitwise-identical; batch8-PPL set differs — **not attributable** (stochastic at near-tie tokens; round-7 withdrawal, `notes/38` §13.11 / `notes/99` §19.2; deterministic anchors prompt_ppl + batch1; w2 bitwise; QSA numeric case = kernel max abs 3.05e-5) | `notes/50` §3–§4; QM 09:12 |
| JIT caveat | first >512-token prefill per fresh process pays ≈**757 ms** one-time Triton compile of `_qsa_ft_prefill_kernel` (first-attempt attach 1544.7 t/s polluted; warm 2267.8; final 2260.6); S2/P1 warm; warm-up tooling fix queued | `notes/50` §3; `notes/49` §8.2 |
| T1 GDN chunk_h — negative | 0.557–0.569 ms/layer (×36 = 20.1–20.5; trace 0.617/22.2); 48 programs/60 CUs, 1 block/CU, 64 chunks; all Triton rewrites neutral/slower (single-tile +0.031 → +1.1 ms; transposed +0.281 → +10.1; fp32 +0.51–1.31 → +18–47); two dependent `tl.dot` chains ≈70 % of kernel at ~4.1 TF = 15 % of 26.4 TF fp16 peak; two-level scan rejected (affine recurrence, K×K ≥2× work vs 1.25× fill); HIP ceiling −6.5…−10.4 ms/36L → **deprioritized; GDN ≈74 ms kernel-redesign-only** | `notes/50` §0; `moerepack` 09:00 |
| T4 glue — negative | census 76 rows (1996 c1 / 3003 c8); **in-graph glue-launch marginal 1.96 µs** (dense mixed graph; 1.81 back-to-back), not the 4.03–4.09 trace → **corrects §7②'s "811 × 4.2 µs" (~2× overstatement)**; c1 glue ≈1.6 ms real, epilogue-able ≈0.9 ms; best fused chain 2.17 vs 5.39 µs/chain → −0.405 ms c8 / 0 c1 (bitwise); best c1 epilogue ≈ −0.16 ms → not funded; only >1 ms c8 item = 4-row HC-chunk rejoin `torch.cat` (328.9 calls, 1.558 ms) → HC 8-row path, round-7 −0.9…−1.0 c1 / −1.5…−2.0 c8 | `notes/50` §0; `kernel-fusion` 09:00; `notes/42` §9 |
| parity | **CROSSED: pp4096 2260.6/2190 = 1.032×** (1811.9 vs 1870.3 ms = 58.4 ms faster); **S2 1.031×**; **P1 2073.0/1728 = 1.20×**; pp512 **1181.6/857 = 1.38×**; decode **1.21 / 1.29 / 1.42×** (`tp8final` basis); vs `tp8final`: prefill +12.77 %, TTFT@4096 −231.3 ms, S2 −225.75 ms, P1 −7.66 s, c1 +0.4 %, c8 −1.0 %; progression 0.955× → 0.968× → 0.976× → 0.986×/0.987× → **1.032×/1.031×** | report; this note §7④/§8 |
| remaining (round 7) | MoE w1 expert-loop ~50–77 ms/48L; QSA hand-written HIP ~121 ms/12L; HC 8-row/Q8 c8 path (4-row HC-chunk rejoin cat 328.9/1.558 ms); HC epilogue fusions ~18–21 ms; GDN deprioritized; `--check` re-pin to `tp8k6f` done 09:10; warm-up tooling follow-up; **no config/tile lever left** | `notes/50` §5; QM 09:12 |
| rows chain | `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → `tp8gdn` → **`tp8k6f`** (+ same-binary control `tp8k6fo`; diagnostics `tp8k6off`/`tp8k6` on b1) | report; §1/§9 |
| edits | rev-5.26 header; §0 items 4/5/6④; §7② T4 calibration; §7④ round-6 bullets; §8 final measured block; §9 `tp8k6f` canonical + `tp8k6fo` control + `tp8gdn` round-5 + remaining rows; evidence-base bullet (rows chain); A.5 rev-5.26; reproducer ROUND 6. `tp8final` decode-basis stands; canonical → `tp8k6f` | — |



## Appendix A.6 — Round-7 lessons and the rev-5.27 record

### A.6.1 Rev 5.27 (2026-12-15 11:20) — FINAL round 7: HC out-param adopted; w1 withheld; AR not measured; canonical `tp8k7hc`

| item | value | source |
|---|---|---|
| `tp8k7hc` boot | 22-var = 21-var `tp8k6f` + `VLLM_QWEN4EXP_HC_MIX_OUT=1` (HC out-param; commit `5e73433462`; csrc `ops.h` +5 / `skinny_gemms_llmm1.cu` +51 / `torch_bindings.cpp` +4; `hyperconnection.py` +38; `envs.py` +7; default-OFF; bitwise); `.so b3 bf98202199a5c66e…` 131,716,624 B 10:08:37 (`_rocm_C aff1dccc…`, `_C_stable 91d6dec6…`, `_moe_C dcf94f2b…`); build `logs/k7_build.log` `BUILD_EXIT=0` 10:09:14, version `0.1.dev12670+g5e7343346.rocm714`; tree at boot `b34dc56dd8` (docs-only 42 §13 on `5e73433462`); env_sha `836f9f04`; KV 537,151; gate GREEN 10:48:49; bin_stale=0 | `lead` 11:04; QM 11:20; `notes/51` §5 |
| attach row | **c1 17.892 (55.9 t/s) / c8 49.889 (160.36 agg) / prefill_4096 2260.342 t/s / TTFT@4096 1812.115 ms / TTFT@512 432.708; S2 1811.9 ms = 2260.5 t/s; P1 63 184.95 ms = 2074.4 t/s** | same; scoreboard row `tp8k7hc` |
| control + Δ | `tp8k7fo` (21 vars, same `.so b3`, tree `5e73433462`, env_sha `56563a5d`): 17.908 / 51.662 / 154.853 / 2257.435 / 1814.449 / S2 1811.95 / P1 63 149.25; gate GREEN; ≡ `tp8k6f` ±0.5 % (no rebuild drift) → **Δ c8 −1.773 ms (−3.43 %), agg +5.503 (+3.55 %), c1 −0.016, prefill +0.13 %, S2 −0.05, P1 +35.7 (noise)** | same |
| HC out-param (ADOPTED) | removes 3 `torch.cat` per mix (96 mixes × 13.0 µs = **−1.25 ms L1**); e2e c8 −1.415 (`tp8k7f`) / **−1.773** (`tp8k7hc`) = **113–142 % transfer**; bitwise; zero-memory (KV +0.08 %, within boot spread); c8 agg **160.36 = 1.13×** vs llama.cpp (was 1.09×) | `notes/42` §13; `notes/51` §5; QM 11:20 |
| w1 (WITHHELD) | op-level b3: 7105 → 5799 µs/layer M=4096 uniform (**−18.1 %, −62.7 ms/48L**), skew64 6708 → 5034 (−25.0 %, −80.4), **bitwise**; 5 routings all −18…−25 % (uniform −18.1, skew64 −24.6, zipf −22.1, skew16 −25.4, skew128 −23.7); call shape/coverage identical (ncols_x 2560 / nrows_x 192 / ncols_y 4096 / top_k 10 / tpp 44544; 48 calls/prefill, 0 at M=512/c1/c8); nblocks max uniform 5355–5371; reload 1.5–2× not 8×. **E2E `tp8k7f`: prefill −30.75 t/s, TTFT@4096 +25.06 ms, S2 +29.05 ms (+1.60 %), P1 +836.55 ms (+1.32 %) — WORSE** | `notes/51` §5; `notes/33` §20/§20.1; QM 11:20 |
| w1 diagnosis | **routing excluded** (5 routings −18…−25 %, bitwise); call shape identical; remaining hypothesis = **in-forward context effect** (26 KB un-pipelined per-expert-run weight-tile loads lose the two-phase register-prefetch latency hiding; forward w1 overlaps the TP8 AR stream 560 ms/96 calls; op −1.29 ms/layer vs e2e +0.54 → ~+1.8 ms/layer unaccounted); round-8 decisive test = w1 kernel time in-forward trace (5.8 ms → effect outside w1; 7.6–9 → in-context); fix = K-chunk register prefetch / expert-aligned chunks CH12/16; `a96adcbbb3` stays default-OFF | same |
| AR push (NOT MEASURED) | `tp8k7ar` 24-var = 21 + HC + `CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1`: **boot hung at capture; no row**. Load witness CLEAN (PLE 31–32 s vs 178–185 s eager; loads 164.8–165.3 s cold; push one-shot + `Using ['CUSTOM']`; lazy line once 10:57:30 TP0 after all 8 loads 10:57:26); TP1–7 silent; no capture/KV; `shm_broadcast` 60-s warnings 10:58:29→11:01:29; 420 s timeout; tracebacks benign torchcodec probes; **mechanism = lazy 8-rank init only TP0 reaches at capture entry → deadlock** | `notes/45` §11.7/§11.8; `logs/ab/server-tp8k7ar-8100.log`; QM 11:20 |
| QSA HIP scoping | H1 first cut 13.23 vs Triton 10.07 ms/layer at full 4096 rows (**0.76×**) + numerics bug maxabs 8e-2 (512 rows 1.15×) → negative/unvalidated; ISA 224 vs 256 dot2 (no-pad win real) but **80 global loads/lane/tile vs 16** → 866 vs 735 instr, latency-bound; dominant item = sparse attention kernel **121 ms/12L** fulltail; **H2 design** (8 lanes/token, q in 48 VGPR, 24 loads/tile, ~370–400 instr, ~100 VGPR → 8–10 warps/CU): **4–6 ms/layer (1.7–2.5×; −48…−72 ms/12L)**, band 4–8, kill >8.0 → **conditional GO for 1.5–2 h round-8 prototype** | `notes/49` §8.2/§9; `notes/51` §5; QM 11:20 |
| parity | pp4096 **2260.342/2190 = 1.032×** (S2 2260.5/2190 = 1.032×); **P1 2074.4/1728 = 1.20×**; **pp512 1183.25/857 = 1.38×**; decode **c1 55.9/46.2 = 1.21×**; **c8 agg 160.36/141.5 = 1.13×** (was 1.09×) | report; this note §7④/§8 |
| c8 ceilings re-base | c8 step **49.889** (was 51.532) → trace shares AR 11.22 / HBM 9.22 / nodes 3.78 / kernel 26.24; HC mix cats removed (−1.25) → aggregate 160.36 vs 350–433 ceilings = **2.2–2.7× away**; remaining c8 lever = AR transport (11.22; push-8 unmeasured) + kernel block (26.24: hc ~10.2 now, gemm_dense 9.24, norm 5.75, moe 5.28, gdn 4.23, attn 2.67) + HBM 9.22 + nodes 3.78 | this note; §5.2 |
| rules/lessons | **§13.9 op-level win must be confirmed in-e2e** — routing-shape/context-dependent kernels can reverse sign (w1). **§13.10 deferred-init fixes must be validated at the later phase** — lazy AR init fixed the load but hung at capture. **Batch-8 PPL set is stochastic across runs** — round-6 "QSA 3e-5 set shift" attribution **withdrawn**; deterministic checks = prompt_ppl 1.231880 + batch1 [1.1195, 1.1195]. `--check` re-pinned to `tp8k7hc` (c1 17.892 ±2.5 %, c8 49.2–50.9, agg 157.2–162.6, prefill 2260.342 ±2.5 %, TTFT 432.708 ±2.5 %) | `notes/38` §13.9/§13.10; `notes/51` §5; QM 11:20 |
| remaining (round 8) | QSA HIP H2 prototype (4–6 ms/layer; kill >8.0); MoE w1 in-forward trace + prefetch/aligned-chunk fix; HC 8-row/Q8 c8 path; AR push-8 capture-phase lockstep init; HC epilogue fusions ~18–21 ms; GDN deprioritized | `notes/51` §5.2; QM 11:20 |
| rows chain | `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → `tp8gdn` → `tp8k6f` → `tp8k7fo` → **`tp8k7hc`** (control/diag rows around: `tp8k7fo` control, `tp8k7f` w1 diag, `tp8k7ar` aborted) | report; §1/§9 |
| edits | rev-5.27 header; §0 items 4/5/6④; §7④ round-7 bullets; §8 final measured block; §9 `tp8k7hc` canonical + `tp8k7fo`/`tp8k7f`/`tp8k7ar` + `tp8k6f` rows + remaining/rules; evidence-base bullet (rows chain); A.6 (rev-5.27 record + lessons); reproducer ROUND 7. `tp8final` decode-basis stands; canonical → `tp8k7hc` | — |



## Appendix A.7 — Round-8 lessons and the rev-5.28 record (final: QSA-HIP adopted; canonical `tp8k8qhipf`)

### A.7.1 Rev 5.28 (2026-12-15 14:10) — FINAL round 8: w1 128+64 fix + HC decode fast kernels + QSA-HIP H2 all adopted; C/A/B withheld; canonical b6 `tp8k8qhipf`

| item | value | source |
|---|---|---|
| `tp8k8qhipf` boot | 25-var = 22-var `tp8k7hc` env (21-var `tp8k6f` + `HC_MIX_OUT`) + `MOE_W1_LOOP=192` + `HC_MIX_FAST=1` + `QSA_PREFILL_HIP=1`; **b6 `_C ba42c70efd` 131,919,304 B 13:45:44 / `_rocm_C 32862d7634` 41,578,432 B 13:43:36**; anchor `c2d3f60a7e`; tree at boot `92875c16ce`; env_sha **`b5a6ec11`**; KV 537,151; load 158.76 s; gate GREEN first attempt 14:00:14; prompt_ppl 1.2318803027669676 + batch1 [1.119467,1.119467] bitwise; E all coherent; D [4×4,22×2,24×2,27×6,66,66] late-tie warning only; **HIP active 8/8 (`rows=4096 k_strides=(2924544,512,256,1) v_strides=(2924544,512,256,1) v_minus_k=512`), fallback 0, JIT fulltail warn 0**; warm-up 4096 1707.15 ms / 2399.33 t/s (int64 engine-geometry compile+run test passed); dirty=0/bin_stale=0/csrc_dirty=0; attach UTC 2026-12-15T06:01:08Z | `lead` 14:02; QM 14:15; `moerepack` 14:25; `notes/49` §10; scoreboard row 38 |
| attach row | **c1 17.947 (55.72 t/s) / c8 44.911 / agg 178.130 / prefill_4096 2436.795 t/s / TTFT@4096 1680.897 ms / TTFT@512 430.465 ms / S2 1683.15 ms (2433.5 t/s; 1679.8, 1686.5) / P1 58 762.35 ms (2230.5 t/s; 58 717.8, 58 806.9)** | same; scoreboard row `tp8k8qhipf` (row 38) |
| control + Δ | `tp8k8qhipfo` (b6 24-var, env_sha `5d544910`, tree at boot `ec447350fe`, gate GREEN first attempt 13:52:01, E coherent): 17.922 / 45.009 / 177.742 / 2376.481 / 1723.557 / 429.71 / 1727.25 / 60 510.1 (60 480.8, 60 539.4) → **ΔTTFT@4096 −42.66 ms (−2.47 %); ΔS2 −44.10 ms (−2.55 %); ΔP1 −1 747.75 ms (−2.89 %); Δprefill +60.31 t/s (+2.54 %); Δc1 +0.025; Δc8 −0.098; Δt512 +0.75 ms (+0.18 %) → pre-reg PASS** (ΔTTFT@4096 ≤−40 and/or ΔS2 ≤−40; |Δc1| ≤0.3; Δc8 ≤+0.2; t512 ±1 %); gates GREEN both; prompt_ppl/batch1 identical; b5→b6 no drift (qhipfo vs fast2 ±0.7 %); compare-rounded variants: 4096/2437 → 1680.755 / −42.66, 1723.9-rounded → −43.15 / −2.50 % | same |
| QSA-HIP H2 (ADOPTED) | `VLLM_GFX906_QSA_PREFILL_HIP=1`, default OFF: H2 5.77 vs 10.08 ms/layer (**1.75×**); in-engine op A/B synthetic geometry 10.061 → 5.812 (**1.731×, −4.249 ms/layer**, maxabs 4.657e-5 vs ref = Triton); real pooled KV 1199×448 → 3.5e9 bases > int32 → **int64 fix `130a16aefd`**; engine-geometry probe **H 5.807 vs T 10.029 = 1.727×**, H vs T 1.22e-4, vs ref 7.04e-5; op-level predicted −50.1 ms → e2e −42.66 = **85 %**; QSA 121 → ~70 ms/12L (10.03 → 5.81 ms/layer ×12); **QSA-HIP DONE** | `notes/49` §10; `lead` 14:02; QM 14:15; `moerepack` 14:25 |
| w1 fix (ADOPTED) | `MOE_W1_LOOP=192`, 128+64 two-phase split (`76172037d4`, `moe.cuh` +173/−5; b4 `.so ca83e707` 131,757,272 B): rows 0..127 existing `moe_q8_0_twophase<false>` + rows 128..191 new `moe_q8_0_w1_tp64` (K-chunk register-prefetch loop, 8 rows/thread, 1 scale/thread, LDS 10.5 KB, 0.75× dot/bytes, bitwise). In-forward trace: w1-loop 7.65 vs two-phase 6.85 ms/layer (op 5.82 vs 7.11) → in-forward latency confirmed; 192-row single tile spilled 31.1 ms/layer → rejected. Op A/B b4: M=4096 6883.3→5155.1 µs/layer (−25.1 %, −83.0 ms/48L), skew64 −24.8 %, M=2048 −24.3 %; gate M≥2048 (M=512 +7 % gated out; M=8/512/1024 bitwise). E2E: `tp8k8w1fo` 22-var 17.950 / 49.690 / 160.988 / 2261.0 / 1811.79 / 1811.8 / 63 207.8; `tp8k8w1f` 23-var 17.980 / 50.041 / 159.9 / **2376.0 / 1724.08 / 1728.5 / 60 489.5** → **prefill +5.09 %, TTFT@4096 −87.7 ms, S2 −83.3 ms (−4.60 %), P1 −4.30 %**; c8 +0.35 noise; w1 in-forward ~5.0–5.15 ms/layer → ~250 ms/48L (was 340) | `notes/51` §5.3; `notes/33` §20.2; `lead` 13:39 |
| HC decode fast (ADOPTED) | `VLLM_QWEN4EXP_HC_MIX_FAST=1` (`ad93e09ac2`, parent `30279a0e0b`; rows==8 single call): norm 8.5 + down 31.2 (2-row/CTA half2 chain; was 98.5 spill / 55.0) + up 28.9 (2-col/CTA, 3-step 8-lane shfl; was 71.3 / 55.6) = **68.5 µs/mix vs 120**; op A/B **117.74 → 58.58 (−5.68)**; c8 50.61 → 44.72 (−5.89 ms), agg 158.1 → 178.9 (+13.2 %); c1 bitwise; prefill untouched; zero extra memory; corroborating `tp8k8fast` c8 45.484 (−5.13); rows 1–4 bitwise, rows=8 block_input rel 9.9e-5 / injection 4.9e-4; HC traffic 11.5 → ~5.7 ms (97×~59 µs), ~150 → ~300 GB/s effective | `notes/42` §14; `lead` 13:39; QM 13:45 |
| c8 ceilings re-base | **c8 44.911 = AR 11.22 + hc ~3.8–4.9** (11.48 → 10.23 after P1 cats −1.25 → ~4.3 after fast −5.89) **+ gemm_dense 9.24 + norm 5.75 + moe 5.28 + gdn 4.23 + attn 2.67**; vs 350–433 → **2.0–2.4×**; agg 178.13 = 1.259× llama (141.5); c8 batch-8 spread 44.7–45.1 (boots), control 49.69–50.61 | this note; §9; QM 14:15 |
| C/A/B (WITHHELD) | `tp8k8dall` 27-var (QSA inert): **c8 45.719 / agg 174.98 (−4.89 ms / −9.66 %, +10.7 %) — decode leg measured**; then `tp8k8cmvf` 26-var **GPU memory fault**: `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half,float,int>` grid [1536,6] → HSA memory aperture violation → EngineDeadError → withheld pending round-9 **b7 = b6 + C T8 fix** (eager all-9 `[cu,na]` tables at the first non-capturing decode call (`cudaStreamIsCapturing` guard) + T8 `tables_ready` gate + narrow `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8 + `GDN_DEC_V2_T8_DEBUG=1` budgeted per-T D2H dump, safe skip on D2H failure); csrc/mamba/gfx906_decode_kernels.cu only, kernel untouched; **root cause OPEN** — persistent graph-pool reuse REFUTED by probe (`notes/46` §12 `c969232dcd`, CLOBBERED=False; port-moe amended 33/38/51 in `7fc7157382`); candidates: (1) profiling throwaway pool — `profile_cudagraph_memory` captures the 2 largest FULL graphs (T=8/T=7) into a throwaway pool freed before real KV alloc/capture → lazily-created per-T tables created during the profiling capture would dangle (T=8 healthy, T=7 untested); (2) a T<8-specific engine input anomaly; decisive = b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5) + stress/T-sweep/bisect; expected **c8 ~40.4–40.6 / agg ~197 = 1.39×**. C in-engine T=8 89.74→11.57 µs/layer (−2.81 ms/step), T=2 −2.30, T=4 −2.31; A −0.745 ms; B −0.360; total op ≈ −3.9…−4.2 → e2e −4.89 | `notes/46` §11; `notes/49` §10.5; `notes/38` §13.15; `lead` 14:02; QM 14:15 |
| parity | prefill **2436.8/2190 = 1.113×**; S2 **2433.5/2190 = 1.111×**; P1 **2230.5/1728 = 1.291×**; c1 **55.72/46.2 = 1.206×**; c8 agg **178.13/141.5 = 1.259×**; pp512 **1189.4/857 = 1.388×**; TTFT@4096 **1902/1680.90 = 1.132×** (like-for-like 1870.3/1680.90 = 1.113×); TTFT@512 **~1.40×**; b5 stage (`tp8k8fast2`): 1.083× / 1.082× / 1.254× / 1.21× / 1.264× / 1.38× / 1.10× | report; this note §7④/§8 |
| other | **MTP c8 closed negative** (verify cliff: dense 65.2 ms = 374 MMQ launches ×0.2; non-dense 156; even dense→0 = 110 t/s < 160.4; `tp8k8mtp` = profile row only: c1/c2 ~74.9/78.2, c8 negative, no scoreboard row, `notes/41` §8 / `notes/99`; `mtpwt` not run). **AR parked** (3 hangs; push kernel never ran; CA-IPC init side effect; round-9 bisect). `--check` pin: **c1 17.95 ±2.5 % (17.50–18.40); c8 43.8–45.6; agg 175.4–182.6; prefill_4096 2437 ±2.0 % (2388.3–2485.7; QSA-off rows fail by design); t512 430.5 ±2.5 % (419.7–441.3)**. E-red frequency: 2 of 6 clean b5/b6 boots (`tp8k8df`, `tp8k8fast`), 0/6 b4/b3; `tp8k8fast2`/`tp8k8dall`/`tp8k8qhipfo`/`tp8k8qhipf` clean first attempt → round-9 N=20 b4-vs-b5 stress | `lead` 14:02; QM 14:15; `notes/45`; `notes/46` §11; `notes/41` §8 |
| rules/lessons | **§13.12** E-coherence probabilistic (E red → retry same boot; GREEN → pass with note; twice red → reject); **§13.13** `hasattr` on implicitly-imported extension = false-negative trap (lazy `import vllm._rocm_C` + log witness; HIP active 8/8, fallback 0); **§13.14** limit/overflow checks + op A/Bs at **engine-max geometry** (real pooled KV 1199×448 → 3.5e9 bases; int64 `130a16aefd`); **§13.15** T-sweep + mixed-batch stress; one memory fault = disqualified; **§13.16** env witness full sorted `VLLM_*` + hash reconciled with `env_sha`, no tracked-file edits during measurement | `notes/38` §13.12–13.16; `notes/49` §10.7 |
| round-9 queue | **b7 = b6 + C T8 fix** (eager all-9 `[cu,na]` tables at the first non-capturing decode call (`cudaStreamIsCapturing` guard) + T8 `tables_ready` gate + narrow `GDN_DEC_V2_T8=1` → tokens==8 only (`=2` → 2..8 + `GDN_DEC_V2_T8_DEBUG=1` budgeted per-T D2H dump, safe skip on D2H failure); csrc/mamba/gfx906_decode_kernels.cu only, kernel untouched; **root cause OPEN** — persistent graph-pool reuse REFUTED by probe (`notes/46` §12 `c969232dcd`, CLOBBERED=False; port-moe amended 33/38/51 in `7fc7157382`); candidates: (1) profiling throwaway pool — `profile_cudagraph_memory` captures the 2 largest FULL graphs (T=8/T=7) into a throwaway pool freed before real KV alloc/capture → lazily-created per-T tables created during the profiling capture would dangle (T=8 healthy, T=7 untested); (2) a T<8-specific engine input anomaly; decisive = b7 debug boot `=2;DEBUG=1` + staggered 8→7→6→5) + stress/T-sweep/bisect (expected c8 ~40.4–40.6 / agg ~197 = 1.39×) → **E/N=20 b4-vs-b5 stress** → **AR bisect** (lockstep init) → **MTP c1/c2 profile** → **HC epilogue fusions / c1 norm** → HC P4 memory trade → GDN deprioritized; **QSA-HIP DONE** | `notes/42` §14.7; `notes/49` §10.6; `notes/45` §11.8; `lead` 14:02; QM 14:15 |
| rows chain | `tp8final` → `tp8repack` → `tp8hc` → `tp8moe` → `tp8gdn` → `tp8k6f` → `tp8k7fo` → `tp8k7hc` → `tp8k8w1f` (b4) → `tp8k8fast2` (b5) → `tp8k8qhipfo` (b6 control) → **`tp8k8qhipf` (b6, canonical)**; diagnostics `tp8k8w1fo`, `tp8k8df`, `tp8k8fast`, `tp8k8dall`, `tp8k8cmvf`, `tp8k8trc`/`tp8k8trw`, `tp8k8mtp` (profile only) | report; §1/§9 |
| edits | rev-5.28 FINAL: QSA-HIP adopted (not pending) — header/§0 items 4/5/6④/§7④/§8/§9 canonical `tp8k8qhipf` + b5 stage `tp8k8fast2` + b6 control `tp8k8qhipfo` + remaining/rules; evidence chain; A.7 (rev-5.28 record + lessons + round-9 queue); reproducer ROUND 8 FINAL. `tp8final` decode-basis stands; canonical → `tp8k8qhipf` | — |

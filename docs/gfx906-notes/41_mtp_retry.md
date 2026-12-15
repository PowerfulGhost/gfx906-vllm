# 41 — MTP re-test on the shipped config: the −26 % was our harness, not MTP

Owner: `mtp-retry` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Tree: `gfx906-vllm` (serving HEAD `a7bd9ce491`, code-bearing ship commit `85873c9833`).
Status: **mechanism found CPU-only (§2); pre-final boot (§5.1–§5.3, build#2 `.so`) — c1 valid, c5–c8/p2 void; coherent-base re-test on `tp8final` in §5.4 → verdict §6, command §7.**

Mission: re-test speculative decoding (`method=mtp`, depth 2) on the **shipped arm-B config**,
because `notes/29_e2e_matrix.md` §5.2 recorded −26.4 % / −32.4 % decode and
`notes/39_external_research.md` R1 argued that result is a measurement artifact.

---

## 1. The premise being tested

| claim | source |
|---|---|
| our MTP arm: S1 45.65 → 33.59 tok/s (**−26.4 %**), S2 44.78 → 30.29 (**−32.4 %**), acceptance healthy (mean length 1.86–2.17) | `notes/29` §5.2, `results/2026-12-14/l3-ab/ab-mtp/verdict.json` |
| same model family, 4× MI50: MTP draft-2 = **+17…+40 %** single-user | `sixvolts/llamacpp-gfx906-furnace` (R1 §5 P1) |
| on ROCm, vLLM **silently downgrades `cudagraph_mode` to PIECEWISE** whenever dynamic spec decode is on → 60 % of decode lost (105.6 → 168.2 tok/s when forced to `FULL_DECODE_ONLY`) | `davetha/mi210-llm-stack` docs/61 (R1 §4 G3, §5 P3) |
| MTP only pays after verify kernels are graph-safe for multi-column n≤8 | `0c33/mi50-vllm-lab` (R1 §5 P2) |

The falsifiable hypothesis handed to me: *the −26 % is MTP running under a downgraded/uncaptured
graph; force FULL and it should flip positive.*

**Result of the CPU-only investigation: the hypothesis as stated is false for our tree (there is
no silent PIECEWISE downgrade, and none fired in the MTP boot), but the conclusion "−26 % is an
artifact" is still correct — the artifact is in our own A/B harness, which never booted the MTP
arm with the shipped cudagraph config at all.**

---

## 2. Mechanism finding (CPU-only, no GPU touched)

### 2.1 There is no PIECEWISE forcing for spec decode in our tree

The only code path that handles "speculative decode + FULL decode cudagraphs" is
`CompilationConfig.resolve_cudagraph_mode_and_sizes()`
**`gfx906-vllm/vllm/config/compilation.py:1684-1702`**:

```python
# check that if we are doing spec-decode + decode full-cudagraphs it is supported
if (
    cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
    and uniform_decode_query_len > 1                      # = 1 + num_speculative_tokens
    and min_cg_support.value < AttentionCGSupport.UNIFORM_BATCH.value   # < 2
):
    if self.splitting_ops_contain_attention():
        cudagraph_mode = CUDAGraphMode.PIECEWISE          # <- the "G3" downgrade shape
    else:
        cudagraph_mode = CUDAGraphMode.NONE
    logger.warning(msg)
```

This **cannot fire for our model**: it requires the weakest attention backend to declare
`UNIFORM_SINGLE_TOKEN_DECODE` (1) or `NEVER` (0), and every backend Qwen3.8-Flash-Next uses on
gfx906 declares `UNIFORM_BATCH` (2):

| backend | site | support |
|---|---|---|
| GDN `mamba_attn` | `vllm/v1/attention/backends/mamba_attn.py:98` | `UNIFORM_BATCH` |
| PLE short conv | `vllm/v1/attention/backends/short_conv_attn.py:169` | `UNIFORM_BATCH` |
| GDN attention core | `vllm/v1/attention/backends/gdn_attn.py:206` | `UNIFORM_BATCH` |
| QSA (common) | `vllm/models/qwen4_exp/common/qsa.py:29` | `UNIFORM_BATCH` |
| QSA indexer | `vllm/models/qwen4_exp/common/qsa_indexer.py:654` | `UNIFORM_BATCH` |

Other things checked and ruled out:

* `_maybe_override_dynamic_sd_cudagraph_mode` (the function named in the external G3 doc) **does not
  exist** in our tree: `grep -rn "_maybe_override_dynamic_sd_cudagraph_mode" vllm/` → empty.
* `_normalize_piecewise_cudagraph_mode` (`vllm/config/vllm.py:1322-1342`) does the **opposite** of
  forcing piecewise: it *strips* `PIECEWISE` when `mode != VLLM_COMPILE` and breakable graphs are off
  (`fallback_mode = cudagraph_mode.without_piecewise()`). It can never turn a FULL mode into
  PIECEWISE, and it cannot fire at all for `FULL_DECODE_ONLY`.
* `resolve_cudagraph_mode_and_sizes` also downgrades on `piecewise_capture_available=False` only for
  modes that *require* piecewise (`FULL_AND_PIECEWISE`/`PIECEWISE`); `FULL_DECODE_ONLY` does not
  require it, so `-cc.mode=none` keeps it.
* `uniform_decode_query_len` is `1 + num_speculative_tokens` (`vllm/config/vllm.py:858`) = **3** for
  MTP depth 2; the model runner's `decode_query_len` is
  `num_speculative_steps + num_new_sampled_tokens_per_step` (`vllm/v1/worker/gpu/model_runner.py:477-480`)
  = 2 + 1 = 3 as well. That is the q the verify batch is dispatched at.

**Empirical confirmation from the earlier MTP boot itself:** `logs/ab/server-mtp2-8010.log` contains
`Capturing CUDA graphs (FULL): 2/2` and then `6/6` right after `Capturing autoregressive
speculator...` and **no** `setting cudagraph_mode=...` warning anywhere. So in the Δ26 % arm the FULL
decode graphs (including the MTP speculator's draft graphs) *were* captured — nothing was silently
downgraded to PIECEWISE-only.

### 2.2 The real artifact: the MTP arm was booted with the *rejected* cudagraph config

`bench/ab_l3.py` applies `--extra-flags` to every arm and **then overwrites the mtp2 arm's flags**,
discarding them (`bench/ab_l3.py:276-288`):

```python
    if args.extra_flags:
        for a in arms:
            a["flags"] = (a.get("flags", "") + " " + args.extra_flags).strip()
    if args.exp == "mtp":
        shape = TP8 if args.shape == "tp8" else TP2PP4
        for a in arms:
            if a["label"] == "mtp2":
                a["flags"] = shape + (' --speculative-config '
                                      f'{{"method":"mtp","num_speculative_tokens":{args.mtp_depth}}}')
                                      # ^ overwrites, so $CG never reaches the MTP arm
```

The documented invocation in `notes/29` §5.2/Appendix (`ab_l3.py mtp --shape tp8 --extra-flags "$CG"`)
therefore produced a **base arm on the shipped config and an MTP arm on the default config**.
The two boot commands are recorded verbatim in the arm boot logs (`[drun] cmd:` line 2) and in
`results/2026-12-14/l3-ab/ab-mtp/cmd.sh` / `plan.json`:

| | base arm (A) | mtp2 arm (B) |
|---|---|---|
| recorded flags | `--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]` | `--tensor-parallel-size 8 --speculative-config {"method":"mtp","num_speculative_tokens":2}` |
| resolved `mode` | `CompilationMode.NONE` | **`CompilationMode.VLLM_COMPILE`** (Inductor on) |
| resolved `cudagraph_mode` | `FULL_DECODE_ONLY` | **`FULL_AND_PIECEWISE`** |
| capture sizes | `[1,2,4,8]`, max 8 | `[1,2,3,4,5,6,8,9,12,16,18,24,32,40,48]`, max **48** |
| decode request sizes | `[1,2,4,8]` | `[1,2,3,4,6,8]` |
| graph passes in log | `FULL 2/2`, `FULL 4/4`, **no PIECEWISE** | `PIECEWISE 12/12`, `FULL 2/2`, `PIECEWISE 12/12`, `FULL 6/6`, speculator capture |

So the −26.4 %/−32.4 % number compares **arm B (the shipped, 22.0 ms winner) against "arm-A-style
compile + FULL_AND_PIECEWISE + default capture grid + MTP"**, which is exactly the cudagraph arm
`notes/30` §6 measured at **55.0 ms / 18.2 tok/s** and rejected as 2.5× slower. Three configuration
deltas (compilation mode, cudagraph mode, capture grid) are folded into the "MTP" delta, so the
result is **not a measurement of MTP on the shipped config** and must not be quoted as one.
`notes/29` §5.2's sentence "both arms … only the arm differs" is wrong for the MTP row, and its
mechanism story ("the verify batch does not ride the captured 1-row FULL graph") was an inference,
not a measured fact — in that boot the q=3 verify graph was in fact captured.

### 2.3 What the MTP verify batch needs from the capture grid

The verify batch is `num_reqs × (1 + num_speculative_tokens)` = `num_reqs × 3` **tokens**, dispatched
as a uniform-decode batch at q=3. Capture sizes are token-keyed and the decode grid is derived per
query length (`vllm/config/vllm.py:2991-3016`, `vllm/config/vllm.py:860-889`):

* With the shipped **legacy** grid `-cc.cudagraph_capture_sizes=[1,2,4,8]` and q=3, only
  `cdiv(s,3)*3 ≤ 8` survives → request counts `[1,2]` → captured verify batches of **3 and 6 tokens**.
  Single-stream (1 request × 3) *is* covered; concurrency ≥ 3 is **not** (8 requests → 24 tokens).
* The modern **split** knob `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]` (request
  counts, not tokens; adopted as the 4th "E" lever at 01:43) gives verify graphs of
  **3, 6, 9, 12, 15, 18, 24 tokens** → covers concurrency 1–6 and 8. (The first draft used the
  narrower `[1,2,4,8]` → 3/6/12/24, c1/c2/c4/c8 only; superseded — see the 01:00 correction above.)
  The draft's own one-token graphs come from `get_draft_decode_cudagraph_request_sizes()`
  (`vllm/config/vllm.py:891-912`; MTP is `one_token_draft_decodes=True` via
  `EagleSpeculatorConfig`) → the platform request grid `[1,2,3,4,5,6,8]` up to `max_num_seqs`
  (7 graphs).
* The two forms cannot be mixed: passing the legacy grid *and* a split size raises
  `ValueError: … cannot be combined with the prefill and decode CUDA graph capture sizes`
  (`vllm/config/vllm.py:3046-3062`).

**Conclusion for the re-test config:** shipped config plus MTP, with the decode capture grid widened
to the request counts MTP needs:

```
-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]
--speculative-config {"method":"mtp","num_speculative_tokens":2}
```

`FULL_DECODE_ONLY` is preserved (not downgraded) by `resolve_cudagraph_mode_and_sizes`; from the log
the expected witness lines are `CompilationMode.NONE`, `CUDAGraphMode.FULL_DECODE_ONLY`,
`Capturing CUDA graphs (FULL): …` with **no PIECEWISE pass**, and `Capturing autoregressive
speculator...`.

---

## 3. Boot and measurement plan (one boot; `bench/quick_probe.py` is the canonical probe)

### 2026-12-15 correction (01:00) — read this before §3.1

Three things moved after the first draft of this section; the rest of §3 is already updated to
match:

1. **The adopted shipped env has two flags, not one.** `VLLM_GFX906_Q8_MULTIVEC=1` (reval2 arm 3,
   00:50) **and** `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` (kernel-fusion / `kfusion-gdn` row, 00:51).
   The MTP arm must carry the same two-flag env, or the c1 delta is measured against a stale base.
   The on-binary control is the `kfusion-gdn` row; `probe-mv` (00:04) ran on the **old** `.so`
   `7d9d98fe…` with the one-flag env and is a **cross-check only**.
2. **The resolved capture grid is `[1,2,3,4,5,6,8,9,12,15,18,24]`** (the first draft had
   `[1,2,3,4,6,8,12,24]`; the E lever's request grid `[1,2,3,4,5,6,8]` superseded it — point 4).
   The draft's one-token graphs use the platform request grid `decode_cudagraph_capture_grid(8)` =
   **`[1,2,3,4,5,6,8]`** ("every count up to 6, then step 2 from 8"), not powers of two, so the MTP
   arm captures **7** draft decode graphs and **7** verify graphs (3/6/9/12/15/18/24 tokens). The
   speculator's prefill manager captures the target's verify request grid `[1,2,3,4,5,6,8]` as
   `Capturing prefill CUDA graphs (FULL): 7/7`. Expected bars are in §3.2.
3. **The boot is executed by sibling agent `mtp-boot`** (QM's ENGINE #5, label `mtp-retry`, port
   8100) with `scratch/mtp_retry_boot.sh` (v3, 01:55) + `scratch/mtp_retry_summary.py`; this note's
   §5–§7 are filled from that run's JSONs (`scratch/mtp_retry_assert.json`,
   `scratch/mtp_retry_score.json`, `results/quick_probe/mtp_retry_scoreboard.csv`, the l3 metrics,
   the server log) and independently cross-checked by `mtp-retry` with
   `scratch/mtp_retry_crosscheck.py` (raw-artifact recomputation). **Do not boot with
   `quick_probe.py` in boot mode for this arm**: at boot time `boot_server()` appended the legacy
   `-cc.cudagraph_capture_sizes=[1,2,4,8]`, which mixed with the split knob raises `ValueError`
   (`vllm/config/vllm.py:3046-3062`); since the 02:05 tool update its default boot flags are the
   split grid `[1,2,3,4,5,6,7,8]` + no speculator, so it still cannot boot the MTP arm as-is.
   Manual `server_restart.sh` boot + `quick_probe --attach` is the tested path (that is what the
   v3 script did).
4. **The canonical config gained a 4th lever while this note was being written** (sched arm E,
   adopted 01:43): the **split decode request grid `[1,2,3,4,5,6,8]`** (7 graphs; it fixes the
   concurrency 5–7 cliff: churn b6 −17 %, b5 −20 %, b3 −9.7 %, while **c1, c8, prefill and
   chunk unchanged**). The MTP arm boots on the 4-lever base:
   `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]`, so the q=3 verify graph set is
   **`{3,6,9,12,15,18,24}`** (7 graphs, from request counts 1..6 and 8) and the resolved token grid
   is **`[1,2,3,4,5,6,8,9,12,15,18,24]`** (draft one-token `[1,2,3,4,5,6,8]` ∪ verify set, max 24):
   main `FULL 2/2 + 7/7`, speculator `prefill FULL 7/7` and `decode FULL 7/7`. Because E leaves c1 and
   c8 untouched, the **c1/c8 control remains the `kfusion-gdn` row** (c1 21.433 ms, c8 55.58 ms,
   band 54.5–56.5); E's KV effect is small (584,612 → 585,499 tokens) and the MTP arm's KV is
   compared to that range. Boot provenance: clean tree HEAD `c6dd65fa47` at 01:58:30 (engine sources
   still `a154805d8d`; docs commits move HEAD only), `_C.abi3.so` `b4fe2226cb37…`, `_rocm_C`
   `3907faadd49c…`, binary manifest in `logs/ab/server-mtp-retry-8100.log.provenance.txt`; a
   `qsa.py` worktree edit was present at 01:57 and reverted before the boot (`tree_status` empty at
   01:58:30).


Conventions handed down by `lead`: **port 8100, label `mtp-retry`**
(container `qwen38-ab-mtp-retry-8100`), log `logs/ab/server-mtp-retry-8100.log`.
`bench/quick_probe.py` landed at 22:16 and is the canonical unit (1 boot + `dec_c1`, `prefill_4k`,
`dec_c8`, ~40 s of measurement, scoreboard row + trace JSON). It only boots the shipped config, so
the MTP boot is started manually through the same `bench/server_restart.sh` template and measured
with `quick_probe.py --attach` (no second boot).

### 3.1 The boot

```bash
export QWEN38_Q8_FILE=/home/powerfulghost/qwen38-flash-next/models/Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf
bash bench/server_restart.sh restart --label mtp-retry --port 8100 --gpus all \
  --log logs/ab/server-mtp-retry-8100.log \
  --env 'VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1' \
  --flags '--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8] --speculative-config {"method":"mtp","num_speculative_tokens":2}' \
  --max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --ready-timeout 600
```

Boot contract (`notes/34` 22:40 + quartermaster 23:50): take the lease first —
`bash infra/gpu_alloc.sh acquire 8 mtp-retry 90` — release it after; the script's
`acquire`/`release` stages do this and save the lease id to `scratch/mtp_retry_lease.id`.
**Provenance is pinned by quartermaster's GO**: the boot must run the same tree SHA and
`_C.abi3.so` sha256 they name, so `provenance` runs *before* `boot`, writes
`logs/ab/server-mtp-retry-8100.log.provenance.txt` (tree SHA, non-docs dirty files, sha256 of
every `gfx906-vllm/vllm/*.abi3.so`, editable-install target, model size/mtime), and aborts if
`EXPECT_TREE_SHA` / `EXPECT_SO_SHA` are set and differ from what is on disk; `assert` then
cross-checks the boot's `meta.txt git_commit` against the provenance tree.
`scratch/mtp_retry_boot.sh all` = preflight → acquire → provenance → boot → assert → probe → score.

`-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]` is **mandatory and exclusive**: no
legacy `-cc.cudagraph_capture_sizes`, because mixing them raises `ValueError` at
`gfx906-vllm/vllm/config/vllm.py:3046-3062`; and it is the **4-lever canonical grid** (sched E), not
the narrower `[1,2,4,8]` of the first draft. It gives the q=3 verify batch graphs at
3/6/9/12/15/18/24 tokens (request counts 1..6 and 8 — covering concurrency 1..8; the legacy
`[1,2,4,8]` derivation only covers 1/2 for q=3).

### 3.2 Boot-log assertions (all must pass before measuring; otherwise stop and report)

| must appear | meaning |
|---|---|
| `'mode': <CompilationMode.NONE: 0>` | compile-free, as shipped (a `VLLM_COMPILE` here means the harness/config regressed to arm A) |
| `'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>` | **the downgrade did not fire** — §2.1 says it cannot, this asserts it |
| `'decode_cudagraph_capture_request_sizes': [1, 2, 3, 4, 5, 6, 8]` (and the q=3 token grid) | the verify batch is inside the capture set |
| `Capturing CUDA graphs (FULL)` | FULL pass ran (expect a main-model pass and the speculator's) |
| `Capturing autoregressive speculator...` | MTP draft decode graphs captured |
| `GPU KV cache size:` | pool cost of the lookahead slots |
| `Model loading took … GiB` + no `Estimated … offload` line | the three provenance lines `notes/34` §Boot contract #5 requires; zero expert offload must be visible |

Expected resolved values (derived from `vllm/config/vllm.py:2694-3080` and the grid helpers
`decode_cudagraph_capture_grid(8)` / `prefill_cudagraph_capture_grid`; corrected 2026-12-15 — see
the correction above; treat a mismatch as a *finding*, not a boot failure):

```
'mode': <CompilationMode.NONE: 0>
'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>
'decode_cudagraph_capture_request_sizes': [1, 2, 3, 4, 5, 6, 8]
'max_decode_cudagraph_capture_requests': 8
'cudagraph_capture_sizes': [1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 18, 24]
    # union of: draft one-token graph sizes (request grid [1,2,3,4,5,6,8], q=1 -> 7 graphs)
    #           and the q=3 verify token sizes {3,6,9,12,15,18,24} (request counts 1..6,8)
    # prefill token sizes are stripped from the recorded grid under FULL_DECODE_ONLY
'max_cudagraph_capture_size': 24
'prefill_cudagraph_capture_token_sizes': [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48]  # recorded only
'use_breakable_cudagraph': False
'Capturing CUDA graphs (FULL): ...'                # main model: 2/2 profiling then 7/7 (verify graphs)
'Capturing autoregressive speculator...'
'Capturing prefill CUDA graphs (FULL): 7/7'       # speculator prefill manager: target verify request grid [1,2,3,4,5,6,8]
'Capturing decode CUDA graphs (FULL): 7/7'        # draft one-token graphs, request grid [1,2,3,4,5,6,8]
```

| must NOT appear | meaning |
|---|---|
| `Capturing CUDA graphs (PIECEWISE)` | a piecewise pass would mean `FULL_AND_PIECEWISE` came back; the shipped decode path is compile-free FULL |
| `setting cudagraph_mode=` / `not supported with spec-decode` | the §2.1 downgrade warning |
| `CompilationMode.VLLM_COMPILE` | Inductor in the decode path |

### 3.3 Measurement (all inside the same boot, ~2 min)

1. **Canonical probe** (the delivered scoreboard unit):
   `MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py --attach --port 8100 --label mtp-retry --server-log logs/ab/server-mtp-retry-8100.log --scoreboard results/quick_probe/mtp_retry_scoreboard.csv --note "MTP n2, shipped CG + q=3 decode grid"`
   (strict provenance is on: `quick_probe.parse_capture()` now recognises the split knobs and records
   `split:dec[1,2,3,4,5,6,8]/pre?`, so the MTP arm's capture spelling is provenance-clean; a mixed
   legacy+split spelling is reported `INVALID` and must not occur. A separate scoreboard file keeps
   the canonical one clean — the canonical rows stay shipped-config-only.)
2. **Directly comparable cells** (same tool as every baseline number in `notes/29`):
   `python3 bench/runner.py l3 --base-url http://127.0.0.1:8100 --no-server-start --cell S1,S2 --arm mtp2 --reps 1 --warmup 1 --model <MTP gguf> --model-name qwen38-flash-next --max-model-len 262144 --max-model-len-guard auto --server-log logs/ab/server-mtp-retry-8100.log --tag mtp-retry-l3` — ~45 s, yields `S1.out_tok_s` / `S1.tpot_ms` / `S2.prefill_tok_s` on the exact metric definition
   of the withdrawn arm (45.65 → 33.59) and of the shipped matrix (45.63 tok/s / 21.99 ms).
3. **Acceptance audit** from the server log's `SpecDecoding metrics:` lines during (1)–(2)
   (mean acceptance length, per-position acceptance, accepted/drafted/verified counts). This is
   what separates "MTP works but the graph is wrong" from "MTP does not fit this model".

### 3.4 Scoring under multi-token steps — the one metric trap

`quick_probe.step_ms` is the **median of pooled inter-token intervals** (`notes/29` A.4
definition). That is exact when a step emits one token, but under MTP a step emits 1–3 tokens
back-to-back, so the pooled ITL distribution is mostly ~0 intra-step intervals plus one large
step gap and **its median is meaningless**. So for this arm:

* `quick_probe`'s `step_c1_ms` / `step_c8_ms` / `agg_c8_tok_s` are **not used** as the verdict;
  the trace JSON's per-cell `harness_out_tok_s` (`out_tok_s.median`, tokens / decode window) is.
* **decode tok/s** = `harness_out_tok_s` (c1) and `8 × harness_out_tok_s` (c8 aggregate);
* **tokens per step** = mean acceptance length `L` from the log;
* **engine step time** = `L × 1000 / decode_tok_s` (ms) — comparable to the baseline 21.99 ms step
  (L = 1) and the current c8 step **55.58 ms** (band 54.5–56.5);
* **graph-or-not test**: if `L ≥ 1.5` (draft works) but `L × 1000 / decode_tok_s` is much larger
  than the baseline step × (verify-batch cost factor), the verify/step is the problem, not the
  draft head.

### 3.5 Baseline control — which number, and why

**The control is the canonical scoreboard row `kfusion-gdn` (00:51)** — the current shipped
config on this board with the two adopted flags, measured with the same tool in the same host
state on the frozen binary (`_C.abi3.so` `b4fe2226cb37`, `bin_stale=0`, `env_sha=83b30def`, tree
`41b5b24f87`):

| field | control (shipped, two-flag env) | note |
|---|---|---|
| `step_c1_ms` | **21.433 ms** → **46.66 tok/s** | c1 is the verdict cell; MTP must beat this |
| `step_c8_ms` | **55.58 ms** → agg **143.94 tok/s**; quick-probe's **band 54.5–56.5 ms / agg ~142–147** | **c8 is a band — do not point-compare** |
| `prefill_4096_tok_s` | **1666.5 t/s** | MTP must not move prefill; a drop indicts the draft overhead |
| `ttft_512_ms` | 492.6 ms | sanity |
| KV pool | `584,612` tokens | MTP lookahead slots expected to cost ~20–24 % of this |
| capture / allreduce | `[1,2,4,8]` / `[]` | the MTP arm must print FULL-only and `[]` |
| provenance | tree `41b5b24f87`, `_C.abi3.so` `b4fe2226cb37`, `bin_stale=0` | quartermaster pins the exact pair in the GO; baseline `_C` `b4fe2226cb37…`, `_rocm_C` `3907faadd49c…` |

**The 4th (E) lever in the MTP boot does not move this control**: sched arm E measured
"b8/chunk/prefill/c8 unchanged" and c1 is a single-stream cell (E only fixes concurrency 5–7);
its KV cost is 584,612 → 585,499 tokens (~+0.15 %). The MTP arm's KV is compared to that range.

Superseded references, kept for provenance: `notes/29` §A.1 45.63 tok/s / 21.99 ms;
`probe-mv` row 00:04 **on the old binary `7d9d98fe…` with the one-flag env** (c1 21.97 ms,
c8 56.87 ms, agg 140.7) — **cross-check only, not the control**; `notes/31` 59.7 ms / 134 tok/s
(HC+MMVQ-band only). The two adopted flags moved c1 21.97 → 21.43 ms and c8 56.87 → 55.58 ms.

Older numbers that are **not** used as the control:

| number | why not |
|---|---|
| 128.1 ms / 58.3 tok/s at 8 streams (`notes/29` §A.3) | pre-cliff-fix; would flatter any MTP c8 claim by 2.2× |
| 59.7 ms / 134 tok/s (`notes/31`, HC+MMVQ-band only) | superseded by the adopted MULTIVEC + GDN flags |
| 45.63 tok/s / 21.99 ms (`notes/29` §A.1) | cross-check only; the current shipped row is 2.5 % faster |

**c8 is a band, not a point**, so the c8 verdict is "inside the 54.5–56.5 ms band", "below the
band" or "above the band", never a point delta.

Two pre-registered predictions (so the c8 cell is not misread):

* **c1 is the verdict cell.** Breakeven is exact: baseline 1-row step **21.43 ms**, acceptance
  L ≈ 1.9 tokens/step (observed 1.86–2.17 in the withdrawn arm) → MTP wins iff the new step
  (2 draft replays + 1 × 3-row verify replay) is **< L × 21.43 ≈ 40.7 ms**. So a win needs
  L ≥ 1.5 *and* the multi-row verify + draft replays to cost < ~1.9× a 1-row step. If
  `L × 1000/decode_tok_s` lands at 29–40 ms that is a real +5…40 %; at ≥ 41 ms MTP is a loss at
  depth 2.
* **c8 is expected to lose even if c1 wins, and that is not a contradiction.** With MTP the
  c8 step verifies 8 requests × 3 = **24 rows**, far outside the 5–8-row multivec band
  (`VLLM_GFX906_Q8_MULTIVEC` covers vecs 5..8; 24 rows is past it), so the verify re-reads
  weights; breakeven there needs the 24-row step **< 1.9 × 55.58 = 105.6 ms**. The note will
  report it as "verify-batch width", not as "MTP does not work"; c8 is a serving-throughput
  cell, c1 is what the external +17…40 % claims are about.

### 3.6 Decision rule (fixes the verdict in advance)

| observation | verdict |
|---|---|
| `dec_c1` tok/s **> baseline + 5 %** and `L ≥ 1.5`, FULL graphs confirmed | **MTP wins** → make the §7 config the documented production one, update `notes/09` §10 and `notes/29` |
| the same, **and** c8 step **> 56.5 ms** (above the adopted 54.5–56.5 ms band) | **single-stream win only** — ship it for c1-dominated serving (or gate MTP by batch size); report both numbers, do not claim a throughput win. This is the expected shape (§3.5 prediction 2). Quote the old 55–60 ms band as historical context only |
| `L ≥ 1.5` but tok/s within ±5 % | **graph/cost-limited** — MTP works, step cost eats it; report step decomposition, do not claim a win |
| `L < 1.3` or 0 acceptance | **model-specific failure** (not a graph artifact) — record as negative with the acceptance numbers |
| tok/s **lower** with FULL graphs + `L ≥ 1.5` | **real loss on this model/shape** — record as a negative, retract R1's optimism for TP8/QSA |
| no FULL capture / mode downgraded in the log | **stop** — report the log and do not publish numbers |

Conditional second boot (only if the win appears): same command with
`num_speculative_tokens: 1` for the depth sweep. If the first boot's log shows the §2.1 downgrade
firing (it should not), fallback = `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE`.

### 3.7 15-minute window budget

As run (see §5.2): clean boot #2 **5 m 34 s** (fused 191 GB MTP GGUF + PLE 6.33 GiB/worker ×8 on
CPU; boot #1 was killed at 3 min on a tree race — §5.3), probe+score+extra cells ~4 min; whole
lease **15 m 44 s** incl. boot #1 kill/reset. The 15-min T+ kill rule was respected: boot #1
produced no usable data and was killed.

---

## 4. Harness defect: fixed, verified, and the other three arms audited

### 4.1 The fix (`bench/ab_l3.py`, CPU-only, no GPU)

* the `mtp2` arm no longer spells `--speculative-config` in its `flags` (that is what made the
  later post-processing replace instead of append);
* the `if args.exp == "mtp"` block **appends** the speculative config to the arm's current flags;
* a new invariant `assert_extra_flags_survived(arms, args.extra_flags)` raises `SystemExit` if any
  arm's final flags lost any whitespace-separated `--extra-flags` token, and an explicit check that
  the `mtp2` arm still contains `--speculative-config`. This makes the 2026-12-14 failure mode
  impossible to reintroduce silently for **any** experiment, not just `mtp`.

Verification (CPU, `--dry-run`, 16/16 checks, throw-away tags removed afterwards):
`mtp --shape tp8 --mtp-depth 1|2 --extra-flags "$CG"` → **both** arms carry the shipped CG block,
only `mtp2` carries `num_speculative_tokens=<depth>`, `base` carries none; `repack` and
`moe_ladder` dry-runs unchanged (all arms keep the CG block); the guard raises
`lost --extra-flags` on a simulated overwritten arm and passes a fixed one.

### 4.2 Audit of the other three arms' recorded boots (lead's request)

Method: `results/2026-12-14/l3-ab/<arm>/plan.json` + `cmd.sh` (what was actually executed and
booted, written before the run), cross-checked against the `[drun] cmd:` line and the resolved
`compilation_config` of the arm boot logs.

| experiment | arms | shipped CG block on every arm? | same-model file? | verdict |
|---|---|---|---|---|
| `repack` | `off` (kill switch), `on` | **yes, both** (`mode=none`, `FULL_DECODE_ONLY`, capture [1,2,4,8]) | yes, 6-shard `Q8_0` | **clean** — the +3.0…3.6 % prefill delta is a valid A/B |
| `moe_ladder` | `off`, `on` | **yes, both** | yes, 6-shard `Q8_0` | **clean** — the +2.0 % decode delta is a valid A/B |
| `tp` (shape) | `tp8`, `tp2pp4`, `tp2pp2`, `tp4` | n/a (never ran; no `--extra-flags` was passed, and the experiment has no post-override block) | yes, 6-shard `Q8_0` | **not corrupted** (no result), but note its `tp8` arm is a bare shape boot, *not* the shipped config — anyone running it must pass `--extra-flags "$CG"`, which now reaches every arm |
| `mtp` | `base`, `mtp2` | **no — `mtp2` only** (the bug) | both use the fused MTP GGUF | **corrupted**, withdrawn in `notes/29` §5.2 and re-tested here |

So exactly **one** arm of **one** experiment was corrupted. The `--extra-env` path was never at risk:
`build_arm_spec()` appends `extra_env` to every arm after the arm's own env, and no post-block
touches `env` (verified by reading `ab_l3.py:205-240` and by the recorded `plan.json` env blocks).

---

## 5. Boot result (filled after the boot)

> **Current result is §5.4 (coherent base, `tp8final` + MTP n2, `.so ff25938d`, 04:33–04:50).** The
> 02:02–02:13 boot in §5.1–§5.3 ran on build#2 `.so b4fe2226cb37`, whose rows-5–8 dense-GEMV
> corruption voids **c5–c8 outputs, step timings and acceptance** (c1–c4 valid; `notes/29` §Q /
> `notes/99` §19.3). On the coherent base the p2 acceptance collapse disappears, c2 is measured as
> a win, and the real cliff is c3. §6 and §7 are written against the coherent base; the build#2
> numbers below are kept as the historical record and marked void where applicable.

**Measured 2026-12-15 02:08–02:12 on the clean boot of tree `c6dd65fa47` (engine sources `a154805d8d`,
`_C.abi3.so` `b4fe2226cb37…`, `_rocm_C` `3907faadd49c…`, two-flag env + E split decode grid + MTP n2,
label `mtp-retry` :8100).** Boot #1 (01:58:41) was killed at 02:01:45 because moerepack's FLA
`chunk_h` commit landed while weights were loading; the commit was saved, HEAD reset to clean
`c6dd65fa47`, and boot #2 ran on the clean tree. After probe+score the FLA commit was restored by
`git cherry-pick 7b1e003872` onto the docs-advanced HEAD → **`post_boot_commit=226718843d`**
(Python-only default-OFF FLA + note 33; `csrc` diff vs `a154805d8d` EMPTY; `.so` unchanged; docs
commits `271017c08d`, `08d6469dd7` preserved). The note below uses the **boot-time tree
`c6dd65fa47`** for the row's `sha`, `dirty=0`, `bin_stale=0`, `csrc_dirty_since_build=0`.
After release the branch advanced with other agents' default-OFF commits (`9cad80af02` QSA prefill
narrow, `319ea3b612` HC prefill operands, `6cf14c8377` GDN out_proj fp16 pin, docs `a303164a7b`);
**none of those were present in the measured boot tree**.

**Scope vs the later venue-final config (`tp8final`, notes/29 §Q, 04:1x):** this MTP measurement was
taken at 02:02–02:13 on the *then-shipped* two-flag + E-grid config (`_C` `b4fe2226cb37`; control
c1 21.433 ms / c8 55.58 ms, prefill 1666.5, TTFT 492.6, KV 584,612). The venue-final `tp8final`
config (11-flag `FINAL_ENV` + split grid `[1..8]`, `.so` `ff25938d2c7d`; c1 **17.867 ms**, c8
**52.195 ms**, agg 153.27, prefill 2004.7, TTFT 462.0, KV 589,491) was adopted afterwards and
**MTP was not re-measured on it** (notes/29 §Q excludes MTP as a separate single-stream serving
mode). Extrapolating only: MTP's c1 step (~29.7 ms) would still sit below the tp8final c1
breakeven `1.98 × 17.867 = 35.4 ms` (margin ~1.19×, smaller than 1.43×) and the c8 step (~222 ms)
would still be far above `1.80 × 52.195 = 94.0 ms`; **these are estimates, not measurements** — a
fresh `tp8final` + MTP boot is required before quoting MTP numbers on the final config.
**Done: the coherent-base re-measure is §5.4 (04:33–04:50); it replaces these extrapolations.**

### 5.1 The four cells (pre-final / build#2 boot — c1 valid, c5–c8 void; coherent base in §5.4)

| cell | config | status | result |
|---|---|---|---|
| **(a) baseline** | shipped 4-lever config: two-flag env (`Q8_MULTIVEC=1;GDN_GROUPED_MMVQ=1`), `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY`; control row `kfusion-gdn` ran on the pre-E legacy grid `-cc.cudagraph_capture_sizes=[1,2,4,8]` (`pdprof` attach replicated it: c1 21.441 / c8 55.676 / agg 143.69 / prefill 1664.4); E split grid `[1,2,3,4,5,6,8]` is now the shipped spelling and changes only b3/b5/b6/b7 (c1/c8 graphs identical) | measured (`kfusion-gdn` 00:51; same binary `b4fe2226cb37`, same two-flag env) | c1 **21.433 ms / 46.66 tok/s**; c8 **55.580 ms / 143.94 agg** (band 54.5–56.5); prefill 1666.5 t/s; TTFT512 492.6; KV 584,612 (E grid: 585,499) |
| **(b) shipped + MTP n2, FULL graphs** | (a) + E split grid `-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]` (no legacy grid) + `--speculative-config {"method":"mtp","num_speculative_tokens":2}`, fused MTP GGUF; tree `c6dd65fa47`, `_C` `b4fe2226cb37`, `_rocm_C` `3907faadd49c` | **measured (this boot, 02:02:33→02:13:00); quick_probe c8 cell aborted on its 200 ms ITL-stall guard → c1/c8 taken from l3 cells + log acceptance (see §5.3)** | **c1 WIN: +43.4 % vs control** (S1 66.91 tok/s vs 46.66; +46.6 % vs the withdrawn ab-mtp base arm 45.65; matrix S1 45.63), tpot 15.00 ms, L 1.98 → step 29.7 ms (tpot×L; 1.39× baseline) vs breakeven 42.4 ms; S2 79.53 tok/s (+77.6 % vs the withdrawn ab-mtp base arm 44.78; matrix S2 44.78), L 2.49 → step 31.4 ms (1.40× baseline); **c5/c6/c8 LOSE ≈ −55 %** (c8 agg 65.1 vs 143.94; step ≈222 vs 55.6 ms; c5 pure agg 52.6 (wall 48.85)/173 ms vs E plain 43.1 ms; c6 pure agg 57.5 (wall 52.44)/192 ms vs E plain 45.1 ms); prefill 1662–1669 t/s unchanged; KV 463,018 (−20.8 %) |
| **(c) breakable fallback** | (b) + `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE` | **not run** — not needed: boot #2 log shows `mode=NONE`, `cudagraph_mode=FULL_DECODE_ONLY`, main FULL 2/2+7/7, spec prefill FULL 7/7, spec decode FULL 7/7, **zero PIECEWISE / VLLM_COMPILE / downgrade warnings**; the §2.1 downgrade did not fire and the FULL-graph hypothesis is directly tested in (b) | — |
| **(d) depth sweep** | (b) with `num_speculative_tokens: 1` | **not run** — (b) is not a clean c1+c8 win (c5–c8 lose ~55 %, and the p2 acceptance collapse at batch ≥5 is a draft-path finding, not just depth); a second boot was not in the 15-min budget and would not rescue c8 (depth 1 still verifies 2×8=16 rows, outside the 5–8-row multivec band) | — |

### 5.2 Fields

> **Void on build#2:** every c5/c6/c8 row and the draft-acceptance (`p2 collapse`) rows below
> describe outputs/timings from the corrupt build#2 binary (`notes/29` §Q); the coherent-base
> replacement is §5.4, where p2 no longer collapses. c1/S1/S2, prefill, TTFT, KV and capture rows
> are valid for the two-flag+E base.

| field | value |
|---|---|
| boot command (exact) | `QWEN38_Q8_FILE=/home/powerfulghost/qwen38-flash-next/models/Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf`; `bash bench/server_restart.sh restart --label mtp-retry --port 8100 --gpus all --log logs/ab/server-mtp-retry-8100.log --env '<two-flag block>' --flags '--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8] --speculative-config {"method":"mtp","num_speculative_tokens":2}' --max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --ready-timeout 600`; env block = `VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1`; driven by `scratch/mtp_retry_boot.sh` (preflight → acquire → provenance → boot → assert → probe → score with `EXPECT_TREE_SHA=c6dd65fa47…`, `EXPECT_SO_SHA=b4fe2226cb37…`, `EXPECT_ROCM_SHA=3907faadd49c…`, `EXPECT_MANIFEST_FILE=scratch/build_manifest_a154805d8d.txt`; exact `[drun] cmd:` in `logs/ab/server-mtp-retry-8100.log`) |
| log | `logs/ab/server-mtp-retry-8100.log` (+ `.meta.txt`, `.provenance.txt`, `.kv.txt`); run transcript `scratch/mtp_retry_run.log`; assertion JSON `scratch/mtp_retry_assert.json`; score JSON `scratch/mtp_retry_score.json` |
| **provenance (GO contract)**: tree SHA + `_C.abi3.so` sha256 (all `*.abi3.so`) | **boot-time `sha=c6dd65fa47…`** (meta `git_commit` == provenance `tree_sha` == `EXPECT_TREE_SHA`; engine sources `a154805d8d`, `git diff a154805d8d..c6dd65fa47 -- csrc vllm tests` EMPTY; `dirty=0`, `csrc_dirty_since_build=0`); `_C.abi3.so` **`b4fe2226cb378aaf9c7eb32d6fdcb4404d23503d8db1099fbcbedc02c310f00a`** (131,199,128 B, 00:27:57), `_rocm_C` **`3907faadd49c1e41f228a30ceb86c1214f2d502f9ba55935a75cbe68513cd589`**; all 7 `.abi3.so` matched `scratch/build_manifest_a154805d8d.txt` in `provenance`; `_C` still `b4fe2226cb37` at assert time; model 191,000,656,320 B. **`post_boot_commit=226718843d`** (FLA `chunk_h` cherry-pick, Python-only default-OFF, `csrc` empty, `.so` unchanged, note 33). No quick_probe row was written (c8 abort) → arm identity for the score is from boot meta + `_C` hash + l3 cells (never another label's trace) |
| resolved `mode` / `cudagraph_mode` | **`CompilationMode.NONE: 0`** / **`CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)`** (EngineCore 02:03:15, `v0.1.dev12521+ga154805d8`); `use_breakable_cudagraph=False`, `enable_prefix_caching=False`, TP8×PP1 |
| `decode_cudagraph_capture_request_sizes` / captured token sizes | **`[1, 2, 3, 4, 5, 6, 8]`** (E, max requests 8); resolved `cudagraph_capture_sizes` = **`[1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 18, 24]`**, `max_cudagraph_capture_size=24`; verify token sizes `{3, 6, 9, 12, 15, 18, 24}` (q=3 × req 1/2/3/4/5/6/8); draft one-token grid `[1,2,3,4,5,6,8]`; prefill recorded-only `[1,2,3,4,6,8,12,16,24,32,40,48]`; exact-grid match = yes (0 findings) |
| capture lines (`FULL`, speculator) / any PIECEWISE | `Capturing CUDA graphs (FULL):` **2/2** (profiling sample) then **7/7** (actual verify graphs); `Capturing autoregressive speculator...`; `Capturing prefill CUDA graphs (FULL): 7/7`; `Capturing decode CUDA graphs (FULL): 7/7`; `Graph capturing finished in 28 secs, took 0.29 GiB` (main model) then `… in 7 secs, took 0.18 GiB` (speculator); **no PIECEWISE bar, no `VLLM_COMPILE`, no `FULL_AND_PIECEWISE`, no `setting cudagraph_mode=` / spec-decode warning**; `max_num_scheduled_tokens is set to 4096` present; `Using []` both `tp:0` and `ep:0` |
| KV pool (tokens) vs shipped 584,612 | **463,018** (−20.8 %; E-grid control 585,499); `Maximum concurrency … 1.77x`; lookahead depth-2 slots cost the pool, as expected |
| control (canonical scoreboard row `kfusion-gdn`, 00:51; `pdprof` attach 01:06 replicates it: c1 21.441 / c8 55.676 / agg 143.69 / prefill 1664.4) | c1 **21.433 ms / 46.66 tok/s**; c8 **55.580 ms / 143.94 agg**, band 54.5–56.5 ms; prefill 1666.5 t/s; TTFT512 492.6; KV 584,612; tree `41b5b24f87`, bin `b4fe2226cb37`, `bin_stale=0`, `env_sha=83b30def`. **Same binary + same two-flag env as the MTP arm**; old `probe-mv` (21.972 / 56.866 / 140.68 / 1663.4) is old-binary/one-flag **cross-check only**, not used. Resolved-config confound check: **PASS** — both sides `mode=NONE` + `FULL_DECODE_ONLY`, same binary, same two-flag env; only deltas = speculator and legacy `[1,2,4,8]`→E `[1,2,3,4,5,6,8]` capture spelling (req-1 and req-8 graphs identical, so c1/c8 directly comparable) |
| `dec_c1` `harness_out_tok_s` / effective decode tok/s / `L` / step | quick_probe trace **not written** (c8 abort); c1 cell printed pooled-ITL `step=29.93 ms` (invalid metric; its `33.4 tok/s` is the degenerate median-ITL number — not quoted), TTFT 494.77 ms, c1-cell prefill 1034.8 t/s (512/494.8 ms). **Canonical c1 = l3 S1 (512/256, conc 1, same tool as the withdrawn ab-mtp base arm 45.65): `out_tok_s` 66.91 tok/s**, tpot 15.00 ms, TTFT 494.1 ms; **L(S1)=1.98**; **engine step = tpot×L = 29.7 ms** (L×1000/tok_s = 29.6 ms; **1.39× baseline**); breakeven L×21.433 = **42.4 ms** (margin 1.43×); **+43.4 % vs control 46.66** (+46.6 % vs the withdrawn ab-mtp base arm 45.65; matrix S1 45.63). c1's own 128-out window: L=2.23 (pos .733/.500). S2 (4096/256): **79.53 tok/s**, tpot 12.62 ms, TTFT 2454.8 ms, **L=2.49** → step **31.4 ms** (1.40× the 22.44 ms S2 baseline); +77.6 % vs the withdrawn ab-mtp base arm S2 44.78 (matrix S2 44.78) (prompt-dependent acceptance) |
| `prefill_4k` tok/s | quick_probe **1661.95 t/s** (TTFT 2464.57 ms); l3 S2 **1668.55 t/s** (TTFT 2454.83 ms); control 1666.5 → **unchanged (−0.3…+0.1 %)**; S1 TTFT 494.1 vs 492.6; S2 TTFT 2454.8 vs shipped matrix 2455 (ab-mtp base arm 2454.8–2456.1). MTP does not move prefill |
| `dec_c8` decode tok/s / step / `L` | quick_probe c8 cell **aborted** (`only 18 clean ITLs after the last 200 ms stall`): MTP's c8 step is ~222 ms and emits 1–3 tokens per step, so its ITLs are bimodal (near-zero intra-step gaps + ~200–300 ms step gaps); many exceed the 200 ms prefill-stall marker, the last one lands near the end, and `pure_step_tail` keeps only 18 ITLs; no trace/row. **Canonical c8 replacement = l3 S1 conc=8 (512/256, no warmup): per-stream 8.14 tok/s → pure-decode aggregate 65.09 tok/s** (wall agg 58.63), tpot **123.41 ms**, TTFT 2471.6 ms; **L(c8)≈1.80** → **engine step ≈ 222 ms** (tpot×L = 222.1; 1.80×1000/8.14 = 221.2) vs control 55.58 ms (**+298 %**), agg **−54.8 %** vs 143.94; breakeven L×55.58 = **100.0 ms**. Corroborated by server-log throughput during the qp c8 cell: `Avg generation throughput 52.7/54.3 tokens/s`, L 1.80/1.77. **c5**: 10.51 tok/s/stream → pure agg 52.57 (wall agg 48.85), tpot 95.49, L 1.81 → step **~173 ms** (4.01×) vs E plain b5 43.1 ms; **c6**: 9.58 tok/s/stream → pure agg 57.51 (wall agg 52.44), tpot 104.75, L 1.83 → step **~192 ms** (4.25×) vs E plain b6 45.1 ms; c5/c6 pure agg vs E plain b5 116.0 / b6 133.0 → **−54.7 % / −56.8 %**. b3/b7 not measured (b7 would pad to b8 graph; E b7 ~55.2 ms); no MTP b3 claim |
| l3_e2e S1 `out_tok_s` / `tpot_ms` / S2 `prefill_tok_s` (comparable to 45.65 / 21.99 / 33.59 arm) | **S1: 66.91 tok/s / 15.00 ms** (ttft 494.1); **S2: 79.53 tok/s / 12.62 ms / prefill 1668.55 t/s** (ttft 2454.8). Cross-checks vs A/arm: S1 out +46.6 % vs 45.65, S1 tpot 15.00 vs 21.99 −31.8 %; S2 out +77.6 % vs 44.78; S2 prefill −0.0 % vs 1668.7. (`S1.tpot_ms` under MTP is ms per *output token*; implied engine step = tpot×L, not tpot.) Files: `results/2026-12-14/l3/20261214T180833Z-mtp-retry-l3/metrics.json`, `…181108Z-mtp-retry-c8`, `…181144Z-mtp-retry-b5`, `…181211Z-mtp-retry-b6` |
| acceptance: mean length, per-position, accepted/drafted/verified | 15 `SpecDecoding metrics` windows, 7,560 verified / 3,780 draft steps; **overall weighted L = 1 + Σaccepted/Σdrafts = 1.861** (accepted 3,255; drafted 7,560; avg draft acceptance 43.1 %); weighted per-position **p1 0.675 / p2 0.187**. **Per-cell L (windows decompose exactly onto cells):** c1(qp 128-out) 2.23 pos .733/.500; S1 1.98 .593/.390; S2 2.49 .825/.660; **c8 1.80 (~.66/.12); c5 1.81 (~.69/.12); c6 1.84 (~.67/.15)**. **Finding — draft quality collapses at batch ≥5, independent of verify width:** p1 0.62–0.79 / **p2 0.10–0.17** at c5/c6/c8 (avg draft 37–44 %) vs p1 0.73–0.83 / **p2 0.39–0.66** at c1 (avg draft 49–74 %); at c5–c8 the second drafted token is almost always rejected. Suspected draft-path defect at batch ≥5 (draft QSA/indexer `share_mtp_topk_indices` path or captured draft-graph row mapping); needs a greedy-text equality check at c8 to separate "wrong draft" from "correct draft, lower acceptance". **Do not attribute the c5–c8 loss to verify width alone** — both the ~4× step (24-row verify outside the 5–8-row multivec band + 2×8-row draft replays) and the p2 collapse are real |
| boot time / probe time | lease 01:57:16 → release 02:13:00 (15 m 44 s incl. boot #1 kill/reset); clean boot #2: container 02:02:33 → EngineCore 02:03:15 → `Model loading took 20.85 GiB / 112.7 s` 02:05:17 → GDN Triton warmup 02:07:44 → capture finished 02:08:02 → ready ~02:08:07 (**~5 m 34 s**; warm page cache; MTP fused GGUF 191 GB + PLE 6.33 GiB/worker ×8 on CPU); assert 02:08:07 (<1 s); quick_probe 02:08:07→02:08:33 (c1 + prefill_4k ok, c8 aborted); l3 S1,S2 02:08:33→02:08:54 (20.7 s); extra c8/b5/b6 02:11:08→02:12:41 (35.2/26.5/29.6 s); release 02:13:00 |

### 5.3 Run notes (tooling / provenance, so the numbers are reproducible)

1. **quick_probe c8 abort:** the canonical probe ran on the live MTP server (`--attach --port 8100 --label mtp-retry --server-log … --scoreboard results/quick_probe/mtp_retry_scoreboard.csv`), completed `dec_c1` (29.93 ms pooled ITL, TTFT 494.77 ms) and `prefill_4k` (1661.95 t/s), then aborted `dec_c8` with `only 18 clean ITLs after the last 200 ms stall`. Cause: MTP c8 engine step is ~222 ms and emits 1–3 tokens/step, so ITLs are bimodal (near-zero intra-step gaps + ~200–300 ms step gaps); many exceed the 200 ms prefill-stall marker, the last one lands near the end, and `pure_step_tail` keeps only 18 ITLs. No trace JSON and no scoreboard row are written on failure. **Suggested tool fix (quick-probe owner): add a `--stall-ms` / MTP-aware stall threshold, or skip the 200 ms cut when median ITL > 200 ms** (the 04:2x `probe-final` update adds the batch-8 numerics gate and repins defaults/`--check`, but `STALL_MS=200` / `pure_step_tail` are unchanged — so MTP c8 still needs `l3 S1 conc=8` or a `--stall-ms` override). No MTP numbers were taken from another label's trace: an early score run at 02:08:54 wrongly fell back to the latest trace (pdprof control) and reported control numbers (+0.6 % c1); the score script was fixed (trace must match `label`; otherwise identity from boot meta + `.so` hash and c1/c8 from l3 cells) and re-run at 02:15 — **the §5 numbers are from the fixed run + per-cell L**.
2. **c1/c8 replacement cells:** c1 = `l3 S1 conc=1` (`out_tok_s` = tokens/decode window, same definition as notes/29 S1); c8 = `l3 S1 conc=8` (per-stream `out_tok_s`, pure-decode aggregate = 8×; wall aggregate 58.63 is admission-bound); c5/c6 = `l3 S1 conc=5/6`. All ran on the same live server inside the same boot; the server log's `Avg generation throughput` / `SpecDecoding` windows independently corroborate c8.
3. **Tree race:** boot #1 was killed because FLA `chunk_h` (`vllm/.../gfx906_pin.py`) was edited at 01:59:48 / committed 02:00:01 while weights were loading; reset to clean `c6dd65fa47`, re-booted, and the commit restored after probe as `226718843d` (cherry-pick onto docs HEAD `08d6469dd7`). The measured boot therefore ran the pre-registered engine (`a154805d8d`, `csrc` unchanged, `.so` `b4fe2226cb37`) with **no Python-only FLA diff in the loaded tree**; control `kfusion-gdn` shares the same `.so` and env.
4. **Caveat on c1 latency:** `quick_probe`'s pooled-ITL `step_c1_ms=29.93 ms` happens to sit near the real engine step (one chunk per step under MTP), but its per-stream `33.4 tok/s` is the median-ITL artifact and must not be cited; use `out_tok_s` (66.91).
5. **No quick_probe row:** `results/quick_probe/mtp_retry_scoreboard.csv` was not created (c8 abort). The row-equivalent is: `sha=c6dd65fa47`, `binary_c=b4fe2226cb37`, `dirty=0`, `bin_stale=0`, `csrc_dirty_since_build=0`, `env=two-flag`, `flags=E split + MTP n2`, `kv_tokens=463,018`; `post_boot_commit=226718843d`.

### 5.4 Coherent-base re-measure — MTP n2 on `tp8final` (2026-12-15 04:33–04:50, `mtp-final` :8100)

**Why:** §5.1–§5.3 ran on build#2 `.so b4fe2226cb37`, whose grouped-multivec arm corrupted every
sharded dense Q8_0 GEMV at **vecs 5..8** (`notes/29` lines 237–258, `notes/99` §19.3): on that
binary c5–c8 outputs and step timings are void, while c1–c4 are valid. The MTP draft step runs at
`num_reqs` rows → at c5/c6/c8 it is exactly 5/6/8 rows, i.e. inside the corrupt band, so the
"p2 collapse at batch ≥5" was the build#2 bug, not an MTP property. A coherent-base re-test was run
after the venue-final config (`tp8final`) and fixed binary (`ff25938d`) were in place.

**Config (verbatim):** `FINAL_ENV` 14 vars (`VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;
VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;
HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;
VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1;VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1;
VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;VLLM_GFX906_QSA_PREFILL_NARROW=1;
VLLM_GFX906_FLA_CHUNK_H_TILE=16x4;VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`) + `FINAL_FLAGS`
(`--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]`) + `--speculative-config
{"method":"mtp","num_speculative_tokens":2}` + fused MTP GGUF. Own 8-GPU lease
`20261215-043304-g292-z20-0-6089be8e` (released 04:50:15; board free; `rocm-smi` 0 % ×8).

**Provenance / resolved config (assert PASS after correcting the draft-grid expectation):**
boot 04:33:11 → ready 04:38:51 (5 m 40 s); tree `995c084e1d` clean at boot, `_C` `ff25938d2c7d…`,
`_rocm_C` `6997287e0925…`, engine diff `d8c175c0f0..HEAD` **empty**; `Model loading took 20.85 GiB`,
no offload estimate, `Using []` (tp:0 + ep:0); KV **466,957** tokens (1.78×, **−20.8 %** vs
589,491). Resolved: `mode=NONE`, `cudagraph_mode=FULL_DECODE_ONLY`;
`decode_cudagraph_capture_request_sizes [1,2,3,4,5,6,7,8]`; **`cudagraph_capture_sizes =
[1,2,3,4,5,6,8,9,12,15,18,21,24]`** (max 24) — the draft one-token grid is the platform grid
`[1,2,3,4,5,6,8]` (**7 graphs**, no 7), the q=3 verify grid is `3,6,9,12,15,18,21,24` (**8 graphs**;
c7 = 21 tokens, c8 = 24); main `FULL 2/2 then 8/8`, speculator `prefill FULL 8/8` (target verify
request grid `[1..8]`), `decode FULL 7/7`; **zero PIECEWISE / VLLM_COMPILE / downgrade warnings**.
At c7 the draft pads onto the 8-request graph (same as plain `tp8final` c7 on the b8 graph).

**Batch-8 numerics gate — RED on D only (one-sided range artifact; lead-waived, publication
approved with the label):**

```
quick_probe --attach --gate auto: gate dir logs/quick_probe/gate-20261214T203932Z-mtp-final/
A prompt PPL 1.231880 (expect 1.15–1.32; healthy ref 1.2319)                                GREEN
B b1 decode PPL [1.174, 1.174] repeat-identical (expect 1.05–1.30)                         GREEN
C b8 decode PPL [1.069…1.153] ×16 (expect 1.00–1.35; healthy 1.07–1.31, corrupt 2.5–93)    GREEN ← documented hold trigger
E coherence 8 streams / 4 prompts: all coherent                                           GREEN
G c8 token dump 8 streams × 128 tokens                                                    GREEN
D first divergence [4,4,24×6,27×4,60,60,69,69] (expect each 3–64; healthy 4–61, corrupt 1–3)   RED
```

Criterion D is `first divergence of greedy ids, batch 1 vs batch 8, same prompt`
(`scratch/reval2_numerics.py:13`). The corruption signature is **1–3**; the minimum here is **4**,
and the two 69s are *later* divergence than any healthy non-MTP sample (healthy 4–61) — batch-1
and batch-8 agreeing longer, i.e. more stable than the non-MTP family. MTP greedy token dumps vs
the non-MTP reference (`logs/tp8final/tokens-final-c{1,8}.json`, same prompts): c1 first divergence
27; c8 4/24/27/6/24/4/27/4 — healthy tie-flip family, no early corruption. So the gate's hold
trigger (C) is GREEN and D's failure is a one-sided upper-bound calibration artifact for
speculative decoding. **Label: `gate=RED (D-only upper-bound; A/B/C/E/G GREEN; no 1–3 corruption
signature; MTP later-divergence)`.** The strict RED→no-numbers rule was waived by the lead for this
D-only range miss; `quick_probe` appended no scoreboard row (canonical CSV untouched,
`results/quick_probe/mtp_final_scoreboard.csv` not created). Criterion F is skipped by design
(`bench/ppl.py` does not tolerate the speculative config: HTTP 400; C is the primary decode-PPL
check). Timing was measured with `l3_e2e` cells on the same live server (as in §5.3).
`notes/38` §11's hold trigger is C; an MTP-aware D (fail only on <3, or token-equality vs the
non-MTP reference) is a tool follow-up.

**Results (S1 prompt 512 in / 256 out; 2 reps + 1 warmup at c1, single rep no warmup for the
c2–c8 ladder; acceptance from `/metrics` `vllm:spec_decode_*` per-cell deltas — L = 1 +
accepted/drafts, p1/p2 = accepted-per-pos/drafts; baselines = non-MTP `tp8final`, notes/29 §Q):**

| cell | MTP out t/s (per stream) | MTP tpot | MTP pure agg | L / p1 / p2 | step = tpot×L | tp8final step / agg | Δ agg |
|---|---:|---:|---:|---|---:|---|---:|
| **c1 S1** (512/256) | **74.93** (74.85/75.00) | **13.40 ms** | — | L_S1≈1.97 (p1 .61 / p2 .36); c1-stage exact L 2.073 | **26.4 ms** (1.48×) | 17.90 ms / 56.07 | **+33.6 %** (+33.9 % vs canonical 17.867/55.97) |
| **c1 S2** (4096/256) | **78.23** (78.14/78.31) | **12.83 ms** | — | L_S2≈2.16 (p1 .68 / p2 .48) | **27.7 ms** (1.50×) | 18.41 ms / 54.53 | **+43.5 %** |
| **c2** | 45.14 | 22.30 ms | **90.3** | 1.99 / .65 / .34 | 44.3 ms (1.82×) | 24.3 ms / 82.3 | **+9.7 %** |
| **c3** | 15.17 | 66.18 ms | 45.5 | 2.07 / .65 / .42 | 136.8 ms (4.98×) | 27.5 ms / 109.1 | **−58.3 %** |
| **c4** | 13.94 | 72.07 ms | 55.8 | 2.05 / .67 / .38 | 147.7 ms (4.78×) | 30.9 ms / 129.2 | **−56.8 %** |
| **c5** | 12.88 | 77.93 ms | 64.4 | 2.12 / .68 / .44 | 165.4 ms (4.01×) | 41.2 ms / 121.4 | **−46.9 %** |
| **c6** | 10.96 | 91.59 ms | 65.8 | 2.11 / .69 / .42 | 193.3 ms (4.43×) | 43.6 ms / 137.6 | **−52.2 %** |
| **c7** | 9.37 | 107.10 ms | 65.6 | 2.03 / .66 / .38 | 217.8 ms (4.31×) | 50.6 ms / 138.4 | **−52.6 %** |
| **c8** | 9.94 | 100.99 ms | **79.5** (wall 72.4) | 2.19 / .72 / .47 | 221.3 ms (4.18×) | 53.0 ms / 151.0 (canonical 52.195 / 153.27) | **−47.3 %** (−48.1 % vs canonical) |

* **c1 win holds on the coherent base, smaller than against the old baseline:** S1 **+33.6 %**
  (74.93 vs 56.07 tok/s; tpot 13.40 vs 17.90 ms), S2 **+43.5 %** (78.23 vs 54.53; 12.83 vs
  18.41 ms). Breakevens: **S1 1.97 × 17.90 = 35.3 ms** (canonical 17.867 → 35.2 ms), measured step
  **26.4 ms** → margin **1.34×**; **S2 2.16 × 18.41 = 39.8 ms**, step **27.7 ms** → margin 1.43×.
  TTFT 467.6 vs 464.5 ms (S1) / 2036.4 vs 2039.0 ms (S2), prefill 1095 vs 1102 / 2011 vs 2009 →
  **unchanged**. The earlier "+43.4 %" was against the old 21.433 ms control; vs `tp8final`'s
  17.867 ms the honest c1 S1 gain is **+33.6 %** (+33.9 % vs canonical).
* **p2 acceptance collapse is GONE — the old finding is void.** On the coherent base p2 = **.34–.47
  at every concurrency** (c5 .44, c6 .42, c7 .38, c8 .47; c1 .36–.48, c2 .34, c3 .42, c4 .38),
  p1 = .65–.72, L = 1.99–2.19. On build#2 the c5/c6/c8 draft ran at 5/6/8 rows (corrupt band) and
  the verifier at 15/18/24 rows; now that the draft is correct its second token accepts normally.
  **The old "p2 collapses to .10–.17 at batch ≥5" was the build#2 rows-5–8 bug, not an MTP
  draft-path defect.** Greedy-equality agrees: MTP vs non-MTP reference first divergence 27 at c1,
  4–27 at c8 — healthy tie-flip family.
* **The real cliff is c3, not c5.** c1 verify = 3 rows, c2 verify = 6 rows (inside the 5–8-row
  multivec band) → **both win**; c3 verify = **9 rows**, the first batch above the 8-row band →
  step **136.8 ms (4.98×)** → −58.3 %; c4–c8 verify 12–24 rows → step 4.0–4.8× → −47…−57 %.
  The step cost grows roughly with verify rows (137 ms @ 9 rows → 221 ms @ 24 rows), i.e. the
  >8-row path re-reads weights per row; the 24-row verify cost is real and not a corruption
  artifact (c8 step 221 ms ≈ old-build 222 ms).
* **c1+c2 are the win zone; c3–c8 lose −47…−58 %.** c2 is +9.7 % (90.3 vs 82.3 agg; 1 rep, no
  warmup — small margin, but step 44.3 ms < breakeven 48.3 ms and the mechanism is the same
  in-band fast path as c1). c3 is the cliff: **gate to ≤2 concurrent requests**.
* **Not a throughput/default config.** KV **466,957** (−20.8 % vs 589,491; max concurrency 1.78×).

## 6. Verdict (coherent base, `tp8final`)

**MTP n2 on the venue-final config: win at c1 (+33.6 % S1, +43.5 % S2) and c2 (+9.7 %); lose at
c3–c8 (−47…−58 %). Single-stream and two-stream win only — not a throughput win; do not ship as
the default config.**

The pre-registered hypothesis passes its falsifiable test on the coherent base: MTP flips c1 from
the old "−26 %" to a clear win, and the graph confound is eliminated — the MTP arm and the non-MTP
`tp8final` baseline are on the **same binary `ff25938d2c7d`**, same `FINAL_ENV`, both resolved
`mode=NONE` + `FULL_DECODE_ONLY`, main FULL `2/2+8/8`, spec prefill FULL `8/8`, spec decode FULL
`7/7`, zero PIECEWISE/VLLM_COMPILE/downgrade lines. The only config deltas are the speculator and
the capture spelling (control `[1..8]` request grid; MTP adds the q=3 verify graphs
`{3,6,9,12,15,18,21,24}` and 7 draft one-token graphs `[1,2,3,4,5,6,8]`; c1/c2 graphs identical).

**Build#2 boot (§5.1–§5.3) — what stands and what is void.** Its **c1 result was valid**
(66.91/79.53 tok/s vs the then-control 46.66/44.78; the draft at 1 row and verify at 3 rows are
outside the corrupt 5–8-row band). Re-based on `tp8final`'s 17.867 ms baseline the honest c1 S1
gain is **+33.6 %** (+33.9 % vs canonical 55.97 tok/s); the old +43.4 % was against the stale
21.433 ms control. Its **c5–c8 numbers, step timings and the "p2 collapse" are VOID** — build#2
rows-5–8 corruption; the MTP draft at c5/c6/c8 runs at 5/6/8 rows and was corrupted, which is
exactly where the p2 collapse appeared. On the coherent base the p2 collapse disappears (p2
.34–.47 everywhere, p1 .65–.72, L 1.99–2.19), c2 is measured as a win, and the loss is −47…−58 %
(not −55 %) with the real cliff at **c3** (verify 9 rows = first above the 8-row multivec band):
c1 (3 rows) and c2 (6 rows) win, c3–c8 (9–24 rows) lose. c8 step 221 ms ≈ old-build 222 ms, so
the 24-row verify cost is real, not an artifact.

**Gateway / veto state:** the batch-8 numerics gate returned **RED on D only** — a one-sided
upper-bound range artifact (min 4, two late 69s > 64; corruption signature 1–3 absent; A/B/C/E/G
all GREEN, C = documented hold trigger). The lead waived the strict RED rule for this D-only
range miss and approved publication with `gate=RED (D-only upper-bound; A/B/C/E/G GREEN; no 1–3
corruption signature)`. No quick_probe scoreboard row was written; timing comes from `l3_e2e`
cells on the same live server. Re-gating with an MTP-aware D (fail only on <3; or compare MTP
tokens to the non-MTP reference dumps) is a tool follow-up.

**What this means for R1 / the external claims:** R1's single-user +17…40 % optimism is
**confirmed and exceeded on this model at c1** (+33.6 % S1 / +43.5 % S2 — prompt-dependent; a
lower-acceptance text can land nearer the external +17–40 % band), and the withdrawn −26 %/−32 %
is fully explained by the A/B harness config confound. It does **not** transfer to concurrent
serving: on `tp8final` MTP is ~47–58 % slower at c3–c8. The earlier "MTP is a negative on this
model" is wrong as a blanket statement; so is the intermediate "c1-only, c5–c8 −55 %, p2
collapse" (build#2-based) verdict — the coherent answer is **c1–c2 positive, c3+ negative**.

**Shipping guidance:** if deployed at all, gate MTP to **≤2 concurrent requests** (c1 verify 3
rows, c2 verify 6 rows — inside the 5–8-row multivec band; c3 = 9 rows is the measured cliff).
Do not enable for mixed or throughput serving. A depth-1 sweep is not justified: at c8 depth 1
still verifies 16 rows, beyond the 8-row band, so it would not rescue c3–c8. A c3-only gate is
not possible in-engine (no flag); it needs admission control. KV pool −20.8 %.

**What remains open:** (i) an MTP-aware gate D (or MTP-vs-reference token comparison) so a
coherent-base MTP boot can run the standard gate GREEN; (ii) whether a batched draft / wider
fast path could keep 9–24-row verify in the fast band (only then would c3–c8 be viable);
(iii) c1/c2 serving integration is a product decision (separate single-stream mode, as notes/29
§Q notes).

## 7. Production command if it wins

**Conditional c1–c2 serving candidate only — not a general/default production win.** If serving
c1/c2-dominated latency-sensitive traffic on the venue-final config, the exact measured command is
`FINAL_ENV` + `FINAL_FLAGS` + the speculator, on the fused MTP GGUF (label `mtp-final`,
2026-12-15 04:33–04:50):

```bash
export FINAL_ENV='VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1;VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1;VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;VLLM_GFX906_QSA_PREFILL_NARROW=1;VLLM_GFX906_FLA_CHUNK_H_TILE=16x4;VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8'
export FINAL_FLAGS='--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]'
QWEN38_Q8_FILE=/home/powerfulghost/qwen38-flash-next/models/Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf \
bash bench/server_restart.sh restart --label mtp-final --port 8100 --gpus all \
  --log logs/ab/server-mtp-final-8100.log --env "$FINAL_ENV" \
  --flags "$FINAL_FLAGS --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":2}" \
  --max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096
```

Expected resolved config (assert before measuring): `mode=NONE`, `FULL_DECODE_ONLY`, decode req
`[1,2,3,4,5,6,7,8]`, grid `[1,2,3,4,5,6,8,9,12,15,18,21,24]` (max 24; 7 draft + 8 verify graphs),
main FULL `2/2+8/8`, spec prefill FULL `8/8`, decode FULL `7/7`, zero PIECEWISE; KV 466,957; model
20.85 GiB; `Using []`.

**Mandatory caveats / required guards:**
* **Admission gate to ≤2 concurrent requests** (there is no engine flag for it): c1 **+33.6 %** /
  c2 **+9.7 %** are the only wins; **c3 (9-row verify) is the measured cliff** — c3–c8 lose
  −47…−58 %.
* **KV pool −20.8 %** (466,957 vs 589,491 tokens; max concurrency 1.78×) — depth-2 lookahead slots.
* **Do not use for throughput / mixed traffic.** Only if c1/c2 latency-sensitive traffic justifies
  a separate serving pool with admission control.
* **Gate status:** the coherent-base boot ran with `gate=RED (D-only upper-bound…)` (lead-waived
  one-sided range artifact; A/B/C/E/G GREEN; `notes/38` §11). Before shipping this as a feature,
  run an MTP-aware gate (D fail only on <3, or token-equality vs the non-MTP reference) and make
  quick_probe's c8 stall guard MTP-aware (`STALL_MS=200` unchanged; timing here came from `l3_e2e`
  cells, not quick_probe). Re-verify after any engine rebuild — one boot, binary `ff25938d2c7d`.

---

## 8. Round-8b addendum — the M=9–24 verify cliff priced; MTP-c8 stays closed

Owner: `wide-gemv`, 2026-12-15 11:25–~13:00. Deliverables: `scratch/k8_mtp/{cliff_pricing.md,
l1.csv, result.md}`. No tree change, no rebuild; `_C.abi3.so` unchanged (`bf98202199a5…`).

1. **The cliff is one dense-Q8 switch plus row-proportional per-token work.** At M≥9
   (`_mmvq_safe_batch=8`) dense Q8_0 runs the canonical 128×64 MMQ tile (repack default OFF;
   GDN grouped-MMVQ and fp16 small-M GEMV are ≤8 rows). `mul_mat_q` computes all 64 token columns
   with clamped indices and loads 128 rows, so on TP8 shards it costs **~0.20–0.26 ms per launch,
   M-independent** (N=6 as expensive as N=1280; lm_head 4.84/4.81/4.97 ms at M=8/16/64). **374 Q8
   dense launches ⇒ 65.2 ms at M=9–24 vs 5.1 ms at M=8** (L1 M=24 on the exact TP8 shapes:
   `results/kernel/k8mtp-M24/l1_q8_0.csv`; GDN `in_proj_a/b` 6×2560 = 72 × 0.2595 = 18.7 ms;
   shared-expert up/gate 96 × 0.203 = 19.5 ms; GDN qkv 7.6; gate 7.5; QSA kv 4.8; q 2.6; down 2.6;
   o 0.8; lm_head shard 0.6; PLE 0.5).
2. **M=24 verify step = 221.3 ms measured** (tpot 100.99 × L 2.19): dense 65 + HC 4-row×6 chunks
   22.7 + MoE 240 routes ~22 + AR 24-row 8 + fp16 out-proj/BF16 indexer/F32 router/MTP draft ~12
   + **row-proportional per-token rest ~83**. The two step anchors (c3 136.8, c8 221.3) fit the
   same model (c3: 65+11+8+30+7+8 ≈ 129). **Non-dense = 221.3 − 65.2 = 156.1 ms measured by
   subtraction**, so the verdict does not depend on the rest split.
3. **Projection (tokens/step 17.52 = 8×L; base c8 49.889 ms / 160.36 t/s `tp8k7hc`):** today
   ~79 t/s; **dense fixed to 8–15 ms → 164–171 ms → 102–107 t/s (−33…−36 %)**; + HC 8-row/Q8 →
   ~148–165 → 112–118; + MoE dedup → ~144–161 → 116–122; + rest cut to 60 ms → ~127–145;
   MTP-leg gate (agg ≥ 190) needs **step ≤ 92 ms ⇒ rest ≤ ~36 ms at 24 rows (2.3× cut)**.
   A production-GEMM reference (rocBLAS fp16 on pre-dequantised weights) costs **25.9 ms** for the
   same 374 launches at M=24 — the floor is ~15–25 ms, not 8.5–10.
4. **Verdict: report-and-stop on the MTP-c8 / wide-M kernel.** The cliff is real but fixing it
   only removes ~29 % of the step; MTP processes 24 rows for 17.52 accepted tokens (1.37
   rows/token vs 1 non-MTP) → +37 % per-token work and 3× MoE route bytes, while non-MTP c8
   already reads every dense weight once per 8 rows. MTP wins only at c1/c2 (verify 3/6 rows,
   inside the fast band) where the non-MTP baseline is the naive 1–2-row path — **c1/c2-only
   serving profile stands; not a throughput config.** A default-OFF `C_WIDEMM` candidate (16-row ×
   M-token LDS-tiled kernel, bitwise vs scalar ref) measured 28.3 ms at M=24 (2.3× MMQ, staging-
   bound; not landed). No base-c8 side-win (`C_WIDE8V4` M=8 = 4.78 vs multivec 5.07 ms L1).
5. **Next track (not dense):** GDN multi-token decode (`dec_v2` is `tokens == 1` only; M≥2 serial
   per-column) is the largest row-proportional block and would help non-MTP c3–c8 too; then
   QSA/indexer/glue (lever ④). If that lands, the dense cliff (65 ms) becomes the next bottleneck
   and the `C_WIDEMM` design (coalesced staging) is the ready answer.
6. **`tp8k8mtp` profile row** (22-var `tp8k7hc` env + MTP n2 + `Q8_0_with_mtp_layer`, canonical
   stays `tp8k7hc`): expected c1 ~74–75 t/s, c2 ~90 agg, c3 ~45 agg, c8 ~79–80 agg (step ~221 ms),
   gate `RED (D-only upper-bound; A/B/C/E/G GREEN; no 1–3 corruption signature; MTP
   later-divergence)` — hold trigger C (batch-8 PPL) must be GREEN; if C RED or any 1–3
   divergence the row is void. `mtpwt` eager+WEDGE_TRACE boot measures the rest split
   (documentation; not a verdict input). Results are filled in `scratch/k8_mtp/result.md` §5.

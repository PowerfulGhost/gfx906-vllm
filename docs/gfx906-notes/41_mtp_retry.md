# 41 — MTP re-test on the shipped config: the −26 % was our harness, not MTP

Owner: `mtp-retry` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Tree: `gfx906-vllm` (serving HEAD `a7bd9ce491`, code-bearing ship commit `85873c9833`).
Status: **mechanism found CPU-only (§2); boot pending the GPU window. §5–§7 filled after the boot.**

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
* The modern split knob `-cc.decode_cudagraph_capture_request_sizes=[1,2,4,8]` (request counts, not
  tokens) gives verify graphs of **3, 6, 12, 24 tokens** → covers concurrency 1/2/4/8. The draft's
  own one-token graphs come from `get_draft_decode_cudagraph_request_sizes()`
  (`vllm/config/vllm.py:891-912`; MTP is `one_token_draft_decodes=True` via
  `EagleSpeculatorConfig`) → request grid up to `max_num_seqs`.
* The two forms cannot be mixed: passing the legacy grid *and* a split size raises
  `ValueError: … cannot be combined with the prefill and decode CUDA graph capture sizes`
  (`vllm/config/vllm.py:3046-3062`).

**Conclusion for the re-test config:** shipped config plus MTP, with the decode capture grid widened
to the request counts MTP needs:

```
-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,4,8]
--speculative-config {"method":"mtp","num_speculative_tokens":2}
```

`FULL_DECODE_ONLY` is preserved (not downgraded) by `resolve_cudagraph_mode_and_sizes`; from the log
the expected witness lines are `CompilationMode.NONE`, `CUDAGraphMode.FULL_DECODE_ONLY`,
`Capturing CUDA graphs (FULL): …` with **no PIECEWISE pass**, and `Capturing autoregressive
speculator...`.

---

## 3. Boot and measurement plan (one boot; `bench/quick_probe.py` is the canonical probe)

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
  --env 'VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1' \
  --flags '--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,4,8] --speculative-config {"method":"mtp","num_speculative_tokens":2}' \
  --max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --ready-timeout 1500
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

`-cc.decode_cudagraph_capture_request_sizes=[1,2,4,8]` is **mandatory and exclusive**: no legacy
`-cc.cudagraph_capture_sizes`, because mixing them raises `ValueError` at
`gfx906-vllm/vllm/config/vllm.py:3046-3062`. It gives the q=3 verify batch graphs of 3/6/12/24
tokens (concurrency 1/2/4/8) instead of the legacy derivation's request counts [1,2]
(concurrency 1/2 only).

### 3.2 Boot-log assertions (all must pass before measuring; otherwise stop and report)

| must appear | meaning |
|---|---|
| `'mode': <CompilationMode.NONE: 0>` | compile-free, as shipped (a `VLLM_COMPILE` here means the harness/config regressed to arm A) |
| `'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>` | **the downgrade did not fire** — §2.1 says it cannot, this asserts it |
| `'decode_cudagraph_capture_request_sizes': [1, 2, 4, 8]` (and the q=3 token grid) | the verify batch is inside the capture set |
| `Capturing CUDA graphs (FULL)` | FULL pass ran (expect a main-model pass and the speculator's) |
| `Capturing autoregressive speculator...` | MTP draft decode graphs captured |
| `GPU KV cache size:` | pool cost of the lookahead slots |
| `Model loading took … GiB` + no `Estimated … offload` line | the three provenance lines `notes/34` §Boot contract #5 requires; zero expert offload must be visible |

Expected resolved values (derived from `vllm/config/vllm.py:2694-3080` for
`-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,4,8]`,
`max_num_seqs=8`, `decode_query_len=3`; treat a mismatch as a finding, not a boot failure):

```
'mode': <CompilationMode.NONE: 0>
'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: (2, 0)>
'cudagraph_capture_sizes': [1, 2, 3, 4, 6, 8, 12, 24]      # 3/6/12/24 = 1/2/4/8 requests x 3 rows
'max_cudagraph_capture_size': 24
'decode_cudagraph_capture_request_sizes': [1, 2, 4, 8]
'max_decode_cudagraph_capture_requests': 8
'prefill_cudagraph_capture_token_sizes': [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48]  # recorded, not captured under FULL_DECODE_ONLY
Capturing CUDA graphs (FULL): ...           # main model, 4 decode graphs (q=3), possibly 2/2 then 4/4
Capturing autoregressive speculator...      # then the MTP draft's 4 one-token graphs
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
   `split:dec[1,2,4,8]/…`, so the MTP arm's capture spelling is provenance-clean; a mixed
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
  (L = 1) and the post-cliff-fix c8 ~60 ms step;
* **graph-or-not test**: if `L ≥ 1.5` (draft works) but `L × 1000 / decode_tok_s` is much larger
  than the baseline step × (verify-batch cost factor), the verify/step is the problem, not the
  draft head.

### 3.5 Baseline control — which number, and why

**The control is the `quick_probe` calibration rows measured on this board at 00:04**
(`results/scoreboard.csv`, label `probe-mv`, `mode=boot` then `mode=attach`, same tool, same
host state, `bin_stale=0`). They are the current shipped config including the now-adopted
`VLLM_GFX906_Q8_MULTIVEC=1`:

| field | control (shipped, multivec=1) | note |
|---|---|---|
| `step_c1_ms` | **21.972 / 22.02 ms** → ~45.5 tok/s | c1 is what the external +17…40 % claims are about; MTP must beat this |
| `step_c8_ms` | **56.87 / 56.78 ms** → agg **140.7 / 140.9 tok/s** | quick-probe's own instruction: **c8 is a BAND 55–60 ms / agg 133–145 — do not point-compare** |
| `prefill_4096_tok_s` | **1663 / 1671 t/s** | MTP must not move prefill; a drop indicts the draft overhead in the prefill step |
| `ttft_512_ms` | 497.1 / 492.5 ms | sanity |
| KV pool | `584,612` tokens | MTP lookahead slots are expected to cost ~20–24 % of this |
| capture / allreduce | `[1,2,4,8]` / `[]` | the shipped shape; the MTP arm must print FULL-only and `[]` |
| provenance | tree `83f4699d10`, `_C.abi3.so` `7d9d98feac9d`, `bin_stale=0` | quartermaster pins the exact pair in the GO |

Older numbers that are **not** used as the control:

| number | why not |
|---|---|
| 45.63 tok/s / 21.99 ms (notes/29 §A.1) | same value, but the calibration row is fresher and same-tool; quoted only as a cross-check (21.97 vs 21.99 = 0.1 %) |
| 128.1 ms / 58.3 tok/s at 8 streams (notes/29 §A.3) | pre-cliff-fix; would flatter any MTP c8 claim by 2.2× |
| 59.7 ms / 134 tok/s (`notes/31`, HC+MMVQ-band fixes, no multivec) | superseded: multivec is now adopted and the calibration row measures 56.9 ms / 140.7 agg |

**c8 is a band, not a point** (quick-probe's explicit instruction), so the c8 verdict is
"inside the 55–60 ms / 133–145 band", "below the band" or "above the band", never a point delta.

Two pre-registered predictions (so the c8 cell is not misread):

* **c1 is the verdict cell.** Breakeven is exact: baseline 1-row step **21.97 ms**, acceptance
  L ≈ 1.9 tokens/step (observed 1.86–2.17 in the withdrawn arm) → MTP wins iff the new step
  (2 draft replays + 1 × 3-row verify replay) is **< L × 21.97 ≈ 41.7 ms**. So a win needs
  L ≥ 1.5 *and* the multi-row verify + draft replays to cost < ~1.9× a 1-row step. If
  `L × 1000/decode_tok_s` lands at 30–42 ms that is a real +5…40 %; at ≥ 42 ms MTP is a loss at
  depth 2.
* **c8 is expected to lose even if c1 wins, and that is not a contradiction.** With MTP the
  c8 step verifies 8 requests × 3 = **24 rows**, far outside the 5–8-row multivec band
  (`VLLM_GFX906_Q8_MULTIVEC` covers vecs 5..8; 24 rows is past it), so the verify re-reads
  weights; breakeven there needs the 24-row step **< 1.9 × 56.9 = 108 ms**. The note will report
  it as "verify-batch width", not as "MTP does not work"; c8 is a serving-throughput cell, c1 is
  what the external +17…40 % claims are about.

### 3.6 Decision rule (fixes the verdict in advance)

| observation | verdict |
|---|---|
| `dec_c1` tok/s **> baseline + 5 %** and `L ≥ 1.5`, FULL graphs confirmed | **MTP wins** → make the §7 config the documented production one, update `notes/09` §10 and `notes/29` |
| the same, **and** c8 above the 55–60 ms band | **single-stream win only** — ship it for c1-dominated serving (or gate MTP by batch size); report both numbers, do not claim a throughput win. This is the expected shape (§3.5 prediction 2) |
| `L ≥ 1.5` but tok/s within ±5 % | **graph/cost-limited** — MTP works, step cost eats it; report step decomposition, do not claim a win |
| `L < 1.3` or 0 acceptance | **model-specific failure** (not a graph artifact) — record as negative with the acceptance numbers |
| tok/s **lower** with FULL graphs + `L ≥ 1.5` | **real loss on this model/shape** — record as a negative, retract R1's optimism for TP8/QSA |
| no FULL capture / mode downgraded in the log | **stop** — report the log and do not publish numbers |

Conditional second boot (only if the win appears): same command with
`num_speculative_tokens: 1` for the depth sweep. If the first boot's log shows the §2.1 downgrade
firing (it should not), fallback = `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE`.

### 3.7 15-minute window budget

boot 75–300 s (page cache warm) → provenance ~5 s → §3.2 assertions ~30 s → quick_probe attach
~40 s → l3_e2e S1,S2 ~45 s → acceptance extraction ~30 s → `docker rm -f` + lease release +
`rocm-smi` check + record ~60 s. Total ~6–9 min, leaving margin to repeat one measurement if a
cell is noisy. `notes/34` boot contract: kill the boot at T+15 min if it produced no usable data.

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

| field | value |
|---|---|
| boot command (exact) | — |
| log | `logs/ab/server-mtp-retry-8100.log` |
| **provenance (GO contract)**: tree SHA + `_C.abi3.so` sha256 (and all `*.abi3.so` manifest) | — (from quartermaster's GO, must match `EXPECT_TREE_SHA` / `EXPECT_SO_SHA`; full manifest in `logs/ab/server-mtp-retry-8100.log.provenance.txt`) |
| resolved `mode` / `cudagraph_mode` | — |
| `decode_cudagraph_capture_request_sizes` / captured token sizes | — |
| capture lines (`FULL`, speculator) / any PIECEWISE | — |
| KV pool (tokens) vs shipped 584,612 | — |
| control (same board, `quick_probe` calibration 00:04) | c1 21.972/22.02 ms (~45.5 tok/s); c8 **band** 55–60 ms / agg 133–145 (rows 56.87/56.78 ms → 140.7/140.9); prefill 1663/1671 t/s; KV 584,612; tree `83f4699d10`, bin `7d9d98feac9d` |
| `dec_c1` `harness_out_tok_s` / effective decode tok/s / `L` / step | — |
| `prefill_4k` tok/s | — |
| `dec_c8` decode tok/s / step / `L` | — |
| l3_e2e S1 `out_tok_s` / `tpot_ms` / S2 `prefill_tok_s` (comparable to 45.65 / 21.99 / 33.59 arm) | — |
| acceptance: mean length, per-position, accepted/drafted/verified | — |
| boot time / probe time | — |

## 6. Verdict (filled after the boot)

Decision rule in §3.6.

## 7. Production command if it wins (filled after the boot)

Template (only if §6 says win):

```
--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,4,8] --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --no-enable-prefix-caching
```

plus the fused MTP GGUF (`Q8_0_with_mtp_layer/…`), the shipped env block, and the KV-pool caveat
(MTP lookahead slots cost ~24 % of the KV pool — 451k vs 585k tokens at max-model-len 262144).

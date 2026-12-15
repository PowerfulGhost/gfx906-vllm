# 29 — L3 end-to-end matrix: the first servable configuration (TP8, Qwen3.8-Flash-Next Q8_0)

Owner: `matrix2` (delegated by `lead`). Date: **2026-12-14**, Asia/Shanghai.
Harness: `bench/runner.py l3` → `bench/l3_e2e.py` (16/16 self-test PASS) → `bench/l3_report.py`.
**Every number below is rendered by `bench/l3_report.py` from
`results/2026-12-14/l3/<run-id>/metrics.json`; none is hand-copied.** Raw per-request
telemetry is in the same directory (`requests.jsonl`), server-side provenance in
`logs/ab/server-base-8100.log.meta.txt` / `.kv.txt`.

Status (2026-12-14 ~12:35): **the shipped matrix is measured on the final config —
arm B cudagraph (`FULL_DECODE_ONLY`) + the 3-row GEMV fix — S1–S4, M2, M4, M8, P1 all
measured (§A), plus three A/B arms (repack real +3.5 %, moe_ladder real +2.0 %, MTP **withdrawn
2026-12-14 22:5x — the MTP arm was booted without the shipped cudagraph flags, so its −26…−32 %
is not an MTP result; see the §5.2 amendment and `notes/41_mtp_retry.md**`; shape arm deliberately
not run — §5). **Clean re-test 2026-12-15 on the venue-final `tp8final` config: MTP n2 is c1 +33.6 %
(S1) / +43.5 % (S2), c2 +9.7 %, c3–c8 −47…−58 % → c1–c2 win only (gate to ≤2 concurrent), not a
throughput config (`notes/41_mtp_retry.md` §5.4–§7; the earlier 02:02 build#2 result is void for
c5–c8/p2 — build#2 rows-5–8 corruption, not MTP).** **Section P below is the current post-fix matrix to quote; §A is the pre-fix
historical matrix.** After the two cliff fixes, the recommended production config is
**§P's shipped config + `VLLM_GFX906_Q8_MULTIVEC=1`** (arm 3, §P.7: c8 60.0 → 57.1 ms,
133.4 → 140.1 t/s aggregate, single-stream canary bit-identical). §0–§4 are
the historical eager baseline (kept because it isolates the cudagraph win and the GEMV
crash/fix; the eager M4/M8 cells are fix-verification evidence, not the matrix).



---

## P. POST-FIX matrix — after the two decode-cliff fixes (REVAL2, 2026-12-14 ~22:00)

**Quote this section for the current shipped numbers.** §A is the *pre-fix* historical
matrix (3-row GEMV fix only): it is kept because it is the protocol/run recipe, but its
batch-5–8 decode numbers (128 ms step, 58–61 t/s aggregate, `M8 131 ms`) are superseded.

The configuration is identical to §A except for the tree: the two decode-cliff fixes are
now **default-on** — `7931337d1d` + `2e7b28514f` (fused HC decode op serves >4 rows by
4-row chunking) and `15199cfa9c` (`_mmvq_safe_batch` small-row band widened 6 → 8, the
decode-graph padding width). No kill-switch env is set; `VLLM_DISABLE_PYNCCL` is **not**
set (off is a code default since `2bcc79abd6`).

| field | value |
|---|---|
| model / shape | Qwen3.8-Flash-Next Q8_0 GGUF, **TP8 × PP1** (8 GPUs), 20.31 GiB/rank, **zero expert offload**, PLE on host |
| engine | `gfx906-vllm` @ `gfx906-opt`, boot HEAD **`a7bd9ce491`** (docs-only delta); code-bearing commits **`2bcc79abd6`, `7931337d1d`, `2e7b28514f`, `15199cfa9c`** |
| flags | `--max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --no-enable-prefix-caching` + `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`, no `--enforce-eager` |
| env | `VLLM_GFX906_MOE_PAD_INTER=1; VLLM_GFX906_QSA_KV_REPLICATE=1; VLLM_GFX906_QSA_FUSED_PREPARE=0; VLLM_GFX906_UNMAP_CHECKPOINT=1; HSA_TOOLS_LIB=0; VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` (no `VLLM_DISABLE_PYNCCL`, no `Q8_MULTIVEC` in §P; the multivec candidate is §P.7) |
| image | `gfx906-py:v2` `sha256:a5c7b649…` |
| KV | **`GPU KV cache size: 586,829 tokens`**, Maximum concurrency for 262,144 tokens per request: **2.24x** |
| graphs | `Capturing CUDA graphs (FULL): 2/2` then `4/4`; resolved `cudagraph_mode=FULL_DECODE_ONLY`, `cudagraph_capture_sizes=[1,2,4,8]`, `max_cudagraph_capture_size=8`, no PIECEWISE pass |
| all-reduce | `Using [] all-reduce backends … group 'tp:0'` and `'ep:0'` |
| boot | 21:59:35 → 22:02:48 ready (~3.2 min); `Model loading took 20.31 GiB` (79.0–82.7 s/rank); **no `Estimated … offload` line** (zero offload), same three-line contract as §A |
| server SHA | serving tree HEAD `a7bd9ce491`; `.meta.txt` records it |

Boots: **one engine at a time**; `docker rm -f` before every boot and `rocm-smi` back to 0 %
between boots (checked). Runs: `results/2026-12-14/l3/20261214T1403*Z-r2ladder-c*` (ladder),
`20261214T141202Z-reval2-single` (S1–S4), `20261214T142052Z-reval2-conc` (M2/M4/M8/P1),
`logs/reval2/numerics-shipped.json` (numerics gate); server logs
`logs/ab/server-reval2-8100.log{,.meta.txt,.kv.txt}`.

### P.1 Single-stream cells (3 reps, 1 discarded warmup; median [min..max])

Unchanged from §A, as expected — both fixes are no-ops at ≤4 rows. Ratios vs the llama.cpp
fork yardstick (pp512 857, pp4096 2190, pp131072 1728 t/s; tg128 46.2 / tg32k 41.5 /
tg128k 35.3 tok/s; Q4_K_XL, §6.3).

| cell | n_in | TTFT (ms) | TPOT (ms) | decode (tok/s) | prefill (t/s) | prefill vs llama.cpp | decode vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 512 | **492.94** [492.78..494.99] | **22.06** | **45.50** | **1038.7** | **1.21×** | 0.98× |
| S2 | 4096 | 2456.6 [2455.9..2458.8] | 22.50 | 44.63 | 1667.4 | 0.76× | 1.08×* |
| S3 | 32768 | 20 461.5 [20 459.7..20 466.3] | 22.88 | 43.88 | 1601.4 | 0.93×** | 1.06× |
| S4 | 131072 | 85 641 [85 617..85 674] | 24.11 | **41.64** | **1530.5** | 0.89× | **1.18×** |
| P1 | 131072 / 1 out | 85 759 ms | — | — | **1528.4** | 0.88× | — |

*\* vs the depth-4k yardstick 41.5.* **\*\* no 32 k yardstick; compared to pp131072.**
All single-stream cells are within 0.7 % of §A (S1 TTFT −0.2 %, S4 decode −0.7 %): the
≤4-row path is bit-for-bit the same code, which is the intended no-op property.

### P.2 Batch-scaling ladder, post-fix (S1 prompt 512 in / 256 out, 2 reps, 1 warmup discarded)

Pure step = per-request median ITL after the last >200 ms interleaved-prefill stall
(§A.4), median across streams/reps. The **pre-fix column is not re-measured in this run**:
it is `batch8`'s same-tree kill-switch probe (`notes/31` §1/§9.2 — the causal control for
the 4→5 comparison; c8 aggregate 62.3 t/s), which is why it is attributed rather than
re-run.

| streams | graph | harness TPOT (ms) | **pure step (ms)** | per-stream (t/s) | **aggregate (t/s)** | pre-fix pure step (ms) | Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 22.0 | 22.0 | 45.6 | 45.6 | 21.9 | 0 |
| 2 | 2 | 28.8 | 27.8 | 36.0 | 71.9 | 27.8 | 0 |
| 3 | 4 | 34.0 | 33.9 | 29.5 | 88.5 | 33.9 | 0 |
| 4 | 4 | 34.5 | 34.4 | 29.0 | 116.2 | 34.4 | 0 |
| 5 | 8 | 57.5 | **57.8** | 17.3 | 86.5 | 128.8 | **−71.0 (−55 %)** |
| 6 | 8 | 58.4 | **58.4** | 17.1 | 102.7 | 128.6 | **−70.2 (−55 %)** |
| 8 | 8 | 59.7 | **60.0** | 16.7 | **133.4** | 128.2 | **−68.2 (−53 %)** |
| 8 (+`Q8_MULTIVEC=1`, §P.7) | 8 | 57.1 | **57.1** | 17.5 | **140.1** | 128.2 | **−71.1 (−55 %)** |

**The plateau sits at 57.8–60.0 ms for 5/6/8 streams** (spread 4 %; +2.2 ms from c5 to c8).
The 4→5 step is **+23.4 ms (1.68×)** instead of the pre-fix +94.4 ms (3.74×); the residual
is the modelled padded-batch overhead (8-row step vs the 4-row trend's 45.6 ms), not a
dispatch cliff. **8-stream aggregate 133.4 t/s vs 62.3 pre-fix = 2.14×.**

### P.3 Concurrency cells (M2/M4/M8 3 reps each, P1 3 reps; warmup discarded)

| cell | TTFT (ms) | cell TPOT mean (ms) | per-stream (t/s) | wall agg (t/s) | **pure step (ms)** | **pure agg (t/s)** | vs pre-fix pure step |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | 129 507 [129 498..129 514] | 199.3 | 18.55 | 2.833 | **29.9** [29.92..29.92] | **66.9** | 0 |
| M4 | 218 915 [218 820..218 924] | 534.7 | 2.09 | 2.872 | **36.9** [36.89..36.97] | **108.3** | 0 |
| M8 | 95 063 [95 057..101 266] | 605.4 | 1.70 | 5.859 | **63.0** [62.94..68.04] | **127.0** | **−52 %** |

### P.4 Numerics gate — the fixes must not change what the model says

Runs: `logs/reval2/numerics-shipped.json` (probe `scratch/reval2_numerics.py`),
`bench/ppl.py` (in-container, see below), `results/.../l0/*reval2-ppl*`.

**(a) Single-stream canary.** Batch-1 greedy output on the fixed 512-token prompt is
**bit-identical across nested probes and boots**: the 2 reps within the shipped boot are
identical (`batch1_repeat_identical=True`), the standalone `b8_token_dump.py` c1 dump is
identical to the numerics probe's batch-1 ids (128/128), and the arm-3 (multivec) reboot
reproduces the same c1 ids bit-for-bit (§P.7). A dedicated **pre-fix kill-switch cross-boot
canary was not re-run** (that boot was skipped to return the board): the pre-fix path values
quoted here are `batch8`'s same-tree kill-switch probes (`notes/31` §9.2), and the canary
argument is the code path — both fixes are no-ops at ≤4 rows (the fused HC op is called
directly for rows ≤4; the MMVQ cap of 8 is above any ≤4-row step), so a single-stream
output change would have been a red flag, not an expected difference.

**(b) Batch-8 coherence.** 8 concurrent 128-token greedy streams on the same prompt are all
coherent continuations of the prompt text. 8 concurrent streams over **4 distinct prompts**
(vLLM README prose, a vLLM source file, long-corpus slice, and a 384-token slice) all
produce on-topic, grammatical text (records in `numerics-shipped.json["coherence"]`); no
repetition collapse, no garbage.

**(c) PPL, batch 1 vs batch 8.** `bench/ppl.py` on the frozen 8 KB corpus (2169 scored
tokens, `prompt_logprobs`):
* batch 1 (single): **PPL 1.3421**;
* batch 8 (8 concurrent ppl.py scoring requests): 1.3062 / 1.3096 / 1.3213 / 1.3253 /
  1.3253 / 1.3253 / 1.3410 / 1.3421 — **no regression** (all ≤ the batch-1 value; spread
  2.7 %), which is the valid gate. NB `bench/ppl.py` prints `gate=FAIL` against a hard-coded
  4.22–4.25 band: that band is the **llama.cpp fork's own corpus reference**
  (`notes/02_measured_baseline.md`), not a vLLM/this-8 KB-corpus value — do not quote it as a
  failure.
* Decode-path NLL (teacher-forced by the model's own greedy continuation, 128 tokens,
  token logprobs from the streaming decode): batch 1 **1.1679** vs batch 8 **1.1239**.

**(d) Single-stream vs batch-8 first divergence (same prompt, greedy 128 tokens).** First
divergent token at **4 / 27 / 49 / 51** across the 8 concurrent streams (per-stream id match
3–44 %). This is expected and pre-existing, not a numerics regression:
* the two paths accumulate in a different order (batch-8 replays the padded `[8]` graph and
  the dense GEMV/MoE paths are shape-keyed), and
* **admission is staggered** (`max_num_partial_prefills=1`), so each stream's early tokens are
  computed under a different sequence of graph shapes; a row's graph-shape history differs
  without any kernel being wrong.
The same intra-batch stream spread exists in the stored **pre-fix** dumps
(`logs/b8/tokens-baseline-c8.json`: streams diverge from stream 0 at tokens 4/22, per-stream
id match 4–30 %), so the fixes did not introduce it. All continuations remain coherent
(§P.4b).

### P.5 Scorecard vs the llama.cpp yardstick (post-fix)

| dimension | vLLM post-fix | llama.cpp (Q4_K_XL) | ratio |
|---|---:|---:|---:|
| prefill pp512 | 1038.7 t/s | 857 | **1.21×** |
| prefill pp4096 | 1667.4 t/s | 2190 | 0.76× |
| prefill pp131072 | 1530.5 t/s | 1728 | 0.89× |
| decode, depth 0 | 45.50 tok/s | 46.2 | 0.98× |
| decode, depth 32k | 43.88 tok/s | 41.5 | **1.06×** |
| decode, depth 128k | 41.64 tok/s | 35.3 | **1.18×** |
| aggregate, 2 streams | 66.9 t/s | — | — |
| aggregate, 4 streams | 108.3 t/s | — | — |
| aggregate, 8 streams | 127.0 t/s (was 61.1 pre-fix) | — | — |
| aggregate, 8 streams (+`Q8_MULTIVEC=1`, recommended) | **140.1 t/s** | — | — |

**Adopted production config — shipped + `VLLM_GFX906_Q8_MULTIVEC=1` (env-only, no code change).** The switch only selects the multivec Q8_0 decode GEMV for vecs 5–8, i.e. it is a no-op for every cell with ≤4 concurrent streams (S1–S4, P1, M2, M4). Measured on arm 3: c1 22.0 ms (ids bit-identical to shipped), c5 55.5 ms, c6 56.2 ms, c8 57.1 ms. M8 cell: pure step 59.7 ms / 133.9 t/s aggregate. **Verdict: adopt** (faster at the same coherence/canary gate; §P.7).

### P.6 What changed vs §A (and what did not)

| metric | §A/§15 (pre-fix) | §P/§16 (post-fix) | Δ |
|---|---:|---:|---:|
| S1 decode | 45.63 t/s | 45.50 t/s | -0.3 % |
| S2 decode | 44.73 t/s | 44.63 t/s | -0.2 % |
| S3 decode | 44.07 t/s | 43.88 t/s | -0.4 % |
| S4 decode | 41.94 t/s | 41.64 t/s | -0.7 % |
| S1 TTFT | 494.1 ms | 492.9 ms | -0.2 % |
| S4 prefill | 1524.0 t/s | 1530.5 t/s | +0.4 % |
| M2 pure step | 30.0 ms | 29.9 ms | -0.3 % |
| M4 pure step | 37.0 ms | 36.9 ms | -0.2 % |
| M8 pure step | 131.0 ms | 63.0 ms | -51.9 % |
| M8 pure aggregate | 61.1 t/s | 127.0 t/s | +107.8 % |

**Wall aggregate vs pure decode — do not conflate (§A.4).** For the cold-prefill
concurrency cells the harness `agg` number is a cell-completion rate: each 131 k prefill is
admitted **serially** (~86 s each), so M4's wall clock is dominated by 4 serialized prefills
even though the decode engine runs at 108–116 t/s. `sched-throughput`'s analysis
(`notes/36_sched_throughput.md`) finds the M4/M8 wall time is **~98 % unavoidable prefill
work**, i.e. no scheduler change can move those cells much; the scheduler lever is a
different workload (staggered arrivals), not these frozen cells. The decode engine
capability is the **pure decode step** column, and that is what the fixes changed.

### P.7 Adopted production config addition: `VLLM_GFX906_Q8_MULTIVEC=1` (env-only)

`batch8`'s pricing measured c8 59.7 ms without the switch and 57.1 ms with it
(`notes/31` §9.2, +4.5 %), because the multivec Q8_0 decode GEMV re-streams each dense
weight once for all 5–8 rows. It is a runtime env switch, no code change, and it is a
**no-op for every cell with ≤4 concurrent streams** (S1–S4, P1, M2, M4: the dispatch only
changes for vecs 5–8). The frozen matrix was therefore measured on the no-multivec shipped
config (§P.1–P.3) and the candidate was validated on its own boot:

* **Arm-3 boot / provenance:** env witness `VLLM_GFX906_Q8_MULTIVEC=1` present in the container; `GPU KV cache size: 584,612 tokens` (2.23× @262144); `Capturing CUDA graphs (FULL) 2/2` then `4/4`, sizes `[1,2,4,8]`; `Using [] all-reduce backends … 'tp:0'` and `'ep:0'`; `Model loading took 20.31 GiB` at 158.6 s/rank (colder host page cache after the matrix); no `Estimated … offload` line. **Measured build = `_C.abi3.so` 2026-12-13 18:30 (`sha256 4b3cb104…`); tree HEAD in `.meta.txt` at boot start `e466deefc6` (disk HEAD had advanced to `9202ec3214` by boot completion — other agents' docs-only commits during the ~4 min boot; the running engine's imported modules and the compiled extension were fixed at start). The commits after `a7bd9ce491` are default-OFF env-gated WIP and the C++ extension was not rebuilt, so the boot is behaviour-identical to the shipped matrix boot.**
* **Arm 3 (multivec candidate) ladder:** c1 22.0 ms, c5 55.5 ms, c6 56.2 ms, c8 57.1 ms (same-tree arm-2 ladder above for comparison).
* **Arm 3 M8 cell:** pure step **59.7 ms**, aggregate **133.9 t/s** vs arm 2's 63.0 ms / 127.0 t/s.
* **Single-stream canary, arm 3 vs arm 2:** single stream **bit-identical**, 128/128 ids
  (expected: multivec is a no-op at vecs ≤4).
* **Batch-8 greedy ids, arm 3 vs arm 2:** 0/8 streams exact vs shipped c8; first divergence
  [60, 27, 4, 49, 4, 66, 6, 27], id match 3.9–51.6 % — expected, multivec changes the Q8_0
  dot accumulation order; the continuations stay coherent (numerics arm3) and PPL does not
  regress. The same is true of the pre-fix reference (shipped c8 vs stored pre-fix c8: 0/8
  streams bit-identical, first divergence [22, 27, 4, 4, 49, 60, 6, 27]) — batch-8 ids are
  not a stable canary across kernel-family changes by construction.
* **Arm-3 numerics:** prompt-PPL 1.2319 (same as arm 2), decode PPL b1 1.1679 vs b8 1.1519,
  first divergence 4/27/49 (same pattern), coherent texts in `logs/reval2/numerics-arm3.json`;
  `bench/ppl.py` b1 = 1.3421 (same as arm 2).

**Verdict: ADOPT.** `VLLM_GFX906_Q8_MULTIVEC=1` is env-only, leaves every ≤4-stream cell
untouched (c1 ids bit-identical), and buys **c8 60.0 → 57.1 ms (−4.8 %), aggregate
133.4 → 140.1 t/s (+5.0 %)**, M8 cell 63.0 → 59.7 ms / 127.0 → 133.9 t/s (+5.4 %), with
TTFT/wall unchanged. The recommended production config is therefore **arm 2 +
`VLLM_GFX906_Q8_MULTIVEC=1`** (Appendix B.2 below is updated). The §P.1–P.3 matrix was
measured on arm 2 (no multivec); the cells it can affect are exactly M8's decode step and
the 5–8-stream ladder points, both re-measured on arm 3 above.



---

### P.8 Mandatory batch-8 decode-output numerics gate (added 2026-12-15 03:10; first measurement on every boot)

**Rule: every boot's first measurement is the batch-8 decode-output gate; if RED, stop, tear
the server down, and trust no timing from that boot.** Prompt-PPL, teacher-forced NLL,
batch-1 PPL and `quick_probe`'s c1/c8 step gates cannot see token corruption. On 2026-12-15
00:27-03:06 five boots on the build#2 `.so` (`b4fe2226cb37`) had clean prompt PPL (1.2319),
clean batch-1 decode (1.1679) and plausible c8 step times while their rows-5-8 decode output
was garbage (per-stream decode PPL 2.5-93, loops like "leLe/kkkk/vrvrvr", first divergence
1-3 tokens).

**Root cause (confirmed 03:06 by bisect + code inspection):** build#2 carried a csrc "grouped
Q8_0 multivec" arm (`f81b1bc04b`) inside `ggml_mul_mat_vec_q8_grouped_dispatch`, which is
shared by the **sharded** Q8_0 dispatch. For `type==8` and vecs 5..8 it ignored the sharded
`dst_stride`/row offset and wrote matrix-major segments from `dst`, so every sharded dense
Q8_0 GEMV at vecs 5..8 was corrupted, **env-independently**: `iso-legacy` (legacy `[1,2,4,8]`),
`iso-fix` (Python grouped path M=1-only), `iso-nogdn` (`GDN_GROUPED_MMVQ=0`) and the three
lever boots (`hc-mmq`, `gdn-outproj`, `qsa-maxm`) all show the same corrupt rows
(`logs/reval2/numerics-iso-*.json`). `MULTIVEC=1` only reused the same broken branch; the
`row>=128` tiny-row guard and the GDN grouped Python path were red herrings. Batch 1-4 and
prompt prefill were clean; only 5..8 rows were bad. Fix: revert the csrc arm (`d8c175c0f0`)
and rebuild `.so`; `iso-fix2` on the rebuilt `.so` is the clean-control boot.

**Consequence for build#2 rows:** c5-c8 ladder and M8 decode outputs are void, and their step
times are routing-affected garbage-token timings, so they are void as timings too; c1-c4, M2,
M4 (<=4 rows) and all prompt/prefill/TTFT numbers are unaffected. The `kfusion-gdn` c8 row
(55.58) and every c8 arm on build#2 are void; the c1 grouped win (21.433) stands.

**Gate criteria** (`scratch/numerics_gate.py --dir <dir> --tag <tag>`; exits 0 GREEN / 2 RED;
writes `numerics_gate-<tag>.json`):
A prompt PPL 1.15-1.32 (healthy 1.2319) - B batch-1 decode PPL 1.05-1.30 (1.1679) -
C **every batch-8 decode PPL 1.00-1.35** (healthy 1.07-1.31; corrupt 2.5-93) -
D **every batch-8 first divergence 3-64** (healthy 4-51; corrupt 1-3) -
E coherence: 8 streams over 4 prompts, no char run >10, no 6-gram x20, no same word x6,
unique-word ratio >=0.35, len >=60 - F optional `bench/ppl.py`: b1 1.30-1.38, every b8
1.25-1.42, max(b8) <= b1+0.05 - G optional c8 token dump 8x128 ids.
Validated: arm-2/arm-3 dumps GREEN; `iso-legacy`, `iso-fix`, `iso-nogdn`, `qsa-maxm`,
`hc-mmq` RED. The final-matrix orchestrator (`scratch/tp8final_matrix.sh`) runs this
immediately after boot provenance and **tears down + exits 2 on RED**. Report text:
`notes/99` §19.3/§21.6.

**Round-3 `tp8repack` boot (05:05:30–05:12:27; `FINAL_ENV` + `VLLM_GFX906_Q8_REPACK_MMQ=1`) also ran this gate first: GREEN** — prompt 1.231880, batch1 [1.1195, 1.1195] repeat-identical True, batch8 1.072–1.251 (median 1.1646), first-div 4–61, coherence 8/8; scoreboard row `tp8repack` (`gate=GREEN`, env_sha `fc6b76ea`).

**Round-4 boots also ran this gate first: `tp8hc` GREEN at 06:08:55** (row `tp8hc`, `gate=GREEN`, env_sha `a9c70667`, binary `ff25938d2c7d`) and **`tp8moe` GREEN at 06:22:46** (row `tp8moe`, `gate=GREEN`, env_sha `bf1e8d4a`, binary `66b8fb133cef`) — same deterministic values each time: prompt 1.231880, batch1 [1.1195, 1.1195] repeat-identical True, batch8 1.072–1.251 (median 1.1646), first-div 4–61, coherence 8/8 (MoE two-phase and HC fast path are bitwise-identical, so GREEN was expected).

**Round-5 `tp8gdn` boot also ran the gate first** (`FINAL_ENV` 19 vars, same `.so 66b8fb13`, engine `07f9ce3d1c`): **dedicated run GREEN at 07:21:07** (`logs/tp8gdn/gate.out`; D [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61]); the **attach auto-gate's first attempt was a D-only upper-bound flake** — `D [4,4,4,4,4,24,27,27,27,27,27,27,27,61,61,66]`: max **66 > 64**, min 4, no 1–3, A/B/C/E/G green (PPL healthy) — **spurious RED, waived by lead; retry `--no-strict` re-ran the gate at 07:21:53 → GREEN** (D 4–61); both gate dirs kept (`gate-20261214T232107Z-tp8gdn` RED, `gate-20261214T232153Z-tp8gdn` GREEN); scoreboard row `tp8gdn` has `gate=GREEN` + the waiver note (20 rows / 37 cols; last row). **D-band rule fixed 07:2x** (retro-3 / notes/38 §11 + §13.5; `scratch/numerics_gate.py`): **D fails only on <3 (corruption 1–3); >64 is a warning only** (late tie-flip; healthy seen 4–66); structural ≥8 samples == batch8 count.

**Round-6 boots (4 gate dirs, all GREEN, gate-first each):** `k6off` 08:24:08 (`--tag k6off`; `gate-20261215T002409Z-tp8k6off`), `k6` 08:35:00 (`gate-20261215T003501Z-tp8k6`), `k6fo` 08:53:27 (`gate-20261215T005328Z-tp8k6fo`), **`k6f` 09:03:50** (`gate-20261215T010350Z-tp8k6f`) — prompt 1.2318803027669676 identical on control and treatment, batch1 [1.1195, 1.1195] identical, batch8 PPL sets healthy (k6f: [1.077, 1.188, 1.052, 1.11, 1.059, 1.064, 1.054, 1.181]), first-div healthy (k6f [4×10, 22×4, 29, 29]), coherence 8/8; scoreboard rows `gate=GREEN`; `tp8k6f` row 25/37. (The `tp8k6` first-attempt pair was also gate-GREEN; its prefill cell was JIT-polluted, not a numeric issue — see the round-6 addendum.)

**Round-7 boots (gate-first each, warm-up 4096 prefill before gate/attach on b3 `.so bf98202199a5`):** `tp8k7fo` control GREEN 10:23:31 (D 21–29), `tp8k7f` w1+HC GREEN 10:32:35 (D 21–29), **`tp8k7hc` GREEN 10:48:49** (D 4–49, 4s also present in `tp8k6f`; batch8 16 vals 1.086–1.230; prompt_ppl 1.2318803027669676; batch1 [1.1195, 1.1195]) — scoreboard rows `gate=GREEN`; `tp8k7ar` (24-var AR) **boot failed at capture (hang) → no gate, no row** (load witness clean 165.2 s). `tp8k7hc` row 28/37.

**Round-8 boots (gate-first each; warm-up 4096 before attach; b4 `.so ca83e707ed76`, b5 `.so b87f2ebbde25`):** `tp8k8w1fo` control gate GREEN 11:53:26 then clean re-attach 11:58:42 (first attach polluted by concurrent lane CPU work — `logs/tp8k8w1fo_polluted/`; not a row), `tp8k8w1f` w1 GREEN 12:06:36, `tp8k8df` **E-red once → same-boot retry GREEN 12:44:25** (first attempt 12:43:40; stream 5 char-run space×12; A/B/C/D/G green — §13.12), `tp8k8dall` GREEN 12:52:36, `tp8k8fast` **E-red once → retry GREEN 13:21:20** (first attempt 13:20:38; stream 1 space×12), **`tp8k8fast2` GREEN first attempt 13:33:07** (no retry); dead boots `tp8k8hc6` (QSA-HIP 32-bit token-base crash) and `tp8k8cmvf` (HSA memory fault — §13.15) → no gate/no row; **b6 QSA pair (gate-first): `tp8k8qhipfo` GREEN first attempt 13:52:01** (`gate-20261215T055202Z-tp8k8qhipfo`; E coherent) and **`tp8k8qhipf` GREEN first attempt 14:00:14** (`gate-20261215T060014Z-tp8k8qhipf`; E coherent, D [4×4, 22,22,24,24,27×6, 66,66] with a recorded late-tie-flip warning 66,66 — >64 warning only, §11/§13.5; prompt 1.2318803027669676, batch1 [1.1195, 1.1195] bitwise); the auto-generated row notes' "E red → re-run once" text is erroneous for both b6 rows (single gate dir each) and is being rewritten — **only 2 of the 6 clean b5/b6 boots (`tp8k8df`, `tp8k8fast`) were E-red-once; 0 of 6 b4/b3 boots**; `tp8k8qhipf` shows **HIP active ×8 / fallback 0** (`QSA prefill: HIP kernel active (gfx906 qsa_prefill_hip; rows=4096 …)`), warm-up 4096 1707.1 ms, load 158.76 s, KV 537,151.

## A. The pre-fix historical matrix — arm B (cudagraph) at `85873c9833`

**Quote this section.** The only difference from the eager baseline in §0–§3 is the decode
graph mode and the GEMV fix; weights, env, KV policy, prompts and cell protocol are identical.

| field | value |
|---|---|
| model / shape | Qwen3.8-Flash-Next Q8_0 GGUF, **TP8 × PP1** (8 GPUs), 20.31 GiB/rank, **zero expert offload**, PLE on host |
| engine | `gfx906-vllm` @ `gfx906-opt`, code-bearing commit **`85873c9833`** (3-row GEMV fix); boot HEAD `7c50faa1` and run-time HEAD `8ba6650b` are docs-only deltas |
| flags | `--max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096 --no-enable-prefix-caching` + **`-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`**, no `--enforce-eager` |
| env | `VLLM_DISABLE_PYNCCL=1; VLLM_GFX906_MOE_PAD_INTER=1; VLLM_GFX906_QSA_KV_REPLICATE=1; VLLM_GFX906_QSA_FUSED_PREPARE=0; VLLM_GFX906_UNMAP_CHECKPOINT=1; HSA_TOOLS_LIB=0; VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` |
| image | `gfx906-py:v2` `sha256:a5c7b649…` |
| KV | **`GPU KV cache size: 584,612 tokens`, Maximum concurrency for 262,144 tokens per request: 2.23x** |
| graphs | `Capturing CUDA graphs (FULL): 2/2` then `4/4` (2 s), **no PIECEWISE pass** |
| all-reduce | `Using [] all-reduce backends … group 'tp:0'` |
| boot | 250 s boot-to-healthy; `Model loading took 20.31 GiB` |

### A.1 Single-stream (3 reps, 1 discarded warmup; median [min..max])

Cells as frozen in `bench/l3_e2e.py`; ratios vs the llama.cpp fork yardstick (pp512 857,
pp4096 2190, pp131072 1728 t/s; tg128 46.2 / 41.5 / 35.3 tok/s at depth 0 / 32k / 128k —
Q4_K_XL, see §6.3).

| cell | n_in | TTFT (ms) | TPOT (ms) | decode (tok/s) | prefill (t/s) | prefill vs llama.cpp | decode vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 512 | **494.1** [493.9..494.1] | **21.99** [21.99..22.06] | **45.63** [45.52..45.66] | 1037 [1036..1037] | **1.21×** | **0.99×** |
| S2 | 4096 | 2455 [2455..2456] | 22.44 [22.39..22.44] | 44.73 [44.73..44.84] | 1668 [1668..1668] | 0.76× | 1.08×* |
| S3 | 32768 | 20 458 [20 444..20 468] | 22.78 [22.77..22.80] | 44.07 [44.04..44.10] | 1602 [1601..1603] | 0.93×** | 1.06× |
| S4 | 131072 | 85 977 [85 826..86 066] | 23.93 [23.93..23.94] | **41.94** [41.94..41.96] | 1524 [1523..1527] | 0.88× | **1.19×** |
| P1 | 131072 / 1 out | 86 280 [86 080..86 426] | — | — | **1519** [1517..1523] | 0.88× | — |

\* vs the depth-4k yardstick 41.5 (the report tool prints 0.97× because it uses the 46.2
tg128 headline for every cell). \** no 32 k yardstick; compared to pp131072.

Run ids: `20261214T014421Z-final-s12` (S1,S2), `20261214T024026Z-final-s34` (S3,S4),
`20261214T024851Z-final-p1` (P1). All `status=ok`, 3 reps, CV < 0.2 %.

### A.2 Concurrency cells — cell numbers and pure decode

| cell | TTFT (ms) | cell TPOT mean (ms) | per-stream (t/s) | wall agg (t/s) | **pure step (ms)** | **pure aggregate (t/s)** | vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 (2×131072) | 129 379 [129 379..129 446] | 199.1 | 18.62 | 2.835 | **30.0** | **67.0** | 1.45× |
| M4 (4×131072) | 220 149 [219 524..220 495] | 538.2 | 2.073 | 2.855 | **37.0** | **108.5** | 2.35× |
| M8 (8×32768) | 95 085 [95 085..95 150] | 651.6 | 1.57 | 5.73 | **131** | **61.1** | 1.32× |

Runs: `20261214T014527Z-final-m2`, `20261214T021509Z-final-m4`, `20261214T015939Z-final-m8`.
All measured 3/3 reps, no crash — this is the GEMV-fix verification on the shipped config.
Pure step = median per-request ITL after the last >200 ms interleaved-prefill stall (method
in A.4); pure aggregate = streams / pure step. The cell mean TPOT and wall aggregate are
**not** decode numbers — see A.4.

### A.3 The batch-scaling cliff (clean probe)

Fixed prompt (S1: 512 tokens) × 256 output, 2 reps, so prefill is negligible and the ITL is
pure decode; same config as A**.** The curve reproduces with long prompts (M4 37 ms at
4×131k ≈ probe 34 ms at 4×512; M8 131 ms at 8×32k ≈ probe 128 ms at 8×512), so **the step
cost is set by batch size, not context depth**:

| streams | TTFT (ms) | step (ms) | per-stream (t/s) | **aggregate (t/s)** | vs llama.cpp 46.2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 494 | **22.0** | 45.6 | **45.6** | 0.99× |
| 2 | 742 | **28.7** | 35.0 | **63.5** | 1.37× |
| 4 | 1473 | **34.4** | 29.2 | **100.0** | **2.16×** |
| 8 | 2413 | **128.1** | 7.8 | **58.3** | 1.26× |

The cliff is between 4 and 8 streams: 22 → 29 → 34 → **128 ms**. Two facts pin it down:

* **It is not launch overhead.** Cudagraph helps batch 1 by 3.5× (eager TPOT 77.6 → 22.0 ms)
  but batch 8 by only 1.4× (eager ~179 ms from the M8 warmup → 128 ms). A launch-bound step
  would have collapsed at batch 8 too.
* **It is not host CPU saturation.** The 32-core host's load average was flat at
  **24.5–25.0 during both the 34 ms (4-way) and the 128 ms (8-way) decode windows**
  (`logs/cpu-probe.txt`); a host-bound step would show a load spike at batch 8. (Caveat: load
  average is 1-min smoothed and the 8 vLLM workers busy-wait, so this is strong but not
  conclusive — a per-thread CPU + `rocm-smi` probe during steady 8-way decode is the
  remaining experiment.)

The shape of the data — a flat 22–34 ms up to 4 streams and a 4× jump at 8, independent of
depth and prompt length — points at a **batch-8-specific GPU path**: the `[8]` FULL graph
replay and/or a wider/padded kernel selected above 4 rows. The stake: a 30 ms step at batch 8
would be **267 tok/s aggregate**; we measure 61. Finding and fixing that path is worth more
than any remaining kernel port for throughput serving.

### A.4 What the cells mean — three distinct numbers (do not conflate)

Every cell in this note reports three different quantities; two of them are not what their
names suggest.

1. **Pure decode step** — the median per-request ITL *after* the last interleaved-prefill
   stall (>200 ms), i.e. the steady-state decode engine capability. Method: from
   `requests.jsonl`, take `itl_ms`, find the last index with `itl > 200 ms`, take the median
   of everything after it, per stream; aggregate = streams / median step. **This is the
   number to compare with llama.cpp and across batch sizes.**
2. **Wall aggregate** (the harness's `agg`) — total output tokens across all streams divided
   by the cell wall clock. In a cold-prefill cell this is **prefill-bound**, because the
   scheduler admits prefill one stream at a time (A.5); e.g. M4 = 4×256 tokens / 358 s =
   2.855 t/s even though its decode engine does 108.5 t/s. It is a cell-completion rate, not
   a serving throughput.
3. **TTFT** — prefill latency (+ admission queueing when `conc > 1`). For M2/M4/M8 the
   reported TTFT is the *median of an admission ladder* (M4: 85.8 / 175.7 / 263.3 / 349.0 s,
   i.e. four serialized 131 k prefills at ~87 s each), not the cost of one prefill.

**The serialized-prefill finding.** With `conc > 1` the engine logs `Running: 1, Waiting: n`
while the first long prompt fills, then admits the next only after it completes; a stream
that is already decoding receives one token per 4096-token prefill chunk of another stream
(~2.5 s), which is why the cell **mean** TPOT at M8 is 651 ms while the **median** ITL is
131 ms (≈30 tokens/stream are paid at 2.5 s each). This is scheduler admission policy, not
a hardware limit: it does not affect single-stream TTFT or the pure decode step, but it
dominates every cold-prefill concurrency cell. A burst of concurrent long prompts is
therefore served at ~1/4 of the decode engine's capability; a serving workload with
staggered arrivals would not pay it. Tuning prefill admission/interleaving is a separate,
potentially large win that the matrix deliberately does not optimise (cells are frozen).

### A.5 The GEMV fix is verified on the shipped config

* GPU numerics (`scratch/hc_m3_check.py`): `_hc_gemv` vs fp32/eager for num_m = 1..5 at
  k = 2560 and k = 10240 — **max abs err 6.1e-5**, including the 3-row batch that used to
  raise the Triton `arange` `CompilationError`.
* M4 and M8 measured **3/3 reps with no crash** on the shipped config (A.2); on the eager
  baseline both cells died at the first measured rep (§4, crash logs preserved).
* CPU regression tests: 18 cases shipped in `tests/gfx906/test_low_latency_gemm_dispatch.py`
  + a 19-case independent cross-check of the same dispatch (both pass).

---

## 0. TL;DR (historical — eager control, pre-cudagraph)

| what | value | note |
|---|---|---|
| Warm single-stream TTFT | **492.9 ms** @512 / 2454 ms @4k / 20.44 s @32k / **85.59 s** @128k | 1 discarded warmup + 3 reps per cell |
| Single-stream decode | **12.93 / 12.33 / 12.25 / 12.27 tok/s** (TPOT 77.6 / 81.4 / 82.0 / 81.8 ms) | **depth-flat: +5.4 % over a 256× context change** |
| Prefill | 1039 / 1669 / 1603 / **1531 tok/s** | 1.21× / 0.76× / 0.93×* / 0.89× the llama.cpp yardstick |
| Prefill-only P1 | **1531 t/s** (TTFT 85.6 s for 131 072 tokens) | isolated prefill, 1 output token |
| M2 (2×131k) | TTFT 129.3 s, TPOT 249.5 ms, **aggregate 2.635 tok/s** | two prefills are admitted serially (§3) |
| M4 / M8 | **engine crash** — `_hc_gemv_kernel` Triton `arange` bug at decode batch 3 | warmups passed (4/4 @363.7 s, 8/8 @187.7 s), first measured rep got HTTP 500. **Fix ready: `gfx906-hcfix` @ `31e642efef`, CPU-proven (§4); GPU re-run pending** |
| KV budget | **599 249 tokens** (`Maximum concurrency for 262 144 tokens per request: 2.29x`) | 525 312 tokens needed by M4 = 87.7 %, under the 95 % guard |
| Weights / offload | **20.31 GiB/rank, zero expert offload**, PLE on host (6.33 GiB) | load 164–165 s |
| All-reduce path | `Using [] all-reduce backends (in dispatch order) for group 'tp:0'` | pynccl off, RCCL process group; witness line saved per boot |

\* no 32 k llama.cpp yardstick exists; 0.93× is against the 128 k number (1728 t/s).

The one-sentence result: **the prefill path is already at the llama.cpp yardstick
(0.76–1.21×, and 1.21× faster at 512), while decode is 3–4× slower and completely
insensitive to context depth — so the remaining gap is the fixed per-token cost
(launch overhead + 96 TP all-reduces), not the QSA long-context indexer.**

---

## 1. Frozen configuration and provenance (identical for every cell)

| field | value | source |
|---|---|---|
| model | `/home/powerfulghost/qwen38-flash-next/models/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf` | server argv |
| shape | **TP8 × PP1**, one PP stage, 8 GPUs | server argv |
| GGUF shape | 48 layers, hidden 2560, 24 heads / 2 KV heads, **512 experts, top-10**, expert FFN 640, shared FFN 640, context 262 144 | GGUF metadata |
| `--max-model-len` | **262144** (≥ 131328 required by S4/P1) | server argv |
| `--gpu-memory-utilization` | 0.90 | server argv |
| `--max-num-seqs` / `--max-num-batched-tokens` | **8 / 4096** | server argv |
| eager / prefix cache | `--enforce-eager`, `--no-enable-prefix-caching` | server argv |
| attention / engram | `--attention-config '{"indexer_kv_dtype":"fp16"}'`, `--engram-config '{"cpu_offload":true}'`, `--mamba-ssm-cache-dtype float32` | server argv |
| number-affecting env | `VLLM_DISABLE_PYNCCL=1; VLLM_GFX906_MOE_PAD_INTER=1; VLLM_GFX906_QSA_KV_REPLICATE=1; VLLM_GFX906_QSA_FUSED_PREPARE=0; VLLM_GFX906_UNMAP_CHECKPOINT=1; HSA_TOOLS_LIB=0; VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400` | `logs/ab/server-base-8100.log.meta.txt` |
| engine tree | `gfx906-vllm` @ `gfx906-opt`, **code SHA `2bcc79abd6`** ("skip PyNccl all-reduce by default") + docs-only commits | `git log`; see the SHA table below |
| docker image | `gfx906-py:v2` `sha256:a5c7b6498b2f8abfaf3979780f9a54c96ea74b0c5e1b9e31858bf307863df81f` | `.meta.txt` |
| weights / offload | **20.31 GiB/rank, zero expert offload**, PLE on host | `Model loading took 20.31 GiB ... 164.47 s` |
| KV cache | **599 249 tokens** (`Maximum concurrency for 262 144 tokens per request: 2.29x`) | `GPU KV cache size` line, saved to `.kv.txt` |
| all-reduce | `Using [] all-reduce backends (in dispatch order) for group 'tp:0'` | worker log, saved to `.kv.txt` |

**Two boots, one code:**

| boot | used for | started | engine HEAD in `.meta.txt` | delta vs `2bcc79abd6` |
|---|---|---|---|---|
| 1 | smoke, S1–S4, M2, M4 | 08:16:03 | `e4f3711f40` | docs only |
| 2 | P1, M8 | 09:01:29 | `b734ae239b` | docs only |

`git diff --stat e4f3711f..b734ae23` touches only `docs/gfx906-notes/*.md`; the working
tree was clean both times. So all cells ran the same engine code
(the pynccl-default commit `2bcc79abd6`), and the KV line / load / all-reduce witness
were identical across boots. `VLLM_DISABLE_PYNCCL=1` was set explicitly in every boot even
though `2bcc79abd6` makes it redundant — belt and braces against exactly the 1000× ghost.

**Comparison arm (`tp8-trace`'s hand-off, the 10.65 tok/s server):** TP8,
`--max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens 128`, KV **292 249** tokens,
20.27 GiB/rank, TTFT 1.59 s / 10.76 tok/s for 512×64, log `logs/tp8trace-bench.out`.
The matrix config above was approved by `lead` as the single frozen config: the 2048/128 arm
cannot legally run S2–S4/M2/M4/M8, and the larger `--max-model-len`/`--max-num-seqs`/
`--max-num-batched-tokens` are the minimum changes that make the protocol cells legal.
Doubling the token budget also doubled the KV pool (292 k → 599 k) at the same `gmu`.

---

## 2. Single-stream matrix (S1–S4) — 3 reps, 1 discarded warmup

Run `20261214T002020Z-base-s12` (S1,S2) and `20261214T003955Z-base-s34` (S3,S4).
Median `[min..max]`; `prefill = n_in / TTFT`; ratios are against the llama.cpp fork
yardstick on this box (`pp512 857`, `pp4096 2190`, `pp131072 1728` t/s; `tg128 46.2 / 41.5 /
35.3 tok/s` at depth 0 / 32k / 128k — **measured on UD-Q4_K_XL, not Q8_0; see §6.3**).

| cell | n_in | TTFT (ms) | TPOT (ms) | decode (tok/s) | prefill (tok/s) | prefill vs llama.cpp | decode vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 512 | **492.9** [492.0..498.5] | 77.64 [77.32..79.03] | 12.93 [12.70..12.98] | 1039 [1027..1041] | **1.21×** | 0.28× |
| S2 | 4096 | 2454 [2453..2460] | 81.43 [81.18..82.76] | 12.33 [12.13..12.37] | 1669 [1665..1670] | 0.76× | 0.27× |
| S3 | 32768 | 20 439 [20 430..20 438] | 81.97 [81.67..82.81] | 12.25 [12.12..12.29] | 1603 [1603..1604] | 0.93×* | 0.30× |
| S4 | 131072 | **85 590** [85 571..85 595] | 81.82 [81.70..82.42] | 12.27 [12.18..12.29] | **1531** [1531..1532] | **0.89×** | 0.35× |
| P1 | 131072, 1 out | **85 562** [85 560..85 564] | — | — | **1531** [1530..1531] | 0.89× | — |

\* no 32 k yardstick; compared against pp131072.

Notes:
* **The warm S1 TTFT (492.9 ms) is 3–4× lower than the cold smoke cell (1997.6 ms)** and
  lower than the hand-off arm's 1.59 s at batch 128. The old config was paying per-chunk
  overhead, not prefill FLOPs; `--max-num-batched-tokens 4096` removes it. Keep the
  discarded warmup in every cell — the first request is not representative.
* Reps are very tight (S1 TTFT spread 6.5 ms, S4 24 ms): the engine is deterministic
  enough that the 3 % CV gate is easily met, and the A/B arms will have a low noise floor.
* Decode TPOT **77.6 → 81.4 → 82.0 → 81.8 ms** across 512 → 4 k → 32 k → 128 k:
  the sparse indexer adds **+5.4 %** over a 256× depth change. This is the headline.
* P1 (1 output token) reproduces S4's TTFT within 28 ms, so TTFT at these lengths really is
  prefill, not first-token/decode overhead.

---

## 3. Concurrency and prefill-only cells

| cell | shape per stream | status | TTFT (ms) | TPOT (ms) | per-stream decode (tok/s) | aggregate tok/s (wall) |
|---|---|---|---:|---:|---:|---:|
| M2 | 131 072 in / 256 out × 2 | **ok** (3 reps) | 129 324 [129 319..129 355] | 249.5 [249.5..249.6] | 7.228 | **2.635** |
| P1 | 131 072 in / 1 out × 1 | **ok** (3 reps) | 85 562 | — | — | 0.0117 |
| M4 | 131 072 in / 256 out × 4 | **PENDING — engine crash** | — | — | — | — |
| M8 | 32 768 in / 128 out × 8 | **PENDING — engine crash** | — | — | — | — |

Run ids: `20261214T002337Z-base-m2`, `20261214T010533Z-base-p1m8`,
`20261214T005317Z-base-m4` (warmup only), `20261214T010533Z-base-p1m8` (M8 warmup only).

### 3.1 Why M2 looks the way it does (scheduler, not hardware)

The per-request ITL makes the mechanism explicit. Both 131 k requests are sent at t=0, but the
scheduler admits one prefill at a time (server log shows `Running: 1, Waiting: 1` while the
first prompt fills, then `Running: 2` once it is done):

* stream A: prefill ≈ 85.6 s → TTFT 85.6 s; then, **while B's prefill runs**, A gets one
  decode token per 4096-token prefill chunk → ITL 2.5–2.8 s for 32 tokens;
* stream B: TTFT ≈ 171 s (two serialized 131 k prefills);
* after both prefills: both decode at **~82 ms/token** (same as single-stream S4).

So the M2 medians are `TTFT = 129 s` (median of 85.6 / 171) and `TPOT = 249.5 ms`
(median of a 415 ms interleaved stream and an 82 ms clean stream); the aggregate 2.635 tok/s
is `2 × 256 tokens / 194.3 s wall` and is **not** a serving throughput. This is a
scheduler/interleaving property (`max_num_seqs=8` admits both requests, but the prefill
phases do not overlap), not a KV or bandwidth limit — KV usage peaked at 43.8 %.

**Warmup-only batching evidence** (server-side 10 s windows, not protocol numbers, but they
show what batching does before the batch-3 bug fires):

| concurrency | aggregate decode | per stream | per-token | KV usage |
|---:|---:|---:|---:|---:|
| 1 (S4) | 12.27 tok/s | 12.27 | 81.8 ms | 21.9 % |
| 2 (M2, clean phase) | ~23 tok/s | ~11.5 | ~87 ms | 43.8 % |
| 4 (M4 warmup) | **31.5 tok/s** | 7.9 | 127 ms | 88.3 % |
| 8 (M8 warmup) | **44.7 tok/s** | 5.6 | 180 ms | 46.8 % |

Batching buys real aggregate throughput (1 → 4 streams = 2.6×, 1 → 8 = 3.6×) at a
2.2× latency cost per stream at 8-way. It is not yet usable because of the crash below.

---

## 4. M4 and M8: the engine crashes on a non-power-of-2 decode batch

**What happened (both cells, two separate boots, same signature):**

* **M4**: warmup `ok=4/4 wall=363.70 s` (4 × 131 072 in + 256 out = 525 312 tokens processed;
  server log at 00:59:14 shows `Running: 4`, generation 31.5 tok/s, KV 88.3 %), then at the
  first stream completion the EngineCore died. Measured rep0: `HTTP 500`, wall 0.05 s.
* **M8**: warmup `ok=8/8 wall=187.69 s` (8 × 32 768 + 128 out = 263 168 tokens; server log at
  01:14:10 shows `Running: 8`, generation 44.7 tok/s, KV 46.8 %), then the EngineCore died and
  rep0 got `HTTP 500` in 0.05 s.
* **M2 never crashed**: its decode batches are 2 → 1, both powers of two.

**Root cause (identified, reproduced twice):**
`gfx906-vllm/vllm/models/qwen4_exp/amd/low_latency_gemm.py`

```
_hc_gemv():  if num_m <= 4:  _hc_gemv_kernel[...]   # (x.shape[0] <= 16 path, HP = FP16 HC projections)
_hc_gemv_kernel:  tokens = tl.arange(0, NUM_M)     # NUM_M = num_m
```

Triton requires `arange` bounds to be a power of 2, so the **first step that decodes exactly
3 sequences** raises `triton.compiler.errors.CompilationError: arange's range must be a power
of 2` in the worker, the EngineCore goes down, and every later request 500s. The wide kernel
used for 5..16 rows has no `arange(NUM_M)` and handles 3 correctly. M4 hits it when the
first of four identical streams completes (batch 4 → 3); M8 hits it in the transition after
its warmup (the 8 streams finish at slightly different steps; batch 6 → … → 3).

**Evidence (preserved):**
* `logs/ab/server-base-8100-m4crash.log` — `Worker_TP5 ... ERROR 12-14 00:59:21`, frames
  `linear.py:444 → low_latency_gemm.py:190 → :117 → _hc_gemv_kernel → arange`; lines ~6763–6899.
* `logs/ab/server-base-8100-m8crash.log` — same frames, `Worker_TP0 01:14:24`, lines ~6633–6760.
* `logs/l3/base-m4.log`, `logs/l3/base-p1m8.log` — the `warmup … ok=4/4 / 8/8` and
  `PENDING: error: HTTPError: HTTP Error 500` lines.

**This is NOT a memory/guard problem.** The KV budget fits both cells:
M4 needs 4 × 131 328 = **525 312** tokens = 87.7 % of 599 249 (< 95 % guard, and the engine
ran at 88.3 %), M8 needs 8 × 32 896 = **263 168** = 43.9 %. The guard correctly did **not**
skip them. It is a correctness bug in the FP16 HC GEMV dispatch.

**Suggested fix (one line, same file):** route `num_m == 3` (or any non-power-of-2 ≤ 4) to
`_hc_gemv_wide_kernel`, i.e. use the wide kernel unless `num_m in (1, 2, 4)`; alternatively
pad `NUM_M` to `next_power_of_2` and mask `tokens < num_m` in both loads/stores. The wide
kernel already handles 3 correctly, so the dispatch change is the low-risk option.
**Until this is fixed, this configuration serves at most 2 concurrent sequences, and then
only because 2 → 1 happens to be power-of-two.**

**Status 2026-12-14 09:45 — fixed and CPU-proven in branch `gfx906-hcfix` @ `31e642efef**
(isolated worktree `scratch/wt-hcfix`; the serving tree was left alone while `tp8-trace`
owns the board). The fix also repairs a **second, latent bug** found while implementing it:
`_thin_gemv_ladder()` chose `BLOCK_K = min(1024, next_pow2(k))` for every batch `num_m <= 4`,
but the wide kernel has **no K loop** — it loads one whole K-sized row. Simply rerouting
`num_m == 3` to the wide kernel without changing the ladder would have silently truncated
K to the first 1024 columns (wrong logits, no crash). Both now key off one predicate:

```python
def _uses_blocked_gemv(num_m: int) -> bool:
    return num_m <= 4 and (num_m & (num_m - 1)) == 0   # tl.arange(0, NUM_M) needs a pow2
```

* dispatch: `_hc_gemv` uses the blocked kernel only when this is true (so `3` rides wide);
* ladder: `BLOCK_K = min(1024, next_pow2(k))` only for the blocked kernel, whole-row
  `next_pow2(k)` otherwise. So for M=3 the wide kernel gets `BLOCK_K >= k`, as it requires.

CPU evidence (`drun.sh --gpus none -- pytest`, no GPU):
* new test `tests/gfx906/test_low_latency_gemm_dispatch.py` — 19 cases over `num_m = 1..9`
  and `k = 2560 / 10240`, tracing the real `_hc_gemv` with the two Triton kernels replaced by
  recorders. It asserts the dispatch table and the K-coverage invariant (`blocked`:
  `BLOCK_K * NUM_K_BLOCKS >= k`; `wide`: `BLOCK_K >= k`), plus a pure test that the blocked
  kernel never receives a non-power-of-2 batch.
* **before the fix: 3 failed** (`[3-2560]`, `[3-10240]` chose `blocked`, predicate test
  AttributeError); **after: 19 passed**.
* full CPU gate `pytest tests/gfx906 -q`: **95 passed, 14 skipped** (was 76/14).
* GPU numerical test to run when the board frees:
  `pytest tests/models/qwen4_exp/test_low_latency_gemm.py -k "long_k or native_hc"` — that
  suite already parametrizes `tokens=3`, so it is a ready-made M=3 correctness check that
  previously could not run; then re-run **M4/M8** (3 reps, warmup discarded) and report the
  aggregate at 4- and 8-way.

---

## 5. The four A/B arms — run on arm B (final config)

Coordinator decision (2026-12-14 ~09:05): do **not** run the arms until `tp8-trace`'s
cudagraph arm has landed, because a large TPOT change would make every arm measured twice.
No `verdict.json` exists yet for `repack` / `moe_ladder` / `mtp` / `tp`; the plans are
validated and ready to execute on the frozen config above.

Harness extensions added for this (recorded in each `plan.json`):
* `bench/ab_l3.py --extra-env '<K=V;...>'` — appended to every arm's server env (this is how
  the whole TP8 env set reaches arms that are otherwise restarted with a bare env delta), and
* `bench/ab_l3.py --shape tp8` — replaces the TP2xPP4 flag set of the repack/moe_ladder/mtp
  arms with `--tensor-parallel-size 8`, so the deltas are measured on the config we ship;
* a `tp8` arm added to the `tp` experiment (TP8 vs TP2xPP4 vs TP2xPP2, compare mode).
* `bench/server_restart.sh` now also saves the `all-reduce backends` witness line to `.kv.txt`.

| arm | A | B | cells (fixed pair) | expected | dry-run plan |
|---|---|---|---|---|---|
| repack | `VLLM_GFX906_Q8_REPACK_MMQ=0` | `=1` | S1, S2, **P1** | **+34..55 % prefill**, decode unchanged | `results/2026-12-14/l3-ab/ab-repack/plan.json` |
| moe_ladder | `VLLM_GFX906_Q8_GEMV_LADDER=0`, `VLLM_GFX906_TOPK_RANK=0` | `=1`, `=1` | S1, S2 | **+3..4 % decode**, prefill unchanged | `…/ab-moe_ladder/plan.json` |
| mtp | fused MTP file, no spec config | same file + `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` | S1, S2 | **+25..35 % decode** (depth 2; acceptance rate to be checked in `/metrics`) | `…/ab-mtp/plan.json` |
| tp | TP2xPP4 | **TP8** (new), TP2xPP2 (compare table) | S1 (quick) / S1,S4 (full) | deployment shape; TP4 still blocked (QSA KV-head sharding) | `…/ab-tp/plan.json` |

Each wrapper is `bench/ab_repack.sh|ab_moe_ladder.sh|ab_mtp.sh|ab_tp.sh` → `bench/ab_l3.py`;
all were dry-run with `MATRIX_GPU_WINDOW=1 … --shape tp8 --extra-env '<TP8 env>'`. The arms
use S1/S2 (fixed pair) so repack's prefill effect and moe_ladder/mtp's decode effect are
directly comparable; repack additionally keeps P1 because its verdict metric list includes
`P1.prefill_tok_s`. None of the arm cells has concurrency > 2, so the §4 crash does not
affect them.

> **Round-3 outcome (2026-12-15 05:1x):** the `repack` arm was finally booted on the final
> config as `tp8repack` (`FINAL_ENV` + `VLLM_GFX906_Q8_REPACK_MMQ=1`, `.so ff25938d…`):
> **prefill_4096 2004.68 → 2090.69 t/s (+4.29 %), TTFT@4096 −80 ms, P1 +4.03 %, TTFT@512 −14 ms;
> c1/c8 unchanged; KV 589,491 → 539,812 (−8.43 %, 2.06× at 262k); model loading +0.64 GiB/rank**;
> adopted. The `+34..55 % prefill` in the row above was an L1/old-path expectation and is
> **superseded** by this e2e measurement (+4.3 % on the already-fused prefill path). Full
> numbers and the explicit trade: §Q round-3 addendum.

### 5.1 A/B harness bug found on the first real run (fixed)

The A/B path (`bench/ab.py` + `bench/ab_l3.py`) had only ever been exercised against mock
servers (notes/19). On the first real run it failed at the first arm switch: `ab.py` runs
`--stop-cmd` only once, at the end of the whole run, while each arm restarts a container
named after its *label* — so the previous arm's server kept port 8010 and the next
`server_restart.sh restart` refused with `rc=2` (`port 8010 is still in use`). Evidence:
`logs/ab/run-repack.log` (first attempt, `insufficient-arms`, leaked `qwen38-ab-off-8010`
container), `logs/ab/run-repack2.log` (rerun).

Fixed in `bench/ab_l3.py`:
* every arm now passes `--name qwen38-ab-arm-${port}` (one container for the whole A/B run),
  so `server_restart.sh restart` kills the previous arm's engine before starting the next —
  which is also the "one engine at a time" guarantee the protocol requires;
* `judge()` now records `insufficient-arms`/`insufficient-data` metrics as **failures**
  instead of silently printing `effect verdict: PASS` with no comparable data.

Because a failed arm aborts the comparison (correctly — never compare against an arm that
did not run), the first attempt produced no verdict; the rerun uses the same tag.

### 5.2 Arm results on arm B (final config)

All arms run with the frozen arm-B config: TP8 + the full TP8 env block + the arm delta +
`-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]`
(via `ab_l3 --shape tp8 --extra-env … --extra-flags …`), prefix caching off, palindrome
order, per-block fresh server, verdict rule `|median_B − median_A| > max(1.5 %, 2σ)`.

#### repack — Q8_0 two-plane repacked prefill GEMM — **real, but +3.5 % not +34…55 %**

`results/2026-12-14/l3-ab/ab-repack/verdict.json` · 4 blocks `off on on off` · reps 2 ·
cells S2,P1 · kmax 531,828 tokens on the ON arm vs 584,612 OFF (the extra dense copy costs
0.64 GiB/rank and 9 % KV) · witness `two-plane repacked layout + 64x128 dp4a tile` present.

| metric | A off | B on | Δ | need | verdict |
|---|---:|---:|---:|---:|---|
| S2.ttft_ms | 2454.7 ms | 2370.0 ms | **−3.45 %** | 1.50 % | **real**, direction ok |
| S2.prefill_tok_s | 1668.7 | 1728.2 | **+3.57 %** | 1.50 % | **real**, direction ok |
| P1.prefill_tok_s | 1530.8 | 1577.2 | **+3.03 %** | 1.50 % | **real**, direction ok |
| S2.out_tok_s | 44.76 | 44.76 | +0.01 % | 1.50 % | within-noise (expected null, as designed) |

The arm is unambiguously active and directionally correct (σ = 0.2–2.6), and decode is
unchanged as predicted — but the e2e prefill win is **an order of magnitude smaller than the
L1/L2 expectation (+34…55 %)**. The log line says why: `two-plane repacked layout + 64x128
dp4a tile (dense; decode keeps the canonical layout)`. The repacked kernel covers **dense**
Q8_0 prefill GEMMs only, while this model's prefill is dominated by the **MoE expert** GEMMs
(48 layers × 512 experts, top-10, ≈74 % of parameter mass). A ~40 % dense-prefill gain
diluted by an expert-dominated prefill lands at ~3.5 %, which is exactly what we see.
**The +34…55 % lives in the MoE expert prefill GEMM; porting the two-plane layout there is
the remaining prefill lever** — the dense port is real but is not where the mass is.


#### mtp — speculative decode depth 2 — **WITHDRAWN 2026-12-14 22:5x: the arm was never on this config**

> **AMENDMENT (2026-12-14 22:5x, agent `mtp-retry`, CPU-only audit — see `notes/41_mtp_retry.md` §2).**
> **This row is not a measurement of MTP on the shipped config and must not be quoted as one.**
> `bench/ab_l3.py:283-288` overwrote the `mtp2` arm's flags with a bare
> `--tensor-parallel-size 8` **after** `--extra-flags "$CG"` had been applied, so the shipped
> cudagraph block never reached the MTP arm. Verbatim from the two arm boot commands
> (`results/2026-12-14/l3-ab/ab-mtp/cmd.sh`, `plan.json`, and the `[drun] cmd:` line of the
> arm logs): A base = `--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
> -cc.cudagraph_capture_sizes=[1,2,4,8]`; B mtp2 = `--tensor-parallel-size 8 --speculative-config
> {"method":"mtp","num_speculative_tokens":2}`. The resolved configs differ accordingly:
> A = `CompilationMode.NONE` / `FULL_DECODE_ONLY` / capture `[1,2,4,8]` / no PIECEWISE pass;
> B = **`VLLM_COMPILE` (Inductor on) / `FULL_AND_PIECEWISE` / capture `[1,2,3,4,5,6,8,9,12,16,18,24,32,40,48]`**
> / `PIECEWISE 12/12` + `FULL 2/2` + `PIECEWISE 12/12` + `FULL 6/6` + speculator capture.
> So the "MTP Δ" folded in **three** config deltas — compilation mode, cudagraph mode and capture
> grid — and the B config is exactly the cudagraph arm `notes/30` §6 rejected at **55.0 ms /
> 18.2 tok/s**. The numbers below are therefore "shipped arm-B vs arm-A-style config + MTP",
> nothing more.
> **Also withdrawn:** the mechanism sentence in the paragraph below ("the verify batch does not
> ride the captured 1-row FULL graph"). In B, FULL graphs *were* captured (log shows `FULL 2/2`
> and `FULL 6/6` after `Capturing autoregressive speculator...`), there is no `setting
> cudagraph_mode=` warning, and no silent PIECEWISE downgrade exists in our tree: the only
> spec-decode downgrade site (`gfx906-vllm/vllm/config/compilation.py:1684-1702`) requires a
> backend below `AttentionCGSupport.UNIFORM_BATCH`, and every backend this model uses declares
> `UNIFORM_BATCH`. The harness bug is fixed and guarded in `bench/ab_l3.py`
> (`assert_extra_flags_survived`); the clean re-test is `notes/41_mtp_retry.md`.

`results/2026-12-14/l3-ab/ab-mtp/verdict.json` · 4 blocks `base mtp2 mtp2 base` · reps 2 ·
cells S1,S2 · both arms use the fused MTP GGUF, only the arm differs (`--speculative-config
'{"method":"mtp","num_speculative_tokens":2}'` on B) · B booted fine with cudagraph,
KV 441,137 vs 584,612 (the lookahead slots cost 24 % of the pool).

| metric | A base | B mtp2 | Δ | need | verdict |
|---|---:|---:|---:|---:|---|
| S1.out_tok_s | 45.65 | 33.59 | **−26.43 %** | 1.50 % | real, **wrong direction** |
| S2.out_tok_s | 44.78 | 30.29 | **−32.36 %** | 1.50 % | real, **wrong direction** |
| S1.tpot_ms | 21.99 ms | 29.89 ms | **+35.9 %** | 1.50 % | real, **wrong direction** |
| S2.tpot_ms | 22.42 ms | 33.14 ms | **+47.8 %** | 1.50 % | real, **wrong direction** |

~~Effect verdict: **FAIL** (2 failing primary metrics).~~ **WITHDRAWN — see the amendment above.**
The acceptance observation survives (it is server-side and config-independent): the
`SpecDecoding metrics` lines report **mean acceptance length 1.86–2.17** (≈0.9–1.2 of the
2 drafted tokens accepted per step, drafted/accepted throughput ~19/11 and ~28/14 tok/s),
so the draft head itself works. The **mechanism sentence that used to follow here — "the loss
is the verify step cost: the verify batch does not ride the captured 1-row FULL graph" — is
withdrawn as an inference contradicted by B's own log** (`FULL 2/2` and `FULL 6/6` were
captured). The same subsection's "also costs 24 % of the KV pool" is real and
config-independent (lookahead slots: KV 441,137 vs 584,612), and the
`max_num_scheduled_tokens is set to 4096` warning is real.
**RESULT — coherent-base re-test (2026-12-15 04:33–04:50, `mtp-final` :8100, `tp8final` + MTP n2,
tree `995c084e1d`, `_C` `ff25938d2c7d`, FINAL_ENV + FINAL_FLAGS `[1..8]`, KV 466,957; `notes/41`
§5.4–§6):** on the venue-final config MTP depth 2 **wins at c1** — S1 **74.93 tok/s / 13.40 ms vs
56.07 / 17.90 (+33.6 %; +33.9 % vs canonical 17.867)**, S2 **78.23 / 12.83 vs 54.53 / 18.41
(+43.5 %)**, L 1.97/2.16, step 26.4/27.7 ms vs breakeven 35.3/39.8 ms — and **at c2 (+9.7 %:
90.3 vs 82.3 agg, step 44.3 vs 24.3, L 1.99)**, then **loses at c3–c8**: c3 45.5 vs 109.1
(−58.3 %, step 136.8 = 4.98×), c4 55.8 vs 129.2 (−56.8 %), c5 64.4 vs 121.4 (−46.9 %), c6 65.8 vs
137.6 (−52.2 %), c7 65.6 vs 138.4 (−52.6 %), c8 79.5 vs 151.0 (−47.3 %; step 221.3 vs 53.0).
**Cliff = c3 (verify 9 rows = first above the 8-row multivec band)**; c1 verify 3 rows, c2 6 rows
(in band). **p2 acceptance does NOT collapse**: p2 .34–.47 at every concurrency (c5 .44, c6 .42,
c7 .38, c8 .47), p1 .65–.72, L 1.99–2.19. Batch-8 gate **RED on D only** (late 69 > 64; no 1–3
corruption signature; A/B/C/E/G GREEN; lead-waived one-sided range artifact). Verdict: **c1–c2 win
only — gate to ≤2 concurrent requests, not a throughput config**; KV 466,957 (−20.8 %).
**The earlier 02:08–02:12 build#2 numbers (c1 +43.4 % vs 21.433 control; c5–c8 ≈ −55 %; "p2
collapse at batch ≥5") are VOID for c5–c8/p2 and superseded:** build#2 `.so b4fe2226cb37` corrupted
rows 5–8, which is exactly the MTP draft width at c5/c6/c8; the p2 collapse was that bug, not MTP.
The old c1 result stands only against the old 21.433 control; re-based on `tp8final` it is +33.6 %.
Do not re-use this subsection's −26 %/−32 % numbers or its mechanism story.


#### moe_ladder — MoE GEMV geometry ladder + router top-k by rank — **real, +2.00 % decode (screen)**

`results/2026-12-14/l3-ab/ab-moe_ladder/verdict.json` · 2 blocks `off on` · **reps 1**
(S1-only screen — the coordinator's time budget; σ cannot be estimated from 1 sample, so the
verdict rule falls back to the 1.5 % threshold) · cells S1.

| metric | A off | B on | Δ | need | verdict |
|---|---:|---:|---:|---:|---|
| S1.out_tok_s | 44.79 | 45.69 | **+2.00 %** | 1.50 % | real, direction ok |
| S1.tpot_ms | 22.41 ms | 21.97 ms | **−1.96 %** | 1.50 % | real, direction ok |

S2 was not measured (the `--quick` cell list is S1 only), which the wrapper reports as
`insufficient-data` — an artifact of the screen, not a failure. The +2.0 % e2e decode gain is
consistent with the L1/L2 +3–4 % kernel effect (the arm also removes some per-token router
work); it is a genuine but small win, and it is already in the shipped config's default path
(both switches default ON on gfx906; A is the kill-switch arm). Keep.

#### shape (TP8 vs TP2xPP4 vs TP2xPP2) — **NOT RUN, deliberately**

Prepared and dry-run-validated (`results/2026-12-14/l3-ab/ab-tp/plan.json`, compare mode,
S1, 3 arms). Skipped by coordinator decision: the final config is TP8 and there is no path
back to PP shapes — TP2xPP4's decode serialises PP stages (~235 s/token before the pynccl
fix, notes/21) and TP2xPP2 ran at 0.1 tok/s with expert PCIe streaming. Re-running them costs
3 boots and cannot beat the shipped shape; the comparison is recorded as not-run rather than
as a number. TP4 remains blocked on QSA KV-head sharding.

### 5.3 What was tried and rejected (read this before re-running anything)

| lever | measured outcome | verdict |
|---|---|---|
| **pynccl in-engine all-reduce** | fixed ~13 s per call; with `VLLM_DISABLE_PYNCCL` / code default off, segments 0.03–0.09 ms and the engine went from 0.01 tok/s to the numbers in this note | **adopted** as code default (`2bcc79abd6` / ship `85873c9833`) — the single enabling fix |
| **`--max-num-batched-tokens` 128** | S1 TTFT 1.42–2.0 s at batch 128 vs **494 ms** at 4096 (per-chunk overhead, not FLOPs) | **adopted 4096** |
| **`--max-model-len` 2048** | cannot run S2–S4/P1 at all; 262144 boot also yields a 2× larger KV pool (292 k → 585–599 k tokens) | **adopted 262144** |
| **cudagraph arm A: compile + `FULL_AND_PIECEWISE`** | TPOT 55.0 ms / 18.2 tok/s (notes/30) — 2× slower than the compile-free arm | rejected |
| **cudagraph arm B: compile-free `FULL_DECODE_ONLY`, capture `[1,2,4,8]`** | **TPOT 22.0 ms / 45.6 tok/s, 3.5× eager**, capture 11 s, boot 5 min, no Inductor | **ship config** |
| **Q8_0 two-plane repacked prefill (dense)** | **+3.0…3.6 % prefill**, decode unchanged; dense-only path, prefill is expert-dominated (at TP8 the expert GEMMs are only 96 columns wide, so the repack has much less to win than at the L1 shapes where +34–55 % was measured) | keep (small real win); **the big prefill lever is repacking the MoE expert GEMM**, not the dense one |
| **MoE GEMV ladder + router top-k by rank** | **+2.0 % S1 decode** (screen); bitwise-identical ids/weights | keep (already default) |
| **MTP speculative decode depth 2** | **WITHDRAWN as an invalid arm and RE-MEASURED on 2026-12-15 — see `notes/41_mtp_retry.md` §5.4–§6.** The old "−26 %" arm was booted without the shipped cudagraph flags (harness bug), so it compared shipped arm-B against compile+`FULL_AND_PIECEWISE`+MTP. Coherent-base re-test on the venue-final `tp8final` config (`.so ff25938d`, FINAL_ENV + split `[1..8]`, KV 466,957): **c1 +33.6 % (S1) / +43.5 % (S2), c2 +9.7 %, c3–c8 −47…−58 %** (cliff at c3 = 9-row verify; c8 step 221 ms vs 53 ms; no p2 collapse — p2 .34–.47 everywhere); batch-8 gate RED on D only (late-divergence range artifact; lead-waived) | **c1–c2 win only — not a throughput config** (gate to ≤2 concurrent requests; c3 = 9-row verify is the measured cliff). Supersedes the old rejection; the 02:02 build#2 c5–c8/"p2 collapse" numbers are void (rows-5–8 corruption) |
| **TP2xPP4 / TP2xPP2 deployment shapes** | PP decode serialises stages (~235 s/token pre-pynccl-fix); TP2xPP2 0.1 tok/s | rejected; TP8 is the ship shape |
| **Host-side levers** (mlock/pin, host page-cache pressure, `HSA_TOOLS_LIB`, checkpoint unmap, PLE placement) | mlock A/B negative; `UNMAP_CHECKPOINT=1`, `HSA_TOOLS_LIB=0`, PLE-on-host are part of the shipped env; the stall era levers are documented in notes/21/26/28 | adopted where measured to help |
| **Admission policy: serialized prefills** | one prefill at a time; cold-prefill concurrency cells run at ~1/4 of the decode engine (A.4) | **open** — scheduler change, not hardware |
| **Batch-8 decode cliff** | step 22/29/34/**128 ms** at 1/2/4/8 streams, depth-independent, no host-load spike (A.3) | **open — the largest remaining throughput lever** |

### 5.4 Final scorecard vs the llama.cpp yardstick (arm B, shipped config)

| dimension | vLLM arm B | llama.cpp (Q4_K_XL) | ratio |
|---|---:|---:|---:|
| prefill pp512 | 1037 t/s | 857 t/s | **1.21×** |
| prefill pp4096 | 1668 t/s | 2190 t/s | 0.76× |
| prefill pp131072 | 1519–1524 t/s | 1728 t/s | 0.88× |
| decode, depth 0 | **45.63 tok/s** | 46.2 tok/s | **0.99×** |
| decode, depth 32k | 44.07 tok/s | 41.5 tok/s | **1.06×** |
| decode, depth 128k | **41.94 tok/s** | 35.3 tok/s | **1.19×** |
| aggregate, 2 streams | 67.0 tok/s | — | 1.45× |
| aggregate, 4 streams | **100.0 tok/s** | — | **2.16×** |
| aggregate, 8 streams | 61.1 tok/s | — | 1.32× |

The vLLM run is on **Q8_0** (~1.5× the bytes/token of llama.cpp's UD-Q4_K_XL on the same
box), so decode parity is on harder terms: at equal quant it would be ahead. Prefill loses
at 4 k (0.76×) and is 21 % ahead at 512; the 4-stream aggregate (2.16×) is the number that
says this engine can serve.


---

## 6. What this says about the roofline

> **Arm-B update.** The cudagraph arm moved single-stream TPOT from 77.6–82 ms to
> **22.0–23.9 ms** (3.5×) with no change to prefill (1037–1668 t/s), exactly as the
> fixed-per-token-cost diagnosis predicted. Single-stream decode is now **0.99× the
> llama.cpp yardstick at 512 and 1.19× at 128 k**; the remaining king-sized gap is no longer
> single-stream per-token cost, it is the **batch-scaling cliff** (22/29/34/128 ms at
> 1/2/4/8 streams, A.3): at 8 streams the aggregate is 61 t/s instead of the ~267 t/s a
> 30 ms step would give. That is a graph/kernel-coverage problem at batch 8, not the roofline
> below.

### 6.1 Decode: depth-flat at ~82 ms/token, far above every bandwidth floor (eager)

* Measured single-stream TPOT: **77.6 → 82.0 ms** from 512 to 131 072 context (+5.4 %).
  A long-context indexer that did not scale would have shown tens of ms of growth per 2×
  depth; there is effectively none. **The QSA indexer is not the bottleneck.**
* Weight floor: the GGUF shape is 48 layers, 512 experts, top-10, expert FFN 640, hidden
  2560. A token activates ~10/512 of the expert parameters plus the dense path — on the order
  of 0.6–1.1 ms/rank at the measured 769 GB/s read roof (the project's working number is
  **~0.6 ms/rank/token**; the dense-inclusive arithmetic gives ~1 ms). Measured **82 ms is
  ~75–140× above that floor.**
* The older measured HBM decode roof on this box, **353 tok/s at TP4 (2.83 ms/token,
  1889 MiB/rank/token)**, is still ~29–35× faster than the measured 12.3–12.9 tok/s. At TP8
  the per-rank slice halves again, so the shape comparison is even less favourable:
  **this is not a bandwidth ceiling, it is a fixed per-token overhead.**
* Budget check on that overhead: 96 TP all-reduces per token (2 per layer × 48). The pynccl
  fix brought a segment to **0.03–0.09 ms** (from a fixed ~13 s), so all-reduce as measured
  accounts for only ~3–9 ms of the 82 ms. The rest is per-launch/per-step serialization in
  eager mode — precisely what the cudagraph arm targets. **If 82 ms is mostly launch
  overhead, a cudagraph should move decode by a large factor, not a few percent.**

### 6.2 Prefill: at the llama.cpp yardstick, not at a FLOPS wall

* 1039 / 1669 / 1603 / 1531 t/s at 512 / 4 k / 32 k / 128 k is **0.76–1.21× the llama.cpp
  fork on the same box** (and 1.21× at 512, 0.89× at 128 k). vLLM's chunked prefill with
  `max_num_batched_tokens=4096` is already at the practical prefill ceiling of this rig.
* Sanity arithmetic from the GGUF shape: ~6.4 B active parameters/token (dense + 10 of 512
  experts) → ~12.8 GFLOP/token; at 1669 t/s that is ~21 TFLOP/s, i.e. **~10 % of the
  8 × 26.4 = 211 TFLOPS fp16 roof** (or ~5 % of the 8 × 51.8 int8 dot4 roof). The prefill
  path is therefore not obviously compute-bound either — it is at the same place llama.cpp
  is, and ~10× above the Q8_0 dp4a floor is a plausible place for this kernel family.
  The point for the matrix is: **prefill has no large, obvious headroom left at this shape;
  decode does.**

### 6.3 Caveat on the yardstick: different quant

The llama.cpp numbers (pp512 857, pp4096 2190, pp131072 1728 t/s; tg128 46.2 / 41.5 / 35.3
tok/s) were measured on **UD-Q4_K_XL (103.7 GiB)**, not on the Q8_0 file vLLM is serving
(~162 GiB of weights across the 8 ranks). Prefill is roughly comparable (both are
compute/dp4a-bound); **decode is not**: Q8_0 reads ~1.5× the bytes per token, so an
equal-weights comparison would make vLLM's decode gap look larger, not smaller. Every
llama.cpp ratio in this note inherits that caveat.

---

## 7. Provenance issues found (fixed in the harness 2026-12-14 09:45)

1. **`bench/common.py` recorded the wrong engine tree — FIXED.** `VLLM_DIR` now points at
   the serving fork `./gfx906-vllm` (falling back to `./vllm` only if the fork is absent),
   so `metrics.json.git_commit` and `l3_report` carry the SHA that actually served the
   request. The runs in this note were captured before the fix and still show
   `git=fbf80a62a7…` (vendored `./vllm`); the authoritative per-boot SHA is in
   `logs/ab/server-*.log.meta.txt` and is what §1 uses. Future runs are correct.
2. **`metrics.json` showed `tp=2/pp=4` from the client profile — FIXED.** In attached mode
   `l3_e2e.py` now parses the serving shape from the server's own launch line (the
   `flags_delta` in `logs/ab/server-*.log.meta.txt`, or the `vllm serve` line in the log)
   and records `tp`/`pp` plus a `shape_source` field; if the shape cannot be discovered it
   records `None` instead of the client default. Verified against this run:
   `fetch_attached_shape(...) -> (8, 1, '…/server-base-8100.log.meta.txt')`. The S1–S4
   `metrics.json` files in this note predate the fix and still show 2/4; the real shape is
   TP8/PP1 (server argv), not 2/4.
3. **`bench/server_restart.sh` wait race — FIXED.** `wait_ready` treated `docker inspect`
   failing (container not yet created by `docker run`) as "exited" and returned rc=3 while
   the boot proceeded. It now only fails on an explicit `State.Running == false`; a missing
   container keeps polling until `--ready-timeout`. This was hit twice during this matrix.
4. **Warmup telemetry is not saved.** M4/M8 have no `requests.jsonl` (only measured reps are
   written), so their warmup timings exist only in `stdout.log` and the server log. For
   cells that crash after a good warmup, the warmup is the only quantitative evidence.
   Fix: persist warmup samples under `warmup_samples` even when no measured rep completes.

---

## 8. State after the shipped run / what is left

Done: GEMV fix (landed `85873c9833`, GPU + CPU verified, §4/§A.5); arm-B baseline
(S1–S4, M2, M4, M8, P1, §A); batch-scaling probe and host-load evidence (§A.3); harness
provenance fixes (§7); A/B arms (§5).

Open items, in value order:
1. **Batch-8 decode cliff** (§A.3): why does the step go 34 → 128 ms between 4 and 8
   streams, depth-independently, with no host-load spike? Next probe: run 5/6/7 streams and
   capture sizes `[1,2,4]` vs `[1,2,4,8]`, with `rocm-smi` and per-thread CPU sampling during
   steady decode. A 30 ms step at batch 8 = ~267 t/s aggregate; this is the largest remaining
   throughput lever.
2. **Serialized prefill admission** (§A.4): one prefill at a time caps cold-prefill
   concurrency cells at ~1/4 of the decode engine. A scheduler admission/interleaving change
   would help burst load; it does not affect single-stream TTFT.
3. Re-run the matrix after any change to (1) or (2); everything is scripted in Appendix B.
4. The eager M4/M8 cells in §3/§4 stay as fix-verification evidence only; never quote them as
   the matrix.

---

## Appendix A — raw artifacts

| run id | cells | result |
|---|---|---|
| `results/2026-12-14/l3/20261214T002006Z-base-smoke` | smoke | measurable, TTFT 1997.6 ms (cold), 10.08 tok/s |
| `results/2026-12-14/l3/20261214T002020Z-base-s12` | S1, S2 | both ok, 3 reps |
| `results/2026-12-14/l3/20261214T002337Z-base-m2` | M2 | ok, 3 reps |
| `results/2026-12-14/l3/20261214T003955Z-base-s34` | S3, S4 | both ok, 3 reps |
| `results/2026-12-14/l3/20261214T005317Z-base-m4` | M4 | PENDING (engine crash); warmup 4/4 @363.7 s |
| `results/2026-12-14/l3/20261214T010533Z-base-p1m8` | P1, M8 | P1 ok (3 reps); M8 PENDING (engine crash); warmup 8/8 @187.7 s |

Server provenance: `logs/ab/server-base-8100.log.meta.txt` (argv, env, image id, SHA,
KV policy), `.kv.txt` (KV + concurrency + all-reduce witness), crash logs
`logs/ab/server-base-8100-m4crash.log`, `logs/ab/server-base-8100-m8crash.log`.
L3 client logs: `logs/l3/base-*.log`.

---

## Appendix B — how to reproduce the whole matrix (next rig / next person)

Everything runs from the workspace root (`$ROOT`), one engine at a time, with the 8 GPUs
otherwise idle. The harness is self-describing: every cell writes `cmd.txt`, `env.json`,
`metrics.json`, `requests.jsonl`, `matrix_status.json`; the server boot writes
`logs/ab/server-<label>-<port>.log.{meta.txt,kv.txt}`.

### B.0 Board discipline (learned the hard way)

```bash
docker ps                              # exactly zero vLLM containers before a boot
rocm-smi --showuse --showmemuse        # all 8 at 0 % use / 0 % VRAM
export MATRIX_GPU_WINDOW=1             # every GPU entry point refuses without it
# before any reboot: docker rm -f <old-container>   (never two 188 GB loads)
```

### B.1 CPU-only readiness (no GPU touched)

```bash
python3 bench/l3_e2e.py --self-test                  # must end: self-test PASS (16/16)
python3 -c "import json; [json.load(open(f'bench/prompts/generated/{n}.json')) \
  for n in ('short_512','code_4096','long_32768','long_131072')]"  # prompts + token counts
bash -n bench/server_restart.sh && python3 -m py_compile bench/l3_e2e.py bench/common.py
```

### B.2 The only two server configs

Shared env block (TP8-specific; quote it whole, it is `;`-separated):

```bash
export MATRIX_ENV='VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400'
export FROZEN_FLAGS='--max-model-len 262144 --gmu 0.90 --max-num-seqs 8 --max-num-batched-tokens 4096'
```

> **Canonical env from 2026-12-14 23:00 (§P, post-cliff-fix + recommended):** drop
> `VLLM_DISABLE_PYNCCL=1` — PyNccl off is a **code default** since `2bcc79abd6`, no env
> needed — and append `VLLM_GFX906_Q8_MULTIVEC=1` (env-only, validated in §P.7). The exact
> measured canonical env is:
> `VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1`.
> (The `MATRIX_ENV` above is the historical pre-fix block and is kept for reproducing §A.)

**(a) Eager control** — this note's baseline and the GEMV-fix verification:

```bash
bash bench/server_restart.sh restart --label base --port 8100 --gpus all \
  --log logs/ab/server-base-8100.log --env "$MATRIX_ENV" \
  --flags '--tensor-parallel-size 8' $FROZEN_FLAGS --eager --ready-timeout 1200
cat logs/ab/server-base-8100.log.kv.txt   # GPU KV cache size + all-reduce backends
```

**(b) Final cudagraph config** — re-baseline and the four arms (drop `--eager`, add the
winning arm-B flags; take the exact string from `tp8-trace`'s arm-B `.meta.txt`, candidates
were `-cc.mode=none -cc.cudagraph_mode=FULL_AND_PIECEWISE` vs
`-cc.cudagraph_mode=FULL_DECODE_ONLY`, with `-cc.cudagraph_capture_sizes=[1,2,4,8]`):

```bash
bash bench/server_restart.sh restart --label final --port 8100 --gpus all \
  --log logs/ab/server-final-8100.log --env "$MATRIX_ENV" \
  --flags '--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]' \
  $FROZEN_FLAGS --ready-timeout 1200
```

Sanity (post-fix values, §P): `GPU KV cache size` **584,612–586,829 tokens**
(2.23–2.24× @262,144); `Capturing CUDA graphs (FULL): 2/2` then `4/4`, sizes `[1,2,4,8]`;
`Model loading took 20.3 GiB` (~79–159 s/rank, page-cache dependent); the worker log must
say `Using [] all-reduce backends … group 'tp:0'` (pynccl off, code default) and contain no
`Estimated … offload` line (zero offload). If any of those is missing, stop — the run is not
comparable.

> To serve an unmerged worktree instead of `$ROOT/gfx906-vllm`, prefix the boot with
> `VLLM_GGUF_TREE=$ROOT/scratch/<worktree>`; `server_restart.sh` puts it on `PYTHONPATH`
> and records its SHA in `.meta.txt` (this is how `scratch/wt-hcfix` was cross-checked).

### B.3 The matrix

One command (smoke gate → S1–S4 → M2/M4/M8/P1 → report):

```bash
MATRIX_GPU_WINDOW=1 bash bench/run_matrix.sh \
  --base-url http://127.0.0.1:8100 --server-log logs/ab/server-base-8100.log \
  --max-model-len 262144 --tag base
```

Or split it exactly as this note did (S1/S2 first so early numbers can be reported, then the
rest):

```bash
python3 bench/runner.py l3 --base-url http://127.0.0.1:8100 --no-server-start \
  --cell S1,S2 --arm base --reps 3 --warmup 1 --model-name qwen38-flash-next \
  --max-model-len 262144 --max-model-len-guard auto \
  --server-log logs/ab/server-base-8100.log --cell-timeout-s auto --tag base-s12

python3 bench/runner.py l3 --base-url http://127.0.0.1:8100 --no-server-start \
  --cell S3,S4 --arm base --reps 3 --warmup 1 --model-name qwen38-flash-next \
  --max-model-len 262144 --max-model-len-guard auto \
  --server-log logs/ab/server-base-8100.log --cell-timeout-s auto --tag base-s34

python3 bench/runner.py l3 --base-url http://127.0.0.1:8100 --no-server-start \
  --cell M2,M4,M8,P1 --arm base --reps 3 --warmup 1 --model-name qwen38-flash-next \
  --max-model-len 262144 --max-model-len-guard auto \
  --server-log logs/ab/server-base-8100.log --cell-timeout-s auto --tag base-conc
```

Cell definitions are frozen in `bench/l3_e2e.py` (`MATRIX`): S1 512/256, S2 4096/256,
S3 32768/256, S4 131072/256, M2/M4 131072/256 at 2/4 streams, M8 32768/128 at 8 streams,
P1 131072/1. Do not shrink a cell to make it fit; the guard records SKIPPED with the exact
reason instead.

### B.4 The four A/B arms (on the final config)

```bash
export CG='-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.cudagraph_capture_sizes=[1,2,4,8]'
MATRIX_GPU_WINDOW=1 python3 bench/ab_l3.py repack    --reps 2 --shape tp8 --extra-env "$MATRIX_ENV" --extra-flags "$CG"
MATRIX_GPU_WINDOW=1 python3 bench/ab_l3.py moe_ladder --reps 3 --shape tp8 --extra-env "$MATRIX_ENV" --extra-flags "$CG"
MATRIX_GPU_WINDOW=1 python3 bench/ab_l3.py mtp       --reps 2 --shape tp8 --extra-env "$MATRIX_ENV" --extra-flags "$CG"
MATRIX_GPU_WINDOW=1 python3 bench/ab_l3.py tp        --quick --extra-env "$MATRIX_ENV" --extra-flags "$CG"

# argparse gotcha: a single dash-leading value must be given as --extra-flags='-cc...=...';
# a value containing spaces (the $CG block) is accepted either way.
```

Always `--dry-run` first; each arm does its own `server_restart.sh` per block, waits for
`/v1/models`, records the KV line, measures with `runner.py l3`, applies the
`max(1.5 %, 2σ)` rule and writes `results/<date>/l3-ab/<tag>/verdict.json`. If the final
config is cudagraph, add its flags to every arm with `--extra-flags '<winning cg flags>'`
so only the arm delta varies.

### B.5 Read back / verify

```bash
python3 bench/l3_report.py --run 'results/<date>/l3/*base-*'     # tables + SKIPPED reasons
python3 bench/l3_report.py --run 'results/<date>/l3/*' --json    # machine-readable
cat results/<date>/l3-ab/<tag>/verdict.json                      # per-arm samples + pct
```

### B.6 Pitfalls that cost time here

* **`--max-num-batched-tokens` matters a lot**: 128 chunked the prefill and gave 1.42-2.0 s
  TTFT at 512 tokens; 4096 gives 492 ms on the same weights. Record it.
* **Prefix caching must be off** (`--no-enable-prefix-caching`): warmup + reps reuse one
  prompt, so a warm cache turns TTFT into a cache-hit number.
* **Discard the warmup**: the first request is 4x slower (cold alloc/kernel) than the
  steady state; the harness's `--warmup 1` exists for that.
* **The client container must not create a HIP context on GPU0**: the harness sets
  `DSH_SKIP_TORCH_INFO=1` for that; don't override it.
* **GPU M=3 numerics before cells** when touching the HC GEMV: `scratch/hc_m3_check.py`.
* **Provenance**: `metrics.json.git_commit` used to record the vendored `./vllm` tree; it is
  fixed (§7), but when reading older runs take the SHA from `logs/ab/server-*.log.meta.txt`.
* **One engine at a time, `docker rm -f` before every boot**, and check `rocm-smi` back to
  0 % before the next boot.

---

## Annex B update — 2026-12-15 00:53 (quartermaster): canonical shipped env gained TWO flags

The shipped TP8 recipe now carries **both** of the below in `MATRIX_ENV` / `env_delta` (in addition to the
existing block `VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400`):

- `VLLM_GFX906_Q8_MULTIVEC=1` — adopted from reval2 arm 3 (c8 60.0 → 57.1 ms on the old `.so`; c1 bit-identical; numerics pass).
- `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` — adopted from kernel-fusion's grouped GDN in-proj kernel (the first e2e win of the 00:00 phase).

**New reference row** (`results/scoreboard.csv` row 5, label `kfusion-gdn`, boot 00:51:00, build `a154805d8d`,
`_C.abi3.so` sha256 `b4fe2226cb37…`, `env_sha=83b30def`, KV 584,612, capture `[1,2,4,8]`, AR `[]`):
**step_c1 21.433 ms · step_c8 55.580 ms · agg_c8 143.94 t/s · prefill_4096 1666.5 t/s · TTFT@512 492.6 ms**.
(Previous reference `probe-mv`, row 2: 21.972 / 56.866 / 140.68 / 1663.4 / 497.1 on the old `.so` `7d9d98fe…`.)
Rows measured before 00:27 used `_C.abi3.so` `7d9d98fe…`; rows from 00:51 use `b4fe2226…` (record `binary_c`/`bin_stale`).

**Runner default follows this annex (2026-12-15 01:00, `quick-probe`):** `bench/quick_probe.py` boot mode now defaults to this
two-flag canonical env (label `probe-gdn`; `--no-gdn` / `--no-multivec` reproduce the older baselines) and `--check` is pinned to
the `kfusion-gdn` windows (c1 21.433 ms ±10 %, c8 **band 54.5–56.5 ms**, agg 141.6–146.8 t/s, prefill_4096 1666.5 ±10 %,
TTFT@512 492.6 ±10 %). Command: `MATRIX_GPU_WINDOW=1 python3 bench/quick_probe.py` (one boot) then
`--attach --port 8100` (~16 s). Full protocol/cost table: `notes/38_cheap_validation.md`.

### Annex B update — 01:43 (quartermaster): E lever adopted — canonical config is now FOUR levers

Lead adopted sched arm E's split decode grid (code-free, zero-risk):
`-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,8]` **replaces** the legacy
`-cc.cudagraph_capture_sizes=[1,2,4,8]` (never both — mixing raises `ValueError`).

E vs A (`m36`): **churn decode b3 33.9→30.6 ms (−9.7 %), b5 54.5→43.1 (−20 %), b6 54.8→45.1 (−17 %),
b7 55.3→53.7 (−2.5 %, still padded on the b8 graph), b8 55.6→55.7 (unchanged)**;
chunk_step identical by design (2578.0/2579.7 vs 2587/2583 ms), S3 TTFT 20,524 vs 20,453 ms,
long-burst wall 171.51 s identical, mixed-2 corrected (6×320+2 longs) short contended ITL p50
45.7 vs 54.9 ms, pure decode aggregate 174.9 vs 145.8 t/s (+20 %), chat/long-burst unchanged.
Provenance: FULL 2/2 + 7/7 graphs, KV 585,499 (−0.30 % vs A, explained by the extra graphs).

**Canonical config (venue for the final matrix):** old block + `VLLM_GFX906_Q8_MULTIVEC=1` +
`VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` + the E split grid (plus any of hc-opt/gdn-outproj/qsa-indexer
that win afterwards). Open: whether `7` joins the grid (`[1..8]`) — sched checking capture cost.

---

## Q. FINAL TP8 matrix — venue canonical config (label `tp8final`)

Measured 2026-12-15 03:26:28 CST → 04:12:17 (last attach; board-free after teardown 04:12:45; planned slot end 2026-12-15 04:15:28 CST) on one boot (label `tp8final`, port 8100), all 8 GPUs exclusive. Sources: `logs/tp8final/metrics.json`, `tables.txt`, `logs/ab/server-tp8final-8100.log*`, `results/2026-12-1(4, 5)/l3/*-tp8final-*`, `results/mixed/tp8final-churn/*/results.json`, `results/scoreboard.csv`.

> **Round-8 FINAL (2026-12-15 14:1x; lead ruling after the QSA-HIP pair): the canonical config is
> 25 vars = 22-var `tp8k7hc` env + `VLLM_GFX906_MOE_W1_LOOP=192` (w1 128+64 two-phase split) +
> `VLLM_QWEN4EXP_HC_MIX_FAST=1` (HC decode kernels) + `VLLM_GFX906_QSA_PREFILL_HIP=1` (QSA HIP
> prefill, H2 PASS), and runs binary epoch **`b6`** — `.so ba42c70efdfc…` (131,919,304 B, 13:45:44;
> `_rocm_C 32862d76…` 41,578,432 B, 13:43:36; `vllm-0.1.dev12714+gc2d3f60a7.rocm714`), anchor
> `c2d3f60a7e` (b6 = b5 + int64 QSA fix `130a16aefd`), **tree at the canonical boot `92875c16ce`**
> (docs-only on b6; `bin_stale=0`/`csrc_dirty=0`/`dirty=0`), env_sha **`b5a6ec11`**, boot HEAD
> `92875c16ce`, KV **537,151** (2.05×); the canonical scoreboard row is **`tp8k8qhipf`** (round-8
> addendum at the end of §Q; b6 QSA-HIP treatment). QSA-off base rows are kept: `tp8k8qhipfo` (b6
> 24-var control: 17.922 / 45.009 / 2376.481), **`tp8k8fast2`** (b5 24-var: 17.924 / 44.717 /
> 2372.242), `tp8k8df` (b5 23-var control: c8 50.609 / 2373.181), `tp8k8fast` (first HC boot:
> c8 45.484, P1 rep0 outlier), `tp8k8w1fo`/`tp8k8w1f` (b4 w1 pair: prefill 2260.75→2375.754, S2
> 1811.8→1728.5), `tp8k8dall` (27-var C/A/B decode, **withheld**), dead boots `tp8k8hc6`/`tp8k8cmvf`
> (no rows); prior rows `tp8k7hc`, `tp8k6f`, `tp8gdn`, `tp8moe`, `tp8hc`, `tp8repack`, `tp8final`,
> `iso-revert` are kept. **`tp8k8mtp`** (MTP) is a profile meta row only — no scoreboard row,
> canonical unchanged. The `tp8final` rows and tables in this section remain the pre-repack
> reference; **`tp8k8qhipf` is canonical**.

### Q. Canonical config (verbatim)

```bash
export FINAL_ENV='VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1;VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1;VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1;VLLM_GFX906_QSA_PREFILL_NARROW=1;VLLM_GFX906_FLA_CHUNK_H_TILE=16x4;VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8;VLLM_GFX906_Q8_REPACK_MMQ=1;VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1;VLLM_GFX906_MOE_TWO_PHASE=1;VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32;VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4;VLLM_GFX906_MOE_W2_LOOP=16;VLLM_GFX906_QSA_PREFILL_FULLTAIL=1;VLLM_QWEN4EXP_HC_MIX_OUT=1;VLLM_GFX906_MOE_W1_LOOP=192;VLLM_QWEN4EXP_HC_MIX_FAST=1;VLLM_GFX906_QSA_PREFILL_HIP=1'
export FINAL_FLAGS='--tensor-parallel-size 8 -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY -cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]'
```

**`tp8k8qhipf` = this ENV/FLAGS + `.so ba42c70efdfc…` (round-8 FINAL canonical, epoch `b6`; 25-var = 24-var + `VLLM_GFX906_QSA_PREFILL_HIP=1`).** `tp8k8qhipfo` = the same env minus `VLLM_GFX906_QSA_PREFILL_HIP` (24-var) on b6; `tp8k8fast2` = 24-var on b5 `.so b87f2ebb…`; `tp8k8df` = 23-var (no `HC_MIX_FAST`) on b5; `tp8k8fast` = 24-var first HC boot on b5; `tp8k8w1fo`/`tp8k8w1f` = 22/23-var on b4 `.so ca83e707…`; `tp8k8dall` = 27-var decode diagnostic on b5; `tp8k7hc` = 22-var on b3; `tp8k6f`/`tp8k6fo` on b2; `tp8gdn`/`tp8moe`/`tp8hc`/`tp8repack`/`tp8final` as before; `iso-revert` = two-flag control.

| field | value |
|---|---|
| model / shape | Qwen3.8-Flash-Next Q8_0 GGUF, TP8 × PP1, 20.31 GiB/rank, zero expert offload, PLE on host |
| **tree HEAD at boot** | `551bce3909b09b6ead0963af8285d42f5805d225` (short `551bce3909`, docs-only) — docs: 99 report re-based to coherent fixed binary — before=iso-revert 21.48/56.65/141.2, all build#2 c8 rows marked void, c1/prefill valid; §17 rewritten (17.1-17.6 incl. batch-8 gate), §18 c8 timing-only, §19.3 defect history/fix, §20/§21.6/§22 updated; final matrix booted on .so ff25938d; numeric placeholders remain |
| HEAD movement during the run (docs-only) | `06e489a47b` (03:27:47) → `0ce991b29c` (03:29:09) → `5e1af75f42` (03:38:23) → `98ab805454` (04:13:50) → `9af9aa1094` (04:15:16) → `e886c52b5d` (04:16:01) → `76ad79490c` (04:16:12); final HEAD at analysis `76ad79490c0674eee290ea870f74088ecf630a90` (short `76ad79490c`) — docs: gfx906-notes 42 §11.6 — final-matrix validation of the HC prefill M-gate |
| engine sources | last commit touching `csrc/ vllm/ tests/` = `95bee55420` — gfx906: fix batch-8 corruption — revert grouped-op matrix-major split, keep grouped GDN in-proj at M=1 only; build commit (last `csrc` commit, the `.so` anchor) = `d8c175c0f0` — gfx906: revert KERNEL-FUSION csrc grouped-multivec arm (+row>=128 guard); `git diff d8c175c0f0..HEAD -- csrc vllm tests` = **empty** (no engine change after the build; every commit above is docs-only) |
| HEAD when provenance printed (03:30:25) | `0ce991b29cbe84e57c23c68542968072b529720b` — two docs commits (`06e489a47b` 03:27:47, `0ce991b29c` 03:29:09) landed between boot start and the provenance print; the boot's `.meta` and the scoreboard `sha` are the boot HEAD above |
| `_C.abi3.so` | sha256 `ff25938d2c7d2b38cda3b9ba64badc939e255dfc6852c118834fcead624e0e50` (mtime 2026-12-15 03:11, 131145368 B) |
| `_rocm_C.abi3.so` | sha256 `6997287e09254105dc8b3817e89db5ea1604e13a7c509b82c3da1d5d546991ac` (mtime 2026-12-15 03:08, 40685960 B) |
| binary staleness | `csrc_dirty_since_build = 0` (csrc files newer than `.so`), `bin_stale = 0`; tree dirty at boot `[]`; at end: csrc newer than `.so` = 0, tree dirty = `[]`; `git diff d8c175c0f0..HEAD -- csrc vllm tests` empty |
| image | `gfx906-py:v2` `sha256:a5c7b6498b2f8abfaf3979780f9a54c96ea74b0c5e1b9e31858bf307863df81f` |
| boot witnesses | `Model loading took 20.31 GiB memory and 158.709891 s` (slowest of 8 ranks; fastest 76.984517 s); **no** `Estimated … offload` line; `GPU KV cache size: 589491 tokens` (2.25× @262144); capture `FULL 2/2 then 8/8`; `Using []` all-reduce tp:0 + ep:0 |
| boot / probe time | boot 237 s (boot_start_epoch→ready); quick_probe probe `14.19` s |
| env witness | `VLLM_DISABLE_PYNCCL=1 ; VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400 ; VLLM_GFX906_FLA_CHUNK_H_TILE=16x4 ; VLLM_GFX906_MOE_PAD_INTER=1 ; VLLM_GFX906_Q8_MULTIVEC=1 ; VLLM_GFX906_QSA_FUSED_PREPARE=0 ; VLLM_GFX906_QSA_KV_REPLICATE=1 ; VLLM_GFX906_QSA_PREFILL_NARROW=1 ; VLLM_GFX906_UNMAP_CHECKPOINT=1 ; VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1 ; VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1 ; VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1 ; VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8` |

### Q. Venue scoreboard row (`results/scoreboard.csv`, label `tp8final`)

| c1 step ms | c8 step ms | agg t/s | prefill_4096 t/s | TTFT@512 ms | KV | capture | `sha` | `env_sha` | `binary_c` | `bin_stale` |
|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| **17.867** | **52.195** | **153.271** | 2004.677 | 462.017 | 589491 | `[1,2,3,4,5,6,7,8]` | `551bce3909b09b6ead0963af8285d42f5805d225` | `a9cee315` | `ff25938d2c7d` | 0 |
| **17.956** | **52.382** | **152.724** | **2090.69** | 447.912 | 539812 | `[1,2,3,4,5,6,7,8]` | `84dc14db8076e344d437b1818ba0ca53995b81d4` | `fc6b76ea` | `ff25938d2c7d` | 0 |
| **17.890** | **52.476** | **152.451** | **2118.711** | 445.603 | 536707 | `[1,2,3,4,5,6,7,8]` | `8ff89705578cb3014389d2f9ceefb001e616e72f` | `a9c70667` | `ff25938d2c7d` | 0 |
| **17.915** | **51.633** | **154.94** | **2137.908** | 438.727 | 536707 | `[1,2,3,4,5,6,7,8]` | `e621d34947e47a838d9a112a8178484a351404be` | `bf1e8d4a` | `66b8fb133cef` | 0 |
| **17.957** | **51.532** | **155.243** | **2160.066** | 438.257 | 539812 | `[1,2,3,4,5,6,7,8]` | `07f9ce3d1c30cdf43f86e87c2870bf6747031a24` | `17f12669` | `66b8fb133cef` | 0 |
| **17.971** | **51.580** | **155.099** | **2158.765** | 438.809 | 536707 | `[1,2,3,4,5,6,7,8]` | `428a312ace5efa793b4615a43dd6efda7e90a24d` | `17f12669` | `45e121a97a8c` | 0 |
| **17.942** | **51.670** | **154.829** | **2260.634** | 433.310 | 536707 | `[1,2,3,4,5,6,7,8]` | `428a312ace5efa793b4615a43dd6efda7e90a24d` | `56563a5d` | `45e121a97a8c` | 0 |
| **17.908** | **51.662** | **154.853** | **2257.435** | 432.845 | 536707 | `[1,2,3,4,5,6,7,8]` | `5e73433462c75ccc9d30d75b9dc38e30a09a1321` | `56563a5d` | `bf98202199a5` | 0 |
| **17.927** | **50.247** | **159.213** | **2226.686** | 435.180 | 537151 | `[1,2,3,4,5,6,7,8]` | `5e73433462c75ccc9d30d75b9dc38e30a09a1321` | `e414c066` | `bf98202199a5` | 0 |
| **17.892** | **49.889** | **160.356** | **2260.342** | 432.708 | 537151 | `[1,2,3,4,5,6,7,8]` | `b34dc56dd8098e0d1ca0f756f00fe592c0e0d7f1` | `836f9f04` | `bf98202199a5` | 0 |
| **17.947** | **49.693** | **160.988** | **2260.750** | 434.260 | 537151 | `[1,2,3,4,5,6,7,8]` | `8dad02f63ca74392050f9bf762862b03c41342ff` | `836f9f04` | `ca83e707ed76` | 0 |
| **17.980** | **50.041** | **159.869** | **2375.754** | 433.371 | 537151 | `[1,2,3,4,5,6,7,8]` | `3771e5c6ab32fec3b5c00952906d39fc96647087` | `5d997c40` | `ca83e707ed76` | 0 |
| **17.903** | **50.609** | **158.075** | **2373.181** | 432.071 | 537151 | `[1,2,3,4,5,6,7,8]` | `8f933557584664a3e436e0df59175719e0b7450f` | `5d997c40` | `b87f2ebbde25` | 0 |
| **17.907** | **45.719** | **174.982** | **2375.756** | 430.826 | 536707 | `[1,2,3,4,5,6,7,8]` | `8f933557584664a3e436e0df59175719e0b7450f` | `69882524` | `b87f2ebbde25` | 0 |
| **17.896** | **45.484** | **175.886** | **2372.290** | 432.882 | 537151 | `[1,2,3,4,5,6,7,8]` | `36d62dc12cb39e5b5cec7329945e8aa9db02d78d` | `5d544910` | `b87f2ebbde25` | 0 |
| **17.924** | **44.717** | **178.903** | **2372.242** | 431.777 | 537151 | `[1,2,3,4,5,6,7,8]` | `27442c24ce6633695b06fe6daa4701eaf6139f0f` | `5d544910` | `b87f2ebbde25` | 0 |
| **17.922** | **45.009** | **177.742** | **2376.481** | 429.710 | 537151 | `[1,2,3,4,5,6,7,8]` | `ec447350febf434110a07dab57d4f318ac43c484` | `5d544910` | `ba42c70efdfc` | 0 |
| **17.947** | **44.911** | **178.130** | **2436.795** | 430.465 | 537151 | `[1,2,3,4,5,6,7,8]` | `92875c16ce39447b628b395414dad9d98d92fe90` | `b5a6ec11` | `ba42c70efdfc` | 0 |

Row `utc=2026-12-14T20:12:17+00:00`, mode `attach`, `ok=1`, `boot_s=`, `bin_stale=0`, `csrc_dirty_since_build=0`, `note=final TP8 matrix venue config (two-flag base + adopted wins; split [1..8] grid; 95bee55420 M=1-only grouped GDN)`.
Row `tp8repack` (round-3 canonical): `utc=2026-12-15T05:09:45+08:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=14.03`, `note=round-3 repack boot: FINAL_ENV + VLLM_GFX906_Q8_REPACK_MMQ=1; .so ff25938d2c7d; gate first`, trace `results/quick_probe/20261214T210945518758-attach-84dc14db8076.json`.
Row `tp8hc` (round-4 HC-only; prior row): `utc=2026-12-15T06:09:55+08:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=14.0`, `note=round-4 attach: FINAL_ENV + VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1; .so ff25938d; gate auto`, trace `results/quick_probe/20261214T220955259569-attach-8ff89705578c.json`.
Row `tp8moe` (round-4 canonical): `utc=2026-12-15T06:23:45+08:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.83`, `note=round-4 MoE two-phase boot: FINAL_ENV + HC_COMBINE_NORM_FAST=1 + VLLM_GFX906_MOE_TWO_PHASE=1; .so <new>; gate first`, trace `results/quick_probe/20261214T222345492626-attach-e621d34947e4.json`.
Row `tp8gdn` (round-5 canonical): `utc=2026-12-15T07:22:52+08:00` (23:22:52Z), mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.8`, `note=round-5 GDN overrides: 19-var env (FLA_RECOMPUTE_TILE=32x32 + FLA_CHUNK_O_TILE=64x64x4); tree 07f9ce3d1c; .so 66b8fb133cef; gate: dedicated run 07:21:07 GREEN (D [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61]); attach auto-gate attempt-1 D-only upper-bound flake (one sample 66 vs 64, min 4, no 1-3; A/B/C/E/G green) waived by lead; retry --no-strict gate GREEN 07:21:53`, trace `results/quick_probe/20261214T232252154570-attach-07f9ce3d1c30.json`.
Row `tp8k6fo` (round-6 same-binary control): `utc=2026-12-15T08:54:26+08:00` (00:54:26Z), mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.79`, `note=round-6 control boot on .so b2: 19-var env; gate first`, trace `results/quick_probe/20261215T005426877311-attach-428a312ace5e.json`.
Row `tp8k6f` (round-6 canonical): `utc=2026-12-15T09:04:49+08:00` (01:04:49Z), mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.64`, `note=round-6 T3+T2 boot: 21-var env; .so b2 45e121a9; tree 428a312ace; gate first`, trace `results/quick_probe/20261215T010449454797-attach-428a312ace5e.json`.
Row `tp8k7fo` (round-7 same-binary control): `utc=2026-12-15T02:24:30+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.64`, `note=round-7 CONTROL tp8k7fo (b3): 21-var tp8k6f env ONLY (no W1/HC/AR flags); .so bf98202199a5; tree 5e73433462; warm-up 4096 before attach; gate GREEN 10:23:31; c1 17.908/c8 51.662/prefill 2257.4/S2 1811.95/P1 63,149.25; control valid (equiv tp8k6f within +-0.5%); bin_stale=0`, trace `results/quick_probe/20261215T022430357866-attach-5e73433462c7.json`.
Row `tp8k7f` (round-7 w1+HC diagnostic): `utc=2026-12-15T02:33:33+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.49`, `note=round-7 DIAGNOSTIC tp8k7f (b3, w1+HC): 23-var = 21-var + MOE_W1_LOOP=8 + HC_MIX_OUT=1; w1 leg FAILED in e2e (prefill -1.36% / S2 +29.05 ms / P1 +836.6 ms) though the isolated w1 op is -18..-25% (op win does not transfer; w1 WITHELD); HC leg PASSED (c8 50.247, -1.415 ms); NOT canonical; .so bf982021; tree 5e73433462; gate GREEN`, trace `results/quick_probe/20261215T023333884385-attach-5e73433462c7.json`.
Row `tp8k7hc` (round-7 canonical): `utc=2026-12-15T02:49:47+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.41`, `note=round-7 HC-ONLY tp8k7hc (b3): 22-var = 21-var + HC_MIX_OUT=1 (no w1, no AR); .so bf982021; tree b34dc56dd8 (docs-only on 5e73433462); gate GREEN 10:48:49; c1 17.892/c8 49.889 (-1.773 ms vs control)/prefill 2260.3/S2 1811.9/P1 63,184.95; HC leg PASS -> ADOPT; bin_stale=0`, trace `results/quick_probe/20261215T024947351658-attach-b34dc56dd809.json`.
Row `tp8k8w1fo` (round-8 w1-fix CONTROL (clean warm re-attach; first attach polluted — see addendum)): `utc=2026-12-15T03:58:42+00:00`, mode `attach`, `ok=1`, `gate=GREEN(boot)`, `bin_stale=1`, `csrc_dirty_since_build=1`, `dirty=1`, `probe_s=13.37`, `note=round-8 w1-fix CONTROL tp8k8w1fo (b4, 22-var tp8k7hc env only; no W1/AR): clean re-run on same boot, node quiet; gate GREEN 11:58:29 (ppl 1.2318803027669676); c1 17.947/c8 49.693/agg 160.988/prefill 2260.75/TTFT@512 434.26/S2 1811.8/P1 63,207.8; == tp8k7hc within +-0.4%; b4 binary anchor 76172037d4; tree at attach 8dad02f63c + prefill-attn uncommitted QSA WIP (dirty=1/bin_stale=1/csrc_dirty_since_build=1; not in .so)`, trace `results/quick_probe/20261215T035842932682-attach-8dad02f63ca7.json`.
Row `tp8k8w1f` (round-8 w1-fix TREATMENT (23-var + MOE_W1_LOOP=192, 128+64 two-phase split)): `utc=2026-12-15T04:07:34+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=1`, `csrc_dirty_since_build=1`, `dirty=0`, `probe_s=13.31`, `note=round-8 w1-fix TREATMENT tp8k8w1f (b4, 23-var = 22-var tp8k7hc env + VLLM_GFX906_MOE_W1_LOOP=192 = 128+64 two-phase split): gate GREEN 12:06:36 (ppl 1.2318803027669676; B [1.1195,1.1195]; C 1.088-1.215; D [4x12,21,21,27,27]); c1 17.980 (+0.03 vs ctrl)/c8 50.041 (+0.35, attach-cell noise; w1 gated off at c8)/agg 159.9/prefill 2376.0/TTFT@4096 1723.9/TTFT@512 433.4/S2 1728.5 (1730.4,1726.6)/P1 60,489.5 (60,454.2,60,524.8); vs ctrl: dS2 -83.3 ms, dTTFT@4096 -87.7 ms / prefill +115 t/s, dP1 -2718.3 ms, dc1 +0.03, dt512 -0.9; w1 legs PASS, guards |dc1| PASS / prefill PASS / gates PASS, dc8 +0.35 marginal-noise (arms within +-0.4% of tp8k7hc; c8 band 49.2-50.9 both in); b4 binary anchor 76172037d4; tree at boot 3771e5c6ab = b4 + C/A+B/QSA-HIP csrc unbuilt (default-OFF; dirty=0/bin_stale=1/csrc_dirty=1); warm-up 1753.2 ms vs ctrl 1834.0 (-80.8 ms) -> ADOPT MOE_W1_LOOP=192; canonical = tp8k8w1f`, trace `results/quick_probe/20261215T040734107642-attach-3771e5c6ab32.json`.
Row `tp8k8df` (round-8b b5 CONTROL (23-var canonical env on b5)): `utc=2026-12-15T04:45:22+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=13.35`, `note=round-8b b5 CONTROL tp8k8df (b5 .so b87f2ebb, anchor cc5d4abd27; tree at boot 8f93355758 clean; dirty=0/bin_stale=0/csrc_dirty=0; 23-var canonical env = 22-var tp8k7hc + MOE_W1_LOOP=192; env_sha 5d997c40): first attach gate RED on E-coherence only (stream 5 space-run x12/6-gram x28) -> same-boot gate re-run GREEN (C/PPL healthy both; deterministic anchors identical) -> row from retry attach: c1 17.903/c8 50.609/agg 158.1/prefill 2373.18/TTFT@512 432.07/S2 1729.3 (1728.5,1730.1)/P1 60,444.05 (60,409.7,60,478.4); vs tp8k8w1f (b4): c1 -0.43%/c8 +1.14% (attach-cell spread 49.69-50.61 +-0.9)/prefill -0.12%/t512 -0.30%/S2 +0.05%/P1 -0.08% -> b4->b5 no build drift at c1/prefill/S2/P1; c8 +0.57 within boot spread (lead/QM accepted; treatment leg vs c8 50.61). E-coherence probabilistic -> notes/38 rule: E red -> re-run gate once same boot; GREEN on re-run -> pass with note; red twice -> reject. Gate GREEN; anchors bitwise. E red row not counted; retry row is the control row.`, trace `results/quick_probe/20261215T044522221728-attach-8f9335575846.json`.
Row `tp8k8dall` (round-8b b5 C/A/B decode diagnostic (27-var; WITHHELD)): `utc=2026-12-15T04:53:31+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=1`, `probe_s=12.74`, `note=round-8b b5 TREATMENT tp8k8dall (27-var = 23-var canonical + GDN_DEC_V2_T8=1;GDN_GROUPED_MV=1;QSA_QKV_MV=1;QSA_PREFILL_HIP=1; env_sha 69882524; b5 .so b87f2ebb; tree at boot 8f93355758; dirty=1 = notes/38 §13.12 docs edit in flight, docs-only, csrc_dirty=0/bin_stale=0; KV 536,707; gate GREEN 12:52:36 E coherent; 27-var witness): c1 17.907/c8 45.719/agg 174.982/prefill 2375.756 (TTFT@4096 1724.08)/TTFT@512 430.83/S2 1726.2 (1728.2,1724.2)/P1 60,490.55 (60,461.5,60,519.6); vs control tp8k8df: c1 +0.004, c8 -4.890 (-9.66%), agg +10.69%, t512 -1.2 (-0.29%), prefill +0.11%, TTFT@4096 -1.87 ms, S2 -3.1 ms, P1 +46.5 -> DECODE LEG PASS (<= -3.0; c8 45.72 <= 47.61; vs tp8k7hc 49.889: -4.17 ms/-8.4%); PREFILL LEG flat (QSA-HIP inert: old gate fell back to Triton fulltail). QSA_PREFILL_HIP DROPPED from canonical: with the gate fix it fires but the kernel 32-bit token-base check rejects the engine KV cache geometry (max_base ~3.5e9 elems = ~7 GB > 4 GB; tp8k8hc6 crash) -> needs int64 token-base kernel fix + b6 (round-9). Canonical b5 = 26-var (decode-only: GDN_DEC_V2_T8 + GDN_GROUPED_MV + QSA_QKV_MV) = tp8k8cmvf; this row = decode-flag evidence with QSA-HIP inert`, trace `results/quick_probe/20261215T045331435399-attach-8f9335575846.json`.
Row `tp8k8fast` (round-8b b5 HC leg (24-var first boot; P1 rep0 outlier)): `utc=2026-12-15T05:22:14+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=1`, `csrc_dirty_since_build=1`, `dirty=0`, `probe_s=12.69`, `note=round-8b b5 HC leg tp8k8fast (1st boot; 24-var = 23-var canonical b5 env + VLLM_QWEN4EXP_HC_MIX_FAST=1; env_sha 5d544910; b5 .so b87f2ebb; tree 36d62dc12c; dirty=0/bin_stale=1/csrc_dirty=1 = QSA int64 tree-ahead, flag off; KV 537,151; E-coherence RED first attach (stream 1 char run ' ' x12; C/D/PPL healthy) -> same-boot retry GREEN -> row from retry; env witness 24-var): c1 17.896/c8 45.484/agg 175.886/prefill 2372.29 (TTFT@4096 1726.8)/TTFT@512 432.9/S2 1727.6 (1729.7,1725.5)/P1 (66,858.7 outlier, 60,505.4) -> median 63,682.05; vs control tp8k8df: c1 -0.007 (exact flat), c8 -5.125 (-10.1%), agg +11.3%, prefill -0.04%, TTFT@4096 +0.7 ms, t512 +0.19%, S2 -0.10%, P1 rep0 +6.45 s transient outlier / rep1 +61 ms (+0.10%) -> HC DECODE LEG PASS (<= -2.5); all other cells flat; P1 median-of-2 polluted by rep0 outlier (corroborating run; clean re-boot tp8k8fast2 has P1 clean 60,473.75 -> HC adopted; canonical tp8k8fast2)`, trace `results/quick_probe/20261215T052214926493-attach-36d62dc12cb3.json`.
Row `tp8k8fast2` (round-8b b5 HC CANONICAL (24-var clean)): `utc=2026-12-15T05:34:01+00:00`, mode `attach`, `ok=1`, `gate=GREEN`, `bin_stale=1`, `csrc_dirty_since_build=1`, `dirty=1`, `probe_s=12.57`, `note=round-8b b5 HC CANONICAL tp8k8fast2 (24-var = 23-var canonical b5 env + VLLM_QWEN4EXP_HC_MIX_FAST=1; env_sha 5d544910; b5 .so b87f2ebb; tree at boot 27442c24ce; dirty=1 = notes/38 §13.15/§13.16 docs edit in flight, docs-only, committed 0f218126eb 11 s after attach; csrc clean; bin_stale=1/csrc_dirty=1 = QSA int64 130a16aefd tree-ahead not in b5, flag off; KV 537,151; gate GREEN 13:33:07 first try, E coherent; witness FULL sorted 24 vars incl HC_MIX_FAST=1 + MOE_W1_LOOP=192, local sha256[:8]=dcf025b8): c1 17.924/c8 44.717/agg 178.903/prefill 2372.242 (TTFT@4096 1726.8)/TTFT@512 431.8/S2 1728.4 (1727.7,1729.1)/P1 60,473.75 (60,449.1,60,498.4); vs control tp8k8df (same b5 binary, 23-var; c1 17.903/c8 50.609/prefill 2373.18/t512 432.07/S2 1729.3/P1 60,444.05): c1 +0.020 (+0.11%), c8 -5.890 (-11.64%), agg +13.16%, prefill -0.04%, TTFT@4096 +0.73 ms, t512 -0.07%, S2 -0.05%, P1 +0.03 s (+0.05%) -> HC DECODE LEG PASS (<= -2.5); all flat guards PASS; P1 clean -> HC_MIX_FAST ADOPTED; canonical b5 = 24-var tp8k8fast2; C/A/B/QSA_QKV_MV withheld (GDN mtp_v2 T=6 fault); QSA_PREFILL_HIP withheld (b6 int64)`, trace `results/quick_probe/20261215T053401382065-attach-27442c24ce66.json`.
Row `tp8k8qhipfo` (round-8 b6 QSA-HIP CONTROL, 24-var): `utc=2026-12-15T05:52:56+00:00`, mode `attach`, `ok=1`, `gate=GREEN` **first attempt 13:52:01** (E coherent; single gate dir `gate-20261215T055202Z-tp8k8qhipfo`; the auto-generated CSV note's "E red → re-run once" text is erroneous and is being rewritten by QM), `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=12.63`, `note=b6 QSA-HIP control: b6 .so = b5 + QSA int64 130a16aefd; 24-var canonical env; no QSA flag; == tp8k8fast2 ±0.5%`, trace `results/quick_probe/20261215T055256243251-attach-ec447350febf.json`.
Row `tp8k8qhipf` (round-8 FINAL CANONICAL, b6 25-var): `utc=2026-12-15T06:01:08+00:00`, mode `attach`, `ok=1`, `gate=GREEN` **first attempt 14:00:14** (D warn 66,66 late tie-flip — >64 warning only; E coherent; single gate dir `gate-20261215T060014Z-tp8k8qhipf`; auto-note "E red" text erroneous/being rewritten), `bin_stale=0`, `csrc_dirty_since_build=0`, `dirty=0`, `probe_s=12.57`, `note=b6 QSA-HIP treatment: 25-var = 24-var canonical env + VLLM_GFX906_QSA_PREFILL_HIP=1; HIP active ×8, fallback 0; warm-up 4096 1707.1 ms; gate first`, trace `results/quick_probe/20261215T060108529789-attach-92875c16ce39.json`.

**Delta vs the fixed-binary control row** (label `iso-revert`, utc 2026-12-14T19:16:12+00:00, same `.so` `ff25938d2c7d`, env = two-flag base, flags `[1..8]`): c1 **17.867 vs 21.484 (−16.8 %)**, c8 **52.195 vs 56.642 (−7.9 %)**, agg **153.27 vs 141.24 (+8.5 %)**, prefill **2004.7 vs 1668.3 (+20.2 %)**, TTFT **462.0 vs 491.3 (−6.0 %)**.

| control row | c1 ms | c8 ms | agg t/s | prefill_4096 t/s | TTFT@512 ms | env |
|---|---:|---:|---:|---:|---:|---|
| **fixed-binary control** `iso-revert` (utc 2026-12-14T19:16:12+00:00, sha `60e6e66ce5cd0468791ff37e06376b4fe970c445`) | 21.484 | 56.642 | 141.238 | 1668.265 | 491.314 | `VLLM_DISABLE_PYNCCL=1;VLLM_GFX906_MOE_PAD_INTER=1;VLLM_GFX906_QSA_KV_REPLICATE=1;VLLM_GFX906_QSA_FUSED_PREPARE=0;VLLM_GFX906_UNMAP_CHECKPOINT=1;HSA_TOOLS_LIB=0;VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=5400;VLLM_GFX906_Q8_MULTIVEC=1;VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` |
| **final** `tp8final` | **17.867** | **52.195** | **153.271** | **2004.677** | **462.017** | see above |

Old `kfusion-gdn` row (c1 21.433 / c8 55.580 / agg 143.94 / prefill 1666.5 / TTFT 492.6) was measured on the **old `.so`** (pre-rebuild); its c8 cell came from corrupt rows and is **void**, so the fixed-binary control above is the re-based before-row.

### Q. Fine ladder, 1–8 streams (S1 prompt 512 in / 256 out; 2 reps + 1 warmup; pure step = median ITL after last >200 ms stall)

| streams | graph (split grid) | pure step ms | harness TPOT ms | per-stream t/s | aggregate t/s | reval2 [1,2,4,8] ms | Δ vs reval2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [1] | **17.9** | 17.93 | 55.9 | **55.9** | 22.0 | −18.7 % |
| 2 | [2] | **24.3** | 25.2 | 41.2 | **82.3** | 27.8 | −12.6 % |
| 3 | [3] | **27.5** | 27.57 | 36.4 | **109.1** | 33.9 | −18.9 % |
| 4 | [4] | **30.9** | 30.96 | 32.3 | **129.2** | 34.4 | −10.0 % |
| 5 | [5] | **41.2** | 41.11 | 24.3 | **121.4** | 57.8 | −28.8 % |
| 6 | [6] | **43.6** | 43.46 | 22.9 | **137.6** | 58.4 | −25.3 % |
| 7 | [7] | **50.6** | 50.27 | 19.8 | **138.4** | — | new (c7) |
| 8 | [8] | **53.0** | 52.89 | 18.9 | **151.0** | 60.0 | −11.7 % |

**c8 cell:** ladder pure step 53.0 ms (tail-med) / TPOT mean 52.89 ms (reps 52.86–52.92); the quick_probe attach row and the scoreboard are the canonical c8 probe values. **c7:** 50.6 ms on the exact 7-graph — only 2.4 ms below c8, i.e. less than the padded→exact graph alone would suggest, because 8-row padding remains in the MoE/GDN kernels at 7 active streams (churn b7 49.5 vs b8 50.7: 1.2 ms).

### Q. Full matrix

| cell | TTFT ms | TPOT ms | decode t/s | prefill t/s | vs §16 |
|---|---:|---:|---:|---:|---|
| S1 | 464.5 | 17.90 | **56.07** | 1102.2 | TTFT −5.8 % · TPOT −18.8 % · decode +23.2 % · prefill +6.1 % |
| S2 | 2039.0 | 18.41 | **54.53** | 2008.8 | TTFT −17.0 % · TPOT −18.2 % · decode +22.2 % · prefill +20.5 % |
| S3 | 16798.4 | 18.77 | **53.48** | 1950.7 | TTFT −17.9 % · TPOT −18.0 % · decode +21.9 % · prefill +21.8 % |
| S4 | 70665.8 | 19.96 | **50.29** | 1854.8 | TTFT −17.5 % · TPOT −17.2 % · decode +20.8 % · prefill +21.2 % |
| P1 131072/1 | 70887 | — | — | 1849.0 | TTFT −17.3 % · prefill +21.0 % |

| cell | TTFT ms | cell TPOT mean ms* | per-stream t/s | wall agg t/s | **pure step ms (pooled median)** | pure agg t/s | tail-med step ms | reps (pooled) | old pooled step / pure agg / wall | step Δ | pure agg Δ | wall Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| M2 | 107493 | 167.4 | 21.28 | 3.402 | **26.40** | **75.8** | 26.4 | 3 (26.45/26.4/26.4) | 29.92 / 66.85 / 2.833 | −11.8 % | +13.4 % | +20.1 % |
| M4 | 183454 | 451.9 | 2.47 | 3.416 | **33.47** | **119.5** | 33.44 | 2 (33.5/33.44) | 36.97 / 108.2 / 2.872 | −9.5 % | +10.4 % | +18.9 % |
| M8 | 78768 | 500.2 | 2.05 | 7.156 | **56.54** | **141.5** | 55.97 | 3 (56.41/56.54/56.65) | 60.3 / 132.67 / 5.859 | −6.2 % | +6.7 % | +22.1 % |

*`cell TPOT mean` is the runner's prefill-interleaved cell mean (M2 167–174 ms, M4 ~450 ms while the pooled pure step is 26.4 / 33.5 ms); it is **not** the pure decode step. **Pure step = median of all `itl_ms` values pooled across streams in each rep (`sorted(all)[n//2]`), median across reps** (lead's 04:04 definition; M2 26.40–26.45, M4, M8 56.41–56.65). The tail-med column is the earlier `notes/29` §A.4 definition (per-stream median after the last >200 ms stall, then median) for reference. Old pooled refs: M2/M4 = `reval2-conc` arm 2 (old `.so`; MULTIVEC is a no-op at ≤4 streams), M8 = `reval2mv-m8` (old `.so` + MULTIVEC): 60.30 / 132.67 / 5.859 (its tail-med was 59.7 / 133.9); §16 arm-2 tail-med M8 was 63.0 / 127.0 — the 60.30 pooled number is the like-for-like old baseline.

Wall aggregates are prefill-admission-bound and are **not** serving throughput (`notes/29` §P.6); the decode engine capability is the pure-step/pure-agg column. M2/M4 TTFTs are admissions-ladder medians (M4 streams start at 71/146/221/293 s); M8 TTFT is the median of 8 staggered admissions.

### Q. Churn b1..b8 — decode step by active batch (split grid verification)

| active batch | n (expected) | legacy A† `[1,2,4,8]` ms | E split† `[1,2,3,4,5,6,8]` ms | **FINAL `[1..8]` ms** |
|---:|---:|---:|---:|---:|
| b8 | ~256 | 55.55 | 55.8 | **50.7** |
| b7 | 224 | 55.35 | 53.75 | **49.55** |
| b6 | 192 | 54.65 | 45.3 | **43.65** |
| b5 | 160 | 54.45 | 43.35 | **41.25** |
| b4 | 128 | 34.45 | 34.0 | **31.0** |
| b3 | 96 | 33.95 | 30.6 | **27.5** |
| b2 | 64 | 28.0 | 27.6 | **24.3** |
| b1 | 32 | 21.65 | 21.2 | **17.9** |

† **A/E are build#2 rows: batch-8 outputs corrupt and their step times are routing-affected garbage-token timings — void; shown only as the historical record, NOT as valid deltas.**

**Do not read churn b8 as the c8 cell.** Churn uses short prompts (128 in / 256 out, same mix as the sched-throughput protocol), so its ITLs sit ~2.3 ms below the S1 512/256 ladder: churn b8 **50.7 ms** vs ladder c8 pure **53.0 ms** / TPOT mean **52.89 ms** (reps 52.86–52.92) and the quick_probe attach c8 row. Report **c8 from the ladder / attach row**; the churn row is the batch scaling of the same-mix churn load (and churn b7 49.5 vs b8 50.7 shows the 7-graph gain in that mix).
Runs: `results/mixed/tp8final-churn/<ts>/results.json`; 2 churn reps (2 × ~13 s). Legacy-A and E-split medians are recomputed from `results/mixed/m36-A/20261214T172007Z` and `m36-E/20261214T173656Z` (churn records only).

**b7 check:** final **49.5 ms** (ladder c7 50.58 pure / 50.27 TPOT) with capture `FULL 2/2 then 8/8` and decode grid `[1,2,3,4,5,6,7,8]`: the exact 7-graph dispatches. But the gain is small — churn b7 is only **1.2 ms** below b8 50.7 ms, and ladder c7 only 2.4 ms below c8 — far less than the 6–8 ms a padded→exact graph alone would give. The 7-row step behaves close to the 8-row step, consistent with **8-row padding remaining in the MoE / GDN kernels at 7 active streams** (the decode graph is exact; the row-tiled kernels are not). This is a measured finding, not a dispatch failure; E's 53.8† / A's 55.4† are void and not used as deltas.

### Q. Numerics gate

* **Single-stream canary:** **differs** from reval2 arm 2: first_div 49, match 51/128; repeat-identical within boot = True. vs reval2 arm 3: differs.
* **Coherence at batch 8:** 8 concurrent streams over 4 distinct prompts — all coherent/on-topic continuations (texts in `logs/tp8final/numerics-final.json`).
* **PPL (`bench/ppl.py`, 8 KB corpus, 2169 scored tokens):** batch 1 **1.3732**; batch 8 (8 concurrent): 1.3119–1.3732 — no regression (b8 ≤ b1). `ppl.py`'s printed `gate=FAIL` is its stale llama.cpp-own-corpus 4.22–4.25 band — not a vLLM gate.
* **Decode-token NLL** (greedy 128-tok continuation): batch 1 **1.1195** vs batch 8 **1.1646**.
* **Batch-1 vs batch-8 first divergence:** tokens [4, 24, 27, 61] — expected accumulation order + staggered admission (pre-existing; same spread in pre-fix dumps, `notes/29` §P.4); continuations coherent.

### Q. Scorecard vs the llama.cpp yardstick (Q4_K_XL, same box)

| dimension | vLLM final | llama.cpp | ratio |
|---|---:|---:|---:|
| prefill pp512 | 1102.2 t/s | 857 | **1.29×** |
| prefill pp4096 | 2008.8 t/s | 2190 | 0.92× |
| prefill pp131072 | 1854.8 t/s | 1728 | 1.07× |
| decode depth 0 | 56.07 t/s | 46.2 | 1.21× |
| decode depth 32k | 53.48 t/s | 41.5 | 1.29× |
| decode depth 128k | 50.29 t/s | 35.3 | 1.42× |
| aggregate 2 streams (pure) | 75.8 t/s | — | — |
| aggregate 4 streams (pure) | 119.5 t/s | — | — |
| aggregate 8 streams (pure) | 141.5 t/s | — | — |
| churn b7 decode step | 49.55 ms | — | — |

### Q. Protocol deviations / notes

One boot (`tp8final`, 03:2x-04:0x), board free. Order: boot -> provenance -> **batch-8 decode numerics gate first** (GREEN required; RED -> stop, teardown, report) -> smoke -> ladder N=1..8 (c7 added; 2 reps + 1 discarded warmup) -> churn b1..b8 (2 reps) -> S1-S4 (warmup 1 + 3 reps) -> P1 (warmup 0 + 3 reps) -> M2 (warmup 0 + 2 reps; 3rd only if schedule allows) -> M8 (warmup 0 + 3 reps) -> M4 (warmup 0 + 1-2 reps, adaptive) -> quick_probe --attach row -> teardown. Deviations from the reval2 protocol: warmup=0 for P1/M2/M4/M8 (engine hot from gate+ladder+churn+S1-S4; reval2 M2 warmup 180.70 s == reps 180.73/180.75/180.75 s); M2/M4 single-rep runner invocations merged as reps; no `--check`; MTP excluded; config differs from reval2 arm 2 (new build + split grid + six e2e levers), so the re-based before-row is `iso-revert` (same .so, two-flag base, flags [1..8]: c1 21.484 / c8 56.642 / agg 141.24 / prefill 1668.3 / TTFT 491.3); old-build kfusion-gdn c8 55.58 is void.

### Q. Adopted levers in this config / arms not included

* **Adopted:** split decode grid `[1,2,3,4,5,6,7,8]` (vs legacy `[1,2,4,8]`); `VLLM_QWEN4EXP_GDN_OUTPROJ_GEMV=1` (GDN out_proj fp16 -> `_hc_gemv`); `VLLM_QWEN4EXP_HC_PREFILL_LAYOUT=1` (M-gated, >=2048 rows); `VLLM_GFX906_QSA_PREFILL_NARROW=1`; `VLLM_GFX906_FLA_CHUNK_H_TILE=16x4`; `VLLM_QWEN4EXP_SMALL_M_GEMV_MAX_M=8`; `VLLM_QWEN4EXP_GDN_GROUPED_MMVQ=1` (now M=1-only after 95bee55420; c1 -0.54 ms win retained); `VLLM_GFX906_Q8_MULTIVEC=1` (vecs 5-8, retained from reval2)
* **Not in config (unmeasured/cut at GO):** `VLLM_GGUF_MOE_MMQ_MIN_TOKENS=64` dropped (no-win in combined boot); MTP excluded from the default config (separate c1–c2 serving mode: re-tested on this exact base in `notes/41` §5.4 — c1 +33.6 %, c2 +9.7 %, c3–c8 −47…−58 %; p2 collapse earlier attributed to MTP was the build#2 rows-5–8 bug); no `--check` (bands pinned to kfusion-gdn, whose c8 cell is void on the old build); no separate boot for other candidate arms at GO (only the levers in the verbatim env are in this config).

### Q. Round-3 addendum — `VLLM_GFX906_Q8_REPACK_MMQ=1` adopted (label `tp8repack`, 2026-12-15 05:05–05:12)

**Verdict: ADOPTED** (lead ruling 05:1x): batch-8 gate GREEN + **prefill_4096 2090.69 t/s (+4.29 %)**; every latency/throughput cell improved or held; `.so` unchanged. **The one regression is KV headroom:** 589,491 → **539,812** tokens (**−49,679, −8.43 %**; 2.25× → **2.06×** at 262,144) and **+0.64 GiB/rank** model memory (20.31 → 20.95 GiB/rank). Still **> 2× at 262,144** (two concurrent full-262k streams fit); the flag is reversible (`VLLM_GFX906_Q8_REPACK_MMQ=0`) if KV headroom ever becomes binding.

**Config delta vs `tp8final`:** `FINAL_ENV` verbatim **+ `VLLM_GFX906_Q8_REPACK_MMQ=1`** (only delta; env_sha `a9cee315` → **`fc6b76ea`**); `FINAL_FLAGS` verbatim; `.so ff25938d2c7d` unchanged before/after; HEAD `84dc14db80` at boot and end; csrc_dirty 0 / bin_stale 0 / dirty `[]`; `git diff d8c175c0f0..HEAD -- csrc vllm tests` empty. Boot 05:05:30 → ready 05:07:59 (149 s, warm cache); capture `FULL 2/2 then 8/8`; no offload line; `Using []` tp0+ep0; **witness:** `gfx906 Q8_0 prefill GEMM: two-plane repacked layout + 64x128 dp4a tile (dense; decode keeps the canonical layout). Kill switch VLLM_GFX906_Q8_REPACK_MMQ=0.`

**Canonical scoreboard row `tp8repack`** (17th row, 37 cols — the `gate` column is appended here; utc `2026-12-15T05:09:45+08:00`; trace `results/quick_probe/20261214T210945518758-attach-84dc14db8076.json`; `gate=GREEN`): sha `84dc14db8076e344d437b1818ba0ca53995b81d4`, env_sha `fc6b76ea`, bin `ff25938d2c7d`, bin_stale 0, csrc_dirty 0, dirty 0, KV **539,812**, capture `[1,2,3,4,5,6,7,8]`, allreduce `[]`, probe_s 14.03.

| metric | `tp8final` (pre-repack) | **`tp8repack` (canonical)** | Δ |
|---|---:|---:|---:|
| c1 step ms | 17.867 | **17.956** | +0.09 (+0.50 %) — unchanged |
| c8 step ms | 52.195 | **52.382** | +0.19 (+0.36 %) — unchanged |
| agg t/s | 153.271 | 152.724 | −0.36 % |
| **prefill_4096 t/s** | 2004.677 | **2090.69** | **+86.01 (+4.29 %)** |
| TTFT@512 ms | 462.017 | 447.912 | −14.1 (−3.05 %) |
| TTFT@4096 ms | 2039.04 | **1959.162** | −79.8 (−3.92 %) |
| KV tokens | 589,491 (2.25×) | **539,812 (2.06×)** | **−49,679 (−8.43 %)** |
| Model loading | 20.31 GiB/rank | **20.95 GiB/rank** | **+0.64 GiB/rank** |

**S2 (4096/256, warmup1 + 2 reps; `results/2026-12-14/l3/20261214T210945Z-tp8repack-s2`):** TTFT 1957.0 / 1958.8 → **1957.90 ms** (−81.1 ms, −3.98 %); TPOT 18.32 / 18.49 → 18.41 (unchanged); decode 54.54 t/s (unchanged); **prefill 2093.0 / 2091.1 → 2092.04 t/s (+4.14 %)**.
**P1 (131072/1, warmup0 + 2 reps; `results/2026-12-14/l3/20261214T211006Z-tp8repack-p1`):** TTFT 68,119.2 / 68,156.7 → **68,137.96 ms** (−2,730.6 ms, −3.85 %); **prefill 1924.2 / 1923.1 → 1923.63 t/s (+4.03 %)**. Smoke: TTFT 454.3 ms / prefill 1127.0 t/s / out 57.632 t/s.

**Batch-8 gate (first measurement, 05:08:43): GREEN** — prompt PPL 1.231880; batch1 decode [1.1195, 1.1195], repeat-identical True; batch8 decode PPL 1.072–1.251 (16 values: rep0 [1.0717, 1.2507, 1.2141, 1.1796, 1.2176, 1.1495, 1.1333, 1.1179], rep1 [1.2507, 1.0717, 1.2141, 1.1796, 1.1333, 1.2176, 1.1179, 1.1495]; median 1.1646); first-div rep0 [24, 27, 4, 27, 27, 4, 61, 4] / rep1 [27, 24, 4, 27, 61, 27, 4, 4] (range 4–61); coherence 8/8 over 4 prompts; c8 dump 8×128. (`bench/ppl.py` not run in this short boot → gate F skipped; decode gate C is primary.) `logs/tp8repack/gate.out`; quick_probe re-ran the gate on attach for the `gate=GREEN` row (`logs/quick_probe/gate-20261214T210845Z-tp8repack/`).

**Explicit trade (recorded so a future operator can flip the flag back):** prefill +4.3 % / TTFT@4096 −80 ms / P1 −2.73 s / TTFT@512 −14 ms **vs KV −8.4 %** (2.06× at 262k) and **+0.64 GiB/rank**; c1/c8 unchanged. Flip `VLLM_GFX906_Q8_REPACK_MMQ=0` to trade the prefill gain back for the KV tokens. **No "zero VRAM cost" claim holds:** `notes/13`'s original "one extra resident copy … not free" was right; its 0.51 GB/GPU (TP8) estimate is ~35 % below the measured +0.64 GiB/rank — the two-plane copy is resident in VRAM alongside the canonical layout (decode keeps canonical; prefill reads the repacked copy). `tests/gfx906/test_q8_0_repack.py --report` (CPU-only, re-run 05:1x): 0 mismatches, all shapes round-trip bit-exact; packed-vs-canonical **byte** overhead +0.147 % (K=10240) / +0.245 % (K=6144) / +0.735 % (K=2048) / +1.176 % (K=1280) / +2.353 % (K=640) — that is the layout's header/alignment delta, not the engine cost; the engine cost is the duplicate resident payload.

**Ladder/churn were not re-run on `tp8repack`** (decode keeps the canonical layout; c1/c8 and S2 TPOT confirm unchanged). `tp8final` remains the pre-repack row (env_sha `a9cee315`, KV 589,491); `iso-revert` remains the fixed-binary two-flag control (env_sha `9f208440`, KV 584,168). `results/scoreboard.csv` is now 17 rows / 37 cols.
Artifacts: `logs/tp8repack/{summary.txt,venue_addendum.md,run.log,gate.out,numerics-repack.json,quick_probe.log,s2.log,p1.log,smoke.log}`, `logs/reval2/{numerics-repack.json,tokens-repack-c1.json,tokens-repack-c8.json}`, `logs/quick_probe/gate-20261214T210845Z-tp8repack/`, `logs/ab/server-tp8repack-8100.log*`, scoreboard row `tp8repack`; lease `20261215-050238-g292-z20-0-d767e5ac` acquired 05:02:38 / released 05:12:5x; teardown 05:12:23–27, containers [], rocm 0 % all 8, 0 live leases.

### Q. Round-4 addendum — HC `combine_norm` fast path + MoE two-phase loader adopted (canonical row `tp8moe`, 2026-12-15 06:18–06:26)

**Verdict: ADOPTED (lead 06:35), canonical row `tp8moe`.** Two round-4 levers, both measured gate-first:
1. **`VLLM_QWEN4EXP_HC_COMBINE_NORM_FAST=1`** — Triton-only, no rebuild; `rows >= 128`; bit-exact. Single-pass HC `combine_norm` kernel (block read once, `grid=(T,)`): L1 **−24.9 ms** over 95 calls. E2e on `tp8hc` (16-var env, `.so ff25938d`): prefill_4096 2090.69 → **2118.711 t/s (+1.34 %)**, TTFT@4096 1959.16 → **1933.25 ms (−25.9)**, S2 1957.90 → **1927.4 ms (−30.5)**, P1 68,137.96 → **67,115.1 ms (−1,022.9)**; c1/c8 unchanged within noise; gate GREEN. Detail: `notes/42` §12.
2. **`VLLM_GFX906_MOE_TWO_PHASE=1`** — csrc `csrc/quantization/gguf/moe.cuh` (+203/−6), rebuild; in-engine L1 **w1 −6.7 % / w2 −2.0 % / chain −4.75 % = −28.4 ms per 48 layers**, bitwise identical, 0 VRAM impact. E2e on `tp8moe` (17-var env, rebuilt `.so 66b8fb13`): prefill_4096 **2137.908 t/s (+0.91 % over `tp8hc`, +19.2 t/s)**, TTFT@4096 **1915.892 ms (−17.36)**, S2 **1914.15 ms (−13.25)**, P1 **66,577.8 ms (−537.3, −0.80 %)**; c1 flat (+0.02). **c8 51.633 is rebuild noise, not a two-phase effect:** −0.84 ms within the 51.63–52.48 spread across the three rows (`tp8repack` 52.382, `tp8hc` 52.476, `tp8moe` 51.633), and c8 MoE is only ~144 w1 + ~1440 w2 blocks (expected ~10–20 µs). Detail: `notes/33` §16.

**Acceptance hairline miss, waived:** the pre-registered round-4 gate was `prefill_4096 ≥ 2140` or `S2 ≤ 1905`; `tp8moe` **missed by a hair** — 2137.91 t/s (−2.1 t/s) and 1914.15 ms (+9.2 ms vs 1905). Lead **waived (06:35)** and adopted: positives are consistent across all three e2e rows (TTFT@4096 −17.4 ms, S2 −13.3 ms, P1 −537 ms over 32 chunks ≈ −16.8 ms/chunk), the in-engine op delta is real (−28.4 ms/48L), outputs are bitwise identical, gate GREEN, c1 flat, 0 VRAM, and binary/tree/env are already aligned.

**L1-baseline lesson (why the gate was pre-registered too tight):** the original projection (−76 ms; probe w1 8.57–8.75 ms) was inflated by a slow *copied* "current" kernel; the engine's own `torch.ops._C.ggml_moe_a8` runs w1 at **7.59 ms**, and the engine two-phase runs **7.08 ms** → true in-engine delta **−6.7 % w1 / −2.0 % w2 / −4.75 % chain (−28.4 ms/48L)**, not the probe's −19.4 %/−4.5 %. Rule: **an L1 probe's "current" arm must be the engine binary's own op (`torch.ops._C`), never a copied kernel**, or the baseline error is charged to the optimization. E2e transfer is ~50–60 % of the op-level delta. Also: `tp8hc` was measured on the old `.so ff25938d` while `tp8moe` is on the rebuilt `66b8fb13` (sources = same + `moe.cuh` only) — the row delta mixes flag + full-rebuild codegen drift; a flag-OFF control on the new `.so` was not run.

**Canonical `tp8moe`** (scoreboard row 19 / 37 cols, `gate=GREEN`, utc `2026-12-15T06:23:45+08:00`, trace `results/quick_probe/20261214T222345492626-attach-e621d34947e4.json`, probe_s 13.83): sha `e621d34947e47a838d9a112a8178484a351404be` (boot HEAD `e621d34947`), env_sha **`bf1e8d4a`**, bin **`66b8fb133cef`**, bin_stale 0, csrc_dirty 0, dirty 0, KV **536,707** (2.05× @262144), capture `[1,2,3,4,5,6,7,8]`, allreduce `[]`; env = 17 vars (above); Model loading 20.95 GiB/rank (max 157.33 s); no offload line; capture `FULL 2/2 then 8/8`; boot created 06:18:09, gate GREEN 06:22:46 (`logs/quick_probe/gate-20261214T222246Z-tp8moe`), attach 06:23:45, S2 06:23:45–06:24:0x, P1 06:24:06–06:26:20, teardown after P1; 0 containers / rocm 0 % ×8 / 0 live leases at 06:34–06:41.

**Binary / sources:** `.so 66b8fb133cefd6a080ef9763378ad6b32b6eee561c897aa2ad1cbf41b3b5bb92` (mtime 06:17, 131,265,920 B); `_rocm_C ff928eb5fdc497dc15ff86f3f737265715ab25d2f3211079b9169da494be8253` (mtime 06:13, 40,690,056 B — full-rebuild rehash); installed `vllm-0.1.dev12632+ga1b7c9e9d`; engine sources = `a1b7c9e9da` (csrc) on `8ff8970557` (HC Python); csrc diff vs `d8c175c0f0` = `csrc/quantization/gguf/moe.cuh` only (+203/−6); `vllm/tests` diff vs `d8c175c0f0` = `vllm/envs.py` (+13), `vllm/models/qwen4_exp/amd/ops/hc.py` (+108), `tests/models/qwen4_exp/test_hc_ops_amd.py` (+36); `git diff a1b7c9e9da..HEAD -- csrc vllm tests` = **empty**; dirty `[]`.

**Row ladder (attach rows; `tp8final`/`iso-revert` are pre-round-3 references on `.so ff25938d`):**

| row | env_sha | bin | c1 ms | c8 ms | agg t/s | prefill_4096 t/s | TTFT@512 ms | TTFT@4096 ms | S2 ms | P1 ms | KV |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iso-revert` (control) | `9f208440` | `ff25938d` | 21.484 | 56.642 | 141.238 | 1668.265 | 491.314 | 2455.246 | — | — | 584,168 |
| `tp8final` (pre-repack) | `a9cee315` | `ff25938d` | 17.867 | 52.195 | 153.271 | 2004.677 | 462.017 | 2043.222 | 2039.04 | 70,887.32 | 589,491 |
| `tp8repack` (round-3) | `fc6b76ea` | `ff25938d` | 17.956 | 52.382 | 152.724 | 2090.69 | 447.912 | 1959.162 | 1957.90 | 68,137.96 | 539,812 |
| `tp8hc` (round-4 HC-only) | `a9c70667` | `ff25938d` | 17.890 | 52.476 | 152.451 | 2118.711 | 445.603 | 1933.251 | 1927.39 | 67,115.11 | 536,707 |
| **`tp8moe` (canonical)** | **`bf1e8d4a`** | **`66b8fb13`** | **17.915** | **51.633** | **154.94** | **2137.908** | **438.727** | **1915.892** | **1914.15** | **66,577.8** | **536,707** |

**S2 (4096/256, warmup1 + 2 reps):** `tp8hc` 1928.8 / 1926.0 → **1927.39 ms** (2123.6 / 2126.7 → 2125.2 t/s); `tp8moe` 1915.12 / 1913.15 → **1914.15 ms**, TPOT 18.39 / 18.38, decode 54.60 / 54.61, prefill 2138.77 / 2140.97 → **2139.87 t/s** (`results/2026-12-14/l3/20261214T222345Z-tp8moe-s2`; `tp8hc` under `results/2026-12-15/l3/20261214T220608Z-tp8hc-s2`). **P1 (131072/1, warmup0 + 2 reps):** `tp8hc` 67,073.97 / 67,156.24 → **67,115.11 ms** (1954.1 / 1951.8 → 1952.9 t/s); `tp8moe` 66,552.63 / 66,603.0 → **66,577.8 ms**, prefill 1969.45 / 1967.96 → **1968.7 t/s** (`…222406Z-tp8moe-p1`; `tp8hc` `…220629Z-tp8hc-p1`).
**Gate:** both round-4 rows GREEN, first measurement — prompt 1.231880; batch1 [1.1195, 1.1195] repeat-identical True; batch8 1.072–1.251 (median 1.1646); first-div 4–61; 8/8 coherent; c8 dump 8×128 (`logs/tp8moe/gate.out`; gate dirs `gate-20261214T222246Z-tp8moe`, `gate-20261214T220855Z-tp8hc`).
**Parity vs llama.cpp yardstick (2190 t/s):** `tp8moe` 2137.91 attach = **0.976×**, S2 2139.87 = **0.977×** (`tp8hc` 0.968× attach); remaining gap ≈ 52 t/s (≈ 2.4 %). Ladder/churn not re-run on round-4 rows (decode unchanged; c1 flat; the c8 51.63–52.48 spread is rebuild noise, not two-phase).
Artifacts: `logs/tp8moe/{gate.out,numerics-moe.json,numerics-moe.out,quick_probe.log,s2.log,p1.log,venue_addendum.md}`, `logs/tp8hc/{attach.log,s2.log,p1.log}`, `logs/ab/server-tp8moe-8100.log*`, `logs/ab/server-tp8hc-8100.log*`, `logs/quick_probe/gate-20261214T222246Z-tp8moe/`, `logs/quick_probe/gate-20261214T220855Z-tp8hc/`, runs listed above, traces above, scoreboard rows `tp8moe`/`tp8hc`; leases: round-4 boots were run under QM/lead-coordinated leases (0 live at 06:34–06:41; see `notes/queue_status.md`).

### Q. Round-5 addendum — GDN chunked-prefill overrides adopted (canonical row `tp8gdn`, 2026-12-15 07:17–07:25)

**Verdict: ADOPTED — both pre-registered acceptance legs met** (`prefill_4096 ≥ 2150` → **2160.07**; `S2 ≤ 1908` → **1895.6 ms**), canonical row **`tp8gdn`**. Two GDN chunked-config overrides, **Python-only, no rebuild** (`07f9ce3d1c`: `vllm/model_executor/layers/fla/ops/wy_fast.py` + `.../gfx906_pin.py`; `.so` stays `66b8fb133cef…` — **no rebuild drift**): `VLLM_GFX906_FLA_RECOMPUTE_TILE=32x32` (recompute_w_u BK=BV=32, w4 s2) + `VLLM_GFX906_FLA_CHUNK_O_TILE=64x64x4` (chunk_fwd_o BK=BV=64, w4 s2). 19-var env = `tp8moe` 17 + those two; startup witness `gfx906: FLA pin overrides active: …`; env_sha **`17f12669`**; boot HEAD `07f9ce3d1c`; KV **539,812** (2.06×); Model loading 20.95 GiB/rank; no offload; capture FULL 2/2 then 8/8; `Using []` tp0+ep0.

**L1 (paired A/B — 8 alternating rounds × 3 reps, round-CV 1.0 %, bitwise identical; `notes/33` §17):** `rec32` −0.2298 ms/layer = **−8.27 ms/36L**; `o64` −0.1018 = **−3.66**; **combined −0.3350 ms/layer = −12.06 ms per 4096-token prefill** (additive −8.27 + −3.66 = −11.93 ≈ −12.06 ✓). Numerics: bitwise identical (o 0/3,145,728; final 0/98,304). A single-pass sweep was VOID (baseline drift 1.666→1.877 ms/layer, +12.7 %); only the paired A/B is the record — the rule is now `notes/38` §13.4.

**E2E vs `tp8moe` (same `.so`, same FLAGS; attach row `tp8gdn`, utc `2026-12-14T23:22:52Z` / 07:22:52 CST, trace `results/quick_probe/20261214T232252154570-attach-07f9ce3d1c30.json`, `gate=GREEN`, probe_s 13.8):**

| metric | `tp8moe` | **`tp8gdn`** | Δ |
|---|---:|---:|---:|
| c1 ms | 17.915 | **17.957** | +0.04 (noise) |
| c8 ms | 51.633 | **51.532** | −0.10 (noise) |
| agg t/s | 154.94 | **155.243** | +0.30 (+0.20 %) |
| **prefill_4096 t/s** | 2137.908 | **2160.066** | **+22.16 (+1.04 %)** |
| TTFT@512 ms | 438.727 | **438.257** | −0.47 (flat) |
| TTFT@4096 ms | 1915.892 | **1896.239** | **−19.65 ms** |
| S2 TTFT ms | 1914.15 | **1895.6** (1894.86 / 1896.33; 2160.8 t/s) | **−18.55 ms (−0.97 %)** |
| P1 TTFT ms | 66,577.8 | **66,009.6** (65,973.56 / 66,045.6; 1985.6 t/s) | **−568.2 ms (−0.85 %)** |
| KV | 536,707 (2.05×) | **539,812 (2.06×)** | +3,105 (+0.58 %) |

S2 reps: 1894.86 / 1896.33 (TPOT 18.37 / 18.37, decode 54.65 / 54.65, prefill 2161.63 / 2159.96 → 2160.8 t/s); P1 reps: 65,973.56 / 66,045.6 (prefill 1986.74 / 1984.57 → 1985.7 t/s). Runs: `results/2026-12-14/l3/20261214T232252Z-tp8gdn-s2`, `…232313Z-tp8gdn-p1`. c1/c8/TTFT@512 flat (the lever only touches prefill; c8 51.532 vs 51.633 is within noise).

**Acceptance accounting (per retro-3 §13.5, recorded honestly):** `prefill_4096` 2160.07 clears the 2150 gate by **+10.1 t/s = 0.6–0.9× attach cell noise (±11–17 t/s)** → it passes the pre-registered gate but is **not independent lever evidence**; **S2 (−18.55 ms vs `tp8moe` = 6–9× cell noise; gate margin 12.4 ms) and P1 (−568 ms = 7× noise)** are the acceptance arms; attach prefill is directionally consistent (+1.04 %, +22 t/s) and the in-engine op A/B (paired, −12.06 ms/36L) confirms. **Transfer note:** vs the 100 %-transfer projection (2151.5 t/s / S2 1902.1 ms / P1 66,192 ms), measured is better by +8.6 t/s attach / −6.5 ms S2 / −182 ms P1 → transfer ≈ 100–160 % of the −12.06 ms op delta; noise + `tp8moe` baseline make exact transfer uncertain — **do not report >100 % as fact**.

**Gate story (D-upper flake, waived):** dedicated gate **GREEN at 07:21:07** (`logs/tp8gdn/gate.out` / `logs/reval2/numerics-gdn.json`; D = [4,4,4,4,4,4,24,24,27,27,27,27,27,27,61,61], prompt 1.231880, batch1 [1.1195, 1.1195] repeat-identical, batch8 1.072–1.251 median 1.1646, 8/8 coherent). Attach auto-gate attempt-1 (07:21:07, `gate-20261214T232107Z-tp8gdn`) was **RED on D only**: `[4,4,4,4,4,24,27,27,27,27,27,27,27,61,61,66]` — max **66 > 64**, min 4, no 1–3, A/B/C/E/G green (same PPLs) → spurious. Lead **waived**; retry `--no-strict` at 07:21:53 re-ran the gate → **GREEN** (D 4–61, `gate-20261214T232153Z-tp8gdn`); row `tp8gdn` = `gate=GREEN` + waiver note; both gate dirs retained. **D-band rule fixed 07:2x** (retro-3 §13.5; `notes/38` §11; `scratch/numerics_gate.py` — fixed by moerepack): **fail only on <3 (corrupt 1–3); >64 = warning only** (late tie-flip; healthy seen 4–66; D varies run-to-run 24↔27, 61↔66). Not a numeric RED; no rows void.

**Parity vs llama.cpp yardstick (pp4096 2190 t/s → 4096/2190 = 1870.3 ms), both bases stated:** like-for-like **attach 0.986×** (1896.24 ms; gap ≈ 25.9 ms ≈ 30 t/s), **S2 0.987×** (1895.6 ms; gap ≈ 25.4 ms); against the older **1902 ms** base the S2 is **1.003×** (parity crossed on that basis — but 1902 was 32 ms above 4096/2190, so the like-for-like 0.987× is the honest statement). **pp512 1168 vs 857 = 1.36×** (attach prefill@512 1168.27 t/s; `tp8moe` 1167.0); **pp131072 1986 vs 1728 = 1.149×** (`tp8moe` 1969 = 1.14×). Ladder/churn not re-run on round-5 (decode unchanged; c1/c8 flat). Scoreboard now **20 rows / 37 cols**, last row `tp8gdn`.

**Provenance:** boot created 07:17:26 → ready 07:20:00; dedicated gate 07:20:24–07:21:07; attach attempt-1 07:21:07 (auto-gate RED) → retry 07:21:53 → row 07:22:52; S2 07:22:52–07:23:12; P1 07:23:13–07:25:25; teardown after (server left up for QM at 07:25; 0 containers / 0 live leases at 07:26). Engine sources: `07f9ce3d1c` (`wy_fast.py` + `gfx906_pin.py`; `git diff 07f9ce3d1c..HEAD -- csrc vllm tests` empty); `.so 66b8fb133cefd6a0…` unchanged (mtime 06:17), `_rocm_C ff928eb5…` unchanged; `bin_stale=0`, `csrc_dirty=0`, dirty `[]`; installed `vllm-0.1.dev12632+ga1b7c9e9d`.
Artifacts: `logs/tp8gdn/{gate.out,numerics-gdn.json,numerics-gdn.out,quick_probe.log,s2.log,p1.log,venue_addendum.md}`, `logs/ab/server-tp8gdn-8100.log{,.meta.txt,.kv.txt,.gate.json}`, `logs/quick_probe/gate-20261214T232107Z-tp8gdn/` (RED attempt) + `gate-20261214T232153Z-tp8gdn/` (GREEN retry), runs + trace above, scoreboard row `tp8gdn`; `notes/33` §17, `notes/37` rev 5.25, `notes/40_retro_3`.
### Q. Round-6 addendum — kernel-rewrite phase: T3 MoE w2 expert-loop + T2 QSA fulltail adopted (canonical row `tp8k6f`, 2026-12-15 08:5x–09:07)

**Verdict: ADOPTED (both levers), canonical row `tp8k6f`** — **21-var env** = 19-var `tp8gdn` + `VLLM_GFX906_MOE_W2_LOOP=16` (T3) + `VLLM_GFX906_QSA_PREFILL_FULLTAIL=1` (T2); **new binary epoch `b2`**: `.so 45e121a97a8c477959fb073640c3ce20ab0cb7c0e1a60ec3e73a446e7afa5054` (131,500,568 B, 08:47:51), `_rocm_C db821bb446dcf08258cfaf52267525eae0d5a145a3e4d72380806a40970e5b2a` (40,685,960 B, 08:45), `_C_stable 8ac5b949149dffaef8955bd4b00b54afee8631e1f90c216219b45334db87a952` (76,737,104 B), `_moe_C cc3d65da65eb432d9e1134c8460d981f9730a75523117e1f391ca24d337030a5` (22,963,640 B); installed `vllm-0.1.dev12648+g30f077142`; tree `428a312ace` (M-gate) ← `f5582a8af1` (QSA) ← `807ee3a83a` (w2) ← `30f0771429`; env_sha **`56563a5d`**; boot HEAD `428a312ace`; KV **536,707** (2.05×); Model loading 20.95 GiB/rank; gate GREEN 09:03:50; `bin_stale=0` / `csrc_dirty=0` / dirty `[]`; rollback backups `scratch/_C.abi3.so.{66b8fb13,a721d9e7,45e121a9}.bak`.

**The two levers (T3 + T2; T1/T4 closed negative):**
* **T3 — MoE w2 expert-loop** (`VLLM_GFX906_MOE_W2_LOOP=16`, csrc `moe.cuh`, commit `807ee3a83a` + M-gate `428a312ace`): one block loads the 128-row w2 tile once and walks CHUNK consecutive token blocks (reload only on expert change; K-loop stops at 3 real blocks instead of the padded 4th). Probe 3.516 → 2.166 ms/layer (−38.4 %); **in-engine op A/B (`torch.ops._C.ggml_moe_a8`, real w2 shape, M=4096, topk=10): 3905.2 → 2725.4 µs/layer = −30.2 % = −56.6 ms/48L (CH16), CH8 −54.0; BITWISE IDENTICAL** (sha256 `29b8c144…` over 104.86 M half). Standard harness w1 untouched (7088.6→7087.8), chain −55.7 ms/48L.
* **T2 — QSA sparse-prefill fulltail kernel** (`VLLM_GFX906_QSA_PREFILL_FULLTAIL=1`, Python-only, commit `f5582a8af1`): `_qsa_ft_prefill_kernel` (unmasked K/V loads, no block-table gather/validity clamps; 735 vs 1117 static instructions, 239 VGPR, 0 spills): 11.87–11.96 → 10.03–10.10 ms/layer = **−1.85 ms/layer = −22.2 ms/12L (1.18–1.19×)**, numerics max abs **3.05e-5** (the two unmasked steps are bitwise); e2e implied share ≈ −25…−27 ms (L1 −22.2, ≥100 % transfer incl. 3–5 ms interaction/warm).
* **T1 (GDN chunk_h) negative, closed**: 0 ms recovered — configs exhausted, 3 rewrites neutral/slower; dot wall 15 % of fp16 peak; two-level scan rejected on math+occupancy; GDN residual ≈74 ms is kernel-redesign-only. **T4 (decode glue fusion) negative, closed**: in-graph glue launch marginal 1.96 µs (not the 4.03–4.09 µs profiler duration) → real c1 glue ≈1.6 ms, epilogue-able ≈0.9 ms; best chain −0.405 ms c8 / 0 c1, best c1 epilogue −0.16 ms → far below gates; the big c8 item is the HC 4-row rejoin `torch.cat` (→ `notes/42` §9), not glue epilogues.

**Same-binary e2e pair (`.so b2`, tree `428a312ace`; control `tp8k6fo` 19-var / treatment `tp8k6f` 21-var):**

| metric | `tp8k6fo` (control) | **`tp8k6f`** | Δ |
|---|---:|---:|---:|
| c1 ms | 17.971 | **17.942** | −0.03 (noise) |
| c8 ms | 51.580 | **51.670** | +0.09 (noise) → **PASS** |
| agg t/s | 155.099 | 154.829 | −0.17 % (noise) |
| **prefill_4096 t/s** | 2158.765 | **2260.634** | **+101.9 (+4.72 %)** |
| TTFT@512 ms | 438.809 | **433.310** | −5.5 (−1.25 %) |
| TTFT@4096 ms | 1897.382 | **1811.881** | **−85.5 (−4.51 %)** |
| **S2 ms** | 1895.0 (1897.1/1892.9) | **1813.25** (1813.4/1813.1; 2258.9 t/s) | **−81.75 (−4.31 %)** |
| **P1 ms** | 66,035.5 (66,009.3/66,061.7) | **63,230.2** (63,201.7/63,258.7; 2073.0 t/s) | **−2,805.3 (−4.25 %)** |

`tp8k6fo` ≡ `tp8gdn` within ±0.1 % (c1 17.97 vs 17.96, c8 51.58 vs 51.53, prefill 2158.8 vs 2160.1, S2 1895.0 vs 1895.6, P1 66,035.5 vs 66,009.6) → **no rebuild drift on epoch b2**. Acceptance (pre-registered same-binary rule: ΔS2 ≤ −55 ms, c8 band, ΔP1): **ΔS2 −81.75 ms, Δc8 +0.09 (noise), ΔP1 −2,805.3 ms → ALL PASS; ADOPT BOTH.** vs `tp8gdn`: prefill +4.66 % / TTFT@4096 −84.36 ms; S2 −82.35 ms; P1 −2,779.4 ms.

**Diagnostic first-attempt pair (`.so a721d9e7`, before the M-gate) — the c8-M=8 trap:** `tp8k6off` (19-var control): 17.991 / 51.559 / 155.162 / 2162.143 / 436.908 / 1894.417 / S2 1895.2 / P1 66,005.15. `tp8k6` (21-var, **un-gated** w2 loop): first attach 00:36:01 — c1 18.005, **c8 53.665 (agg 149.073; +2.08 ms)**, prefill 1544.696 / TTFT@4096 2651.655 (**JIT-polluted**, +757 ms); warm re-attach 00:39:51 — c1 17.967, c8 **53.643**, prefill 2267.821 / 1806.139, TTFT@512 433.807; S2 1811.35, P1 63,187.9. **Root cause:** `_gguf_moe_mmq_min_tokens()` = 5 → **c8 decode (M=8) takes the MMQ `ggml_moe_a8` path** → the w2 loop's grid at M=8 collapses to ~100 programs (vs two-phase ~1480) → latency-bound +34.4 µs/layer = +1.65 ms/48L (+2.08 ms c8). **Fix `428a312ace`:** gate the loop to `n_tokens >= 128` (equivalently `ncols_y >= 1280`) → M=8 stays old two-phase byte-for-byte (M=8 88.3 vs 88.0 µs, bitwise `2aeef882…`), M=512 664.5→620.6, M=4096 3905.4→2726.6 (all bitwise) → **c8 restored (51.67)**. This is the **§13.6 lesson**: a kernel that only shows up for M≥5 can be a decode-tier regression — gate on M and check c8 at the same time.

**JIT caveat (first attach of a fresh process):** the first >512-row prefill pays a one-time Triton compile of the fulltail kernel (~757 ms). The gate's teacher-forced prompts are 512/384 rows → narrow path → the gate does **not** warm it; `tp8k6` 00:36:01's prefill cell (1544.7 t/s / 2651.66 ms) is **JIT-polluted, not a regression**; clean numbers are the warm re-attach (2267.8 / 1806.1) and `tp8k6f` (2260.6 / 1811.9). The harness now runs a `warmup_4096` (4096-token prefill, max_tokens=1) before the attach probe; keep it (or use S2/warm attach as the prefill cell) and tag first attach rows with a `jit` note.

**T2's L1 gate miss, adopted on the pre-registered S2 arm:** T2's L1 was **−22.2 ms/12L vs the ≥ −25 ms gate** (a miss); it was adopted because the pre-registered e2e rule (`treatment S2 ≤ control S2 − 55 ms`) was met by **ΔS2 −81.75 ms = 30× cell noise** (and the combined T3+T2 gain is consistent across S2/P1/prefill). Per retro-3 §13.5 this is recorded as an L1-gate miss adopted on the S2 acceptance arm, not as an L1 pass.

**Parity — prefill parity CROSSED:** pp4096 **2260.6 / 2190 = 1.032×** (1811.88 ms vs 4096/2190 = 1870.3 ms → **58.4 ms faster**); S2 **2258.9 / 2190 = 1.031×**; P1 **2073.0 / 1728 = 1.20×**; pp512 **1181.6 / 857 = 1.38×** (TTFT@512 433.31 ms); decode 1.21/1.29/1.42× on the `tp8final` basis. c8 51.5–52.5 band across rows. Ladder/churn not re-run on round-6 (decode unchanged within noise; c8 band checked).

**`--check` re-pin:** the pin moves to **`tp8k6f`** (c1 17.942 ±2.5 %, c8 band **50.8–53.0** ms (agg 150.9–157.5), prefill_4096 **2260.634 ±2.5 % (2204.1–2317.1)**, TTFT@512 **433.31 ±2.5 %**); re-pinned in `bench/quick_probe.py` by lead at 09:10. **Rows that now fail by design:** `tp8gdn` (2160.07), `tp8k6fo` (2158.77), `tp8moe` (2137.9), `tp8hc` (2118.7), `tp8repack` (2090.7), `tp8final` (2004.7) — prefill 2–7 % low; **`tp8k6` (warm 2267.8) passes prefill but fails the c8 band (53.64)** — good separation. The archived `docs/gfx906-notes/tools/quick_probe.py` copy + self-test are synced in the same docs close-out.

**Provenance / artifacts:** boot created 08:59:03 → gate GREEN 09:03:50 (`logs/quick_probe/gate-20261215T010350Z-tp8k6f`) → attach 09:04:49 → S2 09:05:10–09:05:3x → P1 09:05:10–09:07:2x → teardown after; 0 containers / 0 live leases at 09:09. Build logs `logs/k6_moe_build.log` (`BUILD_EXIT=0`, 08:09:26) + `logs/k6_moe_build2.log`; binaries/backups as above. Scoreboard **25 rows / 37 cols** (last rows `tp8k6off` / `tp8k6` cold / `tp8k6` warm / `tp8k6fo` / `tp8k6f`; `tp8k6f` row 25). Artifacts: `logs/tp8k6f/{gate.out,numerics-k6f.json,quick_probe.log,s2.log,p1.log,measure.out,venue_addendum.md}`, `logs/tp8k6fo/*`, `logs/tp8k6/*`, `logs/tp8k6off/*`, `logs/reval2/tokens-k6f-*` / `tokens-k6fo-*`, `logs/ab/server-tp8k6{f,fo,off,}-8100.log*`, `logs/quick_probe/gate-20261215T0{02409,03501,05328,10350}Z-*`, runs `results/2026-12-15/l3/20261215T010449Z-tp8k6f-s2` / `…010510Z-tp8k6f-p1`, traces `…20261215T010449454797-attach-428a312ace5e.json` / `…T005426877311-attach-428a312ace5e.json`; detail `notes/50` (round-6), `notes/49` §8.2, `notes/37` rev 5.25+.

**Correction (round-7):** the round-6 suggestion that the batch-8 PPL set shift was a QSA-fulltail effect is **withdrawn**: batch-8 PPL is stochastic at near-tie tokens — the same 21-var env, greedy, same prompts differ between `tp8k6f` and `tp8k7fo` (`tp8k6f` [1.077, 1.188, 1.052, 1.11, 1.059, 1.064, 1.054, 1.181], `tp8k7hc` [1.118, 1.092, 1.096, 1.169, 1.086, 1.087, 1.138, 1.158, 1.147, 1.23, 1.199, 1.108, 1.129, 1.178, 1.094, 1.148]). Deterministic checks = **prompt_ppl 1.2318803027669676** and **batch1 [1.119467, 1.119467]** (printed 1.1195); the batch-8 *set* is a health check, not a fingerprint (notes/38 §11/§12/§13.11).

### Q. Round-7 addendum — c8 HC chunk-rejoin fixed by out-param HC mix adopted; w1 withheld; AR aborted (canonical row `tp8k7hc`, 2026-12-15 10:2x–10:52)

**Verdict: canonical row `tp8k7hc`** — **22-var env** = 21-var `tp8k6f` env + `VLLM_QWEN4EXP_HC_MIX_OUT=1` (HC only; **w1 withheld**, **AR not measured**); **new binary epoch `b3`**: `.so bf98202199a5c66e…` (131,716,624 B, 10:08:37), `_rocm_C aff1dccc…` (40,855,160 B, 10:06:27), `_C_stable 91d6dec6…`, `_moe_C dcf94f2b…`; installed `0.1.dev12670+g5e7343346.rocm714`; kernel commit `5e73433462` (HC out-param) on `4f16dd6f03`, docs-only `b34dc56dd8` at the canonical boot; env_sha **`836f9f04`**; boot HEAD `b34dc56dd8`; KV **537,151** (2.05×); Model loading 20.95 GiB/rank; gate GREEN **10:48:49**; `bin_stale=0`, `csrc_dirty=0`, dirty `[]`; b2 `45e121a9` backed up (`scratch/_C.abi3.so.{66b8fb13,a721d9e7,45e121a9,bf982021}.bak`).

**Same-binary pair on `b3` (control 21-var `tp8k7fo` / diagnostic 23-var `tp8k7f` / canonical 22-var `tp8k7hc`):**

| metric | `tp8k7fo` (control) | `tp8k7f` (w1+HC diag) | **`tp8k7hc` (canonical)** | Δ `tp8k7hc` vs control |
|---|---:|---:|---:|---:|
| c1 ms | 17.908 | 17.927 | **17.892** | −0.016 (flat) |
| c8 ms | 51.662 | 50.247 | **49.889** | **−1.773 ms (−3.43 %)** |
| agg t/s | 154.853 | 159.213 | **160.356** | **+5.503 (+3.55 %)** |
| prefill_4096 t/s | 2257.435 | 2226.686 | **2260.342** | +0.13 % (flat) |
| TTFT@512 ms | 432.845 | 435.18 | **432.708** | −0.14 (flat) |
| TTFT@4096 ms | 1814.449 | 1839.505 | **1812.115** | −2.33 (flat) |
| S2 ms | 1811.95 (1812.6/1811.3) | 1841.0 (1839.9/1842.1) | **1811.9** (1811.6/1812.2) | **−0.05 (flat)** |
| P1 ms | 63,149.25 (63,126.8/63,171.7) | 63,985.8 (63,961.8/64,009.8) | **63,184.95** (63,154.6/63,215.3) | +35.7 (+0.06 %, noise) |

Control validity: `tp8k7fo` ≡ `tp8k6f` within ±0.5 % on every cell → **no rebuild drift on b3**; KV 536,707 (control) / 537,151 (k7f, k7hc) — within boot spread ±0.6 % → HC_MIX_OUT is zero-memory.

**Track B — c8 HC 4-row chunk-rejoin (ADOPTED, `5e73433462`):** at padded width 8, rows 5–8 split into two 4-row fused calls + 3 `torch.cat` per mix; 96–97 mixes/step → 1.25 ms of cats (T4 trace 1.27 ✓). **P1 out-param csrc** (`qwen4exp_hc_down_vec_kernel` takes `half* inj_out`; chunks write in place, no cat; kernels/math unchanged → **bitwise**, zero memory, prefill untouched): c8 **−1.773 ms** vs control (49.889 vs 51.662), agg +3.55 %, c1 flat; kills the 96–97×3 cats (1.25 ms) minus the out-param/sync overhead. Rejected: P4 q8 single 8-row (−2.86 ms L1 but +0.69 GiB/rank → KV ~485k / −9.7 %, non-bitwise), P3 fp16 spill fix, P2 empty+copy_; L1 breakdown `notes/42` §13.1.

**Track A — MoE w1 expert-loop (WITHHELD, `a96adcbbb3`, default-OFF, NOT in canonical env):** op-level A/B **−61.8 ms/48L** at M=4096 uniform (7109→5820.8 µs/layer, −18.1 %; skew16 −25.4 %; all bitwise), **but e2e sign reversed**: `tp8k7f` vs control → prefill 2257.4→2226.7 t/s (**+25.1 ms TTFT@4096**), **S2 +29.05 ms (+1.60 %)**, P1 +836.55 ms (+1.32 %) — routing shape excluded (5 routings all −18…−25 %; expert-runs/chunk ≤ ~2.1), call/layout identity verified; not verified (needs w1-ON trace): either in-forward w1 runs 7.6–11.3 ms/layer (loses its isolated advantage) or the rest of prefill is ~7 % slower; leading hypothesis: the loop's un-pipelined 26.1 KB weight-tile loads lose the two-phase baseline's register-prefetch latency hiding in forward context (in-flight TP8 all-reduce); round-8: trace `moe_q8_0_w1_loop` in a w1-ON boot, then K-chunk prefetch or a 128+64 two-phase no-padding tile. Detail `notes/33` §20/§20.1, `notes/51` §5.1.

**Track D — AR push/lazy (ABORTED, no row):** lazy push-AR init (`e6369740d8`) fixed the load regression (load witness normal **165.2 s** vs 178 s eager; PLE line once at 10:57:30) — but the boot **hung at engine startup/capture** (shm_broadcast stall 10:58:29) → `tp8k7ar` (24-var = 21 + `CUSTOM_AR_PUSH=1` + `CUSTOM_AR_PUSH_LAZY=1`) never served, **AR not measured**; AR data-only in `notes/45` §11.8 (round-8 plan: explicit lockstep `force_ready()` after load on all ranks before KV/capture, replace object collective with per-rank broadcast or filesystem handle exchange; push stays default-OFF). The `tp8k7ar` dir/evidence retained (`logs/tp8k7ar/`, `log` witness).

**Track C — QSA HIP (scoping only):** H1 **negative**, H2 **conditional GO for round-8** (design/microbench only; no engine change in round 7; see `notes/49`/`notes/51` §3/§5.2).

**Parity:** pp4096 **2260.3/2190 = 1.032×**; S2 **1.031×**; P1 **2073.0/1728 = 1.20×** (P1 prefill = 131072/63.185 = 2074.4); pp512 **1183.2/857 = 1.38×** (TTFT@512 432.708 ms); **c8 agg 160.356/141.238 = 1.13×** vs the two-flag control. Decode unchanged on `tp8k7fo`/`tp8k7hc` except the HC c8 win; prefill flat (k7hc 2260.34 vs control 2257.44). Ladder/churn not re-run in round 7.

**`--check` re-pin:** pin moves to **`tp8k7hc`** (c1 17.892 ±2.5 %, c8 band **49.2–50.9 ms** = agg 157.2–162.6, prefill 2260.342 ±2.5 % = 2203.8–2316.9, TTFT@512 432.708 ±2.5 % = 421.9–443.5); `bench/quick_probe.py` re-pinned 11:01. Validated: `tp8k7hc` rc=0; **`tp8k7f` rc=0** (diagnostic row sits inside the windows by design: 17.927 / 50.247 / 159.213 / 2226.686 / 435.18); **`tp8k7fo` and `tp8k6f` fail the c8 band by design** (51.662 / 51.670 vs 49.2–50.9); `tp8k6fo`/`tp8gdn`/… fail prefill. Archived `docs/gfx906-notes/tools/quick_probe.py` copy syncs in the same docs close-out.

**Provenance / artifacts:** boot created 10:44:00 → gate GREEN 10:48:49 → attach 10:49:47 → S2 → P1 (10:52) → teardown; 0 containers / 0 live leases at 11:03. Scoreboard **28 rows / 37 cols** (last rows `tp8k7fo` / `tp8k7f` / `tp8k7hc`; `tp8k7hc` row 28). Artifacts: `logs/tp8k7hc/{gate.out,numerics-k7hc.json,quick_probe.log,s2.log,p1.log,measure.out,venue_addendum.md}`, `logs/tp8k7fo/*`, `logs/tp8k7f/*`, `logs/tp8k7ar/`, `logs/ab/server-tp8k7{hc,fo,f}-8100.log*`, traces `…20261215T024947351658-attach-b34dc56dd809.json` / `…T022430357866-attach-5e73433462c7.json` / `…T023333884385-attach-5e73433462c7.json`, runs under `results/2026-12-15/l3/*tp8k7*`; `notes/51` (round-7 record), `notes/42` §13, `notes/33` §20, `notes/45` §11.8, `notes/37` rev 5.27+.

### Q. Round-8 addendum — w1 128+64 split + HC_FAST decode kernels + QSA-HIP prefill ADOPTED (FINAL canonical row `tp8k8qhipf`, 2026-12-15 11:5x–14:05)

**Verdict: FINAL canonical row `tp8k8qhipf`** — b6, **25 vars** = 24-var `tp8k8fast2` env + `VLLM_GFX906_QSA_PREFILL_HIP=1` (QSA-HIP H2 **PASS**: prefill 2376.5→**2436.8** +2.54 %, S2 1727.25→**1683.15** −2.55 %, P1 60,510.1→**58,762.4** −2.89 %). The b5 24-var **`tp8k8fast2`** is the QSA-off base: 24-var = 22-var `tp8k7hc` env + `VLLM_GFX906_MOE_W1_LOOP=192` (w1 128+64 two-phase split, gate `ncols_y >= 2048` ⇔ M≥2048) + `VLLM_QWEN4EXP_HC_MIX_FAST=1` (HC decode kernels).

**Binary epochs:** **b5** `.so b87f2ebbde25…` (131,919,296 B, 12:35:18), `_rocm_C 08a1f5cf…` (41,550,768 B, 12:33:08), `_C_stable c2db22e5…`, `_moe_C b3c5c9d7…`, `vllm-0.1.dev12702+gcc5d4abd2.rocm714`, anchor `cc5d4abd27` (b5 = b4 + C `064d73d5fa` + A+B `38336d9511` + QSA-HIP `3771e5c6ab` + hc `ad93e09ac2`); **b6** `.so ba42c70efdfc…` (`ba42c70efdfccf0f6a3b1120e33c7c050e2df44efabe1d10713667d4b30ef9e2`, 131,919,304 B, 13:45:44), `_rocm_C 32862d7634…` (`32862d76340eb20490572c8c7752b69728182d7256648dcbbdec17b0294af84d`, 41,578,432 B, 13:43:36), anchor `c2d3f60a7e` (= b5 sources + int64 QSA fix `130a16aefd`: `csrc/rocm/qsa_prefill_hip.cu` + `vllm/models/qwen4_exp/amd/ops/qsa.py`; `vllm-0.1.dev12714+gc2d3f60a7.rocm714`), builds `logs/k8_build_b5_r2.log` (12:35:21) / `logs/k8_build_b6.log` + `logs/k8_build_b6_driver.log` (13:45; **duplicate build overlapped ~25 s → log garbled, `BUILD_EXIT=0` per driver/post-build; validated by b6 in-engine/geom probes + pair controls ≡ `tp8k8fast2` ±0.5 %**); b4 `.so ca83e707ed76…` (131,757,272 B, 11:46), `_rocm_C 3d4374b5…`; backups `scratch/_C.abi3.so.{66b8fb13,a721d9e7,45e121a9,bf982021,ca83e707,b87f2ebb,ba42c70e}.bak` + `_rocm_C.abi3.so.{3d4374b5,08a1f5cf,32862d76}.bak`. **Tree provenance:** `tp8k8fast2` boot tree `27442c24ce` = b5 anchor `cc5d4abd27` + b6 int64 fix `130a16aefd` + docs → its `bin_stale=1`/`csrc_dirty=1` is a **tree-ahead artifact** (QSA flag off), `dirty=1` = docs edit in flight committed `0f218126eb` 11 s after; `tp8k8df` clean (`0/0/0`); `tp8k8dall` `dirty=1` docs only; `tp8k8fast`/`tp8k8w1f`/`tp8k8w1fo` `bin_stale=1`/`csrc_dirty=1` tree-ahead (b6 int64 / QSA-HIP / w1; flags off) — same artifact as round-6/7. **b6 pair:** `tp8k8qhipfo` boot tree `ec447350fe` (docs-only, same engine tree as `7127bf453a`; diff = docs provenance patch only; `git diff 27442c24ce..ec447350fe -- csrc vllm tests` empty), `tp8k8qhipf` boot tree `92875c16ce` (docs-only; `git diff 92875c16ce..HEAD -- csrc vllm tests` empty); both `bin_stale=0`/`csrc_dirty=0`/`dirty=0`, KV 537,151, load 158.76–158.78 s, Model loading 20.95 GiB/rank, capture FULL 2/2 then 8/8.

**Three round-8 levers (all adopted):**
1. **w1 128+64 two-phase split** (`VLLM_GFX906_MOE_W1_LOOP=192`, `76172037d4`; `moe.cuh` only; no row padding; gate M≥2048) — round-7's w1 loop was +12 % slower in-forward (trace: two-phase **6.85 ms/layer** vs loop **7.65 ms/layer**, +38.8 ms/pfill; isolated loop 5.82 → +31 % in-forward), confirming round-7's op-vs-e2e reversal (§13.9). b4 pair `tp8k8w1fo` (22-var) → `tp8k8w1f` (23-var): c1 17.947→17.980 (+0.03), c8 49.693→50.041 (+0.35 noise), prefill 2260.75→**2375.754** (+5.09 %; TTFT@4096 1811.788→**1724.084**, −87.7 ms), **S2 1811.8→1728.5 (−83.3 ms, −4.60 %)**, **P1 63,207.8→60,489.5 (−2,718.3 ms, −4.30 %)** → **PASS, ADOPTED**; control ≡ `tp8k7hc` ±0.1 %. `tp8k8w1fo`'s first attach (03:54:24Z, c1 18.519/t512 456.15/c8 50.709) was polluted by concurrent CPU work (`logs/tp8k8w1fo_polluted/`; gate GREEN; not a row) → clean warm re-attach 03:58:42Z is the control row.
2. **HC_FAST decode kernels** (`VLLM_QWEN4EXP_HC_MIX_FAST=1`, `ad93e09ac2`; `_native_hc_mix` chunk=8 for rows==8 only; `qwen4exp_hc_down_fast_kernel<8>` 2 rows/CTA half2 + `qwen4exp_hc_up_gate_fast_kernel<8>`; rows 1–7 unchanged → c1..c4 bitwise, prefill untouched) — attribution: c8 HC block 11.48 ms (23 % of c8 step), ~150 GB/s effective; norm launch ×2 (8.5 µs flat), down instruction-issue bound (55 µs), up shfl 9.2 µs + epilogue 8 µs. Op A/B on b5: canonical 2×4 out-param **117.74 → FAST-on single-8 58.58 µs/mix** = **−59.17 µs/mix = −5.68 ms c8**; shipped single-8 162.88; numerics rows 1–4 bitwise, rows=8 block_input **rel 9.9e-5** (max 9.8e-4), injection **rel 4.9e-4** (max 3.9e-3), up rel 1.5e-6; FAST-off single-8 vs 2×4 bitwise; **KV identical 537,151**. Rejected P4 q8 8-row: −2.86 ms vs cat baseline only, incremental −1.6 ms vs P1 banked, +0.69 GiB/rank → KV ~485k (−9.7 %), non-bitwise (`notes/42` §14.1). b5 pair `tp8k8df` (23-var) → `tp8k8fast` → clean `tp8k8fast2` (24-var): **c8 50.609→44.717 (−5.892 ms, −11.64 %)**, **agg 158.075→178.903 (+13.18 %)**, c1 +0.02, prefill −0.04 %, t512 −0.07 %, S2 −0.05 %, P1 +0.05 % (flat) → **PASS, ADOPTED**. `tp8k8fast`'s P1 rep0 66,858.7 ms was a transient outlier (rep1 60,505.4; HC_FAST inert at prefill rows >8) → `tp8k8fast2` clean P1 60,473.75.
3. **QSA-HIP prefill** (`VLLM_GFX906_QSA_PREFILL_HIP=1`, `3771e5c6ab` + int64 `130a16aefd`; default OFF) — H2 HIP kernel **5.773–5.81 ms/layer vs Triton fulltail 10.082 = 1.73–1.75×, −4.31 ms/layer = −51.7 ms/12L**, numerics 4.657e-5 (= Triton). b6 pair `tp8k8qhipfo` (24-var) → `tp8k8qhipf` (25-var): see the QSA table below → **PASS, ADOPTED, canonical `tp8k8qhipf`**.

**b6 QSA-HIP pair (same b6 binary, anchor `c2d3f60a7e`; control `tp8k8qhipfo` 24-var → treatment `tp8k8qhipf` 25-var):**

| metric | `tp8k8qhipfo` (24-var ctrl) | **`tp8k8qhipf` (25-var FINAL)** | Δ |
|---|---:|---:|---:|
| c1 ms | 17.922 | **17.947** (17.95) | +0.025 (+0.14 %, flat) |
| c8 ms | 45.009 | **44.911** (44.91) | −0.098 (−0.22 %, flat) |
| agg t/s | 177.742 | **178.130** (178.1) | +0.39 (+0.22 %) |
| **prefill_4096 t/s** | 2376.481 | **2436.795** (2437) | **+60.31 (+2.54 %)** |
| TTFT@512 ms | 429.710 | **430.465** (430.5) | +0.76 (+0.18 %, flat) |
| TTFT@4096 ms | 1723.557 | **1680.897** (1680.8) | **−42.66 ms (−2.48 %)** |
| **S2 ms** | 1727.25 (1728.37/1726.10) | **1683.15** (1679.81/1686.49; 2433.5 t/s) | **−44.10 ms (−2.55 %)** |
| **P1 ms** | 60,510.1 (60,480.82/60,539.43) | **58,762.36** (58,717.8/58,806.92; 2230.6 t/s) | **−1,747.74 ms (−2.89 %)** |
| KV | 537,151 | 537,151 | identical |

QSA leg: **ΔTTFT@4096 −42.66 ms / ΔS2 −44.10 ms (−2.55 %) / ΔP1 −1,747.7 ms (−2.89 %) / prefill +2.54 %; c1 +0.03, c8 −0.10 noise, t512 +0.8 ms (+0.19 %)** → **PASS**; b5→b6 flatness (qhipfo vs fast2): c1 0.00 %, c8 +0.65 % (spread 44.72–45.48–45.01 band), prefill +0.18 %, S2 −0.07 %, P1 +0.06 % → **no b6 drift** (the QSA int64 fix is prefill-only; c8 shift is band spread). Rows: `tp8k8qhipfo` attach utc `2026-12-15T05:52:56Z`, env_sha `5d544910`, bin `ba42c70efdfc`, trace `results/quick_probe/20261215T055256243251-attach-447350febf.json`; `tp8k8qhipf` attach utc `2026-12-15T06:01:08Z`, env_sha **`b5a6ec11`**, bin `ba42c70efdfc`, trace `results/quick_probe/20261215T060108529789-attach-92875c16ce39.json`; runs `results/2026-12-15/l3/20261215T055256Z-tp8k8qhipfo-s2` / `…055316Z-…-p1`, `…060108Z-tp8k8qhipf-s2` / `…060128Z-…-p1`.
**Gate (both b6 boots GREEN first attempt):** `tp8k8qhipfo` 13:52:01 (`gate-20261215T055202Z-tp8k8qhipfo`; prompt 1.2318803027669676, batch1 [1.1195, 1.1195], batch8 [1.079, 1.087, 1.202, 1.125, 1.075, 1.161, 1.189, 1.106]×2, D [4×4, 24×12], E coherent); `tp8k8qhipf` 14:00:14 (`gate-20261215T060014Z-tp8k8qhipf`; prompt + batch1 bitwise identical, batch8 [1.106, 1.225, 1.2, 1.132, 1.173, 1.102, 1.127, 1.152]×2 healthy, D [4×4, 22,22,24,24,27×6, 66,66] with a **recorded late-tie-flip warning 66,66** — >64 warning only, §11/§13.5; E coherent). **Correction: the auto-generated row notes for `tp8k8qhipfo`/`tp8k8qhipf` say "E red → re-run once same boot" — that is erroneous for both b6 rows (single gate dir each, GREEN first attempt, E coherent); QM rewrites the notes. **Only 2 of the 6 clean b5/b6 boots were E-red-once: `tp8k8df` 12:43:40 stream 5 space×12 and `tp8k8fast` 13:20:38 stream 1 space×12 (retry GREEN); `tp8k8fast2`/`tp8k8dall` clean; 0 of 6 b4/b3 boots.** Rule §13.12; round-9 recalibrate E + N=20 stress (`notes/31`). **HIP witness:** `QSA prefill: HIP kernel active (gfx906 qsa_prefill_hip; rows=4096 …)` ×8 ranks, fallback 0; warm-up 4096 = 1707.1 ms (no JIT at attach; §13.8).

**C/A/B decode leg — WITHHELD (`tp8k8dall`, 27-var = 23-var + `GDN_DEC_V2_T8=1;GDN_GROUPED_MV=1;QSA_QKV_MV=1` + `QSA_PREFILL_HIP=1` inert; env_sha 69882524):** c1 17.907 / c8 **45.719** / agg 174.982 / prefill 2375.756 / t512 430.826 / S2 1726.2 / P1 60,490.55 → decode leg −4.89 ms / −9.66 % (c8), +10.7 % agg; withheld. `tp8k8cmvf` (26-var GDN C + HC_FAST): **GPU memory fault** — `fused_sigmoid_gating_delta_rule_gfx906_mtp_v2_kernel<c10::Half,float,int>` grid [1536,6], **T=6 not swept** → HSA fault → EngineDeadError → dead boot, no row (§13.15). `tp8k8hc6` (QSA-HIP first attempt): **32-bit token-base crash** on engine pooled-KV geometry → fixed by int64 `130a16aefd` (§13.13/§13.14); dead boot, no row. `tp8k8mtp`: MTP profile meta only (no scoreboard row; c1/c2 ~74.9/78.2; c8 negative; gate D-only upper-bound; canonical unchanged; `notes/41` §8, `notes/99`); `mtpwt` not run.

**Parity at `tp8k8fast2` (b5, QSA-off 24-var):** pp4096 **2372.2/2190 = 1.083×**; S2 **1.082×** (2369.8/2190); P1 **1.254×** (2167.4/1728); c1 **1.21×** (21.645/17.924 = 1.208; llama c1 46.2 t/s = 21.645 ms); **c8 agg 178.90/141.5 = 1.264×** (llama 8-stream pure agg yardstick 141.5); pp512 **1185.8/857 = 1.38×**; TTFT@4096 1870.3/1726.64 = **1.083×** like-for-like (1902/1726.64 = 1.10× older base — both stated).
**Parity at FINAL canonical `tp8k8qhipf` (b6, 25-var, QSA-HIP ON):** prefill **2436.8/2190 = 1.113×**; S2 **2433.5/2190 = 1.111×**; P1 **2230.6/1728 = 1.291×**; c1 **21.645/17.947 = 1.206×** (55.71/46.2 = 1.206×); **c8 agg 178.13/141.5 = 1.259×**; pp512 **1189.4/857 = 1.388×**; TTFT@512 ≈ **1.39–1.40×** (597.4/430.5 = 1.388×); TTFT@4096 **1902/1680.9 = 1.132×** vs older 1902 ms base / **1870.3/1680.9 = 1.113×** like-for-like. **All three levers together: c1 21.484→17.947 (1.20× vs fixed-base control / 1.206× vs llama 46.2), c8 56.642→45.009→44.911 (agg 141.24→178.13, 1.26× vs control), prefill 1668.3→2436.8 (1.46× vs control), TTFT@4096 2455.2→1680.9.** Ladder/churn not re-run in round 8.

**`--check` re-pin (FINAL; lead's edit, committed `94af09e502` + `bench/quick_probe.py` REF/self-test):** pin → **`tp8k8qhipf`**: c1 **17.95 ±2.5 % (17.50–18.40)**; c8 band **43.8–45.6 ms** (agg **175.4–182.6**); prefill_4096 **2437 ±2.0 % (2388.3–2485.7)** — deliberate ±2.0 % so QSA-off rows (2372–2376.5) fail the floor by design; TTFT@512 **430.5 ±2.5 % (419.7–441.3)**. Validation: **`tp8k8qhipf` rc=0**; **`tp8k8qhipfo` fails prefill (2376.5 < 2388) → rc=1 by design**; `tp8k8fast2`/`tp8k8fast` fail prefill (QSA off → rc=1); `tp8k8df`/`tp8k8w1f`/`tp8k8dall` fail c8 (50.609/50.041/45.719 → rc=1); `tp8k8w1fo`/`tp8k7hc`/… fail c8 or prefill; self-test 120/120. (Intermediate target `tp8k8fast2` 17.920 ±2.5 % / prefill 2372.242 ±2.5 % was superseded by the QSA patch.) Pin edit = lead at close (`bench/quick_probe.py` + `docs/gfx906-notes/tools/` + README); archived tools copy at prepared pass still showed the round-7 pin — sync in close-out and verify it now reads `tp8k8qhipf` bands.

**Provenance / artifacts:** `tp8k8qhipf` boot created ~13:55 → warm-up 13:59:33 → gate GREEN 14:00:14 → attach 14:01:08 → S2 14:01:08–14:01:2x → P1 14:01:28–14:04 → teardown; 0 containers / 0 live leases at ~14:05. **Scoreboard 37 rows / 37 cols** (36 `tp8k8qhipfo`, 37 `tp8k8qhipf`). Artifacts: `logs/tp8k8fast2/*`, `logs/tp8k8df/*`, `logs/tp8k8fast/*`, `logs/tp8k8dall/*`, `logs/tp8k8w1fo/*` + `_polluted/`, `logs/tp8k8w1f/*`, `logs/tp8k8cmvf/`, `logs/tp8k8hc6/`, `logs/tp8k8qhipfo/*`, `logs/tp8k8qhipf/*`, `logs/ab/server-tp8k8*-8100.log*`, `logs/quick_probe/gate-20261215T0{43526?…}` — round-8 gate dirs `logs/quick_probe/gate-20261215T0{35326,40636,44340,44425,45236,52038,52120,53307,55202,60014}Z-*`; runs `results/2026-12-15/l3/*tp8k8*`; traces in row lines; `notes/42` §14, `notes/33` §20.2/§20.3, `notes/46` §11.5, `notes/49` §10, `notes/51` §6/§7, `notes/38` §13.12–§13.16, `notes/31` (E-red).

### Q. Artifacts

* `logs/tp8final/metrics.json`, `tables.txt`, `numerics-final.json`, `tokens-final-c{1,8}.json`, `ppl-b{1,8}.log`, `churn.log`, `run.log`
* `results/2026-12-14/l3/*-tp8final-*` and `results/2026-12-15/l3/*-tp8final-*`; `results/mixed/tp8final-churn/<ts>/results.json`; `results/scoreboard.csv` row `tp8final`; `results/quick_probe/20261214T201217816499-attach-551bce3909b0.json`
* `logs/ab/server-tp8final-8100.log{,.meta.txt,.kv.txt}`; `logs/tp8final/teardown.txt` (manual teardown 04:12:45; containers [], rocm 0 %, 0 live leases, port 8100 closed)
* `logs/tp8final/quick_probe.log`, `logs/tp8final/analyze.out`; `results/quick_probe/20261214T201217816499-attach-551bce3909b0.json`
* Generated 2026-12-15 04:17 CST from `logs/tp8final/metrics.json`.

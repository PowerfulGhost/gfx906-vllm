# 11b — llama.cpp `gfx906-opt` reference baseline on Q8_0 (our own measurement)

Status: **in progress** (bench tiers running); numbers below are filled from
`results/2026-12-13/llamacpp/<run-id>/metrics.json` only.

## 1. What is being measured and why

The llama.cpp fork (`gfx906-opt` @ `9e8fd6141`, tree `45c604ba9`) is the reference
implementation of every technique catalogued in
[02_llamacpp_catalogue.md](02_llamacpp_catalogue.md). Its published numbers were measured
on **UD-Q4_K_XL** (103.7 GiB), not on our target Q8_0 (191 GB), so we cannot use them as
the yardstick. This note is that yardstick, measured with the fork's own binaries and
deployment config on the same hardware.

Artifacts:

```
results/2026-12-13/llamacpp/<run-id>/{cmd.txt,stdout.log,metrics.json,env.json}
results/2026-12-13/llamacpp/<run-id>/q8_bench.csv        # external kernel bench, if run
results/golden/llamacpp_<prompt>.json                    # greedy parity goldens
```

Every number below is produced by `bench/llamacpp_ref.py` through `bench/runner.py`;
`metrics.json` carries the exact `cmd`, the docker image id, the `rocm-smi`
clocks/temps/power before and after, and the env hash.

## 2. Exact configuration (the fork's deployment recipe, T13)

```bash
# inside docker image mixa3607/rocm-gfx906:7.14-complete-20260802001858
#   id sha256:622c0258...  (recorded in env.json)
HSA_FORCE_FINE_GRAIN_PCIE=1     # mandatory: without it the custom AR falls back to RCCL
GFX906_TP_SIZE=2                # one Meta device per 2 cards -> 4 pipeline stages
LD_LIBRARY_PATH=<build>/bin:/opt/rocm/lib
<build>/bin/llama-bench \
    -m models/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
    -ngl 99 -fa on -ctk f16 -ctv f16 -b 16384 -lm mmap \
    -sm tensor -ub 1024 \
    -p <list> -n <list> -d <list> -r <reps> -o csv
```

Build: `/home/powerfulghost/qwen38-flash-next/builds/9e8fd6141/bin` (commit
`9e8fd61416a9aba3e42a502be4a3f1e2951971b3`, tree `45c604ba92`, built 2026-11-26 with
HIP/ROCm, `GPU_TARGETS=gfx906`, RCCL on).
Model: `Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf` (6 shards, 188.2 GiB on disk,
176.9 B params as reported by llama-bench).

`llama-bench` semantics that shaped the tier design: it expands `-p/-n/-d` as a
**cartesian product**, and `n_gen=0` instances are prefill-only while `n_prompt=0`
instances are decode-only (`tools/llama-bench/llama-bench.cpp`). One invocation loads the
191 GB model once (~90 s), so the harness uses four grid tiers.

## 3. Numbers (TP2×PP4)

<!-- TABLE_START -->
Run: `results/2026-12-13/llamacpp/20261213T092647Z-q8-ref-ingest/metrics.json`
(status `partial`: stopped after the `decode_deep` tier for a GPU handover per the lead's
order; `prefill_deep` — pp512/pp4096 @ d32768/d131072 — is **PENDING**; goldens **PENDING**,
deferred to the next exclusive window).

| tier | tok/s (all samples) | llama-bench stddev | n | note |
|---|---|---|---|---|
| pp512 @ d0 | 857.23, 844.99 | 8.55, 0.00 | 2 | two separate invocations (r=4 and r=1) |
| pp4096 @ d0 | 2190.60, 2152.34 | 7.60, 0.00 | 2 | "
| pp131072 @ d0 | 1728.36 | 0.00 | 1 | r=1 (single rep) |
| tg128 @ d0 | 46.17 | 3.74 | 1 | r=4; the 8 % spread is the in-process cold first rep |
| tg128 @ d32768 | 41.52 | 2.18 | 1 | r=4 |
| tg128 @ d131072 | 35.30 | 0.25 | 1 | **main metric shape**, r=2 |
| pp512 @ d32768 | PENDING | — | — | tier stopped before it ran |
| pp512 @ d131072 | PENDING | — | — | tier stopped before it ran |
| pp4096 @ d32768 | PENDING | — | — | tier stopped before it ran |
| pp4096 @ d131072 | PENDING | — | — | tier stopped before it ran |

Read this as: at 128k context, TP2×PP4 decode is **35.3 t/s** (vs 46.2 at d0, so the
long-context tax is −24 %); a cold 128k prefill runs at **1728 t/s** (76 s TTFT for 131072
tokens); pp4096 peaks at **2191 t/s**.
<!-- TABLE_END -->

## 4. Golden outputs (parity reference)

`bench/llamacpp_ref.py --stage golden` starts `llama-server` with the same TP2×PP4 config
(`-np 1 -c 32768 --no-cache-idle-slots`) and requests each of the five fixed prompts with
`temperature=0, top_k=1, seed=1, ignore_eos=true, n_predict=128`, twice, to record
determinism. Outputs land in `results/golden/llamacpp_<name>.json` with:

```
{prompt, prompt_tokens, prompt_n_tokens, output_tokens, output_n_tokens,
 output_text, output_md5, deterministic, timings, run_id, env_hash}
```

Prompt set: `g01_capital`, `g02_python`, `g03_math`, `g04_zh`, `g05_code`
(see `bench/llamacpp_ref.py:GOLDEN_PROMPTS`).

These are what `bench/parity.py` compares vLLM against (≥95% token match).

## 5. Caveats

- `-lm mmap`: the first invocation after a cold page cache pays disk I/O; the harness runs
  one discarded global warmup, and each tier is a fresh process, so each tier's first rep
  is in-process cold. Metrics keep every rep (median/min/max) so this is visible.
- TP2×PP4 only was measured first (the fork's best-known config). PP8 / TP8 arms can be
  added with `--order "TP2PP4,PP8,PP8,TP2PP4"`; they are not in this table yet.
- The fork's published "+30.8% tg128 / +25.1% pp32768" is ON-vs-OFF **on Q4_K_XL**; it is
  not comparable to these absolute Q8_0 numbers.

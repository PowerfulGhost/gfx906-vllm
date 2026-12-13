# 05 — Collaboration protocol (GitHub repo, branches, reporting)

Read `00_context.md` first. This file defines **how we work together on GitHub** and **how results are
reported**. Anything not following this is not an accepted result.

## 1. Repository layout

| Thing | Value |
|---|---|
| Upstream | `vllm-project/vllm` (master **moved ahead** of our base; do not rebase onto it silently) |
| Our fork | `PowerfulGhost/vllm-mi50` (only fork allowed — GitHub permits one fork per parent) |
| Development branch (**stable**) | **`gfx906-opt`** @ `fbf80a62a7d38b3a2537fd7d78ddcb74909a0dd3` (upstream master tip when the project started) |
| Base commit | `fbf80a62a7d38b3a2537fd7d78ddcb74909a0dd3` — every feature branch starts here |
| Feature branches | **`feat/<area>-<name>`**, cut from `gfx906-opt` |
| Canonical checkout | `/home/powerfulghost/dsh_inference_optimize/vllm` (remote `fork`, on branch `gfx906-opt`, tracking `fork/gfx906-opt`) |

`<area>` is one of: `runtime`, `gguf`, `model`, `kernels`, `bench`, `infra` (plus `docs`, `repo`).
Examples: `feat/kernels-q8_0-tile`, `feat/gguf-loader`, `feat/bench-harness`.

**Branch rules**

- `gfx906-opt` is **coordinator-only**: no agent pushes to it, **force-push is forbidden**, only the
  coordinator merges. It must always be a clean, buildable base.
- Agents push only their own `feat/*` branch. Never rewrite a feature branch after someone has reviewed it —
  append commits instead. (Force-push on your own unreviewed `feat/*` is tolerated; never on `gfx906-opt`.)
- Keep history linear-ish: rebase your own feature branch on `fork/gfx906-opt` before asking for a merge.
- Do not commit model weights, GGUF files, wheel files, container images, or anything > ~5 MB.
  Small result JSON/CSV and *short* log excerpts are welcome under `results/` and `logs/`.

**Repo state note (2026-12-13):** the fork was archived (read-only, issues disabled) and was unarchived +
issues enabled by the coordinator so this plan could be created. Upstream `main` is now `8ea9c78e1`
(2 commits past `fbf80a62`); we deliberately stay on `fbf80a62` until P2 passes.

## 2. Per-agent dev tree (do not fight over one checkout)

The canonical `vllm/` tree is coordinator-owned and stays checked out on `gfx906-opt`. If you need to
edit/build, make your own tree **without extra network cost**:

```bash
export https_proxy=http://127.0.0.1:10808 http_proxy=http://127.0.0.1:10808
cd /home/powerfulghost/dsh_inference_optimize
git clone --shared ./vllm scratch/vllm-<area>        # shares objects with the canonical clone
cd scratch/vllm-<area>
git remote add fork https://github.com/PowerfulGhost/vllm-mi50.git
git fetch fork gfx906-opt
git switch -c feat/<area>-<name> fork/gfx906-opt
```

Alternatively `git worktree add scratch/vllm-<area> gfx906-opt` from the canonical clone — but never leave
the canonical tree on a `feat/*` branch and never `git checkout` in it while another agent is building.

## 3. Commit message convention

```
agent: <area>: <what changed> — <why it matters>

<optional body: mechanism, measured evidence, constraints>

Refs: #<issue>[, #<issue>]
```

- `agent:` prefix = authored by an automated agent (human/coordinator commits omit it).
- `<area>` = `runtime|gguf|model|kernels|bench|infra|docs|repo`.
- Subject <= 72 chars, imperative, and must answer **what + why**.
- If the commit claims a speedup, put the command and the before/after numbers in the body.

Example:

```
agent: kernels: fuse Q8_0 dequant into GEMM tile load — halves HBM reads at M=1

Previously each tile loaded q8_0 blocks and dequantized to fp16 in LDS, reading
1.5x the bytes. Now the dot product consumes int8 directly (v_dot4) with fp16 d.

Bench: scripts/kernels/bench_q8_0_gemm.py --M 1 --N 5120 --K 2560 (n=5)
before 78 GB/s / 0.11 TFLOPS, after 151 GB/s / 0.21 TFLOPS (MI50, gfx906)

Refs: #2, #4
```

## 4. How to push (subagents)

```bash
export https_proxy=http://127.0.0.1:10808 http_proxy=http://127.0.0.1:10808
export GIT_TERMINAL_PROMPT=0

gh auth setup-git                      # once per machine: wires git to the gh token (already done)
git remote add fork https://github.com/PowerfulGhost/vllm-mi50.git   # once per tree
git fetch fork gfx906-opt

git switch -c feat/<area>-<name> fork/gfx906-opt
# ... work, commit(s) ...
git push -u fork feat/<area>-<name>

# NEVER:
#   git push fork gfx906-opt
#   git push --force fork gfx906-opt
#   git push https://<token>@github.com/...        (no tokens in URLs, no tokens in commits)
```

The credential helper supplies the token; do not paste it anywhere. All network operations need the proxy
variables above. If a push is rejected, it is a permissions/credentials problem — report it, do not retry
with a token in the URL.

## 5. Issue tracker

Labels: `area:runtime`, `area:gguf`, `area:model`, `area:kernels`, `area:bench`, `area:infra`,
`status:blocked`, `status:done`, `result`.

| # | Issue | Labels |
|---|---|---|
| 1 | [runtime] PyTorch/Triton on gfx906 (MI50) — capability gate — https://github.com/PowerfulGhost/vllm-mi50/issues/1 | `area:runtime` |
| 2 | [gguf] Q8_0 GGUF loader + quantized GEMM for vLLM — https://github.com/PowerfulGhost/vllm-mi50/issues/2 | `area:gguf`, `area:kernels` |
| 3 | [model] Qwen3.8-Flash-Next (Qwen4Exp) bring-up on 8x MI50 — https://github.com/PowerfulGhost/vllm-mi50/issues/3 | `area:model` |
| 4 | [kernels] Port llama.cpp gfx906 optimizations to vLLM — https://github.com/PowerfulGhost/vllm-mi50/issues/4 | `area:kernels` |
| 5 | [bench] Layered benchmark harness: kernel -> module -> end-to-end — https://github.com/PowerfulGhost/vllm-mi50/issues/5 | `area:bench` |
| 6 | [infra] Container runtime, GPU allocator, build pipeline — https://github.com/PowerfulGhost/vllm-mi50/issues/6 | `area:infra` |
| 7 | [meta] Tracking: vLLM on gfx906 for Qwen3.8-Flash-Next Q8_0 — plan and status — https://github.com/PowerfulGhost/vllm-mi50/issues/7 | — |

Post to the issue of your workstream; use #7 only for cross-cutting status. Update the meta table by
commenting, not by editing history.

Add `status:blocked` + a comment naming the exact blocking condition when stuck; remove it when unblocked.
Add `result` to an issue/comment that carries accepted numbers. `status:done` only after the deliverable
exists in the repo and the numbers are reproducible.

## 6. Reporting results — the only accepted format

Every claim is a **comment on the workstream issue**, formatted as:

````markdown
### result: <one-line claim, with the number>

**command**
```
<exact copy-pasteable command, including container invocation if any>
```

**config**: commit `<sha>`, image `<digest>`, GPUs `<list>`, TP/PP, dtype, ctx, batch, n=<runs>
**numbers**
| metric | value | unit | agg |
|---|---|---|---|
| ...    | ...   | ...  | median of 5 (min–max) |

**artifacts**: script `scripts/...`, raw `results/...json`, log `logs/...`
**status**: verified | UNVERIFIED
````

Rules:

1. **No number without a committed reproducer.** Every measurement must be reproducible from a script
   committed to this repo (or to a `feat/*` branch and referenced by path+sha). Hand-typed numbers,
   numbers from a path that no longer exists, or numbers you did not produce yourself must be labelled
   `UNVERIFIED`.
2. Always state **command, config, numbers, artifacts path** — the four required fields.
3. State the aggregation and **n**; single runs are noise, flag them.
4. Record the container image digest and commit SHA: the same script on a different stack is a different number.
5. Negative results are results: post them (with the command) so nobody repeats the work.

Post with:

```bash
gh issue comment <n> -R PowerfulGhost/vllm-mi50 --body-file /tmp/result-<area>.md
```

## 7. GPU and workspace etiquette (summary; see 00_context)

- Claim GPUs through `infra/gpu_alloc.sh acquire <n> <label>` before any timing run; never assume 0-7 are free.
- Stay inside your assigned subdirectory. The canonical `vllm/` tree is read-only for everyone except the coordinator.
- Write findings to numbered `notes/`, measurement data to `results/`, long logs to `logs/`. Do not paste
  huge logs into issues or chat — link the artifact.

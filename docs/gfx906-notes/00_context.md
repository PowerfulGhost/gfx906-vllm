# 00 — Shared context (read first)

## Mission
Run **Qwen3.8-Flash-Next Q8_0 GGUF** on **8x AMD MI50 (gfx906)** with **vLLM**, porting the
valuable gfx906 optimizations from the llama.cpp fork, then measure performance in layers
(kernel -> module -> end-to-end; short/long context; 1/2/4/8 concurrency).

## Hardware / OS facts (verified)
- 8x AMD Instinct MI50 32GB (device id 0x66a1), 34,342,961,152 B VRAM each (~32 GiB).
- Topology: all PCIe, 2 hops between every pair (no XGMI). All NUMA node 0.
  Bus: 06,09,45,48,8A,8D,C5,C8.
- Host: 32 cores, 377 GiB RAM, / has ~270 GB free. Host has NO ROCm, NO cmake, NO nvidia.
- ROCm 7.14 for gfx906 lives **inside docker image** `mixa3607/rocm-gfx906:7.14-complete-20260802001858`
  (HIP 7.14.60850, clang 23, Ubuntu 24.04 noble, python3.12, no pip, no torch).
- GPU container flags that work:
  `--device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 --ipc=host --network host`
  (`/dev/kfd` is group `render` gid 102? -> use `--group-add 993` and `--group-add video` as the
  existing builder recipe does; verified rocm-smi works inside).
- Network: proxy required. `http_proxy=http://127.0.0.1:10808 https_proxy=...` (also 192.168.2.4:10808
  is the same proxy from inside containers: prefer `--network host` + 127.0.0.1).
- GitHub: `gh` CLI authed as **PowerfulGhost** (scopes gist, read:org, repo, workflow).
  Existing fork: `PowerfulGhost/vllm-mi50` (old, based on vLLM v0.9.0, branches:
  main, large-tile-small-segment, scalable-size-kernel). GitHub allows one fork per parent, so we
  push our work as new branches on `PowerfulGhost/vllm-mi50`.

## Model facts
- `/home/powerfulghost/qwen38-flash-next/models/`
  - `Q8_0/Qwen3.8-Flash-Next-Q8_0-0000{1..6}-of-00006.gguf` (total 191 GB) <- the target weights
  - `Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf` (191 GB fused single file)
  - `MTP/mtp-*.gguf`, `mmproj-{F16,BF16}.gguf`
  - `UD-Q4_K_XL/` may be deleted if disk is tight.
- Architecture (from model README): 125B params / 6B activated, +51B n-gram embedding table
  (20,000,000 rows), +4B MTP. hidden 2560, 48 layers = 12 x (3 x (Gated DeltaNet -> MoE) -> 1 x
  (Qwen Sparse Attention -> MoE)). GDN: 48 V heads / 16 QK heads, head_dim 128.
  QSA: 24 Q heads / 2 KV heads, head_dim 256, rope dim 64, indexer MQA 4 Q heads / 1 shared K head,
  indexer head dim 128, budget 512 blocks or 2048 tokens. MoE: 512 experts, 10 routed + 1 shared,
  expert intermediate 640. Gated Residual: 4 branches, bottleneck rank 320. Vocab 248320.
  Context 262144 native. MTP 1 layer.
- Tokenizer/config: only `README.md` + `configuration.json` = `{"framework":"pytorch","task":"image-text-to-text","allow_remote":true}`
  -> NO HF config.json/tokenizer.json. We must reconstruct config + tokenizer from GGUF metadata.

## Software assets
- vLLM master cloned (shallow) at `/home/powerfulghost/dsh_inference_optimize/vllm`
  commit `fbf80a62a7d38b3a2537fd7d78ddcb74909a0dd3` (2026-12-13).
  - `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` / `Qwen4ExpMTP` registered in
    `vllm/model_executor/models/registry.py`; implementation in `vllm/models/qwen4_exp/{common,amd,nvidia,xpu}/`.
    `__init__.py` dispatches: is_rocm -> `.amd.model`. So vLLM **does** have an AMD Qwen4Exp path.
  - **vLLM has NO GGUF support in this version** (no `vllm/model_executor/layers/quantization/gguf.py`,
    no `csrc/quantization/ggml/`). We must implement GGUF Q8_0 load + quantized GEMM ourselves.
  - `gfx906` appears only in `CMakeLists.txt` and `gpt_oss_triton_kernels_moe.py`.
- llama.cpp fork (gfx906 optimizations, reference): `/home/powerfulghost/qwen38-flash-next/llama.cpp`
  branch `gfx906-opt` HEAD `9e8fd6141`. Commits prefix `T1..T16` describe measured optimizations.
  Build dirs with prebuilt binaries: `/home/powerfulghost/qwen38-flash-next/builds/<hash>/bin/llama-server`
  (host cannot run them: needs the ROCm container and LD_LIBRARY_PATH).
  Prior llama.cpp baseline numbers: `tg128` ~= 36-40 tok/s with TP2xPP4; see commit messages.
- Python wheels available (proxy): `https://download.pytorch.org/whl/rocm7.14`
  - `torch-2.15.0+rocm7.14-cp312-cp312-manylinux_2_28_x86_64.whl` (1.73 GB)
  - `triton-3.9.0-cp312-...whl`
  - whether these contain gfx906 code objects is **unverified** -> first gate.

## Rules for all agents
- Workspace root: `/home/powerfulghost/dsh_inference_optimize`. Stay inside your assigned subdir.
  Do not modify `/home/powerfulghost/qwen38-flash-next/**` except `builds/` (scratch) and never `models/`.
- Do not delete anything under `models/` unless explicitly told (Q4 deletion is allowed by the user only if
  disk is short; ask the coordinator first).
- Write findings to files under `notes/` (numbered) and keep `results/` for benchmark data.
  Long outputs/logs -> `logs/`. Do not dump huge logs into chat; summarize.
- Prefer background jobs (`run_in_background`) for long builds/benchmarks, and check them.
- GPU allocation: a shared allocator will be provided at `infra/gpu_alloc.sh`
  (`acquire <n> <label>` prints CUDA/HIP visible device list; `release`). Until it exists, tell the
  coordinator which GPUs you need; assume GPUs 0-7 are shared and do not run concurrent heavy loads
  without claiming them.
- Timebox exploration; prefer measuring over speculating. Every number reported must state the exact
  command/config that produced it. Never report a number produced by an unverified path.

---

## DECISION LOG (coordinator, updated live — read this before acting)

**D1 (17:00).** Prebuilt gfx906 PyTorch exists (mixa3607 `s3.arkprojects.space/py-gfx906/rocm7.14/torch-v2.14.1+gfx906.20261018172427`),
so we do NOT build torch from source. Installed in `venv/` (cp312, ROCm 7.14 container `gfx906-py:v1`).
**Verified**: `torch.cuda.get_arch_list() == ['gfx906']`, fp16 matmul OK, triton 3.9.0 imports.

**D2 (17:05). EQUILIBRIUM CHANGE — the project base is now `ttdxq/gfx906-vllm`.**
`https://github.com/ttdxq/gfx906-vllm` branch `gfx906/main`, commit `2d34adc8ce42` (2026-12-11), cloned at
`/home/powerfulghost/dsh_inference_optimize/gfx906-vllm`.
It is a maintained gfx906 vLLM (vLLM 0.26.1rc1-dev era, synced to upstream `4e6372f45e`, roadmap through 2026-12-11)
that ALREADY contains: GGUF loader + adapters incl. **`gguf_adapters/qwen4_exp.py`** (our model!), Q8_0 MMVQ/MMQ,
grouped-quant MoE + expert cache + offload staging, QSA int8/int4 KV kernels, gfx906 prefill attention,
GDN decode kernels, HC kernels, push-based custom all-reduce, and its README lists
`unsloth/Qwen3.8-Flash-Next-GGUF` as tested-and-working.
Therefore: **we do not port GGUF + gfx906 platform from scratch**; we bring this up on our hardware, verify our
Q8_0 weights, then port the llama.cpp optimizations that are NOT yet in it, and benchmark.
The earlier vLLM-master tree `vllm/` (upstream fbf80a62) remains as a reference for newer upstream code only.
Fork/repo target: to be decided (likely `PowerfulGhost/vllm-mi50` branch based on ttdxq's tree).
Its historical stack: ROCm 10.2, py3.11, torch 2.15.0+rocm10.2.0.gfx906, triton 3.9.0+rocm10.2, RCCL 2.32.3
(prebuilt wheels in its GitHub Releases). Our stack: ROCm 7.14, py3.12, torch 2.14.1+gfx906, triton 3.9.0.
Two tracks: (A) build ttdxq source on our 7.14 stack — primary; (B) exact-stack ROCm 10.2 image — fallback.

**Agent ownership after D2** (avoids conflicts):
- `vllm-build`: build/run the engine in `gfx906-vllm/`, platform + build fixes, TP bring-up.
- `gguf-loader`: GGUF/quant/loader/model bring-up for our weights in `gfx906-vllm/`.
- `q8ops`: kernel-level Q8_0/GEMM/MoE perf + llama.cpp kernel ports into `gfx906-vllm/csrc/**`.
- `kernel-census`: gap analysis (llama.cpp catalogue vs ttdxq code) -> port plan (`notes/12_*`).
- `bench`: harness + llama.cpp golden outputs/baseline (`bench/`, `results/`).
- `runtime`: Track B image + metal roofline numbers (`infra/`, `notes/01_*`).
- `lead`: integration, merges, GitHub, final report.

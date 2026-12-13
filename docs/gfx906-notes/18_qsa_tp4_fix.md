# 18 — Qwen4Exp QSA at TP4: head-aligned GGUF qkv + replicated KV heads

Status: code + L0 done (commit `27082dff45` on `gfx906-opt`), default **off**. TP4
weight loading is validated e2e through `/v1/models`; the first generated token is
still blocked by an unrelated GDN prefill wedge (see "TP4 runs"), so the env opt-in
and the default-off decision stay as is.
Files: `gfx906-vllm/vllm/model_executor/layers/linear.py`,
`gfx906-vllm/vllm/models/qwen4_exp/amd/ops/qsa_prepare.py`,
`gfx906-vllm/vllm/models/qwen4_exp/amd/qsa_indexer.py`,
`gfx906-vllm/tests/gfx906/test_qsa_tp4_layout.py` (new), `.gitignore` (one negation).

## Symptoms

Qwen4Exp QSA full-attention blocks: 24 query heads, **2 KV heads**, `head_dim=256`,
and a 24-head sigmoid output gate packed next to Q. The runtime packs these into one
`QKVParallelLinear` (`total_num_heads=48` = 24 q + 24 gate, `total_num_kv_heads=2`),
checkpoint width `13312 = (24+2+2+24) * 256` (Q/gate interleaved per head, then K, then V).
At TP4:

- fused prepare: `assert main_gate_out.shape == main_q_out.shape` at
  `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py:655` (derives
  `num_main_q_heads = width // (2*head_dim) - num_main_kv_heads`);
- non-fused: `RuntimeError: split_with_sizes expects ... 3328, but got [3072, 256, 256]`.

Both are the same 3328-row local projection: the GGUF fast path in
`QKVParallelLinear.weight_loader` (`vllm/model_executor/layers/linear.py:1416`)
sliced **every** checkpoint shard as `loaded_weight.size(0) // tp_size`:

- q: `12288/4 = 3072` = 12 complete (q, gate) head slots — already head aligned;
- k: `512/4 = 128` rows = **half** of a 256-row KV head;
- v: `512/4 = 128` rows = half a head.

`3072 + 128 + 128 = 3328 = 6.5 * 512`, so the prepare derived 5 query heads against
the layer's 6, and the non-fused split expected `[3072, 256, 256]` but got 3328.

The layer already declares the right thing: `num_kv_heads = max(1, total_kv_heads // tp)`
(`qsa.py:672`) and the KV-cache spec uses that count (`qsa.py:847`), so at TP4 the cache
exposes **1** KV head per rank. `QKVParallelLinear` already implements vLLM's replication
convention (`num_kv_head_replicas = tp_size / total_kv_heads`); only the GGUF early return
bypassed it.

## Correct per-rank layout (after the fix)

Head-slot = `head_dim` rows. Q and its gate are interleaved per head (two slots per
query head), K follows, then V. `k`/`v` are one whole local head per rank when
`tp > total_kv_heads`; a replica group of `tp / total_kv_heads` adjacent ranks shares
the same head (this is `QKVParallelLinear`/`MergedColumnParallelLinear` convention, not
full replication — full replication would need 2 KV heads in every rank's cache and a
different GQA head mapping in the decode kernels, contradicting `qsa.py:672/847`).

| TP | q/gate slots | k heads | v heads | rows/rank | KV replica groups | q/gate head pairs |
|----|--------------|---------|---------|-----------|-------------------|-------------------|
| 1  | 48 (24 pairs) | 2 | 2 | 13312 = 52·256 | — | 24 |
| 2  | 24 (12 pairs) | 1 | 1 | 6656 = 26·256 | — (1 head/rank) | 12 |
| 4  | 12 (6 pairs)  | 1 | 1 | 3584 = 14·256 | {0,1}→kv0, {2,3}→kv1 | 6 |

TP4 row offsets inside the local projection: q/gate `[0, 3072)`, k `[3072, 3328)`,
v `[3328, 3584)`. The prepare kernel's `width // (2*head_dim) - kv_heads` derivation gives
`3584/512 - 1 = 6 = attn.num_heads`, and every other consumer
(`_project_qkv_gate` split `[2*q_size, kv_size, kv_size]`, the native decode kernel, the
fused prepare) indexes with `num_heads`/`num_kv_heads` = 6/1, so all head math agrees.
The "16 heads / 4096 rows" alternative (`k 2 + v 2` per rank) was considered and rejected:
it would require 2 KV heads in a cache that declares 1.

### Cache-spec cross-check (loader ⟷ attention ⟷ prepare)

The KV cache is allocated with the layer's replicated count, and the prepare kernel reads
that same count back, so the loader's K/V row count and the kernel's `HK` agree:

- `vllm/models/qwen4_exp/amd/qsa.py:672` — `num_kv_heads = max(1, total_kv_heads // tp)`
  → 2 / 1 / 1 for tp 1 / 2 / 4.
- `qsa.py:840-849` — `AttentionSpec(num_kv_heads=self.num_kv_heads, head_size=self.head_dim,
  head_size_v=self.head_dim, ...)`.
- `vllm/v1/kv_cache_layout.py:18` — per-layer logical shape `[B, H, N, C]`, default
  `LBNHC` (`:24`), i.e. raw `(blocks, num_kv_heads, block_size, 2*head_dim)`.
- `qsa_indexer.py:_fused_prepare` — `main_kv_cache = attn.kv_cache.transpose(1, 2)`
  → `[B, N, H, C]`; `qsa_prepare` then reads `num_main_kv_heads = main_kv_cache.shape[2]`
  (= H) and `MAIN_PAGE_SIZE = main_kv_cache.shape[1]` (= N), and checks
  `main_qkv.shape[1] == 2 * (HQ + HK) * head_dim`.
- The kernel's packed-row offsets are `q/gate` at `2*h*head_dim`, k at
  `(2*HQ + h)*head_dim`, v at that plus `HK*head_dim` — exactly the loader's
  `[q|gate, k, v]` order.

| TP | q rows | k rows | v rows | q/gate head pairs | cache HK | `attn.num_heads` | derived q heads |
|----|--------|--------|--------|-------------------|----------|------------------|-----------------|
| 1  | 12288  | 512    | 512    | 24                | 2        | 24               | 13312/512−2 = 24 |
| 2  | 6144   | 256    | 256    | 12                | 1        | 12               | 6656/512−1 = 12  |
| 4  | 3072   | 256    | 256    | 6                 | 1        | 6                | 3584/512−1 = 6   |

At TP4 the cache therefore holds exactly one KV head per rank (`H=1`), the loader writes
exactly 256 contiguous k rows and 256 contiguous v rows per rank, and the prepare kernel's
`MAIN_HK` is 1 — the invariant that was violated by the 128-row half heads.

## TP4 boot prediction (exact expected output for the GPU window)

The loader fix is off by default, so the window should show a clean before/after:

**Without `VLLM_GFX906_QSA_KV_REPLICATE` (default 0, i.e. the old slice):**
TP4 must fail. `qkv_proj` emits 3328 rows per rank (`3072 + 128 + 128`).
- `VLLM_GFX906_QSA_FUSED_PREPARE=1`: `AssertionError` (no message) at
  `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py:692`,
  `assert main_gate_out.shape == main_q_out.shape` — `main_q_out` is `(T, 5, 256)`
  (5 = 3328//512 − 1 … floored from 6.5) while the gate buffer is `(T, 6, 256)`.
- `VLLM_GFX906_QSA_FUSED_PREPARE=0`: `RuntimeError: split_with_sizes expects split_sizes
  to sum exactly to 3328 (input tensor's size at dimension -1), but got
  split_sizes=[3072, 256, 256]` from `_project_qkv_gate` (`torch.split` on the 3328-row
  qkv with the layer's `[2*6*256, 1*256, 1*256]` = `[3072, 256, 256]`).
- Either way this is the regression evidence that the failure is the loader, not the
  kernels.

**With `VLLM_GFX906_QSA_KV_REPLICATE=1`:**
- `qkv_proj` per-rank width is **3584** = 3072 q/gate + 256 k + 256 v (`14 * 256`).
- Fused prepare derives `num_main_q_heads = 3584//512 − 1 = 6 == attn.num_heads`, and the
  gate buffer `(T, 6, 256)` matches `main_q_out` — the `:692` assert passes.
- Non-fused split is exactly `[3072, 256, 256]` summing to **3584**; `_project_qkv_gate`
  then views q/gate as 6 pairs and k/v as 1 head each.
- Expect a clean boot and one coherent 8-token completion for both
  `VLLM_GFX906_QSA_FUSED_PREPARE=0` and `=1`.


## Changes

1. `vllm/model_executor/layers/linear.py:1151` — new pure helper
   `gguf_qkv_local_shard(...)`; `QKVParallelLinear.weight_loader`'s GGUF branch
   (`:1416`) now calls it. Generic sharding paths untouched.
   - q: `tp_rank * num_heads * head_size` (unchanged arithmetic).
   - k/v when `num_kv_head_replicas == 1` (TP1/TP2): historical
     `loaded_out_size // tp_size` **byte-identical no-op**.
   - k/v when `num_kv_head_replicas > 1`: `num_kv_heads * head_size` rows starting at
     `(tp_rank // num_kv_head_replicas) * shard_size`; validates the loaded width against
     the global `total_num_kv_heads * head_size` (k) / `* v_head_size` (v).
   - Gate: `VLLM_GFX906_QSA_KV_REPLICATE`, **default 0**. Unset/`0` reproduces the old
     even split exactly; `1` opts into replication. TP1/TP2 take the old branch regardless
     of the env var, so the default-off tree is bit-identical for existing arms.
2. `vllm/models/qwen4_exp/amd/ops/qsa_prepare.py:600` — `derive_main_q_heads()` factors the
   width derivation, now requiring `width % (2*head_dim) == 0` (3328 raises instead of
   silently deriving 5) and a positive query-head count. `qsa_prepare()` gained the
   keyword-only `num_main_q_heads` (`:655`); when given it cross-checks the derivation and
   raises on disagreement, and the output buffer uses the layer's head count.
3. `vllm/models/qwen4_exp/amd/qsa_indexer.py:354` — pass `attn.num_heads` into
   `qsa_prepare`. (No `qsa.py` change; the coordinator owns that file.)
4. `tests/gfx906/test_qsa_tp4_layout.py` (new, L0): drives the **real**
   `QKVParallelLinear.__init__`/`weight_loader` with a monkeypatched TP world and
   row-tagged q/k/v tensors (no GPU, no `SimpleNamespace` stand-ins for the layer).
   Adds a scoped amdsmi arch-probe stub only when `amdsmi` is absent, so the CPU-only
   container can import the ROCm platform.
5. `.gitignore`: one negation for the new test file (this repo ignores `test_*.py`;
   the other `tests/gfx906/` files have the same negations).

The GGUF adapter (`gguf_adapters/qwen4_exp.py`) needs **no change**: its fused
`attn_qkv_gate`/`ssm_beta_alpha` row split applies to GDN blocks (`in_proj_qkv` +
`in_proj_z`, `in_proj_b` + `in_proj_a`); this checkpoint's QSA blocks ship separate
`attn_q[12288]`, `attn_k[512]`, `attn_v[512]` tensors (verified from the real Q8_0
GGUF headers: `blk.3.attn_q.weight = (2560, 12288)`, `blk.3.attn_k/v = (2560, 512)`).

## Tests

### L0 (no GPU) — green

```
$ ../infra/drun.sh --gpus none --env HSA_TOOLS_LIB=1 \
    --env PYTHONPATH=$PWD -- /opt/venv/bin/python -m pytest \
    tests/gfx906/test_qsa_tp4_layout.py -q --confcutdir=tests/gfx906
15 passed in 7.32s
```

(`--confcutdir` only because `tests/conftest.py` imports `tblib`, which the container venv
lacks; the suite itself runs under GPU CI normally.)

Covered: per-rank row sums equal `layer.output_size_per_partition` and are multiples of
`head_dim` at TP1/2/4; q/gate shards consist of complete contiguous (q, gate) pairs and
their union is every checkpoint q/gate head exactly once; TP4 k/v are single contiguous
heads, 2 adjacent ranks per replica group have equal shards, and the groups cover heads
0 and 1 exactly once; gate-on vs gate-off vs unset at TP1/TP2 are row-for-row identical;
gate-off/default reproduce 3328 and gate-on gives 3584; `derive_main_q_heads` equals
`attn.num_heads` for TP1/2/4 and rejects 3328.

### Tree boot (no GPU)

`import vllm` + import of the QSA prepare module with the env unset, `=0` and `=1`:
all print `boot ok 6`.

### L1 (1 GPU) — not run

No 1-GPU slot was ever free (the board stayed on the critical-path experiments), so the
default-off model load was not repeated on a single card. The CPU-only boot checks above
plus the TP4 loads below cover import and weight loading; a 1-GPU default-off smoke is
still the cheapest missing check for the benchmark arms.

### L2 / e2e (TP4) — weights load; first forward blocked by the GDN wedge

See "TP4 runs": with the env opt-in the model loads and serves `/v1/models` at TP4,
but the first forward wedges in the GDN causal-conv prefill path (unrelated to QSA).
The default stays off until a TP4 forward completes and the coordinator approves.

## TP4 runs (4× MI50, Qwen3.8-Flash-Next Q8_0)

Load command: `--dtype half --tensor-parallel-size 4 --max-model-len 8192
--gpu-memory-utilization 0.92 --max-num-seqs 1 --cpu-offload-gb 9
--mamba-ssm-cache-dtype float32 --attention-config '{"indexer_kv_dtype": "fp16"}'
--engram-config '{"cpu_offload": true}' --enforce-eager --max-num-batched-tokens 2048
--no-enable-prefix-caching`, with `VLLM_GFX906_QSA_KV_REPLICATE=1` and
`VLLM_GFX906_QSA_FUSED_PREPARE=1`.

**Load-time validation (also the coordinator's two runs on the same commit):** with the
env opt-in, the 3328 split error and the prepare shape assert are gone; weights load at
23.47 GiB/rank, the KV cache sizes at 8,738 tokens, and `/v1/models` answers 200. This
validates the loader fix through real GGUF weight loading at TP4.

**Run A — `VLLM_GFX906_TRITON_CAUSAL_CONV1D=0`, 512-token exact-id prompt:** server ready
in ~11 min, `POST /v1/completions` accepted, but no first token within the 150 s watchdog.
`py-spy` shows all four TP workers inside the eager fallback
`_causal_conv1d_gfx906_prefill` (`vllm/model_executor/layers/mamba/ops/causal_conv1d.py:69`),
i.e. `F.conv1d(groups=dim=2560)` over the 512-token sequence, with ~335 % CPU each and
GPUs 0-3 at 0 % use; EngineCore reports "No available shared memory broadcast block" every
60 s. So the escape hatch trades the Triton-conv ring wedge for a CPU-bound grouped-conv
stall at this prompt length — not QSA-related. Full stack chain on every rank:
`_causal_conv1d_gfx906_prefill:69` (the `F.conv1d`) <- `causal_conv1d_fn:794` <-
`GatedDeltaNetAttention._forward_core:906` <- `GatedDeltaNetAttention.forward:702`
(`num_actual_tokens=512`, `mixed_qkv_non_spec` 2560x512); locals `dim=2560, width=4,
state_len=3`. Stacks saved as `logs/qsa_tp4_pyspy_worker{223,224,225,226}.txt`, client
log `logs/qsa_tp4_client.out` (the client's own 150 s watchdog fired and exited 4).

**Interpretation (coordinator + this run):** in both stack shapes seen at TP4 the
`synchronize` (Triton conv, default path) or `torch.unique` (expert-staging lease,
`gguf_moe_staging.py:163`, reached from `GGUFMoEMethod.apply`) frame is the **first host
sync after an earlier async kernel that never completes**; the conv/unique site is where
the sync lands, not necessarily the culprit. The decisive experiment is
`AMD_SERIALIZE_KERNEL=3`, which serialises every launch so the stack points at the kernel
that never finishes; it was handed to the `gdn-wedge` agent when the board was reassigned.
A second run with the default (patched Triton conv, `VLLM_GFX906_TRITON_CAUSAL_CONV1D=1`)
was stopped during model load when the coordinator reassigned the board, so it produced no
token and no stack.

**Residual e2e status:** boot, GGUF weight load, TP4 sharding, KV sizing and the HTTP
frontend are validated; token generation is not, for a reason outside this change. The
QSA fix is therefore validated at load level, not at output level.

## Residual risk

- **The other fused GGUF projections do not need KV replication.** The adapter's
  `_FUSED_PROJECTIONS` (`gguf_adapters/qwen4_exp.py:32`) splits three row-concatenated
  checkpoint tensors: `attn_qkv_gate → in_proj_qkv + in_proj_z` and
  `ssm_beta_alpha → in_proj_b + in_proj_a` (both GDN blocks), and
  `input_mix_weight_down_inject → input_mix_weight_down + block_inject_weight`
  (hyper-connections). None of them has KV heads. Qwen4Exp builds GDN with
  `create_in_proj_qkvz=False, create_in_proj_ba=False` (`amd/model.py:225-231`), so the
  split modules are `in_proj_qkv` = `MergedColumnParallelLinear([2048, 2048, 6144])`,
  `in_proj_z` = `ColumnParallelLinear(6144)`, and `in_proj_b`/`in_proj_a` =
  `ColumnParallelLinear(48)` (one scalar per value head); there is no paged KV cache in
  a gated-delta-net, and every section divides by TP head-aligned at TP4:
  key_dim `2048/4 = 512` = 4 key heads × 128, value_dim `6144/4 = 1536` = 12 value heads
  × 128, b/a `48/4 = 12` values. The hyper-connection pair is dense,
  non-attention (`hc_lowrank=320 → 80/rank`, `hc_count=4 → 1/rank`). All of them load
  through `MergedColumnParallelLinear`/`ColumnParallelLinear`, whose GGUF branch keeps the
  plain even split — my change touches only `QKVParallelLinear.weight_loader` and only
  shard ids `k`/`v` when `num_kv_head_replicas > 1`, so `ssm_beta_alpha`,
  `input_mix_weight_down_inject` and every GDN/hyper-connection shard keep their existing
  layout and need no replication.
- **Numerics**: TP1/TP2 are structurally the old slice; the env-off path is the old code
  path. The change only takes effect at `tp > total_kv_heads`, where the previous math was
  invalid (half a head), so there is no working configuration whose numerics change. The
  TP4 layout changes the weight layout only; the K/V values each rank holds are now whole
  heads, and replica-group ranks hold identical KV, consistent with the single local KV
  head in the cache.
- **MTP**: MTP steps call the same attention/prepare code and the same local layout; the
  native decode fast path only runs for `num_speculative_tokens`-sized decode and uses
  `attn.num_heads`/`num_kv_heads`, so it inherits the corrected layout. Still unvalidated
  end-to-end at TP4.
- **INT8 KV (`int8_per_token_head`) and Octave caches**: the fused prepare is disabled for
  Octave caches and takes the same packed `[q|gate, k, v]` pointer for INT8; the local
  head math is unchanged by the loader fix. Only the 16-bit FP16/BF16 and int8 cache paths
  are planned for e2e; Octave is out of scope for TP4 here.
- **Other GGUF QKV models**: the gate is generic. With `=1`, any GGUF `QKVParallelLinear`
  whose TP outnumbers its KV heads gets head-aligned replicated K/V (the correct behavior);
  with the default `=0` nothing changes for them.
- **TP4 expert offload**: TP4 still needs ~13.5 GiB/rank of routed-expert offload
  (134 GiB / 4 > 32 GiB), so decode is expected to be slower than TP2xPP4; TP4's value is
  as the 4-GPU tuning shape, not as the fastest decode.

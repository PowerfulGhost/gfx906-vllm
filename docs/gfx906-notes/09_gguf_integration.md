# 09 — GGUF integration: Qwen3.8-Flash-Next Q8_0 on gfx906-vllm

Status: **loader/config/tokenizer path verified end-to-end on the real checkpoint (TP4 loads, PLE Q8_0
host table works); first coherent generation still pending (two boots died on host-RAM pressure).**
Engine: `ttdxq/gfx906-vllm` @ `gfx906/main` = **2d34adc8** (tree `gfx906-vllm/`, built green by
`vllm-build` as `vllm-0.1.dev12444+g2d34adc8c.rocm714`, ROCm 7.14, torch 2.14.1+gfx906,
triton 3.9.0, transformers 5.25.1, gguf 0.19.0).

Checkpoint: `/home/powerfulghost/qwen38-flash-next/models/Q8_0/` (6 shards, 1224 tensors,
188,214,008,320 B, 811 × Q8_0 / 389 × F32 / 24 × BF16). Pass **shard 1** to vLLM; the loader
finds the rest (`get_gguf_shard_files`, `<name>-NNNNN-of-00005.gguf` convention).

---

## 1. Verdict on Q8_0

| Component | GGUF type in our file | Loader path | Q8_0 works? |
|---|---|---|---|
| dense linears (attn q/k/v/o, GDN qkv/z/ba/out, PLE key/value) | Q8_0 | `GGUFLinearMethod` → MMVQ / MMQ (`_fused_mul_mat_gguf`) | **yes**, Q8_0 ∈ `MMVQ_QUANT_TYPES ∩ MMQ_QUANT_TYPES` |
| routed MoE experts `ffn_{gate,up,down}_exps` | Q8_0 (3D, 512 experts) | `GGUFMoEMethod` → `_fused_moe_gguf` (MMVQ decode, grouped MMQ prefill) | **yes for tp ≤ 4**, see §5 |
| shared experts `ffn_*_shexp` | Q8_0 | dense `GGUFLinearMethod` (TP-column shards) | yes |
| PLE / n-gram table `per_layer_token_embd` | Q8_0 [320001536, 160] | `Qwen4ExpPLE{Device,PinnedHost}Embedding` + GGUF quantized embedding method; rows gathered and dequantized (`apply_gguf_embedding` / host lookup) | **yes** (generic gather+dequant; only Q4_0 has a dedicated `_lookup_gguf_q4_0_ple_kernel` fast path, Q8_0 uses the generic path) |
| embeddings `token_embd`, `lm_head` `output` | Q8_0 | `GGUFEmbeddingMethod` (`_apply_gguf_embedding`: index_select + `ggml_dequantize`) | yes |
| hyper-connection projections (`hc_*`, `output_hc_*`) | Q8_0 | adapter **dequantizes on the host** to fp16 (`_dequantize_hc_projection`); `input_mix_weight_up` stays quantized only with `VLLM_QWEN4EXP_GGUF_HC_UP_QUANT=1` | yes (by design not resident-quantized) |
| norms, router `ffn_gate_inp`, `shared_expert_gate`, indexer q/k (BF16), conv1d, `ssm_a`, `ssm_dt.bias` | F32/BF16 | unquantized, loaded as-is | n/a |
| MTP block (`nextn.*`) | — | `Qwen4ExpMTPGGUFAdapter` exists; our `Q8_0/` has **no** MTP (`mtp_num_hidden_layers=0`). The single 191 GB `Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf` exercises it | **tested 2026-12-15 on `tp8final`** — c1 +33.6 %/+43.5 %, c2 +9.7 %, c3–c8 −47…−58 %, ≤2-concurrent only; `notes/41_mtp_retry.md` §5.4–§7 and §10 |

No loader-side gap for Q8_0 except the MoE TP limit (§5). All **1224/1224** tensors are addressed
by the adapter name map (0 unmapped); every non-F32/BF16 tensor is Q8_0.

---

## 2. How a GGUF directory becomes a model

```
vllm serve <shard1>.gguf
  └─ arg_utils: is_gguf(model)                      -> quantization = load_format = "gguf"
     ├─ transformers_utils/config.py::get_config
     │    └─ check_gguf_file(model) is True        -> gguf_utils.qwen4exp_gguf_config_dict(model)
     │         reads KV metadata of ALL shards, validates split completeness,
     │         derives layer_types from present attn_q (QSA) vs attn_qkv (GDN) tensors,
     │         cross-checks compress_ratios, PLE table shape/offsets, MTP blocks
     │         -> {"architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp",
     │             "text_config": {...}, "image_token_id": 248056}
     │    └─ Qwen4ExpConfig.from_dict(...)          (transformers >= 5.16.1, < 5.26.0)
     ├─ tokenizer: gguf_utils.qwen4exp_gguf_tokenizer_path(model)
     │    └─ _materialize_gguf_tokenizer  -> ~/.cache/vllm/qwen4exp_gguf_tokenizers/<digest>/
     │         config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja
     │         (PreTrainedTokenizerFast created by transformers' GGUF converter, qwen35 BPE)
     └─ GGUFModelLoader (vllm/model_executor/model_loader/gguf_loader.py)
          ├─ _prepare_weights -> local shard-1 path
          ├─ adapter = get_weights_adapter(model_config)   # qwen4_exp adapter matched on model_type
          ├─ name_map = adapter.build_name_map(model_config)         # GGUF name -> HF/vLLM name
          ├─ weight_type_map = get_gguf_weight_type_map(...)         # F32/F16/BF16 -> "unquantized module"
          ├─ quant_config.unquantized_modules += unquantized names
          ├─ initialize_model(...)  (params created via GGUFLinearMethod/GGUFMoEMethod/
          │                          GGUFEmbeddingMethod: qweight uint8 + qweight_type scalar)
          ├─ model.load_weights(adapter.transform_weights(
          │        gguf_quant_weights_iterator(model_path, name_map)))   # 2 passes: types first
          │      - non-F32/BF16 tensors are yielded as `.qweight` (+ `.qweight_type`)
          │      - qwen4_exp adapter splits fused tensors and fixes layouts (see §4)
          └─ process_weights_after_loading -> materialize/repack qweights on device,
             expert offload / staging setup, PLE table binding
```

Key design points:
- **No config.json / tokenizer files are needed in the model dir.** Everything is synthesized
  from GGUF KV metadata into the HF cache; the model dir may contain just the shards.
- The tokenizer needs `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=qwen35`, tokens+merges
  (our file has all three; `qwen35_gguf_tokenizer_path`/`qwen4exp` share the converter).
- 9,993-char chat template is carried in `tokenizer.chat_template` and materialized as
  `chat_template.jinja`.
- The GGUF MoE weights stay **quantized in VRAM** (packed bytes), and the MoE kernels consume
  them directly; experts can additionally be **offloaded to host (UVA) with an expert cache**
  (see §6). This is exactly the design constraint we needed, already implemented.
- PLE/n-gram table default is **pinned host memory with GGUF quantization retained**
  (`EngramConfig.cpu_offload=True`), only the requested rows are dequantized on the GPU. With
  `--engram-config '{"cpu_offload": true}'` this is explicit.

---

## 3. Synthesized config (all values from our GGUF, verified by constructing Qwen4ExpConfig)

| field | value | source metadata |
|---|---|---|
| vocab_size | 248320 | `tokenizer.ggml.tokens` length |
| hidden_size | 2560 | `qwen4exp.embedding_length` |
| num_hidden_layers | 48 | `block_count` (no MTP in this file: `mtp_num_hidden_layers=0`) |
| num_attention_heads / kv | 24 / 2 | `attention.head_count` / `head_count_kv` |
| head_dim | 256 | `attention.key_length` |
| max_position_embeddings | 262144 | `context_length` |
| rms_norm_eps | 1e-6 | `attention.layer_norm_rms_epsilon` |
| layer_types | 12 × `indexed_attention` at 3,7,…,47; 36 × `linear_attention` | presence of `attn_q` vs `attn_qkv`; agrees with `attention.compress_ratios` |
| rope_parameters | `rope_type=default, rope_theta=1e7, partial_rotary_factor=0.25, mrope_section=[11,11,10], mrope_interleaved=True` | `rope.freq_base`, `rope.dimension_count=64 / 256`, `rope.dimension_sections=[11,11,10,0]` |
| num_experts / top_k | 512 / 10 | `expert_count` / `expert_used_count` |
| moe_intermediate_size | 640 | `expert_feed_forward_length` |
| shared_expert_intermediate_size | 640 | `expert_shared_feed_forward_length` |
| hc_count / hc_lowrank | 4 / 320 | `hyper_connection.count` / `low_rank` |
| GDN | 16 key heads × 128, 48 value heads × 128, conv 4 | `ssm.group_count`, `ssm.state_size`, `ssm.inner_size`, `ssm.conv_kernel` |
| indexer/QSA | 4 q heads, 1 kv head, head_dim 128, budget 2048, compress 4 | `attention.indexer.*`, `attention.compress_ratios` |
| PLE | layer id 2 (1-based; GGUF layer 1), ngram 3, 8 heads/ngram, embed 2560, conv 4, table rows 320,001,536 | `ple.layers`, `ple.ngram_size`, `ple.heads_per_ngram`, `embedding_length_per_layer_input=160` × 16 |
| output_gate_type | `sigmoid` (loader pins it) | not in GGUF, pinned by the adapter |
| eos / bos / pad | 248046 / 248044 / 248044, `tie_word_embeddings=False` | `tokenizer.ggml.*`, `output.weight` present |

Tokenizer (materialized, verified): `Qwen3_5Tokenizer`, vocab 248320, eos 248046, bos/pad
248044, round-trip exact on ASCII/CJK/emoji-free unicode/whitespace/newlines, chat template
9993 chars.

---

## 4. Complete GGUF → vLLM name map (canonicalized: `blk.N` = any layer, `layers.N` = same)

Produced from the **real adapter** (`Qwen4ExpGGUFAdapter.build_name_map`) over the real file;
type column is what our checkpoint contains. All 47 distinct pairs + 3 global tensors:

| GGUF tensor | vLLM parameter | type |
|---|---|---|
| `token_embd.weight` | `model.embed_tokens.weight` | Q8_0 |
| `output.weight` | `lm_head.weight` | Q8_0 |
| `per_layer_token_embd.weight` | `model.layers.1.ple.ple_embedding.ngram_embedding.weight` | Q8_0 |
| `output_hc_down.weight` | `model.hyper_connection_mixer.input_mix_weight_down.weight` | Q8_0 |
| `output_hc_up.weight` | `model.hyper_connection_mixer.input_mix_weight_up.weight` | Q8_0 |
| `output_hc_norm.weight` | `model.hyper_connection_mixer.hc_norm.weight` | F32 |
| `blk.N.attn_qkv.weight` (GDN) | `layers.N.linear_attn.in_proj_qkv.weight` | Q8_0 |
| `blk.N.attn_gate.weight` (GDN) | `layers.N.linear_attn.in_proj_z.weight` | Q8_0 |
| `blk.N.ssm_beta.weight` | `layers.N.linear_attn.in_proj_b.weight` | Q8_0 |
| `blk.N.ssm_alpha.weight` | `layers.N.linear_attn.in_proj_a.weight` | Q8_0 |
| `blk.N.ssm_a` | `layers.N.linear_attn.A_log` (loader stores `log(-x)`) | F32 |
| `blk.N.ssm_dt.bias` | `layers.N.linear_attn.dt_bias` | F32 |
| `blk.N.ssm_conv1d.weight` | `layers.N.linear_attn.conv1d.weight` (unsqueeze(1)) | F32 |
| `blk.N.ssm_norm.weight` | `layers.N.linear_attn.norm.weight` | F32 |
| `blk.N.ssm_out.weight` | `layers.N.linear_attn.out_proj.weight` | Q8_0 |
| `blk.N.attn_q.weight` (QSA) | `layers.N.self_attn.q_proj.weight` (q + sigmoid gate, per head) | Q8_0 |
| `blk.N.attn_k.weight` | `layers.N.self_attn.k_proj.weight` | Q8_0 |
| `blk.N.attn_v.weight` | `layers.N.self_attn.v_proj.weight` | Q8_0 |
| `blk.N.attn_output.weight` | `layers.N.self_attn.o_proj.weight` | Q8_0 |
| `blk.N.attn_q_norm.weight` | `layers.N.self_attn.q_norm.weight` (`-1.0` applied) | F32 |
| `blk.N.attn_k_norm.weight` | `layers.N.self_attn.k_norm.weight` (`-1.0`) | F32 |
| `blk.N.indexer.q_proj.weight` | `layers.N.self_attn.indexer.index_qk_proj_q.weight` → merged into `index_qk_proj` | BF16 |
| `blk.N.indexer.k_proj.weight` | `layers.N.self_attn.indexer.index_qk_proj.weight` (+ q merged, q rows first) | BF16 |
| `blk.N.indexer.q_norm.weight` | `layers.N.self_attn.indexer.q_layernorm.weight` (`-1.0`) | F32 |
| `blk.N.indexer.k_norm.weight` | `layers.N.self_attn.indexer.k_layernorm.weight` (`-1.0`) | F32 |
| `blk.N.hc_attn_down.weight` | `layers.N.attn_hyper_connection.input_mix_weight_down.weight` (host dequant) | Q8_0 |
| `blk.N.hc_attn_inject.weight` | `layers.N.attn_hyper_connection.block_inject_weight.weight` (host dequant) | Q8_0 |
| `blk.N.hc_attn_up.weight` | `layers.N.attn_hyper_connection.input_mix_weight_up.weight` (host dequant) | Q8_0 |
| `blk.N.hc_attn_norm.weight` | `layers.N.attn_hyper_connection.hc_norm.weight` (`-1.0`) | F32 |
| `blk.N.hc_ffn_down.weight` | `layers.N.mlp_hyper_connection.input_mix_weight_down.weight` (host dequant) | Q8_0 |
| `blk.N.hc_ffn_inject.weight` | `layers.N.mlp_hyper_connection.block_inject_weight.weight` (host dequant) | Q8_0 |
| `blk.N.hc_ffn_up.weight` | `layers.N.mlp_hyper_connection.input_mix_weight_up.weight` (host dequant) | Q8_0 |
| `blk.N.hc_ffn_norm.weight` | `layers.N.mlp_hyper_connection.hc_norm.weight` (`-1.0`) | F32 |
| `blk.N.ffn_gate_inp.weight` | `layers.N.mlp.gate.weight` | F32 |
| `blk.N.ffn_gate_inp_shexp.weight` | `layers.N.mlp.shared_expert_gate.weight` (1-D → [1,H]) | F32 |
| `blk.N.ffn_gate_exps.weight` | `layers.N.mlp.experts.0.gate_proj.weight` (stacked; MoE loader slices) | Q8_0 |
| `blk.N.ffn_up_exps.weight` | `layers.N.mlp.experts.0.up_proj.weight` | Q8_0 |
| `blk.N.ffn_down_exps.weight` | `layers.N.mlp.experts.0.down_proj.weight` | Q8_0 |
| `blk.N.ffn_gate_shexp.weight` | `layers.N.mlp.shared_expert.gate_proj.weight` | Q8_0 |
| `blk.N.ffn_up_shexp.weight` | `layers.N.mlp.shared_expert.up_proj.weight` | Q8_0 |
| `blk.N.ffn_down_shexp.weight` | `layers.N.mlp.shared_expert.down_proj.weight` | Q8_0 |
| `blk.N.ple_key.weight` | `layers.N.ple.key_proj.weight` (merged into `ple.kv_proj`) | Q8_0 |
| `blk.N.ple_value.weight` | `layers.N.ple.value_proj.weight` (merged) | Q8_0 |
| `blk.N.ple_conv1d.weight` | `layers.N.ple.conv1d.weight` (unsqueeze(1)) | F32 |
| `blk.N.ple_norm_key.weight` | `layers.N.ple.norm_key.weight` (`-1.0`) | F32 |
| `blk.N.ple_norm_query.weight` | `layers.N.ple.norm_query.weight` (`-1.0`) | F32 |
| `blk.N.ple_norm_conv.weight` | `layers.N.ple.norm_conv.weight` (`-1.0`) | F32 |

Naming conventions the map also accepts but our export does **not** use (168 extra map entries,
harmless): fused `blk.N.attn_qkv_gate`, fused `blk.N.ssm_beta_alpha`, and
`blk.N.hc_{attn,ffn}_down_inject` (down+inject pre-merged). Our file ships the separate-tensor
form for all three, which the adapter handles by splitting at load time when the fused form is
present (`_split_fused_projections`).

Extra transforms applied by the adapter (`transform_weights`) that matter for correctness:
- **GDN value-head reorder**: GGUF tiles value heads across key heads; `in_proj_qkv`/`in_proj_z`/
  `in_proj_a`/`in_proj_b`/`out_proj` are permuted back (`restore_value_heads`). `out_proj` is
  dequantized before the permutation because a value head (128) can be narrower than a GGML
  block for some formats.
- `ssm_a` is stored as negative decay `-exp(A_log)`; loader applies `torch.log(-x)`.
- all Gemma-style norms (`hc_norm`, q/k norms, indexer layernorms, ple norms, MTP pre-norms)
  arrive as the *effective scale* and get `-1.0` to match the model's zero-based parameter.
- `A_log`/`dt_bias`/`in_proj_{a,b}` are permuted by value head (dim 0) when `value_heads/key_heads > 1`.
- `ffn_gate_inp_shexp` arrives flat `[H]` and is viewed `[1, H]`.
- indexer q/k GGUF tensors are merged into one `index_qk_proj` (q rows first, then the single k head).

---

## 5. The one real gap: Q8_0 MoE cannot be TP-sharded 8 ways

The fork shards GGUF expert tensors through `RoutedExperts.weight_loader` with
`full_load=True` (3-D tensors):
`final_shape[shard_dim] //= tp_size`, where for `w13` (gate/up) `shard_dim=1` (the 640-wide
intermediate **output** axis, rows of self-contained Q8_0 blocks → any tp is fine) but for `w2`
(down_proj) `shard_dim=2` (the **input** axis, i.e. bytes).

```
ffn_down_exps row bytes = 640/32 * 34 = 680 B
tp=2 -> 340 B = 10 blocks  OK
tp=4 -> 170 B =  5 blocks  OK
tp=8 ->  85 B = 2.5 blocks BROKEN (non-aligned Q8_0 block; kernel would read K=64 instead of 80)
```

TP=8 is impossible for the Q8_0 checkpoint as-is (`640/tp` must stay a multiple of 32). Every
other tensor in the model is fine at TP8 (dense K axes 2560/6144/10240 all stay 32-aligned when
divided by 8; expert `w13` rows are whole rows).

Consequences and options:

1. **Run TP=4 today (default in `infra/run_qwen38_q8.sh`).** No code change. Memory: experts
   119.5 GiB / 4 = 29.9 GiB/rank + 5.1 GiB other = 35.0 GiB/rank > 32 GiB, so the fork's
   automatic expert offload kicks in: with `--gpu-memory-utilization 0.9` the estimator
   (`estimate_gguf_expert_offload_gib`) offloads **~14.2 GiB/rank** (17.3 GiB at 0.95), i.e.
   ~2.3 GiB/rank of experts stay resident per expert-cache partition, rest read over PCIe/UVA
   with the gfx906 expert cache. Host cost: 4 × 14.2 GiB UVA + 54.4 GiB pinned PLE table
   ≈ 110 GiB host RAM (box has 377 GiB).
2. **TP=8 by padding the MoE intermediate** (not implemented; needs loader + kernel-touching
   work): pad 640 → 736/768 so each rank gets 92/96 (a multiple of 32) and fill the tail with
   zero blocks. Worst case rank 7 owns only padding. Then weights = 20.0 GiB/rank → **no
   offload, ~8 GiB KV/GPU**, i.e. much better decode. This is the recommended follow-up if TP4
   throughput is insufficient.
3. **TP=8 with expert-parallel (EP)**: not supported for GGUF — the MoE kernels take no
   `expert_map`, and `estimate_gguf_expert_offload_gib` explicitly bails out when
   `enable_expert_parallel` is set.

---

## 6. Memory plan (8 × 32 GiB = 256 GiB; model 188.2 GB = 175.3 GiB)

Component bytes (from `scratch/gguf_inventory.json`):

| component | bytes | GiB |
|---|---|---|
| MoE routed experts (Q8_0) | 128,345,702,400 | 119.5 |
| PLE n-gram table (Q8_0) | 54,400,261,120 | 50.7 |
| everything else (dense+embed+lm_head+HC+PLE) | 5,468,044,800 | 5.1 |
| **total** | **188,214,008,320** | **175.3** |

- PLE table → **pinned host memory by default** (`EngramConfig.cpu_offload=True`), 54.4 GiB
  host, 0 VRAM; each rank owns 1/tp of the rows and dequantizes only looked-up rows on GPU.
  This is the fork's intended mechanism; no need to invent one.
- Experts → per-rank `experts/tp`; at TP4 the overflow is auto-offloaded (§5).
- KV/workspace: `PREFILL_RUNTIME_HEADROOM = 512 MiB`, probe ≈ 512 MiB + 512 KiB/token
  (12,288 tokens → 7.0 GiB accounted at startup), FP32 SSM cache + FP16 QSA caches.
- **Do not use TP1/TP2**: TP2 leaves 59.8 GiB of experts per rank (≈36 GiB offloaded/rank).

---

## 7. Exact commands

Environment gotchas (both applied in `infra/run_qwen38_q8.sh`):
- `HSA_TOOLS_LIB=1` — **required**, otherwise `import vllm` (which promotes
  `libtorch_cpu.so` to `RTLD_GLOBAL` for profiling) makes the later `import triton`
  **segfault** (triton 3.9.0 / torch 2.14.1+gfx906). This is the intended escape hatch in
  `vllm/env_override.py:122`; cost = no external-HSA-tool GPU profiling.
- `PYTHONPATH=<fork>:...` — the editable install only resolves `vllm` from inside the tree;
  put the tree first on `PYTHONPATH` (or `cd` into it). Also `/opt/rocm/share/amd_smi`.

Static analysis (no GPU allocation; reads headers only):

```bash
./infra/run_qwen38_q8.sh probe
# or: HSA_TOOLS_LIB=1 PYTHONPATH=$PWD/gfx906-vllm:/opt/rocm/share/amd_smi \
#       /opt/venv/bin/python -m pytest gfx906-vllm/tests/gfx906/test_qwen38_gguf_static.py -v
```

Serve (TP4, GPUs 0-3):

```bash
./infra/run_qwen38_q8.sh serve --tp 4 --gpus 0,1,2,3
# equivalent:
HSA_TOOLS_LIB=1 PYTHONPATH=$PWD/gfx906-vllm:/opt/rocm/share/amd_smi \
  /opt/venv/bin/vllm serve \
  /home/powerfulghost/qwen38-flash-next/models/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  --served-model-name qwen38-flash-next \
  --tensor-parallel-size 4 --dtype half --max-model-len auto \
  --gpu-memory-utilization 0.92 --max-num-seqs 1 \
  --mamba-ssm-cache-dtype float32 \
  --attention-config '{"indexer_kv_dtype": "fp16"}' \
  --engram-config '{"cpu_offload": true}' \
  --enforce-eager
```

Offline greedy continuation (no HTTP, for golden-text comparison):

```bash
./infra/run_qwen38_q8.sh offline --tp 4 --gpus 0,1,2,3 --prompt "The capital of France is"
```

Optional MTP (not in the 6-shard `Q8_0/` directory; needs the fused 191 GB file):
`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` (the key is
`num_speculative_tokens`, not `num_tokens`; with the separate MTP GGUF file add
`"model": "<mtp>.gguf", "quantization": "gguf"`). **Measured 2026-12-15 on the venue-final `tp8final`
config: c1 +33.6 % (S1, 512) / +43.5 % (S2, 4096), c2 +9.7 %, c3–c8 −47…−58 % → gate to ≤2
concurrent requests only; full result, config, gate caveat and analysis in `notes/41_mtp_retry.md`
§5.4–§7 and §10 below.**

---

## 8. Unresolved gaps / risks

1. **First coherent generation not yet captured** — TP4 loads the model, config, tokenizer and PLE
   host table correctly (see §9) but the first boot was killed by host-RAM pressure during KV
   profiling and the boot is being driven by the coordinator. Unverified at runtime: numerics,
   coherence, KV capacity, decode t/s.
2. **Q8_0 TP8 unsupported** (§5). TP4 + ~14 GiB/rank host offload is the fallback; padded TP8
   is the proper fix.
3. **PLE Q8_0 lookup has no dedicated kernel** (only Q4_0 does). Per-token cost should still be
   small (16 rows × 160 values/token/layer, one PLE layer), but it is a decode-path risk to
   measure. `--engram-config '{"cpu_offload": true}'` keeps 54 GiB out of VRAM; `disk_offload`
   (read rows from the GGUF each step) is untested.
4. **`output_gate_type` is pinned to `sigmoid`** by the config synthesizer even though the GGUF
   carries no such field. If llama.cpp's reference uses SiLU here, logits diverge. Resolve with
   the golden-text comparison (agent `bench`).
5. **rope `mrope_interleaved=True` + sections [11,11,10]** — text-only prompts use identical
   positions on all 3 axes, so interleaving should be a no-op, but it is unverified.
6. **MTP** (`Q8_0_with_mtp_layer`, 1256 tensors) untested; adapter exists
   (`Qwen4ExpMTPGGUFAdapter`), `mtp_num_hidden_layers` comes from `nextn.*` blocks.
7. **`ssm_beta`/`ssm_alpha` → `in_proj_b`/`in_proj_a` order** is assumed from the adapter
   (`beta`→b, `alpha`→a). A swap would be a silent numeric error; golden text will catch it.
8. **Vision/mmproj** not relevant for the text-only Q8_0 dir (`models/` has separate
   `mmproj-{F16,BF16}.gguf`; do not put them next to the Q8_0 shards or the loader will build a
   multimodal model).

---

## 9. Measured facts from the real TP4 boots (gpus 4-7, 188 GB checkpoint)

Two boots were made with `--tensor-parallel-size 4 --dtype half --enforce-eager
--gpu-memory-utilization 0.92` (run 1) and `0.85 --max-model-len 32768 --max-num-seqs 1
--max-num-batched-tokens 4096` (run 2). Logs: `logs/qwen38_tp4_run1_died.out`,
`logs/qwen38_boot_lead.out`.

| observation | value | exact log line (abridged) |
|---|---|---|
| config+tokenizer synthesis from GGUF | OK | `tokenizer=/home/powerfulghost/.cache/vllm/qwen4exp_gguf_tokenizers/ff81f0867ba60080` |
| auto expert offload decision | **13.55 GiB/GPU** | `Estimated 13.55 GiB per GPU for GGUF expert offload. Using eager execution for the expert cache.` |
| weight load, cold page cache | 177–184 s | `Model loading took 19.01 GiB memory and 177.263820 seconds` |
| weight load, warm page cache | 115–127 s | `Model loading took 19.01 GiB memory and 115.207260 seconds` |
| resident weights / rank | **19.01 GiB** | (TP4: 29.9 GiB experts/rank total − 13.55 offloaded + 5.1 dense) |
| PLE n-gram table | **Q8_0, host-staged, 12.67 GiB/rank** | `Loaded GGUF PLE table: type=8, local_shape=(80000384, 170), storage=12.67 GiB on cpu, lookup_dtype=torch.float16` |
| PLE quantization method | `Qwen4ExpPLEGGUFEmbeddingMethod`, weight dtype uint8 on cpu | `Initialized AMD PLE embedding model.layers.1.ple.ple_embedding.ngram_embedding: quantization_config=GGUFConfig, quantization_method=Qwen4ExpPLEGGUFEmbeddingMethod, weight_dtype=torch.uint8, weight_device=cpu` |
| offloader | UVA | `Offloader set to UVAOffloader` |
| KV layout | hybrid BLNHC | `Using BLNHC KV cache layout.` |
| ext KV cache | disabled (gfx906 vmm patch) | `Disabling the extensible KV cache: HIP VMM probing is disabled on gfx906 (hipMemSetAccess hangs)` |
| engine startup | died in run 1 | `Worker proc VllmWorker-0 died unexpectedly (exit code: None)` ≈ 9 min after autotune start — signal kill under host-RAM pressure, not a Python error |

Interpretation: `local_shape=(80000384, 170)` = 320,001,536/4 rows × (160/32·34) bytes — the PLE table keeps
the **Q8_0 GGUF layout on the host** and is dequantized row-wise on the GPU, exactly as designed by the
fork; total across 4 ranks = **50.7 GiB pinned host** (54.4 GB / 1.074). Host peak per worker was therefore
≈ 12.67 (PLE) + 13.55 (expert offload) + ~3.5 (torch/ROCm) ≈ **29.7 GiB RSS**, ×4 ranks = 119 GiB, on top
of up to 188 GB of GGUF page cache — that (not VRAM) is what killed the worker.

## 9b. Why the first boots died (evidence, not speculation)

Both TP4 boots loaded the full model and then the engine vanished without a Python traceback
(`Worker proc VllmWorker-0 died unexpectedly (exit code: None)`, and later
`RuntimeError: Engine core initialization failed … Failed core proc(s): {}`). Evidence gathered:

- **No OOM kill**: `sudo dmesg -T | grep -E "Killed process|oom-kill|Out of memory"` → empty;
  swap still 41/49 GB free. The "host-RAM OOM" theory is **not** supported.
- **libLLVM segfaults**: 13 crashes on 2026-12-13 from 17:10 onward, all at the same instruction
  in `libLLVM.so.23.0git[842890,…]`, e.g.
  `[17:50:57] python[468667]: segfault at 0 ip … error 4 in libLLVM.so.23.0git` — that is
  Triton's in-process AMDGPU compile crashing (GDN `chunk_o` autotune is the suspected site;
  py-spy on a healthy worker showed `Autotuner._bench → compile_amdgpu`).
- The empty `Failed core proc(s): {}` is a reap race in
  `vllm/v1/engine/utils.py:1496-1508`: the poller fires on a dead process' sentinel before
  `exitcode` is set, so the dict is empty even though a process died.
- `ulimit -l` = 8192 KB on this host, hence the `mlock2 … Cannot allocate memory` warnings for
  the PLE / expert-offload host buffers. These are best-effort (pages are still pinned through
  `cudaHostRegister`) and are not the crash cause.

Diagnostic recipe for the next boot (all pure env, no rebuild):
`PYTHONFAULTHANDLER=1` (get a Python traceback if it is not a hard LLVM crash),
`VLLM_ENABLE_V1_MULTIPROCESSING=0` (run the engine in-process so a worker crash is logged in the
main log), `VLLM_LOGGING_LEVEL=DEBUG` for the diagnostic run only, drop page cache right before
launch, and `VLLM_QWEN4EXP_GDN_CHUNK_PREFILL=0` to skip the `chunk_o` autotune entirely (falls
back to the previous recurrent GDN prefill; slower prefill, but it should yield the first
serving baseline).

## 10. Config space: TP4 / TP4×PP2 / TP2×PP4 / MTP

| config | legal for Q8_0 MoE? | experts per rank | expert offload | notes |
|---|---|---|---|---|
| TP8×PP1 | **no** | — | — | 640/8 = 80 = 2.5 Q8_0 blocks (§5) |
| TP4×PP1 | yes (measured loading) | 29.9 GiB | 13.55 GiB/GPU (auto) | host peak 119 GiB; KV limited |
| TP4×PP2 | expected yes (layers split 24/24) | 16.0 GiB/stage | **0** (estimator disabled for PP>1) | host peak ≈ PLE 50.7 + 4×3.5 ≈ 65 GiB; ~19 GiB VRAM → ~8-10 GiB KV/GPU |
| TP2×PP4 | yes | 16.0 GiB/stage | 0 | 4× KV per rank, no 8-way PCIe AR; host PLE = 50.7 GiB |
| TP2×PP1 | yes | 59.8 GiB | ~40 GiB/GPU | host-RAM worst |

PP support evidence (files/lines):
- `vllm/model_executor/model_loader/gguf_loader.py:88-90` — auto expert-offload estimator returns 0 when
  `pipeline_parallel_size != 1` (so PP means no expert streaming; intended for TP4×PP2 because a stage fits).
- `vllm/model_executor/layers/quantization/gguf_moe_staging.py:75` — expert-cache auto-growth off for dp/pp>1.
- `gguf.py` and `fused_moe/routed_experts.py` — **no** PP references; the `full_load` expert sharding is
  layer-set agnostic → no silent-wrongness path.
- `vllm/models/qwen4_exp/amd/model.py` — `SupportsPP`; `PPMissingLayer` for `embed_tokens`, `lm_head`,
  final HC mixer; `get_pp_group()` gates at 447/500/526/571/632/754/1064/1141/1157; the PP boundary
  **materializes the delayed HC tuple before transport** (`model.py:632-638`, `IntermediateTensors({
  "hidden_states": …})`, width hc_count×hidden = 10240, matching `make_empty_intermediate_tensors`), and the
  next stage restarts with `prev_block_output=None` — correct.
- `vllm/config/speculative.py:1781` — MTP draft is forced to PP=1, so MTP+PP is not a conflict.
- Risk: **no test in `tests/` exercises qwen4exp/Qwen3.5 GGUF with PP>1** (`grep -r pipeline_parallel
  tests/*gguf*` → nothing). First expected failure is a hybrid-mamba-cache assertion at engine init, not
  weight loading.

MTP — **measured 2026-12-15 on the venue-final `tp8final` config; see `notes/41_mtp_retry.md`
§5.4–§7.** The fork's "+25–35 %" is a single-user number; our clean coherent-base re-test gives
**c1 +33.6 % (S1, 512-token prompt; 74.93 vs 56.07 tok/s, tpot 13.40 vs 17.90 ms) / +43.5 % (S2,
4096-token prompt; 78.23 vs 54.53 tok/s), c2 +9.7 % (90.3 vs 82.3 agg), c3–c8 −47…−58 % (the
real cliff is c3 = 9-row verify, first above the 8-row multivec band) → a c1–c2 serving candidate
only, NOT a throughput/default config** (needs an admission gate to ≤2 concurrent requests; no
engine flag). The old "MTP is −26 %" was a harness bug (the MTP arm was booted without the shipped
cudagraph flags) and is withdrawn — `notes/29` §5.2. An intermediate 02:02 boot on the pre-fix
build#2 `.so` reported c5–c8 ≈ −55 % and a "p2 acceptance collapse at batch ≥5": **both are void**
— build#2 corrupted dense Q8_0 GEMV rows 5–8, which is exactly the MTP draft width at c5/c6/c8;
on the coherent base p2 = .34–.47 at every concurrency (no collapse) and L = 1.99–2.19.
Required flags: `-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
-cc.decode_cudagraph_capture_request_sizes=[1,2,3,4,5,6,7,8]` (FINAL_FLAGS; the q=3 verify graphs
are 3,6,9,12,15,18,21,24 and the draft one-token graphs are [1,2,3,4,5,6,8]); KV pool −20.8 %
(466,957 vs 589,491); prefill/TTFT unchanged. Batch-8 gate on this arm is RED on criterion D only
(one-sided upper-bound: late 69 > 64; corruption signature 1–3 absent; A/B/C/E/G GREEN; lead-waived
for the coherent-base measurement). Wiring for reference:
- The tree already contains the full wiring: `qwen4_exp_mtp` ∈ `MTPModelTypes` (`speculative.py:91`),
  `Qwen4ExpMTP` (`vllm/models/qwen4_exp/amd/mtp.py:407`), `Qwen4ExpMTPGGUFAdapter`
  (`gguf_adapters/qwen4_exp.py:477`).
- `Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf` verified statically: single file, **1256
  tensors**, `block_count=49`, `nextn_predict_layers=1`, `blk.48.nextn.{eh_proj,enorm,hnorm,hc_head_down,
  hc_head_up,hc_head_norm}` + `blk.48.{attn_q,k,v,output,q_norm,k_norm,indexer.*,hc_*,ffn_*}`; config
  synthesis → `num_hidden_layers=48, mtp_num_hidden_layers=1`. The 32 `blk.48.*` tensors are deliberately
  unmapped by the *target* adapter (base `Qwen4ExpGGUFAdapter`) and mapped only by the MTP adapter
  (`blk.48.nextn.*` → `mtp.*`, `blk.48.<layer>` → `mtp.layers.0.*`).
- Command (fused file):
  ```
  QWEN38_Q8_FILE=.../Q8_0_with_mtp_layer/Qwen3.8-Flash-Next-Q8_0_with_mtp.gguf \
  ./infra/run_qwen38_q8.sh serve --tp 4 --maxlen 32768 --gmu 0.85 --max-num-seqs 1 \
    -- --max-num-batched-tokens 4096 --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
  ```
  standalone draft: add `"model": "<mtp>.gguf", "quantization": "gguf"` to the spec config.
- **`num_speculative_tokens` must be 2** (not ≥4): `speculative.py:1520-1545` warns that a verify batch of
  n+1 > 4 leaves the ROCm GGUF MMVQ combine fast path and re-reads weights per row (~2.5× slower decode).
- **Measured 2026-12-15 04:33–04:50 on `tp8final` + MTP n2 (label `mtp-final` :8100; tree
  `995c084e1d` clean, `_C` `ff25938d2c7d`, `_rocm_C` `6997287e0925`, FINAL_ENV + FINAL_FLAGS split
  `[1..8]`, fused MTP GGUF; boot 5 m 40 s; KV 466,957; resolved grid
  `[1,2,3,4,5,6,8,9,12,15,18,21,24]`; main FULL 2/2+8/8, spec prefill 8/8, spec decode 7/7, zero
  PIECEWISE):** c1 S1 **74.93 tok/s / 13.40 ms** vs 56.07 / 17.90 (+33.6 %; +33.9 % vs canonical
  17.867), L_S1≈1.97 → step 26.4 ms, breakeven 35.3 ms (margin 1.34×); S2 **78.23 / 12.83 ms**
  (+43.5 %), L_S2≈2.16 → step 27.7 ms, breakeven 39.8 ms; c2 **90.3 agg vs 82.3 (+9.7 %)**, step
  44.3 vs 24.3, L 1.99; c3 45.5 vs 109.1 (−58.3 %, step 136.8 = 4.98×), c4 55.8 vs 129.2 (−56.8 %),
  c5 64.4 vs 121.4 (−46.9 %), c6 65.8 vs 137.6 (−52.2 %), c7 65.6 vs 138.4 (−52.6 %), c8 79.5 vs
  151.0 (−47.3 %; step 221.3 vs 53.0 = 4.18×); prefill/TTFT unchanged; gates: **RED on D only** (late
  69 > 64; no 1–3 corruption signature; A/B/C/E/G GREEN; lead-waived). Details + acceptance audit
  + build#2-void note: `notes/41_mtp_retry.md` §5.4–§5.3.

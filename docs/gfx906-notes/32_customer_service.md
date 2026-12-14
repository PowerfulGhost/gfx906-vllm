# 32 — 客户推理服务（llama.cpp）部署与使用

状态：**已上线，2026-12-14 14:26 起运行**。

## 1. 拓扑

```
客户 ------------- ssh -L <本地端口>:127.0.0.1:18082 ------------> 203.88.125.79 (Cloudcone79)
                                                                        |
                                          ssh -R 127.0.0.1:18082:127.0.0.1:8081
                                                                        |
                                   本机(g292) llama-tunnel.service ---> 127.0.0.1:8081 llama-server
```

* 本机 `llama-server` 监听 **127.0.0.1:8081**（只绑本地，不对外）。
* `llama-tunnel.service`（已有，systemd 常驻）把本机 8081 反向转发到 `203.88.125.79:127.0.0.1:18082`。
* 客户侧只需对自己的 SSH 客户端做本地端口转发到 `203.88.125.79:18082`，然后请求 `http://127.0.0.1:<本地端口>/v1/...`。

已验证：从 `203.88.125.79` 上 `curl http://127.0.0.1:18082/health` → `{"status":"ok"}`，并且
`/v1/chat/completions` 能返回完整推理结果。

## 2. systemd 单元

| 单元 | 作用 | 文件 |
|---|---|---|
| `llama-server.service` | 在 ROCm 容器内跑 llama-server，映射到本机 8081 | `/etc/systemd/system/llama-server.service` → `infra/run_llama_service.sh` |
| `llama-tunnel.service` | 反向 SSH 隧道 8081 → 203.88.125.79:18082 | `/etc/systemd/system/llama-tunnel.service`（既有） |

两个都是 `enabled` + `Restart=always`，重启机器后自动恢复。

```bash
systemctl status llama-server.service llama-tunnel.service
sudo systemctl restart llama-server.service     # 约 75 s（page cache 热）恢复健康
docker logs -f llama-server-qwen38              # 服务日志
```

## 3. 服务配置

| 项 | 值 | 说明 |
|---|---|---|
| 模型 | Qwen3.8-Flash-Next Q8_0 GGUF（6 分片） | `/home/powerfulghost/qwen38-flash-next/models/Q8_0/...-00001-of-00006.gguf` |
| 构建 | llama.cpp fork `gfx906-opt` @ `9e8fd6141` | 含 gfx906 自定义 all-reduce / repack / fused MoE |
| 切分 | **TP2×PP4**（`GFX906_TP_SIZE=2`，`-sm tensor`） | 本机实测最快的部署形态 |
| GPU | 8× MI50 32GB，`-ngl 99` 全部层上卡 | |
| 上下文 | `-c 65536 -np 2` → **2 个并发槽，每槽 32768 tokens** | 加大要同时调 `-c`/`-np` |
| KV | `-ctk f16 -ctv f16`，`-fa on` | |
| batch | `-b 16384 -ub 1024` | 短 prompt 的 TTFT 主要靠它 |
| 加载 | `-lm mmap` | 首次加载 ~2-3 min，热重启 ~75 s |
| 接口 | OpenAI 兼容 + `--jinja` 聊天模板 + `--metrics` | |

关键环境变量（缺一不可）：
`HSA_FORCE_FINE_GRAIN_PCIE=1`（否则 gfx906 自定义 all-reduce 退回 RCCL）、
`GFX906_TP_SIZE=2`、`GPU_MAX_HW_QUEUES=8`、
`LD_LIBRARY_PATH=<build>/bin:/opt/rocm/lib:/opt/rocm/lib/llvm/lib`。

## 4. 接口

OpenAI 兼容端点（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/v1/embeddings` 视模型而定），
另有 `/health`、`/metrics`（Prometheus）、`/props`。

`model` 字段传任意字符串即可（当前只加载一个模型），例如 `"qwen"`。

```bash
curl http://127.0.0.1:<本地端口>/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"max_tokens":256}'
```

## 5. 推理模型的注意事项（重要）

Qwen3.8-Flash-Next 是**带思维链**的模型，llama.cpp 会把思考过程放进
`message.reasoning_content`，正文在 `message.content`。

* **`max_tokens` 一定要给足**（建议 ≥512）。如果给太小（例如 16），token 会全部消耗在
  `reasoning_content` 上，`content` 返回空字符串——这是正常现象，不是故障。
* 想关闭思考过程时，用 `--reasoning-format none` 重启服务，或在请求里通过 chat template 参数控制。
* 服务启动日志会提示 "chat template supports preserving reasoning, it is enabled by default"。

## 6. 实测性能（本机，同一权重）

| 指标 | 数值 |
|---|---|
| 解码 | **~40-46 tok/s**（实测一次 157 token 生成 3.97 s，含 64 token prompt → 39.6 tok/s） |
| prefill | pp512 857 t/s、pp4096 2190 t/s、pp131072 1728 t/s |
| 并发 | 2 个槽（`-np 2`） |
| 冷启动 | 首次 ~2-3 min（188 GB 权重），热重启 ~75 s |

## 7. 调整入口

改 `infra/run_llama_service.sh` 里的参数后 `sudo systemctl restart llama-server.service`：

* 更大上下文 / 更多并发：`-c 131072 -np 4`（每槽 32k），注意显存。
* 关思考：加 `--reasoning-format none`。
* 加鉴权：加 `--api-key <key>`（客户请求需带 `Authorization: Bearer <key>`）；当前未设，
  因为远端监听只绑在 `203.88.125.79` 的 127.0.0.1 上，只有该主机本地可达。

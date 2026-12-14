# 32 — 客户推理服务（llama.cpp）部署与使用

状态：**已上线，2026-12-14 14:26 起运行；14:40 起带 API token 与官方 Web UI**。

## 1. 拓扑

```
                    ┌─ 客户 A: ssh -L <本地端口>:127.0.0.1:18082 → 203.88.125.79
                    │
203.88.125.79 ──ssh -R 127.0.0.1:18082:127.0.0.1:8081──┐
(Cloudcone79)                                          │
                                                       ▼
客户 B: http://g292-z20-0.dynv6.net:8081 ────► [::]:8081  llama-webui.service（同源前置代理）
                                                       │   ├─ 静态文件（Llama Chat UI，免鉴权）
                                                       │   └─ 其余路径原样透传 + Authorization
                                                       ▼
                                          127.0.0.1:8082  llama-server（--api-key 在此生效）
```

* 对外只有一个端口 **8081**，由 `llama-webui.service`（`infra/llama_webui_proxy.py`）在 `[::]:8081` 提供，
  同时覆盖 **IPv4 回环**（反向隧道）和 **公网 IPv6**（dynv6 主机名）。
* 官方 Llama Chat UI（`@ggml-org/llama-chat` 0.5.0 静态构建，8.5 MB）由代理直接返回，**不需要鉴权**；
  所有 API 路径（`/v1/*`、`/props`、`/health`、`/slots`…）原样转发到 `127.0.0.1:8082`，
  由 `llama-server --api-key` 统一鉴权。
* 为什么需要这个代理：本机这版 `llama-server` 的 `--api-key` 中间件**连 `--path` 的静态文件也一起 401**，
  官方 UI 因此白屏（`_app/*.js` 被拒）；而且 `--host` 只能填一个地址，无法同时服务 IPv4 回环与公网 IPv6。

**两条访问路径均已实测通过**（从 203 机器发起）：

| 路径 | Web UI | 带 token 的 API |
|---|---|---|
| `http://127.0.0.1:18082/`（反向隧道） | 200 | 200 |
| `http://g292-z20-0.dynv6.net:8081/`（公网 IPv6） | 200 | 200 |

无 token 请求 API 一律 **401**。

## 2. systemd 单元

| 单元 | 作用 | 文件 |
|---|---|---|
| `llama-server.service` | 在 ROCm 容器内跑 llama-server，监听内部端口 127.0.0.1:8082 | `/etc/systemd/system/llama-server.service` → `infra/run_llama_service.sh` |
| `llama-webui.service` | 对外 [::]:8081：静态 Web UI + API 透传 | `/etc/systemd/system/llama-webui.service` → `infra/llama_webui_proxy.py` |
| `llama-tunnel.service` | 反向 SSH 隧道 127.0.0.1:8081 → 203.88.125.79:18082 | `/etc/systemd/system/llama-tunnel.service`（既有） |

两个都是 `enabled` + `Restart=always`，重启机器后自动恢复。

```bash
systemctl status llama-server.service llama-webui.service llama-tunnel.service
sudo systemctl restart llama-server.service     # 约 75 s（page cache 热）恢复健康
sudo systemctl restart llama-webui.service      # 秒级，只重启前置代理
docker logs -f llama-server-qwen38              # 推理服务日志
journalctl -u llama-webui.service -f            # 代理访问日志（含每次请求的路径与状态码）
```

## 3. 服务配置

| 项 | 值 | 说明 |
|---|---|---|
| 模型 | Qwen3.8-Flash-Next Q8_0 GGUF（6 分片） | `/home/powerfulghost/qwen38-flash-next/models/Q8_0/...-00001-of-00006.gguf` |
| 构建 | llama.cpp fork `gfx906-opt` @ `9e8fd6141` | 含 gfx906 自定义 all-reduce / repack / fused MoE |
| 切分 | **TP2×PP4**（`GFX906_TP_SIZE=2`，`-sm tensor`） | 本机实测最快的部署形态 |
| GPU | 8× MI50 32GB，`-ngl 99` 全部层上卡 | |
| 上下文 | **`-c 262144 --kv-unified -np 2`** → **单会话可用满 256k**，2 个槽共享一个大 KV 池 | 模型训练上下文即 262144 |
| KV | `-ctk f16 -ctv f16`，`-fa on` | |
| batch | `-b 16384 -ub 1024` | 短 prompt 的 TTFT 主要靠它 |
| 加载 | `-lm mmap` | 首次加载 ~2-3 min，热重启 ~75 s |
| 接口 | OpenAI 兼容 + `--jinja` 聊天模板 + `--metrics` | |
| **API token** | **`e7V6jYNpV5`**（`--api-key`，请求头 `Authorization: Bearer e7V6jYNpV5`） | |
| Web UI | 官方 Llama Chat（`@ggml-org/llama-chat` 0.5.0 静态构建） | 从 `:8081/` 直接打开 |
| 监听 | llama-server `127.0.0.1:8082`（内部）/ 代理 `[::]:8081`（对外） | |

关键环境变量（缺一不可）：
`HSA_FORCE_FINE_GRAIN_PCIE=1`（否则 gfx906 自定义 all-reduce 退回 RCCL）、
`GFX906_TP_SIZE=2`、`GPU_MAX_HW_QUEUES=8`、
`LD_LIBRARY_PATH=<build>/bin:/opt/rocm/lib:/opt/rocm/lib/llvm/lib`。

## 4. 接口

OpenAI 兼容端点（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/v1/embeddings` 视模型而定），
另有 `/health`、`/metrics`（Prometheus）、`/props`。

`model` 字段传任意字符串即可（当前只加载一个模型），例如 `"qwen"`。

```bash
curl http://<地址>:8081/v1/chat/completions \
  -H 'Authorization: Bearer e7V6jYNpV5' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"max_tokens":512}'
```

## 4b. Web UI 使用

浏览器打开 `http://g292-z20-0.dynv6.net:8081/`（或经隧道的本地端口）。
第一次会显示 **"Server Connection Error / Access denied"** + **Enter API Key** 按钮：

1. 点 **Enter API Key**，粘贴 `e7V6jYNpV5`，点 **Save & Retry**；
2. token 存在浏览器 localStorage 里，之后不再询问；
3. 页面里会显示模型名 `Qwen3.8-Flash-Next-Q8_0-00001-of-00006`，可以直接对话。

已用无头浏览器实测：输入「1+1等于几？」→ 折叠的 Reasoning 段 + 正文「1+1 等于 2。」，
prefill 508 tokens / 396 tk/s，生成 26.95 tk/s。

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
| 并发 | 2 个槽（`-np 2`），KV 统一共享池 |
| 上下文 | **262144 (256k) 实测可用**：262,000 token 提示词 prefill **1277 t/s**、205 s 完成；131,072 token **1325 t/s**、99 s |
| 冷启动 | 首次 ~2-3 min（188 GB 权重），热重启 ~75 s |

## 7. 调整入口

改 `infra/run_llama_service.sh` 里的参数后 `sudo systemctl restart llama-server.service`：

* 更多并发：`-np 4` 配合 `--kv-unified`（共享同一 256k 池），注意显存。
* 更大上下文需 RoPE 扩展（`--rope-scale`），模型原生上限就是 262144。
* 关思考：加 `--reasoning-format none`。
* 加鉴权：加 `--api-key <key>`（客户请求需带 `Authorization: Bearer <key>`）；当前未设，
  因为远端监听只绑在 `203.88.125.79` 的 127.0.0.1 上，只有该主机本地可达。

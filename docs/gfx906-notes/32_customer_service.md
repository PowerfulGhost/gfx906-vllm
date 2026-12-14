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
* 官方 Llama Chat UI（llama.cpp **master @`6f5774124`** 的 `ui/apps/chat` 静态构建，8.5 MB，
  部署在 `infra/webui-master/`）由代理直接返回，**不需要鉴权**；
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
| Web UI | Llama Chat，**llama.cpp master @`6f5774124`（2026-12-14）** 自建静态包 | 部署在 `infra/webui-master/`，`build.json` = `b13259+master.6f5774124`；旧 npm 0.5.0 包留在 `/home/powerfulghost/qwen38-flash-next/webui` 可回滚 |
| 图片输入 | **未启用**（`/props` → `modalities.vision=false`） | 原因见 §4c：fork 的 gfx906 Meta 后端处理图片 embedding 时会 SIGSEGV |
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

已用无头浏览器实测（新版 master 构建，2026-12-14）：填 token 后界面正常，
发「你好，用一句话介绍你自己」→ 折叠的 Reasoning 段 + 正文
「你好，我是通义千问，一个能陪你聊天、帮你创作、解答问题并协助你探索知识的 AI 助手。」，
prompt 16 tokens / 0.5 s / 34.92 tk/s，生成 90 tokens / 2.2 s / 41.12 tk/s。
（旧 0.5.0 版本的同类实测：prefill 508 tokens / 396 tk/s，生成 26.95 tk/s。）

## 4c. 图片输入（当前禁用）与 Web UI 升级记录（2026-12-14）

### 4c.1 图片输入：为什么关着

* 模型本身是多模态（`configuration.json`: `image-text-to-text`，`mmproj-F16/BF16.gguf` 在
  `~/qwen38-flash-next/models/`），本构建也带多模态支持：`bin/libmtmd.so`、`--mmproj*` 参数齐全，
  `tools/mtmd/models/qwen3vl.cpp` 支持 `qwen3vl_merger` 视觉塔。
* 加 `-mm mmproj-F16.gguf` 后服务能正常加载：`/props` → `vision:true`、`/v1/models` →
  `input_modalities:["text","image","video"]`。
* **但任何带图请求都会把 llama-server 打崩（SIGSEGV，退出码 139）**，文本请求不受影响。
  已实测两种配置均崩：视觉塔放 GPU（`-mmdev ROCm2`）和放 CPU（`--no-mmproj-offload`）。
  崩溃点在 prompt processing、`core` 栈顶为 `libggml-base.so` 里的
  `ggml_backend_meta_get_split_state`（fork 自研的 TP2×PP4 Meta 后端 split-state 逻辑），
  即**图片 embedding batch 触发的 Meta 后端 bug**，与视觉编码器放哪无关。
* 因此 `run_llama_service.sh` 里 **`-mm` 被注释/未传**（`MMPROJ` 变量保留备用）。
  客户现在发图只会得到 HTTP 500 `image input is not supported`，**不会宕机**。
* 将来要修：需要给 fork 的 Meta 后端补上 multimodal batch 的 split-state 处理（上游在
  2026-11-03 之后重构/修复过 meta backend，但本 fork 锁在 `b11804` base，未合入）；
  修好后重新加 `-mm "$MMPROJ" --no-mmproj-offload` 并重启即可。

### 4c.2 Web UI 已升级到 master 自建版

* 旧版本：npm `@ggml-org/llama-chat@0.5.0`（`build.json` = `b13100`，2026-12-08 发布）。
* 新版本：**llama.cpp master @`6f5774124`（2026-12-14）的 `ui/apps/chat` 源码自建**，
  部署目录 `infra/webui-master/`，`build.json` 写为 `b13259+master.6f5774124`。
  比 0.5.0 多了 0.5.0 之后合入 master 的 16 个 UI commit（含 serverUrl 路由修复、@ 提及附件、
  MCP 默认关闭、设置面板修复等）。
* 代理 `infra/llama_webui_proxy.py` 的 `WEBUI` 常量已指向新目录；可用环境变量
  `LLAMA_WEBUI_DIR` 覆盖，便于回滚。
* **回滚**：改回默认目录即可，无需重建：
  `sed -i 's#infra/webui-master#/home/powerfulghost/qwen38-flash-next/webui#' infra/llama_webui_proxy.py`
  （或把 `WEBUI` 默认值改回去），然后重启代理（见下）。
* **重建/再升级**（npm 包已是最新 0.5.0，master 有更新的 UI 时才需要）：

```bash
cd /tmp && rm -rf llama-master
git clone --depth 1 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp.git llama-master
cd llama-master && git sparse-checkout set ui
cd ui/apps/chat
# 注意1：环境里 NODE_ENV=production 时 npm 会跳过 devDependencies（构建工具都在 dev 里），必须显式包含
# 注意2：如 ~/.npm 无写权限，加 --cache /tmp/npm-cache
NODE_ENV=development npm ci --include=dev --min-release-age=0 --no-audit --no-fund
NODE_ENV=production npm run build            # 产物在 dist/
rm -rf /home/powerfulghost/dsh_inference_optimize/infra/webui-master && \
  cp -a dist /home/powerfulghost/dsh_inference_optimize/infra/webui-master
# dist/build.json 是 b0000 占位，需手写真实版本：
printf '{"version":"b13259+master.<sha>"}' > /home/powerfulghost/dsh_inference_optimize/infra/webui-master/build.json
```

### 4c.3 本次会话用到的重启技巧（无 sudo 时）

本会话所在 shell 没有 root（`sudo` 被 no-new-privileges 挡住），用下面方式应用脚本改动：

```bash
# llama-server：杀掉容器，systemd 的 Restart=always 会按最新脚本重新 docker run
docker stop -t 30 llama-server-qwen38        # 约 60-90 s 后 /health 变 200
# 代理：kill 掉 python 进程，systemd 3 s 内用新代码重启
kill $(pgrep -f llama_webui_proxy.py)
```

> 注意：改 `run_llama_service.sh` 的行尾续行 `\` 时不要把注释插在参数列表中间——
> 注释行会截断命令（本次曾因此把参数掉光、服务以默认 9931 端口/无鉴权启动，已修复）。
> 改动后先 `bash -n run_llama_service.sh` 校验。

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
* 加鉴权：加 `--api-key <key>`（客户请求需带 `Authorization: Bearer <key>`）；当前已设
  `e7V6jYNpV5`（见 §3）；`--api-key` 也会 401 掉 `--path` 的静态文件，所以 Web UI 必须走代理（见 §1/§4c）。
* 图片输入：**当前未启用**，开启前必须先修 fork 的 Meta 后端 multimodal bug，详见 §4c.1。
* 无 root 时应用改动：`docker stop llama-server-qwen38`（systemd 自动按新脚本重拉），
  代理用 `kill $(pgrep -f llama_webui_proxy.py)`，详见 §4c.3。

# 34 — GPU 排队与工作流分工（2026-12-14 22:40 起，到 02-15 09:00）

**硬规则：同时只允许一个 agent 占用 8 卡跑引擎。** 一个 188 GB 的加载 + 一次 boot 约 5-6 分钟，
并发两个会 OOM 并且把测量污染。CPU-only 的工作不限并发。

## 两条泳道（2026-12-14 23:00 修正：之前把 probe 也串行了，是调度失误）

| 泳道 | 占用 | 并行性 | 内容 | 判据 |
|---|---|---|---|---|
| **ENGINE** | **8 卡独占** | ❌ 一次只能一个 | TP8 端到端、矩阵、A/B arm、profiler | 绝对计时，任何并发负载都会污染 |
| **PROBE** | **1-2 卡** | ✅ 多路同时跑（各占不同卡） | L1 内核 bench、模块测试、数值校验、编译后冒烟 | 相对比较（tile A vs tile B），不加载大模型、只占几百 MB |

规则：
1. **PROBE 不需要排队等 ENGINE 释放全部 8 卡**——只要引擎没在跑，就可以把 4 个 probe 分别放到 GPU 0/1/2/3 同时跑。
2. **PROBE 与 ENGINE 不能重叠**：引擎跑的时候 probe 会同时偷带宽和算力，两边的数字都不可信。
   例外：纯正确性/相对比较的 probe 可以并行，但结论只能写"相对"，不能引用绝对 GB/s。
3. **ENGINE slot 之间是天然的空档**（boot 75 s + 测量 40 s，前后各有几分钟），把 PROBE 塞进空档。
4. **编译（build_ext）不需要 GPU，但必须没有引擎在跑**：它会重写 `_C.abi3.so`，而运行中的进程已经 mmap 了它。
   所以编译窗口 = 两个 ENGINE slot 之间的间隙（6 分钟足够）。
5. 每张卡的显存还必须留 ~11 GB 给引擎的 KV（引擎占 ~21 GB/32 GB），probe 只用几百 MB 完全没问题。
6. **ENGINE slot 抢占 PROBE lease**（2026-12-15 00:00 补）：引擎排队时，probe 持有者收到 5 分钟收尾通知后必须释放；probe 在下一个空档继续。引擎排队期间发的 probe lease 用短 TTL（10–15 分钟）。实时队列/状态/干预记录见 `notes/queue_status.md`（quartermaster 维护）。


## GPU 队列（按顺序，前一个释放后后一个才能 boot）

| # | agent | 任务 | 状态 |
|---|---|---|---|
| 1 | `reval2` | 两个断崖修复的完整重验证矩阵（S1-S4/P1/M2/M4/M8 + 数值门禁） | 运行中，持有 8 卡 |
| 2 | **`quick-probe`** | **4 分钟标定槽**：跑 `quick_probe.py --attach --check`，发布 scoreboard 首行并广播用法给所有 agent | 等 #1 |
| 3 | **`moerepack`** | **已编译的 32/64-token 宽 tile MoE 预填 kernel（当前被 Python 硬门控为 0）**：L1 probe → 3 行 dispatch 改动 → 数值校验 → 1 次 e2e 验证 | 等 #1（已插队） |
| 4 | `profile-decode` | decode 步内核级分解 + HIP graph node 成本 + NCCL_ALGO 扫描 | 等 #2 |
| 5 | `sched-throughput` | R2：`VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE` + `--long-prefill-token-threshold`（零代码） | 等 #3 |
| 6 | `mtp-retry` | R1：MTP 在 FULL graph 下重测（外部 fork 同模型 +17~40%） | 等 #5 |

释放后必须：`docker rm -f` 所有容器、`rocm-smi` 确认 0 %、然后 `send_message` 通知 lead 和下一位。

## 并行（不需要 GPU）

| agent | 任务 |
|---|---|
| `moerepack` | 预填成本分解（fill vs 专家 GEMM vs attention），决定 repack 还是去零 |
| `roofline-model` | 逐组件 roofline 账本，给出剩余空间排序 |
| `research-web` | 外部资料检索：MI50/gfx906、Q8_0 内核、MoE 预填、ROCm graph、调度 |
| `quick-probe` | 廉价验证协议（见 notes/38） |

## Boot 契约（retro-1 复盘后新增，2026-12-14 22:40）

复盘证据：昨夜 00:00-08:15 共 44 次 boot，其中 **26 次从未到达引擎初始化**；一个被混淆的 compile arm
烧掉 73 分钟；5 次 boot 在悄悄跑 14.94 GiB 专家换出而没人注意。

1. **先拿锁再 boot**：`infra/gpu_alloc.sh acquire 8 <label>`，释放时 `release`。队列顺序是 advisory，锁是硬保证。
2. **每个假设最多 3 次 boot**。超过就停下来重新设计实验，而不是再试一次。
3. **T+15 分钟没有产生新信息的 boot 立刻杀掉**（boot 本身 ~5 min，健康后 10 分钟还没有可用数据 = 方向错了）。
4. **交接不经过 lead**：上一位 `send_message` 下一位并同时告诉 lead 一行；下一位确认锁已释放后直接 boot，不要再等我转发（省 5-15 分钟/次）。
5. **boot 日志必须记录三行 provenance**：`Model loading took N GiB`、是否有 `Estimated ... offload`、`GPU KV cache size`。缺任何一行，这次测量的解释力就为零。
6. **实验前写明判据**：这次 boot 能改变哪个决策。写不出来就不要 boot。

## 验证成本规则（详见 notes/38）
1. **迭代用 `bench/quick_probe.py`**（1 次 boot + 3 个测量 ≈ 6 分钟），不要为每个改动跑全量矩阵；
2. 全量矩阵只在**里程碑**跑一次（用于对外发布数字）；
3. 保持 GGUF 在 page cache 里（**不要 drop_caches**），boot 从 250 s 降到 75 s；
4. 成本单位是 **boot 次数**，不是测量次数：一次 boot 里能测多少就测多少。

## 交接协议
1. 上一位释放 GPU 后 message 我（lead）"board free"；
2. 我 message 下一位 "board is yours"；
3. 下一位 boot 前先 `docker ps` 确认没有别人的容器。

---

## 补丁（retro-2 后新增，2026-12-15 06:58；round-2→4 的实操教训）

1. **boot 进行中不得改 csrc / 不得 commit 代码**：会移动 HEAD，使 `csrc newer than .so`、
   `csrc_dirty_since_build` 变脏，污染该行 provenance。做法（round-4 已验证有效）：
   **teardown 之后才 CLEAR** 下一位提交 csrc + 重建 —— `tp8hc` 行在 06:09:55 记录完毕后，
   06:10:20 发 CLEAR，moerepack 才 commit `a1b7c9e9da` 并启动 `_C` 重建；该行
   `dirty=0` / `csrc_dirty_since_build=0`。文档 commit 在 boot 期间可以落（只动 docs/），
   但同样建议等 teardown。
2. **引擎 load 阶段（boot → ready）不得在任一 GPU 上跑 probe**：round-4 有一次 4 s 的
   GPU1 probe 撞上 `tp8hc` 的 load 阶段（06:03:10–14）。本次未发现污染（行值与预期一致，
   且 c8 差异后来被 op 分析归因为 rebuild 噪声），但规则应是硬的：**引擎容器在跑 = 所有
   probe 停**（含 load 阶段）；要 probe 就等 teardown。
3. **重建（rebuild）不保证可复现**：`_C` 完整重建会把全部 7 个 `.so` 重新 hash
   （`ff25938d`→`66b8fb13`，`_rocm_C 6997287e`→`ff928eb5`；`_rocm_C` 源未变）。因此：
   - 任何 csrc 改动 → 重建后，**必须在同一新二进制上 boot 一次 flag-OFF 对照**再比较行
     （尤其当预期 delta < 3× cell 噪声时：`tp8hc` 在旧 `.so`、`tp8moe` 在新 `.so`，两行之
     差混入了 codegen drift；c8 51.63 vs 52.48 就是可见的 ~0.84 ms drift，不是 two-phase
     的效果）；
   - 报告/note 里 `.so` hash 变化要写成"重建 provenance"，不能写成"源变了"（源 diff 单独
     列：`d8c175c0f0..HEAD -- csrc`）。
4. **boot 期间文档冻结**：一位（doc-writer）在 teardown 后统一落 `99` + 镜像；owner 只写
   自己的 note；每轮目标 **1 次汇总 docs commit**（本轮 3–6 次 × 8 h 20 m ≈ 14 次，是
   close-out 拖到 1 h 45 m 的主因）。
5. **阶段边界**：当"配置/固定 pin/tile 类"杠杆全部测尽（`notes/99` §20 的判定：QSA 多行
   1.02× 关闭、pinned-FLA −3.3 ms 关闭、GDN chunked config ceiling 撤回、MoE two-phase
   已采纳），**停止 boot**，把报告收口；剩下的（GDN chunked ~80 ms @1–3 TF、手写 QSA
   HIP/asm、MoE w2 重构、HC epilogue ~18/21 ms）是**新阶段的 kernel 重构**，需要新计划，
   不要用剩下的时间窗去榨最后 0.1%。本轮 06:47 收口，board 空闲、0 容器、0 live lease。

6. **入口文档每轮收尾必须更新**：`notes/21`、`notes/34`、`notes/queue_status.md` 当轮收尾写 `Last update` 并指向权威章节（`notes/99` §17–§22 + 29 §Q + 37 + 33/42/41/49 的本轮节）。本轮停在 00:01 / 23:59 / 05:47，新读者从入口读会落后 6–7 小时。
7. **docs 收敛**：22:00–07:00 共 150 commits，其中 142 个是 docs（89%；04:00 单小时 29 个），与 boot 期间的 `--no-check`/镜像竞态叠加，拖长了 close-out。规则：每轮每 owner 最多 1 个 docs commit（只改自己拥有的 note + mirror），doc-writer 独占 99/29 §Q/queue_status + 统一镜像；轮末 1 个 close-out commit 落 99 + 受影响 note 镜像 + scoreboard。
8. **`--check` pin 随 canonical row 重钉、prefill 窗口收 ±2–3%**（见 notes/38 §13.3-3）：pin 停在 `tp8final` ±10% 时，repack+HC+MoE 的 +6.6% 都能通过，等于没有门。

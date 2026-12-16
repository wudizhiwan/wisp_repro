# 在 vLLM 上运行 WiSP

本分支将 WiSP 已公开的专家分页、共激活预取和 MV-WSA 动态分配移植到 vLLM 的 V1 引擎。vLLM 基点为 `72ff142c37564790a11a186e64bbcaa1d4441142`，WiSP 源码基点为 `e69641fd7d772ac8571bb789a125a79e38705ade`。[vLLM 源码](https://github.com/vllm-project/vllm/tree/72ff142c37564790a11a186e64bbcaa1d4441142) · [WiSP 源码](https://github.com/nokia-applied-research/WiSP/tree/e69641fd7d772ac8571bb789a125a79e38705ade)

## 在本机启动

从仓库根目录执行以下命令，模型路径按本机权重位置替换。

```bash
WISP_MODE=paged WISP_CAP_EXPERTS=16 WISP_DYNAMIC=1 \
  .venv/bin/vllm serve ~/moemodel/Qwen3-30B-A3B-Instruct-2507 \
  --enforce-eager --dtype bfloat16 --max-model-len 4096 \
  --kv-cache-memory-bytes 2147483648 --max-num-seqs 4
```

每层路由专家的完整权重加载到页锁定主存，GPU 只分配指定数量的槽。路由、共享专家、激活函数和加权合并沿用此版本的 vLLM。一次前向中，如果所有 token 用到的专家总数超过槽数，分页器会按输入顺序分组计算。主存需能容纳全部专家权重。首次加载的耗时受权重文件所在磁盘和页缓存影响。

| 设置 | 行为 |
| --- | --- |
| `WISP_MODE=paged` | 按路由结果从主存换入，每组内保护已命中的专家，按 LRU 淘汰 |
| `WISP_CAP_EXPERTS` | 每层初始槽数，默认取专家总数与 24 的较小者，至少为模型的 top-k |
| `WISP_MODE=resident` / `copy` | 两种校验方式，分别为初始化时装入全部专家和每次前向拷贝全部专家 |
| `WISP_DYNAMIC=1` | 启用排空后的物理扩缩容。单独指定也会启用分页 |
| `WISP_DYN_CAP_MIN`、`WISP_DYN_CAP_MAX` | 每层槽数的控制范围，必须包含初始槽数 |
| `WISP_DYN_KV_FLOOR_BLOCKS` | KV 块数下限。引擎另按最长单条请求、混合注意力分组和保留块计算可调度下限 |
| `WISP_DYN_HEADROOM`、`WISP_DYN_DEADZONE`、`WISP_DYN_MIN_INTERVAL_S` | 默认给峰值额外预留 15% 的 KV，变化至少 1 个专家槽即可调整，两次调整之间最短间隔为 0 秒 |
| `WISP_DYN_LOG_FILE` | 将实际调整前后的槽数、KV 块数、观测峰值、排队信号及预算追加为 JSONL |
| `WISP_DYN_QUEUE_PRESSURE` | 服务路径默认取 1，出现排队时按整池占满估计需求。作者的 AgentInstruct 分轮实验只使用实测占用峰值，对应取 0 |
| `WISP_PREFETCH=1 WISP_COOCCUR_ONLINE=1` | 从空共激活表开始学习，预测下一层并用单独的 CUDA 流提前拷贝。默认关闭预取 |
| `WISP_COOCCUR_PATH` | 与预取配合使用，读取原作者的 v1 JSON 或 JSON.GZ 共激活表，亦可继续在线学习 |
| `WISP_PLUGIN_DISABLE=1` | 用同一份安装运行原生 vLLM 对照 |

控制器记录每次调度分配完 KV 后的占用峰值。服务模式默认在出现排队时用当前池容量估计需求。请求和已提交的批次全部排空后，控制器将当前 GPU 专家槽和 KV 块的实际字节数相加，用这个预算计算下一轮的分配。计算只分配完整的槽和块，因此一轮取整剩下的零头不计入下一轮预算，启用原生 CPU KV 卸载时也遵循这条规则。实际变更会清除 GPU 前缀缓存，替换 worker 的 KV 张量、注意力元数据以及调度器的块池。跨轮复用前缀的实验需把这个开销计入。CUDA 上下文、激活和其他常驻权重另占显存。

## 将前缀 KV 卸载到主存

在前面的启动命令上加 `--enable-prefix-caching --kv-offloading-backend native --kv-offloading-size 1` 即可启用 `OffloadingConnector` 并为 KV 单独配置 1 GiB 主存。要按实际页数注册页锁定内存，可再加 `--kv-transfer-config '{"kv_connector_extra_config":{"exact_host_allocation":true}}'`。

调度器在完整注意力、滑动窗口和 Mamba 组之间求共同可恢复的前缀。worker 按组把所需的行写入主存，回载时只写到调度器分配的目标 GPU 块。混合组传输期间这些块持有引用，所有相关 worker 确认任务完成后才释放。[原生连接器实现](../../vllm/distributed/kv_transfer/kv_connector/v1/offloading)

启用 WiSP 专家分页时，连接器按层传输 KV。使用 `WISP_DYNAMIC=1` 时，控制器还会等待所有 KV 传输完成。调整 GPU 池的过程中，主存页和前缀索引继续保留。下一轮命中这些前缀时，连接器将数据读入新 GPU 池。可从连接器的 `GPU_to_CPU` 和 `CPU_to_GPU` 传输字节数核对这两个方向。

## 逐 token 核对和负载回放

下列命令对同一批文本使用贪心解码，记录每轮槽数、实际 KV 字节数、换入、命中、预取、输出 token ID 和耗时。每个实验组都在新进程中启动。`--concurrency` 控制每轮提交的请求数。如果要与其他引擎的调度配置对齐，可用 `--max-num-seqs` 单独指定引擎允许的最大序列数。

```bash
model="$HOME/moemodel/Qwen3-30B-A3B-Instruct-2507"
for arm in native fixed dynamic; do
  .venv/bin/python benchmarks/wisp_replay.py run --arm "$arm" \
    --model "$model" --out "/tmp/wisp-$arm.json"
done
.venv/bin/python benchmarks/wisp_replay.py compare /tmp/wisp-native.json /tmp/wisp-fixed.json
.venv/bin/python benchmarks/wisp_replay.py compare /tmp/wisp-native.json /tmp/wisp-dynamic.json
```

`--burst --async-scheduling --prefix-caching` 可测试先四个、再八个、最后四个请求的负载变化。原生组在显存紧张时可显式传入 `--cpu-offload-gb`。固定分页和动态分页使用同样的初始槽数和 KV 大小即可对齐可分配预算。与原生 CPU offload 做等显存吞吐对比时，还需校准原生组的 GPU 驻留权重和 KV 分配。

在 Qwen3.5-35B-A3B 上运行短测时，给两组都加上 `--max-model-len 2048 --max-batched-tokens 2048`。这份权重在本机的混合 Mamba KV 布局使用 1056-token 对齐块，vLLM 要求调度器单步 token 上限能容纳一整个块。Nemotron 的本地 checkpoint 可加上 `--trust-remote-code`。Gemma 和 Qwen3.5 走文本入口。

回放原作者的 AgentInstruct 实验时，脚本直接使用 `~/wisp` 中的会话构造、分轮函数和 KV 采样器。预热完成后，采样器在同一引擎进程中每 20 毫秒读取一次空闲块数。每轮请求完成后，动态组使用该轮采到的峰值决策一次，固定组记录同一指标。输出中的 `sampled_kv_peaks` 保存各轮实测值。首次执行需要能读取 `THUDM/AgentInstruct` 数据集。以下例子采用作者公开结果中的初始参数。原实验使用 Qwen3-30B-A3B，此处模型路径由使用者指定。可将 `os` 改为 `db`，也可将 `dynamic` 改为 `fixed`。[作者的运行记录](https://github.com/nokia-applied-research/WiSP/tree/e69641fd7d772ac8571bb789a125a79e38705ade/artifacts/dyn/2026-08-30_rtx3090)

首次回放时准备数据集依赖和原版脚本。如果已有对应版本的 WiSP 源码，可直接用 `--wisp-source` 指向该目录。

```bash
uv pip install datasets
git clone https://github.com/nokia-applied-research/WiSP.git "$HOME/wisp"
git -C "$HOME/wisp" checkout --detach e69641fd7d772ac8571bb789a125a79e38705ade
```

在本仓库运行动态分配实验。

```bash
model="$HOME/moemodel/Qwen3-30B-A3B-Instruct-2507"
WISP_DYN_CAP_MIN=16 WISP_DYN_CAP_MAX=48 WISP_DYN_KV_FLOOR_BLOCKS=640 \
WISP_DYN_HEADROOM=0.20 .venv/bin/python benchmarks/wisp_replay.py run \
  --model "$model" --arm dynamic --workflow os --wisp-source "$HOME/wisp" \
  --cap 32 --kv-bytes 2790000000 --max-model-len 8192 \
  --max-batched-tokens 2048 --concurrency 4 --max-conv 12 --max-turns 3 \
  --prefix-tokens 1500 --max-tokens 128 --out /tmp/wisp-os-dynamic.json
```

## 按 trace 做性能实验

`benchmarks.wisp_trace` 在独立的本地 OpenAI 服务上运行固定槽或动态槽实验。
直接使用预先校验、解包的 SWE 工作负载和对照组的 `capacity.jsonl`。
仓库随附的 [23 轮会话](../../checkpoints/wisp/README.md#用预热会话重建预测表) 仅用于预热预测器。模型权重和正式评测 trace 需另行准备。每次使用一个新的结果目录。

```bash
inputs="$HOME/wisp-results/trace-inputs/qwen3"
model="$HOME/moemodel/Qwen3-30B-A3B-Instruct-2507"
out="$HOME/wisp-results/qwen3-dynamic-mini"
.venv/bin/python -m benchmarks.wisp_trace.run \
  --model "$model" --workload "$inputs/workload" \
  --capacity "$inputs/capacity.jsonl" --out "$out" \
  --arm dynamic --mode mini --numa 0 --util 0.475
```

Qwen3.5 使用 `trace-inputs/qwen35` 和 `moemodel/Qwen3.5-35B-A3B`。
启动器按模型选择 FLASH_ATTN 或 TRITON_ATTN，Qwen3.5 另开纯文本模式和
`--mamba-cache-mode align`。对齐 TP1、BF16、eager、同步调度、最大长度
262144、四并发、每步 2048 tokens、分块 prefill、前缀缓存和原生 CPU KV 卸载。
两组都沿用 WiSP 的逐层 LRU，默认关闭预取。`--prefetch` 单独测在线学习预取。
启动器继承 `WISP_DYN_*` 调参变量（不继承日志路径），记录在 `run.json`。
可以加 `--model-manifest "$inputs/model.sha256"` 核对模型、权重分片和 tokenizer 的
SHA-256。文件清单使用 `sha256sum` 格式。模型检查在回放计时前完成。

| 参数 | 范围 |
| --- | --- |
| `--check-only` | 校验选中请求的 payload 哈希、模型、参考 token 和容量配置，打印命令后退出 |
| `--mode mini` | SM15 前两轮，使用原始请求、参考输出和轮间等待 |
| `--mode short` | 四名用户各自首轮和 SM15 第二轮，适合快速检查并发与前缀复用 |
| `--mode smoke` | 四名用户各自首轮、SM15 第二轮和长上下文探针，共六个请求 |
| `--mode full` | 四用户、32 会话、1014 请求。按计划到达，各用户 FIFO，保留轮间工具和末轮等待 |
| `--arm fixed` | 全程固定初始专家槽及 GPU KV 块数 |
| `--arm dynamic` | 保留 WiSP 自然排空后的动态调整，不插入强制排空 |

短测把会话到达和终止等待归零。长探针只有一个自然生成的 token，
分页下长 prompt 可能很慢。其余请求在 `/v1/completions` 的
`vllm_xargs.kwai_reference` 中携带 JSON 数组字符串。服务按已提交输出的位置
在每一步采样时强制选择参考 token，客户端核对 SSE token ID、结束标记及用量。
网络仍执行实际模型前向，强制回放无法证明自由生成的数值一致性。
轮间等待从上一轮最后一个 token 开始。TPOT 用首末 token 时间差除以
输出数减一，单 token 请求不参加 TPOT 统计。墙钟吞吐包括会话到达及工具等待。

### 对比和验收

启动时读取对照配置中的每层静态槽、GPU 块数及 CPU 池字节数。
弹性共享槽占用 KV 物理空间，不能再加进预算。`--util` 应和对照组相同，
显式指定块数时还要核对 `capacity.jsonl` 的实际容量。
调度器在启动后检查页宽、层数、专家字节数和各组块长。GPU KV 每次重新分配
均会重置 GPU 前缀，CPU 池保留。控制器按整个物理池统计峰值，包含保留块。
例如 Qwen3 配置为每层 17 槽和 16614 个 GPU 块时，准入下限为 16385 块，
全模型每层多一槽需要释放 288 块，因此即使排空也无法增至 18 槽。

| 日志 | 含义 |
| --- | --- |
| `run.json`、`effective-config.json`、`setup.jsonl`、`capacity.jsonl` | 版本、输入哈希、启动参数、实际初始预算、准入下限和可达上限 |
| `expert_counts.jsonl` | 从预热后开始计数，每个有请求完成的 step 写一次累计值。每层前向开始时按去重专家集合统计 needed、cached、in_flight、missing，混合 step 归入 prefill |
| `dynamic_slots.jsonl`、`wisp_decisions.jsonl`、`idle.jsonl` | 完成时实际容量和驻留数、动态组每次排空决策和原因、排空结束时的状态。决策记录调整前后每层及全模型槽数、KV 块数、字节数、峰值、排队信号、耗时、丢弃槽数和回滚 |
| `per_step.jsonl`、`gpu_memory.jsonl` | 调度数、抢占、并发、KV 使用、专家拷贝字节、PyTorch 显存高水位 |
| `prefix_admissions.jsonl`、`cpu_storage.jsonl`、`kv_jobs.jsonl`、`dma_kv.jsonl` | GPU 与 CPU 前缀命中、主存淘汰和按 KV 组实际页宽核算的双向流量 |
| `dma_expert_sample.jsonl` | 每 64 次实际装入专家采样一次 CUDA 时间。与 KV 传输重叠的采样时长只能作为观测下界 |
| `client/`、`engine_requests.jsonl`、两个 `*-analysis.csv` | 客户端时间线、流式输出、服务端排队和执行时间、逐请求和逐会话指标 |

自动验收通过后生成 `verified.json`。横向比较用 `expert_hit_rate`，
按 cached 总数除以 needed 总数，prefill、decode 分列。WiSP 会把一层的 token
切成多个能装入缓存的小组，`pager.hit_rate` 记录组内实际命中，包含同一步中的重复访问。
实际需求装载和预取流量计入 `step_totals`，扩缩容中从主存恢复的流量单列。
下列命令分别重新验收和横向汇总。横向汇总仅接受完整回放，检查输入、物理预算、
预取状态和关键服务参数，支持读取相同格式的对照组结果。

```bash
.venv/bin/python -m benchmarks.wisp_trace.report "$out"
.venv/bin/python -m benchmarks.wisp_trace.compare "$base_full" "$elastic_full" "$wisp_full"
```

## 预取预测表

使用仓库随附的 [四模型预测表](../../checkpoints/wisp/README.md) 可直接跳到[从同一份表回放](#从同一份表回放)。例如在仓库根目录设置 `table="$PWD/checkpoints/wisp/qwen3.json.gz"` 后即可用于 Qwen3。模型权重和评测工作负载需另行准备。

随附的四份表使用同一个预热会话，每个模型使用各自的 token 序列。请将预热会话与正式评测会话分开。同一模型的不同实验可以加载同一份
WiSP v1 共激活表。表中只有统计量与来源元数据，不包含请求原文、token 序列、KV、
驻留专家或 LRU 状态。每轮评测都启动新服务。为复用同一预测起点，请固定模型权重、
tokenizer 和预测表文件。预测表的模型标识按模型目录名或仓库 ID 的末段匹配。

### 构建一次

只有请求时，准备 JSONL 或 JSONL.GZ，每行一个请求。可用文本、prompt token ID
和可选的参考输出。指定参考输出时，`max_tokens` 必须等于其长度，省略时自动推导。

```jsonl
{"prompt":"What is a mixture of experts?","max_tokens":32}
{"prompt_token_ids":[12,34,56],"output_token_ids":[78,90,12]}
```

也可将 `--requests` 指向含 `pack.json` 和 `payloads/` 的预热工作负载目录。
支持 `prompt` 数组和 `vllm_xargs.kwai_reference` 字符串。先用 `--check-only`
在 CPU 校验输入和估算 decode 步数，去掉该参数后会在单张 GPU 上实际执行请求。

```bash
model="$HOME/moemodel/Qwen3-30B-A3B-Instruct-2507"
table="$HOME/wisp-tables/qwen3.json.gz"
.venv/bin/python -m benchmarks.wisp_trace.warmup \
  --model "$model" --requests "$HOME/warmup/qwen3.jsonl" \
  --cap 24 --util 0.475 --output "$table" --check-only
```

预热使用单并发、同步调度、BF16 和 eager 模式。关闭前缀缓存、预取拷贝和动态调整。
统计从引擎初始化完成后开始，跳过所有 prefill 分块。首个输出来自最后一个 prefill 分块，
因此生成 N 个 token 默认只计 N−1 个 decode 步。需要统计 prefill 时加
`--include-prefill`。可以用 `--limit` 限制读取的请求数。

已有每步的专家路由时，可以在 CPU 上直接构建。每行对应一次前向，
`phase` 取 `prefill` 或 `decode`，`experts` 依模型中的 MoE 层顺序列出从 0
开始的路由专家 ID。同一层同一步的重复 ID 只计一次。以下为两层模型的格式示例。

```jsonl
{"phase":"decode","experts":[[1,3],[2,5]]}
{"phase":"decode","experts":[[0,3],[1,5]]}
```

Qwen3-30B-A3B-Instruct-2507 每步提供 48 层、每层 128 个候选专家。
Qwen3.5-35B-A3B 每步提供 40 层、每层 256 个候选专家。
`--limit` 在此模式下限制按阶段筛选前的记录条数。

```bash
.venv/bin/python -m benchmarks.wisp_trace.warmup \
  --model "$model" --routes "$HOME/warmup/qwen3-routes.jsonl.gz" \
  --experts-per-layer 128 --output "$table"
```

两种构建方式任选一种。默认只统计 decode。输出支持 `.json` 和 `.json.gz`，
写完后一次性发布，已有文件不会被覆盖。命令输出包含输入摘要、记录数、实际观测步数、
共激活对数量及文件 SHA-256。保留原文件即可重复加载。

### 从同一份表回放

给 `benchmarks.wisp_trace.run` 加上对应参数。可先加 `--check-only`，
校验表的模型标识、层数、专家范围和计数。原版 v1 表缺少的模型和层数信息无法核对。

| 参数 | 初始状态 | 回放期间 |
| --- | --- | --- |
| 无 | 关闭预取 | 不预测 |
| `--prefetch` | 空表 | 在线学习 |
| `--prefetch-checkpoint "$table" --freeze-prefetch` | 预热表 | 只预测，冻结计数 |
| `--prefetch-checkpoint "$table"` | 预热表 | 预测并继续在线学习 |

```bash
inputs="$HOME/wisp-results/trace-inputs/qwen3"
for arm in fixed dynamic; do
  .venv/bin/python -m benchmarks.wisp_trace.run \
    --model "$model" --workload "$inputs/workload" \
    --capacity "$inputs/capacity.jsonl" --arm "$arm" --mode mini \
    --prefetch-checkpoint "$table" --freeze-prefetch \
    --out "$HOME/wisp-results/qwen3-$arm-frozen"
done
```

在线模式沿用 WiSP 的逐步更新规则，包括评测中的 prefill。更新只存在于本次进程，
不会写回文件。冻结可固定统计量，实际预测仍取决于当前步路由和专家槽数。
`run.json` 记录启动器计算的 SHA-256，worker 加载时复核。
`verified.json` 中的 `prefetch_metrics` 包含初末计数、预测精确率和召回率，
以及实际提前装入的专家中首次被使用的比例。未使用的传输字节包括未用就被淘汰、
以及结束时仍未使用的两部分。预测命中包含已驻留专家，未必产生提前拷贝。
横向比较默认要求预取策略和文件摘要相同。需要比较不同策略时显式给
`benchmarks.wisp_trace.compare` 添加 `--allow-prefetch-difference`。

## 适配范围

当前实现针对单张 CUDA GPU、eager、Triton FusedMoE 和无偏置的路由专家。多模态模型的回放入口使用文本推理。KV 卸载使用原生 `OffloadingConnector` 和 `CPUOffloadingSpec`。多卡并行、LoRA 和 CUDA Graph 超出本次验证范围。序列化 block-FP8 的专家权重和块缩放张量已接入同一分页器，端到端核对覆盖 BF16。初始分配由用户提供的槽数和 KV 大小确定。作者公开的静态配置脚本也能从给定比例换算这些值。论文所用离线模拟器与初始比例求解器未公开。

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

## 适配范围

当前实现针对单张 CUDA GPU、eager、Triton FusedMoE 和无偏置的路由专家。多模态模型的回放入口使用文本推理。KV 卸载使用原生 `OffloadingConnector` 和 `CPUOffloadingSpec`。多卡并行、LoRA 和 CUDA Graph 超出本次验证范围。序列化 block-FP8 的专家权重和块缩放张量已接入同一分页器，端到端核对覆盖 BF16。初始分配由用户提供的槽数和 KV 大小确定。作者公开的静态配置脚本也能从给定比例换算这些值。论文所用离线模拟器与初始比例求解器未公开。

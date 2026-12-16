# WiSP 预取预测表

四份文件保存了各模型预热后的跨层专家共激活计数。克隆仓库后可以直接加载，无需重新执行预热请求。模型权重需另行准备，所用版本见下表。

| 模型和固定版本 | 预测表 | MoE 层数 | 每层专家数 | Decode 步数 |
| --- | --- | ---: | ---: | ---: |
| [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) | `qwen3.json.gz` | 48 | 128 | 4,147 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/ec2d4ece1ffb563322cbee9a48fe0e3fcbce0307) | `qwen35.json.gz` | 40 | 256 | 4,364 |
| [Gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4c55b528bdc40b4e79ed7fd4e2f8e46fa5aaed5a) | `gemma4.json.gz` | 30 | 128 | 4,961 |
| [NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/tree/cbd3fa9f933d55ef16a84236559f4ee2a0526848) | `nemotron.json.gz` | 23 | 128 | 4,342 |

## 加载预测表

在仓库根目录执行以下命令，先校验文件，再用本分支安装的 vLLM 启动 Qwen3。模型目录的末段应与 [manifest.json](manifest.json) 中的 `model` 相同。

```bash
(cd checkpoints/wisp && sha256sum -c SHA256SUMS)
model="$HOME/moemodel/Qwen3-30B-A3B-Instruct-2507"
table="$PWD/checkpoints/wisp/qwen3.json.gz"
WISP_MODE=paged WISP_CAP_EXPERTS=16 WISP_DYNAMIC=1 \
  WISP_PREFETCH=1 WISP_COOCCUR_ONLINE=1 WISP_COOCCUR_PATH="$table" \
  .venv/bin/vllm serve "$model" --enforce-eager --dtype bfloat16 \
  --max-model-len 4096 --kv-cache-memory-bytes 2147483648 --max-num-seqs 4
```

每次启动从同一份表开始在线学习，更新只保留在进程内。需要冻结计数时设置 `WISP_COOCCUR_ONLINE=0`。切换模型时一起替换权重路径和预测表。Qwen3.5、Gemma 4 的文本推理加 `--language-model-only`。Nemotron 预热时对已核验的本地模型使用了 `--trust-remote-code`。

使用 [trace 回放入口](../../docs/features/wisp.md#按-trace-做性能实验) 时，在 `benchmarks.wisp_trace.run` 命令中传入 `--prefetch-checkpoint "$table"`，冻结时再加 `--freeze-prefetch`。该入口目前内置 Qwen3 和 Qwen3.5 的评测配置。四个模型都可通过上面的环境变量加载各自的表。

## 预热来源与复现范围

这些表由本项目用独立的 23 轮会话生成。四个模型分别在单张 A100 80 GiB 上使用 BF16、单并发和完整的专家槽容量，逐轮回放各自的参考 token。仅统计 decode，跳过引擎初始化和所有 prefill 分块。每轮首个输出来自 prefill，所以总观测步数等于参考输出 token 数减 23。

[清单](manifest.json) 记录模型版本、输入摘要、计数和文件摘要。预测表采用 WiSP v1 JSON.GZ 格式，不含提示词、输出 token、模型权重、KV 或专家驻留状态。原始预热请求和评测 trace 未随仓库分发。要从其他数据构建新表，请参阅[预热说明](../../docs/features/wisp.md#构建一次)。

本项目复现了 WiSP 已公开的在线方法。原论文的预热表、离线模拟器和初始显存比例求解流程未公开，实验的初始专家槽和 KV 预算需另行指定。

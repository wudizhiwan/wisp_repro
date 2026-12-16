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

## 用预热会话重建预测表

[conan-warmup.zip](conan-warmup.zip) 保存了一个来自 SWE-smith 的 23 轮 Conan 会话 `WU-SM00`。压缩包里的四份 JSONL 分别对应上表的四个模型。例如 `qwen3.jsonl` 生成 `qwen3.json.gz`。每行是一轮请求，`prompt` 是输入 token ID，`vllm_xargs.kwai_reference` 是参考输出 token ID 的 JSON 字符串。四个模型的 token 序列各自独立，不能互换。

建表时在单张 A100 80 GiB 上使用 BF16、单并发和完整的专家槽容量。预热程序按顺序执行请求并核对参考输出，跳过引擎初始化和所有 prefill 分块。每轮首个输出来自 prefill，所以总观测步数等于参考输出 token 数减 23。

在仓库根目录运行下面的 Bash 命令。修改 `key` 即可选择模型。默认只在 CPU 上检查输入，实际建表时去掉最后的 `--check-only`，并准备好对应的本地权重。Nemotron 使用 `--trust-remote-code`，请使用上表中已核验的版本。

```bash
key=qwen3
work=$(mktemp -d)
(cd checkpoints/wisp && sha256sum -c SHA256SUMS) || exit 1
unzip -q checkpoints/wisp/conan-warmup.zip -d "$work"
extra=()
case "$key" in
  qwen3)    model=Qwen3-30B-A3B-Instruct-2507; cap=128; max_len=24576 ;;
  qwen35)   model=Qwen3.5-35B-A3B; cap=256; max_len=24576 ;;
  gemma4)   model=gemma-4-26B-A4B-it; cap=128; max_len=28672 ;;
  nemotron) model=NVIDIA-Nemotron-3-Nano-30B-A3B-BF16; cap=128; max_len=28672
            extra+=(--trust-remote-code) ;;
  *) exit 1 ;;
esac
VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_DEEP_GEMM=0 PYTHONHASHSEED=0 \
  .venv/bin/python -m benchmarks.wisp_trace.warmup \
  --model "$HOME/moemodel/$model" --requests "$work/conan-warmup/$key.jsonl" \
  --cap "$cap" --util 0.975 --max-model-len "$max_len" --max-batched-tokens 2048 \
  --output "$PWD/rebuilt/$key.json.gz" "${extra[@]}" --check-only
```

实际建表会写入 `rebuilt/`，已有文件不会被覆盖。压缩包中的 `warmup.py` 是向已启动服务发送 HTTP 请求的客户端，生成 checkpoint 请使用上面的 `benchmarks.wisp_trace.warmup`。

[清单](manifest.json) 中的 `source_sha256` 对应原始 ZIP，模型条目中的 `input_sha256` 对应解压后的 JSONL，`sha256` 对应已发布的预测表。预检输出的 `source_sha256` 应和该模型的 `input_sha256` 一致。固定参考输出只约束 token 序列，不同硬件或推理内核仍可能产生不同的专家路由。需要完全相同的初始统计量时，请直接使用随附的预测表。

## 复现范围

预测表采用 WiSP v1 JSON.GZ 格式，不含提示词、输出 token、模型权重、KV 或专家驻留状态。原始预热输入和参考输出单独存放在 ZIP 中。模型权重与正式评测 trace 需另行准备。要从其他数据构建新表，请参阅[预热说明](../../docs/features/wisp.md#构建一次)。

本项目复现了 WiSP 已公开的在线方法。原论文的预热表、离线模拟器和初始显存比例求解流程未公开，实验的初始专家槽和 KV 预算需另行指定。

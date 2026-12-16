<!-- markdownlint-disable MD001 MD041 -->

# WiSP 复现 · vLLM V1

本仓库将 WiSP 在 vLLM 0.11.2 上公开的专家分页、共激活预取和在线显存分配移植到 vLLM V1。复现基点为 [WiSP `e69641fd`](https://github.com/nokia-applied-research/WiSP/tree/e69641fd7d772ac8571bb789a125a79e38705ade) 和 [vLLM `72ff142c`](https://github.com/vllm-project/vllm/tree/72ff142c37564790a11a186e64bbcaa1d4441142)。

- **专家分页器**将完整的路由专家权重保存在页锁定主存中，按需加载到 GPU，按 LRU 淘汰。[分页器实现](vllm/model_executor/layers/fused_moe/wisp.py)
- **专家预取**支持从空表在线学习，也可以用独立的预热请求或已记录的专家路由构建共激活表。每次回放加载同一份文件，可冻结计数或继续在线更新。[预测表构建和加载](docs/features/wisp.md#预取预测表)
- **MV-WSA 控制器**在引擎排空后，根据上一轮共享 KV 块池的占用峰值、安全余量和容量下限估算下一轮需求，把剩余预算分给专家槽。所有 cache group 共用一个峰值。[控制器实现](vllm/v1/engine/wisp.py)
- **原生 KV 卸载**通过扩展 vLLM 的 `OffloadingConnector` 支持多种 cache group。GPU 池重建后，连接器可从主存回载已保存的前缀。[连接器实现](vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py)

固定参考 token 的性能实验支持比较固定槽和动态槽两组，记录每次分配、专家命中、预取、KV 传输和请求延迟。[按 trace 回放和验收](docs/features/wisp.md#按-trace-做性能实验)

## 预测器预热会话和 checkpoint

仓库提供 [Qwen3、Qwen3.5、Gemma 4 和 Nemotron 3 Nano 的四份 checkpoint](checkpoints/wisp/README.md) 和生成它们的 [23 轮预热会话](checkpoints/wisp/conan-warmup.zip)。四个模型分别回放同一个 SWE-smith 会话 `WU-SM00`，按各自的参考 token 执行推理。预测器只统计 decode 阶段的跨层专家共激活次数。

- 准备好对应版本的模型权重后，可以[**直接加载 checkpoint**](checkpoints/wisp/README.md#加载预测表)，无需解压会话或重新预热。每次启动从同一份表开始，可选择冻结计数或继续在线学习。
- 要[**从预热会话重新建表**](checkpoints/wisp/README.md#用预热会话重建预测表)，请解压会话并选择模型对应的 JSONL。正式评测 trace 需另行准备，避免复用预热会话。

## 复现步骤

在单张 CUDA GPU 上，从仓库根目录安装本分支。以下示例用相同的初始专家槽数和 KV 预算，分别回放固定分配和动态分配，再核对生成的 token ID。

```bash
uv venv --python 3.12
uv pip install -e . --torch-backend=auto
for arm in fixed dynamic; do
  .venv/bin/python benchmarks/wisp_replay.py run --arm "$arm" \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507 --cap 16 --kv-bytes 2147483648 \
    --out "/tmp/wisp-$arm.json"
done
.venv/bin/python benchmarks/wisp_replay.py compare /tmp/wisp-fixed.json /tmp/wisp-dynamic.json
```

复现作者的 AgentInstruct 四并发实验时，脚本复用原仓库的会话构造和 20 ms 采样器，逐轮记录 KV 峰值与分配结果。初始专家槽数和 KV 预算由运行参数指定。原作者尚未公开离线模拟器和初始比例求解器。[实验参数与回放命令](docs/features/wisp.md) · [回放脚本](benchmarks/wisp_replay.py)

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vllm website to help you get started with vllm. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, and more.

vLLM seamlessly supports 200+ model architectures on HuggingFace, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

Install vLLM with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv pip install vllm
```

Or [build from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source) for development.

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)

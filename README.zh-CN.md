# `xullm` — 纯 Xu 本地 LLM 推理与服务引擎

[English](README.md) · [简体中文](README.zh-CN.md) · [官网](https://xullm.xulang.org/zh/)

`xullm`（`github.com/xulang-org/xullm`）是从原 `examples/llm_engine` 独立出的纯 Xu 本地大模型推理、服务、离线量化、多模态视觉（VLM）、语法约束解码与 LoRA 后训练引擎，直接编译为原生机器码（`arm64` / `x86_64`），零 C/C++ 推理运行时依赖。

它提供类似 `llama.cpp` 的单二进制 CLI 与兼容 OpenAI / Anthropic / Responses / Ollama 的 HTTP/SSE 服务，底层直接复用 Xu 标准库 `#tensor`、`#sync/pool`、`#net/http`、`#image` 以及编译器 MIR 张量融合（`--tensor-fusion --tensor-fast-math`）；底层张量原语保留在 `xu/src/tensor`，GPU 后端保留在 `packages/gpu` 与 `packages/llm_metal`。

## 模块结构

- [main.xu](main.xu)：极简 `@main` 入口，直接委托 `cli.run()`。
- [common/](common/)（`@common`）：零内部依赖叶子包，提供小端二进制读写、文本/JSON 辅助与 GGUF 元数据常量与跳过/读取工具（`binary.xu`、`text.xu`、`gguf_io.xu`）。
- [mcore/](mcore/)（`@mcore`）：模型配置与核心数据结构、支持 Mamba 快照的 Paged KV Cache、复用 `InferScratch` 与 RoPE/YaRN 旋转表构建（`types.xu`、`kv.xu`、`scratch.xu`、`rope.xu`）。
- [tokenizer/](tokenizer/)（`@tokenizer`）与 [sampler/](sampler/)（`@sampler`）：SentencePiece/GPT-2 BPE 分词、工具调用/`<think>` 标签解析、对话模板（ChatML/Llama-3/Gemma/Gemma-4/Mistral）、采样、logit bias/softcap、JSON 状态约束与 logprobs。
- [engine/](engine/)（`@engine`）：保留 9 个 MIR `--tensor-fusion` 热路径算子（`kernels.xu`）、CPU/紧致权重分发（`dispatch.xu`）、Transformer/MoE/MLA/Mamba/Gemma-4 前向（`forward.xu`）、预填充与连续批处理（`batch.xu`）、生成/困惑度/检视/投机解码（`generate.xu`）。
- [loader/](loader/)（`@loader`）：统一的 SafeTensors/mmap 加载器（`safetensors.xu`）、模块化 GGUF v2/v3 流式加载（`gguf_header.xu`、`gguf.xu`）、HF 分片目录加载（`hf.xu`）、LoRA 加载与合并（`lora.xu`）及分阶段 Metal 初始化与流式规划（`metal_init.xu`）。
- [serve/](serve/)（`@serve`）：HTTP/SSE 连接循环（`http.xu`）、零依赖内置 Web Chat UI（`webui.xu`）、OpenAI/Anthropic/Responses/Ollama 协议解析与输出格式化（`protocol.xu`）、基于 `ServeSlot` 的连续批处理调度器（`scheduler.xu`）。
- [train/](train/)（`@train`）：共享 `LoraTrainCtx`（`common.xu`）及 SFT（`sft.xu`）、DPO（`dpo.xu`）、GRPO/RLVR（`rl.xu`）、蒸馏（`distill.xu`）训练器。
- [cli/](cli/)（`@cli`）：命令帮助（`help.xu`）、支持浮点采样参数与拼写纠错的 `CliOptions` 解析器（`options.xu`）、`run`/`chat` 交互式 REPL（`chat.xu`）与分命令执行器（`commands.xu`）。
- [gpu_metal/](gpu_metal/)（`@gpu_metal`）：零内部依赖的 Apple Metal 后端（`mod.xu`、`encode.xu`、`forward.xu`、`shaders.xu`、`stream.xu`）。
- [mt/mod.xu](mt/mod.xu)（`@mt`）：零内部依赖的多线程 CPU 辅助模块。
- [vision/mod.xu](vision/mod.xu)（`@vision`）：`--mmproj` ViT+MLP 视觉编码器，支持 SafeTensors 投影器与 `mmproj.gguf`（`F32`/`F16`/`BF16`），支持 PNG、JPEG、PPM、24 位 BMP、base64 `data:` URI、`http(s)://` URL 与 `rgb:` 解码，内置 SSRF/LFI 图像加载策略（`ImageLoadPolicy`）、双线性缩放与多图嵌入提取。
- [gbnf/mod.xu](gbnf/mod.xu)（`@gbnf`）：GBNF 语法编译器、Trie 索引 `VocabIndex` + `GbnfMaskCache`（含 `grammar_hash` 键校验）与原生 JSON Schema → GBNF 编译器（支持 `--json-schema` 与 HTTP `response_format`/`text.format`，包含 `$ref`/`$defs`、`allOf`、`anyOf`/`oneOf`、`enum`/`const`、`pattern` 及数值/长度/数组边界）。
- [quantize/mod.xu](quantize/mod.xu)（`@quantize`）：多源离线 GGUF v3 量化器，支持 SafeTensors（`F32`/`F16`/`BF16`）、HuggingFace 目录或现有 GGUF 文件，输出 `q4_0`、`q8_0`、`q4_k`、`q5_k`、`q6_k`、`q4_k_m` 与 `q5_k_m`。
- [models/mod.xu](models/mod.xu)（`@models`）：本地模型缓存管理（`models list`、`models pull`、`models rm`）。

## 支持格式与架构

- **模型容器**：HuggingFace 目录（`config.json` + 单文件或分片 `model.safetensors` + `tokenizer.json` / `tokenizer_config.json`，支持 `F32`/`F16`/`BF16`/`F8_E4M3`）、单文件 SafeTensors 与流式 GGUF（`F32`、`F16`、`BF16`、`F8_E4M3`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q8_0`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`，含 `p4k4` SIMD 重排与 `--q8k-act` / `--f32-act` 整数激活点积）。
- **模型架构**：LLaMA、Qwen2 / Qwen3（`qkv` 偏置、`qk_norm`、`attention.key_length`）、Gemma / Gemma2、Mistral（滑动窗口）、MoE 混合专家（Mixtral、Qwen2-MoE、DeepSeek 共享专家）、MLA 多头潜在注意力（DeepSeek-V2/V3/R1）、**Mamba SSM 与混合架构**（含投机解码拒绝时状态快照回放回滚）、**VLM 多模态（`--mmproj`）** 及内联 `<image>` 交织、部分 RoPE、交错/NeoX RoPE（`--rope-type auto|norm|neox`）与线性/YaRN RoPE 缩放。
- **分词器与对话模板**：SentencePiece BPE、GPT-2 字节级 BPE、`ids:1,2,3` 显式输入与自动模板检测（ChatML / Llama-3 / Gemma / Mistral）。

## 构建与验证

```sh
make check
make build
make test
```

- `make build`：启用 `--tensor-fusion --tensor-fast-math` 编译 `build/xullm`。
- `make build-strict`：仅启用 `--tensor-fusion` 编译严格浮点模式 `build/xullm-strict`。
- `make bench-cpp`：与 Clang C++（`-O3` / `-O3 -ffast-math`）进行同构推理基准对比。
- `make bench-llamacpp MODEL=/path/to/model.gguf`：与 `llama.cpp` 对比分词、贪婪解码一致性、吞吐与内存占用。

## 快速开始

```sh
# 单轮流式生成（Apple Silicon 默认自动启用 Metal GPU、自动线程数、ctx=4096、f16 KV 与对话模板）
./build/xullm run model.gguf "用三句话解释 PagedAttention。"

# 交互式多轮对话 REPL（支持 KV 前缀复用与 /help、/reset、/stats 等斜杠命令）
./build/xullm chat model.gguf -s "回答简洁。"

# 启动兼容 OpenAI/Anthropic/Responses/Ollama 服务与内置 Web Chat UI（http://127.0.0.1:8080/）
./build/xullm serve model.gguf --host 127.0.0.1 --port 8080 --gpu --kv-dtype f16
```

`~/.xu/models`（或 `--models-dir`）中的模型可直接按名称调用，无需写 `.gguf` 后缀；`models pull <url|hf://org/repo/file.gguf>` 支持自动推断本地文件名。

## 常用子命令

```sh
./build/xullm help [command]
./build/xullm <command> --help
./build/xullm --version

./build/xullm <run|chat|serve|generate|perplexity|inspect|bench|verify|quantize|models|merge-lora|train-*> <model_name|path> [args...] \
  [-p TEXT] [-s TEXT] [-n N] [-t F] [-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--greedy] [--raw] \
  [--ctx N] [--kv-dtype f32|f16|bf16|q8_0|fp8_e4m3fn|...] [--threads N] [--gpu|--cpu|-ngl N] \
  [--host H] [--port P] [--no-ui] [--max-slots N] [--api-key K] [-q|--quiet] [--json]
```

采样参数同时支持自然浮点数（如 `--temp 0.7`、`--top-p 0.9`、`--min-p 0.05`、`--repeat-penalty 1.1`）与旧版千分整数（`700`、`900`、`50`、`1100`）；未知命令或未知选项会直接报错并给出拼写建议。

## 已知边界

- **CPU + Apple Metal GPU 执行**：`xullm` 支持 `#sync/pool` 多线程与 `#tensor` MIR SIMD 融合 CPU 推理，并内置纯 Xu Apple Silicon Metal GPU 卸载（`--gpu` / `-ngl N`，见 `gpu_metal/`）。NVIDIA CUDA 与 Vulkan 后端仍位于 `packages/gpu` 与 `packages/llm_metal`。
- **不支持的 imatrix 类型**：暂不支持 `IQ1`–`IQ4` imatrix 量化格式。
- **CPU `f32` LoRA 训练**：后训练子命令仅在 CPU 上以 `f32` 更新 LoRA 适配器。


## 参考文献与致谢

本仓库涉及的学术论文、技术规范与开放标准完整致谢清单见 [REFERENCES.md](REFERENCES.md)（每次正式发布前强制核对并更新）。

## 许可证

MIT License — 详见 [LICENSE](LICENSE)。

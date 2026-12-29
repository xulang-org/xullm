# `xullm` — Pure-Xu Local LLM Inference & Serving Engine

[English](README.md) · [简体中文](README.zh-CN.md) · [Website](https://xullm.xulang.org)

`xullm` (`github.com/xulang-org/xullm`) is a standalone, zero-C/C++-runtime LLM inference, serving, quantization, multimodal vision, structured decoding, and LoRA post-training engine written in pure Xu, compiled to native machine code (`arm64` / `x86_64`).

It provides a `llama.cpp`-style single-binary CLI and OpenAI/Anthropic/Ollama-compatible HTTP server built directly on Xu's lower-level `#tensor`, `#sync/pool`, `#net/http`, `#image`, and MIR tensor-fusion infrastructure (`--tensor-fusion --tensor-fast-math`). Lower-level tensor primitives remain in `xu/src/tensor` and GPU backends remain in `packages/gpu` / `packages/llm_metal`.

## Package Layout

- [main.xu](main.xu): Thin `@main` entrypoint delegating to `@cli`.
- [common/](common/) (`@common`): Zero-internal-dependency binary LE, text/JSON helpers, and GGUF metadata I/O constants (`binary.xu`, `text.xu`, `gguf_io.xu`).
- [mcore/](mcore/) (`@mcore`): Core model config/types, paged KV cache with Mamba snapshots, reusable `InferScratch`, and RoPE/YaRN table builders (`types.xu`, `kv.xu`, `scratch.xu`, `rope.xu`).
- [tokenizer/](tokenizer/) (`@tokenizer`) & [sampler/](sampler/) (`@sampler`): SentencePiece/GPT-2 BPE encoding, tool-call/think-tag parsing, chat templates (`ChatML`/`Llama-3`/`Gemma`/`Gemma-4`/`Mistral`), sampling, logit bias/softcap, JSON state masking, and logprobs.
- [engine/](engine/) (`@engine`): MIR `--tensor-fusion` SIMD kernels (`kernels.xu`), CPU/compact dispatch (`dispatch.xu`), transformer/MoE/MLA/Mamba/Gemma-4 forward (`forward.xu`), prefill/continuous batching (`batch.xu`), generation/perplexity/inspect/speculative decoding (`generate.xu`).
- [loader/](loader/) (`@loader`): Unified SafeTensors/mmap loader (`safetensors.xu`), modular GGUF v2/v3 loader (`gguf_header.xu`, `gguf.xu`), HF sharded dir loader (`hf.xu`), LoRA adapter load/merge (`lora.xu`), and staged Metal init/streaming planner (`metal_init.xu`).
- [serve/](serve/) (`@serve`): HTTP/SSE connection loop (`http.xu`), built-in zero-dependency Web Chat UI (`webui.xu`), OpenAI/Anthropic/Responses/Ollama request parsers & formatters (`protocol.xu`), and `ServeSlot`-based continuous batching scheduler (`scheduler.xu`).
- [train/](train/) (`@train`): Shared `LoraTrainCtx` (`common.xu`) with SFT (`sft.xu`), DPO (`dpo.xu`), GRPO/RLVR (`rl.xu`), and logit distillation (`distill.xu`) trainers.
- [cli/](cli/) (`@cli`): Command help (`help.xu`), `CliOptions` flag parser with natural float flags & typo suggestions (`options.xu`), `run`/`chat` interactive REPL (`chat.xu`), and per-command handlers (`commands.xu`).
- [gpu_metal/](gpu_metal/) (`@gpu_metal`): Standalone Apple Metal backend (`mod.xu`, `encode.xu`, `forward.xu`, `shaders.xu`, `stream.xu`) with zero internal package dependencies.
- [mt/mod.xu](mt/mod.xu) (`@mt`): Standalone multi-threaded CPU scratch/kernel helpers.
- [vision/mod.xu](vision/mod.xu) (`@vision`): `--mmproj` ViT+MLP vision encoder supporting both SafeTensors projectors and `mmproj.gguf` (`F32`/`F16`/`BF16`), native `#image/png`, `#image/jpeg`, PPM (`P6`/`P3`), 24-bit BMP, base64 `data:` URI, `http(s)://` URL, and `rgb:` decoding with configurable SSRF/LFI image loading policy (`ImageLoadPolicy`), bilinear resizing, channel normalization, and multi-image embedding extraction.
- [gbnf/mod.xu](gbnf/mod.xu) (`@gbnf`): GBNF grammar compiler, Trie-indexed `VocabIndex` + `GbnfMaskCache` (`grammar_hash` keyed), and native JSON Schema → GBNF compiler (`--json-schema` CLI & `response_format` / `text.format` `json_schema` HTTP enforcement, including `$ref`/`$defs`, `allOf`, `anyOf`/`oneOf`, `enum`/`const`, `pattern`, and numeric/length/item bounds).
- [quantize/mod.xu](quantize/mod.xu) (`@quantize`): Multi-source offline GGUF v3 quantizer accepting single-file SafeTensors (`F32`/`F16`/`BF16`), HuggingFace directories (sharded/single + `config.json` + `tokenizer.json` + `tokenizer_config.json`), or existing `GGUF` files, emitting `q4_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `q4_k_m`, and `q5_k_m`.
- [models/mod.xu](models/mod.xu) (`@models`): Local model cache manager (`models list`, `models pull`, `models rm`).

## Supported Formats & Architectures

- **Model containers**: HuggingFace model directories (`config.json` + single `model.safetensors` or sharded `model.safetensors.index.json` + `tokenizer.json` / `tokenizer_config.json`, supporting `F32`, `F16`, `BF16`, `F8_E4M3`), single-file SafeTensors (`F32`/`F16`/`BF16`), and streaming GGUF (`F32`, `F16`, `BF16`, `F8_E4M3`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, tied or untied embeddings; `p4k4` SIMD packed layer weights + `--q8k-act` / `--f32-act` activation dots).
- **Architectures**: LLaMA, Qwen2 / Qwen3 (`qkv` biases, `qk_norm`, `attention.key_length`), Gemma / Gemma2 (`final_logit_softcapping`, `attn_logit_softcapping`, `use_geglu`, `post_attention_norm`/`ffn_post_norm`, `sqrt(dim)` embedding scale), Mistral (`sliding_window`), Mixture-of-Experts / MoE (`Mixtral`, `Qwen2-MoE`, `DeepSeek-V2/V3` style packed/split experts, shared experts), Multi-head Latent Attention / MLA (`DeepSeek-V2/V3/R1`), **Mamba SSM & Hybrid Attention+SSM GGUF** (with per-slot recurrent states and speculative rejection snapshot/replay rollback), **Multimodal VLM (`--mmproj`)** with inline `<image>` interleaving, partial RoPE, interleaved/NeoX RoPE (`--rope-type auto|norm|neox`), and linear/YaRN RoPE scaling.
- **Tokenizers & Chat Templates**: SentencePiece BPE (`▁` + `<0xHH>` byte-fallback), GPT-2 byte-level BPE with merge ranks, explicit `ids:1,2,3` inputs, and auto-detected chat templates (`ChatML`, `Llama-3`, `Gemma`, `Mistral`, or raw fallback).

## Build & Verify

```sh
make check
make build
make test
```

Build options:

- `make build` compiles `build/xullm` with `--tensor-fusion --tensor-fast-math`.
- `make build-strict` compiles `build/xullm-strict` with `--tensor-fusion` (strict IEEE rounding).
- `make bench-cpp` compares `xullm` against Clang C++ (`-O3` / `-O3 -ffast-math`).
- `make bench-llamacpp MODEL=/path/to/model.gguf` compares tokenizer, greedy parity, throughput, load time, and memory footprint against `llama.cpp`.

## Quick Start

```sh
# One-shot streaming generation (auto Metal GPU, auto threads, ctx=4096, f16 KV, auto template)
./build/xullm run model.gguf "Explain paged attention in 3 bullets."

# Interactive multi-turn chat REPL with KV prefix reuse & slash commands (/help, /reset, /stats)
./build/xullm chat model.gguf -s "Be concise."

# OpenAI/Anthropic/Responses/Ollama server + built-in Web Chat UI at http://127.0.0.1:8080/
./build/xullm serve model.gguf --host 127.0.0.1 --port 8080 --gpu --kv-dtype f16
```

Cached model names stored under `~/.xu/models` (or `--models-dir`) work directly without `.gguf`: `xullm run gemma4 "Hello"`. `models pull <url|hf://org/repo/file.gguf>` auto-infers the local filename.

## CLI Usage

```sh
./build/xullm help [command]
./build/xullm <command> --help
./build/xullm --version

./build/xullm <run|chat|serve|generate|perplexity|inspect|bench|verify|quantize|models|merge-lora|train-*> <model_name|path> [args...] \
  [-p TEXT] [-s TEXT] [-n N] [-t F] [-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--greedy] [--raw] \
  [--ctx N] [--kv-dtype f32|f16|bf16|q8_0|fp8_e4m3fn|...] [--threads N] [--gpu|--cpu|-ngl N] \
  [--host H] [--port P] [--no-ui] [--max-slots N] [--api-key K] [-q|--quiet] [--json]
```

Sampling flags accept natural floats (`--temp 0.7`, `--top-p 0.9`, `--min-p 0.05`, `--repeat-penalty 1.1`) as well as legacy milli-integers (`700`, `900`, `50`, `1100`). Unknown commands and flags fail loudly with typo suggestions.

## Subcommands

- `run` / `chat`: Smart-default streaming generation and interactive multi-turn REPL with KV prefix reuse and slash commands (`/help`, `/reset`, `/clear`, `/system`, `/temp`, `/max-tokens`, `/stats`, `/quit`).
- `serve`: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`), Anthropic (`/v1/messages`), and Ollama (`/api/chat`, `/api/generate`) compatible HTTP/SSE server with built-in zero-CDN Web Chat UI (`GET /`, disable with `--no-ui`), paged KV prefix caching, SSE client-disconnect cancellation, CORS, `--api-key`, `/health`, and Prometheus `/metrics`.
- `verify` / `verify-f32act`: Compare sequential and continuous-batch outputs bit-for-bit across paged KV slots (supports `--lora`, `--threads`, and `--mmproj --image`).
- `bench` / `bench-f32act`: Measure load time, TTFT, p50/p99 decode latency, and single/continuous-batch throughput.
- `generate`: Low-level single-sequence generation with `token:` telemetry, sampling penalties, `top_k`/`top_p`/`min_p`, GBNF/JSON-Schema constrained decoding, VLM `<image>` prompts, `--lora`, and speculative decoding (`--draft` / `--draft-k`).
- `perplexity` / `inspect` (`--json`) / `quantize` / `merge-lora` / `models` (`list --json`, auto-filename `pull`, `rm`): Evaluation, model inspection, offline GGUF v3 quantization, LoRA merging, and local model cache management.
- `train-lora` / `train-dpo` / `train-grpo` / `train-rlvr` / `train-distill`: CPU `f32` LoRA post-training suite with JSONL datasets, gradient accumulation, warmup/cosine LR schedule, checkpoint save/resume, and PEFT SafeTensors export.

## Known Limitations

- **CPU + Apple Metal GPU execution**: `xullm` runs multi-threaded on CPU (`--threads N` via `#sync/pool` + `#tensor` MIR SIMD fusion) and supports pure-Xu Apple Silicon Metal GPU offload (`--gpu` / `-ngl N` via `gpu_metal`). NVIDIA CUDA and Vulkan GPU backends remain in `packages/gpu` and `packages/llm_metal`.
- **Unsupported legacy/imatrix GGUF types**: `IQ1`–`IQ4` imatrix GGUF types are not supported.
- **CPU `f32` LoRA training only**: Post-training subcommands update LoRA adapters in `f32` on CPU (no distributed or GPU training).


## References & Acknowledgments

See [REFERENCES.md](REFERENCES.md) for the academic papers, technical specifications, and standards cited by this repository (audited and updated before every release).

## License

MIT License — see [LICENSE](LICENSE).

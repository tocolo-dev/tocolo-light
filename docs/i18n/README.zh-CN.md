# Lexcount

[English](../../README.md) · **中文** · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

Lexcount 是一个采用 MIT 许可证的纯 Rust 库，用于**离线、感知模型的 Token 计数、请求预算规划、提示词耗时与成本画像以及费用估算**。Rust、Python、Node.js、TypeScript、C、C++17、Swift、Ruby、Go 和 WebAssembly 均共享同一份编译后的核心计数引擎。计数过程**零网络调用**，无需 API 密钥、CMake、C++ 编译工具链或模型权重。

内置目录覆盖 **455 个模型标识符**和 **185 个经过 SHA-256 校验锁定的分词器文件**，涵盖 OpenAI、Anthropic、Google、Qwen/阿里云、Mistral、DeepSeek、Kimi/月之暗面、GLM/智谱、MiniMax、Cohere、Amazon Bedrock/Ergo、xAI、Meta、NVIDIA、LiquidAI、IBM Granite、AllenAI、百度、腾讯、阶跃星辰、Reflection、InclusionAI 以及语音/向量模型——包括 **155 个图像、98 个音频、73 个 PDF、120 个已验证对话模板以及 247 个定价配置（其中 42 个支持长上下文阶梯定价）**。每次计数都会显式返回 `quality`（`exact`、`formula` 或 `estimate`）与 `method`。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount Dual-Path Architecture" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **快速导航**：[模型目录](../models.md) · [准确率与覆盖率](../coverage.md) · [功能指南](../application.md) · [架构设计](../architecture.md) · [AI 代理索引 (`llms.txt`)](../../llms.txt) · [贡献与代理指南 (`AGENTS.md`)](../../AGENTS.md)

## 核心能力

- **100% 纯 Rust 原生分词引擎**：默认构建无需 CMake，内置 `o200k_base`/`cl100k_base`、纯 Rust Hugging Face `tokenizer.json`（覆盖全部 160 个锁定仓库的 ByteLevel BPE、Metaspace BPE、WordPiece 与 Unigram）、纯 Rust SentencePiece、Tekken/tiktoken 排序 BPE、重建 Claude DFA、Gemini 4、Grok、Kimi、DashScope 与 Inkling H200K——并支持通过 `Counter::from_tokenizer_bytes` 加载任意私有或未收录的分词器。
- **双路径吞吐（多 GB/s 精确计数 + 通用 32B 上下文光环采样与 `pread` 随机文件采样）**：精确模式通过超额分片自适应对称与异构多核（16 MB 文本 **0.8–6.9 GB/s**，单核比 Hugging Face `tokenizers` `encode_fast` 快 **2.5×–42×**、18 核快 **30×–286×**，1,024 文档多线程批处理快 **4×–26×**）；面向海量文档与大文件，`estimate_sampled` 与 `estimate_file_sampled`（基于安全 `pread`/`seek_read` 无需整文件读入内存）结合 32 字节上下文光环与 95% 置信区间（`lower_bound_95` / `upper_bound_95`），16 MB 达到 **83–337 GB/s**、全部 6 类架构实测误差仅 **0.01%–0.03%**（仅扫描约 32 KB），512 MB 磁盘文件直采达 **142–311 GB/s**（峰值内存约 1 MB）；`check_context_sampled` 仅在接近上下文上限时自动升级精确计数。
- **特殊 Token 控制与提示词缓存**：通过 `text_with_special` 支持 `default`、`ordinary_only` 与 `allow_all` 三种特殊 Token 处理策略；Anthropic Messages 适配器支持解析 `cache_control` 断点并报告 `cached_input_tokens`。
- **结构化请求、画像分析与多模型对比**：统一的 `Request` / `RequestCount` 提供分项统计（`text`、`framing`、`tools`、`response_format`、`images`、`audio`、`pdf`、`video`、`warnings`），支持按段落归因 Token 与费用的 `profile_request`、多模型横向对比 `compare`，以及 **OpenAI Chat Completions & Responses**、**Anthropic Messages**、**Google Gemini `generateContent`** 与开源多轮对话模板适配器。
- **预算控制、分块、裁剪、Token 偏移与流式计数**：高速并行 `text_batch`、O(1) 短路 `fits()`、单遍 `truncate()`、精确 UTF-8 字节区间 `token_spans()`、支持重叠与语义边界的 `chunk_with()`、保持工具调用配对完整的 `trim_request()`、按费用上限分批的 `BatchPlanner`、`ModelLimits::check()` 以及适用于实时 SSE 增量的 O(N) `StreamCounter`。
- **可覆盖的离线费用分析**：使用万亿分之一美元整数精度的 `PriceSheet`，支持内置价格快照、自定义/合并价目表、批处理折扣以及长上下文阈值阶梯。
- **多模态输入与代码库统计**：图像尺寸/文件头解析（字节与文件）、原生 PDF 计数（含扫描版 PDF 告警）、PCM/WAV/FLAC/OGG-Opus/MP3 音频头解析（支持可选重采样）、视频帧估算，以及遵循 `.gitignore` 的并行目录统计（`lexcount count-dir`，支持大文件低能耗 `--sampled` 模式）。
- **智能别名解析**：支持精确 ID、忽略大小写匹配、网关/供应商前缀（`openai/gpt-4o`、`openrouter/openai/gpt-4o`、`alibaba/Qwen3-8B`）及日期快照（快照回退会自动降级为 `estimate`）。

## Rust 快速上手

```toml
[dependencies]
lexcount = "2.0" # 本地检出：lexcount = { path = "../lexcount" }
# 可选特性：cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# 最小纯文本/无文件系统构建：default-features = false, features = ["bundled-openai", "portable-spm"]
```

```rust
use lexcount::{
    BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
    Usage,
};

fn main() -> Result<(), lexcount::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);

    // 批量计数、上下文检查与确定性装箱
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // 支持重叠与段落边界的分块，以及流式增量计数
    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    // 可覆盖的精确离线费用估算
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

可使用 `CounterPool` 在多模型与多线程间共享已加载的校验分词器，通过 `Counter::from_artifact_bytes` 从内存加载锁定文件，或通过 `Counter::from_tokenizer_bytes` 加载私有分词器。设置 `exact_text: true` 会拒绝任何代理或快照回退。

## 多语言绑定

所有原生语言绑定均链接至统一版本化的 C ABI（`lexcount_v2_*`，定义见 [bindings/include/lexcount.h](../../bindings/include/lexcount.h)）。使用 `cargo build --release --locked --features ffi,parallel --lib` 即可编译共享库。

### Python 与 Node.js / TypeScript

从源码构建本机安装包（需要 Rust、Python 3.11+、Node 20+、npm；无需 CMake/C++）：

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "你好世界"])
    spans = model.token_spans("hello world")  # [(0, 5), (5, 11)]
    profile = model.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(counts, spans, profile["total"], profile["sections"])
    with model.stream() as stream:
        stream.push("Hello ")
        print(stream.push("world"), stream.cost()["total_usd"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "Hello world"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  const counts = counter.textBatch(["hello world", "你好世界"]);
  console.log(counts, counter.tokenSpans("hello world"));
  console.log(counter.chunkWith("one two three four", { maxTokens: 3, overlapTokens: 1 }));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "Hello world"));
  const stream = counter.stream();
  try {
    stream.push("Hello ");
    console.log(stream.push("world"), stream.finish());
  } finally {
    stream.close();
  }
} finally {
  counter.close();
}
```

Python 与 Node 同时内置标准库离线缓存工具（`from lexcount import cache; cache.install("Qwen/Qwen3-8B", "./tokenizers")` 或 `import { installTokenizer } from "lexcount-native/cache"`）、完整类型定义（[Python `.pyi`](../../bindings/python/lexcount/__init__.pyi)、[TypeScript `.d.ts`](../../bindings/node/index.d.ts)）以及 `from_tokenizer_bytes` / `from_tokenizer_file`。

### C、C++17、Swift、Ruby 与 Go

| 语言 | 入口文件 | 说明 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | 直接调用 `lexcount_v2_*` C ABI 并使用 `lexcount_v2_free` 释放 |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | 仅头文件 RAII 封装（`lexcount::Counter`、`StreamCounter`、`CounterPool`） |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | SwiftPM 包（`Counter`、`StreamCounter`、`CounterPool`） |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | 零依赖标准库 `Fiddle` 封装（`Lexcount::Counter.open`） |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | 惯用 cgo 封装（`lexcount.Open`、`Counter`、`StreamCounter`、`CounterPool`） |

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # 生成 dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # 生成 dist/lexcount-wasm-slim-2.0.0.tgz（不含内置 OpenAI 表）
```

WASM 暴露内置分词器、`Counter.fromArtifact`、`Counter.fromTokenizer`、批处理、分块、`tokenSpansJson`、`profileRequestJson`、`compareTextJson`、`compareRequestJson`、上下文/费用检查、图像/音频/视频解析与全部结构化请求适配器。详见 [功能指南 — WebAssembly](../application.md#webassembly)。

## CLI 与离线分词器缓存

```sh
cargo install --path . --locked --features cli,parallel

# 为离线/内网环境下载、校验、清理或打包分词器
lexcount --cache ./tokenizers cache install Qwen/Qwen3-8B          # 受限仓库自动读取 HF_TOKEN
lexcount --cache ./tokenizers cache status Qwen/Qwen3-8B
lexcount --cache ./tokenizers cache verify
lexcount --cache ./tokenizers cache prune
lexcount --cache ./tokenizers cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# 文本、代码库目录、Token 偏移、结构化请求、画像、多模态与多模型对比
lexcount --cache ./tokenizers --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount count-dir gpt-4o ./src --top 10 --table                   # 遵循 .gitignore 的并行目录计数
lexcount profile gpt-4o --table < request.json                     # 按段落输出 Token 与费用归因
lexcount token-spans gpt-4o "hello world"                          # 输出每个 Token 的 UTF-8 字节区间
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
```

## 性能基准（18 核 Apple Silicon，`--release --features parallel`）

可通过 `cargo run --release --features parallel --example bench_suite` 在本地复现：

| 模型 / 引擎 | 82 B 延迟 | 1 MB 吞吐 | 16.6 MB 吞吐 |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B`（原生 `tokenizer.json` BPE） | 0.20 µs | 2.78 GiB/s | **6.09 GB/s** |
| `Llama-3.3-70B`（原生 `tokenizer.json` BPE） | 0.19 µs | 2.65 GiB/s | **5.87 GB/s** |
| `gpt-4o`（`o200k_base` 内置 BPE） | 0.21 µs | 3.02 GiB/s | **5.04 GB/s** |
| `text-embedding-3-small`（`cl100k_base` 内置 BPE） | 0.17 µs | 3.37 GiB/s | **4.99 GB/s** |
| `DeepSeek-V4.1-Flash`（原生三阶段 BPE） | 0.26 µs | 2.55 GiB/s | **4.56 GB/s** |
| `bge-large-en-v1.5`（原生 WordPiece） | 0.55 µs | 2.34 GiB/s | **3.67 GB/s** |
| `claude-opus-5-5`（重建 DFA） | 0.58 µs | 2.50 GiB/s | **3.52 GB/s** |
| `gemma-4-12B-it`（原生 Metaspace BPE） | 0.42 µs | 1.81 GiB/s | **2.17 GB/s** |
| `Amazon-FMR/Ergo`（原生 Metaspace BPE） | 0.47 µs | 1.45 GiB/s | **1.97 GB/s** |
| `gemini-2.5-pro`（纯 Rust SentencePiece BPE） | 0.63 µs | 1.05 GiB/s | **1.38 GB/s** |
| `bge-m3`（原生 Unigram Viterbi） | 1.10 µs | 550 MiB/s | **>650 MB/s** |

## 面向 AI 代理与自动化工具

- 阅读 [llms.txt](../../llms.txt) 获取面向大语言模型与代码代理的精简 API、不变量与命令索引。
- 修改源码、新增模型或扩展 C ABI 与语言绑定前，请先阅读 [AGENTS.md](../../AGENTS.md)。

[发布验证](../verification.md) · [架构设计](../architecture.md) · [更新日志](../../CHANGELOG.md) · [贡献指南](../../CONTRIBUTING.md) · [安全策略](../../SECURITY.md) · [许可证](../../LICENSE) · [第三方声明](../../NOTICE)

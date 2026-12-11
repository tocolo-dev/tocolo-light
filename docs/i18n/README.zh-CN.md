# Lexcount

[English](../../README.md) · **中文** · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 455 Models · 185 Artifacts](https://img.shields.io/badge/catalog-455%20models%20%C2%B7%20185%20artifacts-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount** 是一个采用 MIT 许可证的纯 Rust 库，用于跨 **455 个开源与闭源模型**进行**离线、感知模型的 Token 计数、精确 UTF-8 字节区间提取、结构化 API 请求预算规划、提示词 Token 与成本画像、多模态计量以及费用估算**。Rust、Python、Node.js、TypeScript、C、C++17、Swift、Ruby、Go 和 WebAssembly 共享完全相同的已编译计数核心——计数路径**零网络调用**，无需 API 密钥、CMake、C++ 工具链或模型权重。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount 双路径架构图" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **快速导航**：[模型目录](../models.md) · [准确率与覆盖率](../coverage.md) · [功能指南](../application.md) · [架构设计](../architecture.md) · [AI 代理索引 (`llms.txt`)](../../llms.txt) · [贡献与代理指南 (`AGENTS.md`)](../../AGENTS.md)

## 为什么选择 Lexcount？（与传统分词器的区别）

大多数分词器库（`tiktoken`、Hugging Face `tokenizers`、`gigatoken`）专注于**将文本编码为 `Vec<u32>` Token ID 序列以供模型推理或训练**——这迫使应用开发者自行拼凑各种工具来处理闭源模型（Claude、Gemini、Grok）、对话与工具调用封装、图像/音频/PDF 计量、上下文窗口检查以及计费核算。

Lexcount 专为**请求发送前的计数、预算控制与成本分析层**打造，在同一零网络核心中提供**两条互补的计数路径**：

- **路径 1 — 精确且感知模型的核心（`0.8–6.9 GB/s`）**：适用于提示词、API 请求、多轮对话、RAG 分块、精确 UTF-8 `token_spans`、实时 SSE 流式增量以及账单核对。跳过 `Vec<u32>` ID 分配，运行 16 类纯 Rust 分词器引擎，并显式返回 `quality`（`exact`、`formula` 或 `estimate`）。
- **路径 2 — `<1%` 分层采样核心（内存 `83–337 GB/s` · 磁盘 `142–311 GB/s`）**：适用于数兆字节文档、大型代码库以及磁盘上的数 GB 大文件（通过 `pread` / `seek_read` 仅占约 1 MB 内存）。采用抖动二叉树采样与 32 字节上下文翼区（halo），返回校准后的 95% 置信区间；在硬性准入检查中，`check_context_sampled` 仅在数学可证明的边界上短路，其余情况均升级到路径 1（估计模型同时标记 `provisional: true`）；接受统计风险的调用方可通过 `check_context_sampled_provisional` / `--provisional-budget` 显式启用。

| 能力 | **Lexcount** | `tiktoken` | HF `tokenizers` | `gigatoken` |
| :--- | :---: | :---: | :---: | :---: |
| **核心定位** | 计数、区间提取、预算与计费 | OpenAI ID 编码 | 通用 ID 编码 | 高速 BPE 编码 |
| **闭源 + 开源模型**（OpenAI、Claude、Gemini、Grok、Qwen、Llama、Mistral、Gemma、DeepSeek…） | **455 模型 / 16 引擎** | 仅 OpenAI BPE | 仅开源 `tokenizer.json` | 仅 BPE 词表 |
| **结构化请求、工具封装、提示词缓存与多模态**（图像/音频/PDF/视频） | **内置** | 不支持 | 不支持 | 不支持 |
| **离线计费、提示词画像、分块、裁剪与流式计数** | **内置** | 不支持 | 不支持 | 不支持 |
| **亚毫秒 `<1%` 采样 + `pread` 磁盘直采（~1 MB 内存）** | **内置（全引擎）** | 不支持 | 不支持 | 不支持 |
| **纯 Rust · 零 CMake · 10 语言目标 + 浏览器 WASM** | **支持** | Rust/Python | Rust/Python/Node | Rust/Python |
| **`encode()` / `decode()` 词表 ID 编解码** | 不支持 *（按设计）* | 支持 | 支持 | 支持 |

内置目录（**2026 年 12 月快照**：`models.dev` + SHA-256 校验锁定的上游修订版）涵盖 **455 个模型标识符**和 **185 个锁定分词器文件**，覆盖 OpenAI、Anthropic、Google、Qwen/阿里云、Mistral、DeepSeek、Kimi/月之暗面、GLM/智谱、MiniMax、Cohere、Amazon Bedrock/Ergo、xAI、Meta、NVIDIA、LiquidAI、IBM Granite、AllenAI、百度、腾讯、阶跃星辰、Reflection、InclusionAI 以及语音/向量检查点——包含 **155 个图像、98 个音频、73 个 PDF、120 个已验证对话模板以及 247 个定价配置（其中 42 个支持长上下文阶梯定价）**。

## 核心能力

- **100% 纯 Rust 原生引擎与特殊 Token 控制**：默认零 CMake 构建，内置 `o200k_base`/`cl100k_base`、纯 Rust Hugging Face `tokenizer.json`（覆盖全部 160 个锁定 `tokenizer.json` 文件的 ByteLevel BPE、Metaspace BPE、WordPiece 与 Unigram，100% 验证一致）、纯 Rust SentencePiece、Tekken/tiktoken 排序 BPE、重建 Claude DFA、Gemini 4、Grok、Kimi、DashScope 与 Inkling H200K——另支持通过 `Counter::from_tokenizer_bytes` 加载私有分词器，并通过 `SpecialTokens::{Default, OrdinaryOnly, AllowAll}` 显式控制特殊 Token（`text_with_special`）。
- **双路径吞吐（精确多 GB/s + 通用 32 字节上下文翼区（halo）采样与 `pread` 磁盘采样）**：精确计数在对称与异构多核上良好扩展（16 MB 输入达 **0.8–6.9 GB/s**；对比单线程 Hugging Face `tokenizers` `encode_fast` 单核快 **2.5×–42×**、18 核快 **30×–286×**；在 1,024 文档批处理中对比多线程 `encode_batch_fast` 快 **4×–26×**）。面向海量文本与磁盘大文件，`estimate_sampled` 与 `estimate_file_sampled` 在 16 MB 内存输入上达 **83–337 GB/s**（**实测误差 0.01%–0.03%**，仅扫描 32 KB），在 512 MB 异构磁盘文件上直采达 **142–311 GB/s**（约 1 MB 内存）。
- **结构化请求、提示词缓存、画像分析与多模型对比**：标准 `Request` / `RequestCount` 提供分项明细 `breakdown`（`text`、`framing`、`tools`、`response_format`、`images`、`audio`、`pdf`、`video`）以及顶层字段 `cached_input_tokens` 与 `warnings`，支持按段落归因 Token 与费用的 `profile_request`、多模型横向对比 `compare`，以及 **OpenAI Chat Completions & Responses**、**Anthropic Messages**（支持 `cache_control` 前缀断点追踪）、**Google Gemini `generateContent`** 与开源多轮对话模板适配器。*（注：若消息包含非空的 `reasoning_content` 字段，也会计入消息计数。）*
- **预算控制、分块、裁剪、区间提取与流式计数**：高速并行 `text_batch`、O(1) 短路 `fits()`、单遍 `truncate()`、精确 UTF-8 字节 `token_spans()`、支持重叠与语义边界的 `chunk_with()`、保持工具调用配对完整的 `trim_request()`、支持费用上限的 `BatchPlanner`、`ModelLimits::check()` 以及适用于实时 SSE 增量的增量 `StreamCounter`（在含刷新边界的常规文本上为均摊 O(N)）。
- **可覆盖的离线费用分析**：使用万亿分之一美元（10⁻¹² 美元）整数精度的 `PriceSheet`，支持内置价格快照、自定义/合并价目表、批处理折扣以及长上下文阈值阶梯。
- **多模态输入与代码库统计**：图像尺寸/文件头解析（字节与文件）、原生 PDF 计数（含扫描版 PDF 告警）、PCM/WAV/FLAC/OGG-Opus/MP3 音频头解析（支持可选采样率重采样）、视频帧估算，以及遵循 `.gitignore` 的并行目录统计（`lexcount count-dir`，大文件可启用 `--sampled`）。
- **智能别名解析**：支持精确 ID、忽略大小写匹配、网关/供应商前缀（`openai/gpt-4o`、`openrouter/openai/gpt-4o`、`alibaba/Qwen3-8B`）以及日期快照（快照回退自动降级为 `estimate`）。

## 性能基准

测试环境：Apple M5 Max（18 核）、Rust `1.100`、release 配置（`--features parallel,hf-tokenizers`），所有吞吐均以一致的**十进制 GB/s（10⁹ B/s）**中位数报告。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-vs-hf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-vs-hf-light.svg">
    <img alt="Lexcount 纯 Rust 精确计数对比 Hugging Face tokenizers 0.22" src="../assets/benchmarks-vs-hf-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-dual-path-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-dual-path-light.svg">
    <img alt="Lexcount 多引擎精确计数与双路径采样吞吐量" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> **基准测试透明度说明**：Lexcount 直接计算精确 Token 数（`u64`）而不分配 `Vec<u32>` ID 数组。Hugging Face `tokenizers` v0.22 没有专门的纯计数 API，因此基线调用 `encode_fast(text, false).len()` / `encode_batch_fast(..., false)`（其跳过偏移追踪的最快模式），并在每个模型上验证 100% 精确计数相等（`lexcount == hf_tokenizers`）。在本地复现全部数据：
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>完整基准数据表（精确 1 核 / 18 核、规划与流式操作、16 MB 与 512 MB 采样以及真实 5.09 MB 仓库语料）</strong></summary>

### 多引擎精确吞吐量（十进制 GB/s）

| 模型 / 引擎 | 82 B 延迟 | 16 MB ASCII（1 核） | 16 MB ASCII（18 核） | 16 MB 混合 Unicode（18 核） |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B`（原生 `tokenizer.json` BPE） | 0.20 µs | 0.56 GB/s | **6.91 GB/s** | 4.21 GB/s |
| `Llama-3.3-70B`（原生 `tokenizer.json` BPE） | 0.19 µs | 0.52 GB/s | **6.68 GB/s** | 5.16 GB/s |
| `text-embedding-3-small`（`cl100k_base`，内置 BPE） | 0.17 µs | 0.57 GB/s | **6.55 GB/s** | 4.25 GB/s |
| `gpt-4o`（`o200k_base`，内置 BPE） | 0.21 µs | 0.47 GB/s | **5.99 GB/s** | 3.78 GB/s |
| `zai-org/GLM-5.3-Flash`（原生 `tokenizer.json` BPE） | 0.21 µs | 0.43 GB/s | **5.57 GB/s** | 4.35 GB/s |
| `mistral-large-2512`（原生 Tekken BPE） | 0.24 µs | 0.49 GB/s | **5.56 GB/s** | 3.43 GB/s |
| `DeepSeek-V4.1-Flash`（原生三阶段 BPE） | 0.25 µs | 0.39 GB/s | **5.21 GB/s** | 1.78 GB/s |
| `claude-opus-5-5`（重建 DFA） | 0.62 µs | 0.47 GB/s | **4.96 GB/s** | 3.29 GB/s |
| `bge-large-en-v1.5`（原生 WordPiece） | 0.28 µs | 0.32 GB/s | **3.80 GB/s** | 1.15 GB/s |
| `gemma-4-12B-it`（原生 Metaspace BPE） | 0.22 µs | 0.20 GB/s | **2.58 GB/s** | 2.52 GB/s |
| `Amazon-FMR/Ergo`（原生 Metaspace BPE） | 0.38 µs | 0.18 GB/s | **2.38 GB/s** | 2.64 GB/s |
| `gemini-2.5-pro`（纯 Rust SentencePiece BPE） | 0.60 µs | 0.12 GB/s | **1.55 GB/s** | 1.72 GB/s |
| `bge-m3`（原生 Unigram Viterbi） | 0.43 µs | 0.06 GB/s | **0.82 GB/s** | 0.46 GB/s |

### 规划与流式操作

| 操作 | 中位数 | 说明 |
| :--- | ---: | :--- |
| `text_batch`（1,024 文档，`rayon`） | 0.18–0.24 ms | 约 4.2–5.5M 文档/秒 |
| `fits()` O(1) 短路（265 KB） | <0.001 µs | 通过长度上下界跳过分词 |
| `truncate()` 单遍前缀提示（265 KB → 128 tok） | 4.88–5.25 µs | 无需解码整篇文档 |
| `chunk_with()`（271 KB → 512-tok 段落） | 1.01–1.06 ms | 单遍 O(N) `token_spans` 分块器 |
| `trim_request()`（120 轮，12.9k → 4.3k tok） | 0.34–0.36 ms | 估算引导精确搜索，保持工具配对完整 |
| `StreamCounter`（200 条 SSE 增量） | 0.08–0.09 ms | 增量边界重解析 |

### 路径 2 — 分层采样（32 字节翼区 + `pread` 磁盘读取）

| 模型 | 精确计数（16 MB 内存） | `estimate_sampled`（16 MB 内存，扫描 32 KB） | 实测误差（95% CI） | 真实 5.09 MB 仓库语料误差 | 512 MB 异构磁盘文件（`pread`，约 1 MB 内存） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 4.95 ms (3.30 GB/s) | **0.05 ms (305.5 GB/s)** | **0.01%** (±0.04%) | **0.21%** (±0.63%) | **1.73 ms (311.1 GB/s)** |
| `gpt-4o` | 4.17 ms (3.92 GB/s) | **0.11 ms (144.8 GB/s)** | **0.01%** (±0.05%) | **0.31%** (±0.70%) | **1.87 ms (289.2 GB/s)** |
| `Qwen/Qwen3.8-27B` | 3.87 ms (4.23 GB/s) | **0.20 ms (83.5 GB/s)** | **0.01%** (±0.05%) | **0.38%** (±0.81%) | **2.25 ms (240.1 GB/s)** |
| `google/gemma-4-12B-it` | 5.97 ms (2.74 GB/s) | **0.05 ms (336.9 GB/s)** | **0.02%** (±0.05%) | **0.38%** (±0.79%) | **3.58 ms (150.8 GB/s)** |
| `gemini-2.5-pro` | 9.47 ms (1.73 GB/s) | **0.12 ms (131.0 GB/s)** | **0.02%** (±0.05%) | **0.40%** (±0.79%) | **3.80 ms (141.9 GB/s)** |
| `BAAI/bge-m3` | 32.27 ms (0.51 GB/s) | **0.19 ms (85.3 GB/s)** | **0.03%** (±0.04%) | **0.47%** (±0.77%) | **3.37 ms (160.2 GB/s)** |

</details>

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

可使用 `CounterPool` 在多模型与多线程间共享已加载的校验分词器，通过 `Counter::from_artifact_bytes` 从内存加载锁定文件，或通过 `Counter::from_tokenizer_bytes` 加载私有/未收录分词器。设置 `exact_text: true` 将拒绝任何代理或快照回退。

## 多语言绑定

所有原生语言绑定均链接至统一版本化的 C ABI（`lexcount_v2_*`，定义见 [bindings/include/lexcount.h](../../bindings/include/lexcount.h)）。执行一次 `cargo build --release --locked --features ffi,parallel --lib` 即可构建共享库。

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
// 在 TypeScript 5.2+ / Node 24+ 上支持显式资源管理（`using counter = ...`）。
```

Python 与 Node 同时内置标准库离线缓存工具（`from lexcount import cache; cache.install("Qwen/Qwen3-8B", "./tokenizers")` 或 `import { installTokenizer } from "lexcount-native/cache"`）、完整类型定义（[Python `.pyi`](../../bindings/python/lexcount/__init__.pyi)、[TypeScript `.d.ts`](../../bindings/node/index.d.ts)）以及 `from_tokenizer_bytes` / `from_tokenizer_file`。

### C、C++17、Swift、Ruby 与 Go

| 语言 | 入口文件 | 示例与说明 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | 直接调用 `lexcount_v2_*` C ABI 并显式调用 `lexcount_v2_free` |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | 纯头文件（header-only）RAII 封装（`lexcount::Counter`、`StreamCounter`、`CounterPool`） |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | SwiftPM 包（`Counter`、`StreamCounter`、`CounterPool`） |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | 基于 `Fiddle` gem 的封装（`Lexcount::Counter.open`） |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | 符合 Go 习惯的 cgo 封装（`lexcount.Open`、`Counter`、`StreamCounter`、`CounterPool`） |

```cpp
// C++17（纯头文件：-Ibindings/include -Ibindings/cpp -llexcount）
#include "lexcount.hpp"
auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
auto tokens = c.text_tokens("hello world"); // 2
```

```swift
// Swift（SwiftPM 包位于 bindings/swift）
import Lexcount
let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
```

```ruby
# Ruby（位于 bindings/ruby，需要 fiddle gem）
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go（cgo 模块位于 bindings/go）
c, err := lexcount.Open("gpt-4o", "", true)
defer c.Close()
tokens, err := c.TextTokens("hello world") // 2
```

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # 生成 dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # 生成 dist/lexcount-wasm-slim-2.0.0.tgz（不含内置 OpenAI 表）
```

WASM 暴露内置分词器、`Counter.fromArtifact`、`Counter.fromTokenizer`、`textWithSpecialJson`、`estimateSampledJson`、`checkContextSampledJson`、批处理、分块、`tokenSpansJson`、`profileRequestJson`、`compareTextJson`、`compareRequestJson`、`StreamCounter`、上下文/费用检查、图像/音频/视频文件头计数以及全部结构化请求适配器。详见 [功能指南 — WebAssembly](../application.md#webassembly)。

## CLI 与离线分词器缓存

```sh
cargo install --path . --locked --features cli,parallel

# 下载、校验、清理或打包已校验分词器（自动使用 --cache、LEXCOUNT_CACHE 或操作系统默认缓存目录）
lexcount cache install Qwen/Qwen3-8B                               # 受限仓库自动读取 HF_TOKEN
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# 查询模型、统计文本/代码库、预算/分块、采样估算、画像分析、计费与多模型对比
lexcount info gpt-4o                                               # 模型上下文上限、能力与定价
lexcount -q text gpt-4o "hello world"                              # 仅输出纯数字（`2`），便于脚本调用
lexcount --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount text gpt-4o 'hello <|endoftext|> world' --special allow-all
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount truncate gpt-4o --file prompt.txt --budget 128 -q
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount count-dir gpt-4o ./huge_dataset --sampled --max-error 0.01
lexcount profile gpt-4o --table < request.json                     # 自动识别标准、OpenAI、Anthropic 或 Gemini JSON
lexcount token-spans gpt-4o "hello world"                          # 输出每个 Token 的精确 UTF-8 字节区间
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch           # 直接通过参数计费（或从 stdin 读入 JSON）
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200 --override-model
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
lexcount context gpt-4o 120000 4096
lexcount audio-file gpt-realtime-2.1 clip.flac input --allow-resample
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

## 面向 AI 代理与自动化工具

- 阅读 [llms.txt](../../llms.txt) 获取覆盖所有 API、不变量、绑定与 CLI 命令的精简机器可读索引。
- 修改源码、新增模型或扩展 C ABI 与语言绑定前，请先阅读 [AGENTS.md](../../AGENTS.md)。

## 测试与验证

```sh
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib   # 包含 39,850 条输入的 Claude 全量校验
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
```

[发布验证](../verification.md) · [架构设计](../architecture.md) · [更新日志](../../CHANGELOG.md) · [贡献指南](../../CONTRIBUTING.md) · [安全策略](../../SECURITY.md) · [许可证](../../LICENSE) · [第三方声明](../../NOTICE)

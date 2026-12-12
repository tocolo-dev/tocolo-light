# Lexcount

[English](../../README.md) · **中文** · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 463 IDs · 192 Pins](https://img.shields.io/badge/catalog-463%20IDs%20%C2%B7%20192%20pins-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount** 可在本地统计 token 数、检查上下文限制并估算费用。库和命令行工具共用 Rust 核心。计数无需联网、API 密钥或模型权重。部分模型需要事先单独安装分词器文件。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount 双路径架构图" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **快速导航**：[模型目录](../models.md) · [准确率与覆盖率](../coverage.md) · [功能指南](../application.md) · [架构设计](../architecture.md) · [AI 代理索引 (`llms.txt`)](../../llms.txt) · [贡献与代理指南 (`AGENTS.md`)](../../AGENTS.md)

## 如何选择计数方式

处理原始文本时，请查看 `text()` 返回的 `quality` 和 `method`。目录中的别名和托管模型可能共用同一个分词器。设置 `exact_text: true` 可以拒绝原始文本估算，但请求格式和多媒体内容仍可能需要估算。

`exact` 表示按所选本地编码精确计数。`formula` 表示按公开规则计算，例如计算图像块数。`estimate` 表示近似结果，例如来自重建或替代分词器的估算。即使原始文本计数精确，服务商的计费结果也可能不同。

- **完整输入。** 用 `text()` 统计字符串，用 `count_request()` 统计结构化请求。例如，按内置的 `gpt-4o` 编码，`hello world` 在添加对话格式前占用两个 token。Lexcount 返回计数，部分后端还支持返回字节范围。如需词表中的 token ID，可使用 `tiktoken` 或 Hugging Face 的 `tokenizers`。
- **大文件。** `estimate_sampled()` 和 `estimate_file_sampled()` 会抽取部分输入进行估算。默认的 1% 是采样目标。实际误差可能更大，尤其是当少量文本中集中了大量 token 时。判断输入是否超出预算时，请使用 `check_context_sampled()` 并检查 `provisional`。只有能接受统计误差时才使用 `check_context_sampled_provisional()` 或 `count-dir --provisional-budget`。

内置目录（**2026 年 12 月快照**：`models.dev` + SHA-256 校验锁定的上游修订版）涵盖 **463 个模型标识符**和 **192 个锁定分词器文件**，覆盖 OpenAI、Anthropic、Google、Qwen/阿里云、Mistral、DeepSeek、Kimi/月之暗面、GLM/智谱、MiniMax、Cohere、Amazon Bedrock/Ergo、xAI、Meta、NVIDIA、LiquidAI、IBM Granite、AllenAI、百度、腾讯、阶跃星辰、Reflection、InclusionAI 以及语音/向量检查点——包含 **205 个图像、103 个音频、89 个 PDF、120 个已验证对话模板以及 248 个定价配置（其中 43 个支持长上下文阶梯定价）**。

## 核心能力

- 默认 Rust 构建内置 `o200k_base` 和 `cl100k_base`，支持目录中固定版本的 160 个 `tokenizer.json` 条目，无需 CMake。使用 `Counter::from_tokenizer_bytes` 加载私有分词器，通过 `text_with_special` 选择已注册标记的处理方式。
- **结构化请求、提示词缓存、画像分析与多模型对比**：标准 `Request` / `RequestCount` 提供分项明细 `breakdown`（`text`、`framing`、`tools`、`response_format`、`images`、`audio`、`pdf`、`video`）以及顶层字段 `cached_input_tokens` 与 `warnings`，支持按段落归因 Token 与费用的 `profile_request`、多模型横向对比 `lexcount compare`，以及 **OpenAI Chat Completions & Responses**、**Anthropic Messages**（支持 `cache_control` 前缀断点追踪）、**Google Gemini `generateContent`** 与开源多轮对话模板适配器。*（注：若消息包含非空的 `reasoning_content` 字段，也会计入消息计数。）*
- 使用 `fits()` 和 `truncate()` 控制原始文本长度，使用 `chunk_with()` 生成有重叠的文本块，使用 `trim_request()` 裁剪对话，使用 `BatchPlanner` 规划批次。一个 UTF-8 字符可能跨越多个 token。`token_spans()` 返回的偏移量以字节为单位。
- **可覆盖的离线费用分析**：使用万亿分之一美元（10⁻¹² 美元）整数精度的 `PriceSheet`，支持内置价格快照、自定义/合并价目表、批处理折扣以及长上下文阈值阶梯。
- 图像可直接指定尺寸，也可调用 `image_bytes()`。PDF 根据模型规则按页计数，或在提取的文本之外加上每页的视觉处理开销。如果没有提取到文本，`scanned_warning` 会给出提示。Lexcount 不执行 OCR。
- 音频可指定 PCM 帧数和采样率，或传入 WAV、FLAC、Ogg Opus、MP3 数据。`--allow-resample` 会估算转换到模型所需采样率后的帧数。比较结果前请检查 `unit`，编码器位置数和编解码器帧数可能与计费 token 数不同。
- [视频](../application.md#choosing-a-video-rule)需指定时长（毫秒）以及模型要求的帧参数。Lexcount 不读取视频文件。可通过 `capabilities.video` 查看专用规则。能按帧估算并不代表模型原生支持视频输入。
- `lexcount count-dir` 遵循 `.gitignore` 并行处理文件。大文件可使用 `--sampled`。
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
    <img alt="Lexcount 处理完整输入和采样时的吞吐量" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> 16 MB 测试输入由重复的正文和代码组成，1 MiB Rust 源码测试使用未重复拼接的文本。完整输入的耗时包含 Claude 等模型的本地估算。采样吞吐量为输入总大小除以耗时，误差以本地完整计数为基准。标称 95% 区间仅反映采样不确定性。与 Hugging Face 比较时，在对应的分词器上调用 `encode_fast(text, false).len()` 或 `encode_batch_fast(..., false)`。
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>基准测试详情与采样误差</strong></summary>

### 完整输入的吞吐量（十进制 GB/s）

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
| `text_batch`（1,024 文档，`rayon`） | 0.18–0.25 ms | 约 4.0–5.5M 文档/秒 |
| `fits()` O(1) 短路（265 KB） | <0.001 µs | 通过长度上下界跳过分词 |
| `truncate()` 单遍前缀提示（265 KB → 128 tok） | 4.88–5.38 µs | 无需解码整篇文档 |
| `chunk_with()`（271 KB → 512-tok 段落） | 1.01–3.27 ms | 单遍 O(N) `token_spans` 分块器 |
| `trim_request()`（120 轮，12.9k → 4.3k tok） | 0.34–0.40 ms | 估算引导精确搜索，保持工具配对完整 |
| `StreamCounter`（200 条 SSE 增量） | 0.08–0.09 ms | 增量边界重解析 |

规划和流式处理的完整测试数据见[英文基准测试表](../../README.md#benchmarks)。

### 分层采样与磁盘读取

| 模型 | 完整输入 (16 MB) | `estimate_sampled`（16 MB 内存，扫描 32 KB） | 实测误差（95% CI） | 真实 5.09 MB 仓库语料误差 | 512 MB 异构磁盘文件（`pread`，约 1 MB 内存） |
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

Python 和 Node 可在准备阶段下载分词器文件。两者均提供 [Python `.pyi`](../../bindings/python/lexcount/__init__.pyi) · [TypeScript `.d.ts`](../../bindings/node/index.d.ts)

```python
from lexcount import cache
cache.install("Qwen/Qwen3-8B", "./tokenizers")
```

```js
import { installTokenizer } from "lexcount-native/cache";
await installTokenizer("Qwen/Qwen3-8B", "./tokenizers");
```

加载本地分词器文件时，Python 使用 `Counter.from_tokenizer_file`，Node 使用 `Counter.fromTokenizerFile`。

### C、C++17、Swift、Ruby 与 Go

| 语言 | 入口文件 | 示例与说明 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | 用 `lexcount_v2_free` 释放返回的 JSON 字符串，用 `lexcount_v2_free_u64_array` 释放由库分配的 `uint64_t` 数组。所有调用结束后，为每个计数器调用一次 `lexcount_v2_close`。 |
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
package main

import (
    "fmt"
    "log"

    lexcount "github.com/lexcount/lexcount/bindings/go/v2"
)

func main() {
    c, err := lexcount.Open("gpt-4o", "", true)
    if err != nil {
        log.Print(err)
        return
    }
    defer c.Close()
    tokens, err := c.TextTokens("hello world")
    if err != nil {
        log.Print(err)
        return
    }
    fmt.Println(tokens) // 2
}
```

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # 生成 dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # 生成 dist/lexcount-wasm-slim-2.0.0.tgz（不含内置 OpenAI 表）
```

WASM 暴露内置分词器、`Counter.fromArtifact`、`Counter.fromTokenizer`、`textWithSpecialJson`、`estimateSampledJson`、`checkContextSampledJson`、批处理、分块、`tokenSpansJson`、`profileRequestJson`、`compareTextJson`、`compareRequestJson`、`StreamCounter`、上下文/费用检查、处理图像和音频字节的 `imageBytesJson` 和 `audioBytesJson`、处理视频元数据的 `videoJson`以及全部结构化请求适配器。详见 [功能指南 — WebAssembly](../application.md#webassembly)。 发布的 `wasm` 和 `wasm-slim` 包均不含 PDF 解析功能。

## CLI 与离线分词器缓存

```sh
cargo install --path . --locked --features cli,parallel

# 下载、校验、清理或打包已校验分词器（自动使用 --cache、LEXCOUNT_CACHE 或操作系统默认缓存目录）
lexcount cache install Qwen/Qwen3-8B                               # 受限仓库自动读取 HF_TOKEN
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune --dry-run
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
lexcount dimensions gpt-4o 1024 768 --detail low
lexcount pdf claude-sonnet-4-6 tests/fixtures/two-pages.pdf
lexcount audio-file gpt-realtime-2.1 tests/fixtures/silence.wav input --allow-resample
lexcount video gpt-6.3-astra 2000 --fps 2 --width 768 --height 432 --detail original
lexcount audio gpt-6.3-astra 96000 48000 input
lexcount video amazon.nova-lite-v1:0 30000
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

Astra 示例对应一次读取 2 秒视频。视频压缩前，画面预计占用 1,616 个上下文 token，音频占用 20 个。音频按 40 个输入单位计费。详见 [Astra 计费示例](../application.md#gpt-63-astra-video-reads)。

用 `lexcount cache prune --dry-run` 预览即将清理的损坏或孤立的 SHA-256 文件及过期临时文件。去掉 `--dry-run` 即可执行清理。其他文件和非空目录会保留。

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

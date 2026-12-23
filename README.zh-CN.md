# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

快速、离线、零运行时依赖的 UTF-8 文本、对话消息与多模态元数据 Token 估算库。Rust 核心采用 `#![no_std]` 与 `#![forbid(unsafe_code)]`，估算路径零堆内存分配，无需下载词表、模型权重或联网。

在本地 `policy19` 测试中，选择对应的模型家族后，日常文本的加权绝对百分比误差（WAPE）为 **2.58%**，长文档为 **1.92%**。这两项结果合并了 19 个家族的精确参考值和 7 个家族的近似参考值。在日常文本上，不指定模型的 `Universal` 误差为 **8.89%**，而字符数除以 4 的误差为 **34.20%**。

### 一览对比

| 方案 | 日常文本 WAPE | 长文档 WAPE | 长文档延迟 | 闭源前沿模型支持 |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | 仅粗略估算 |
| **`tocolo-light`（零参数 `Universal`）** | **8.89%**（19 精确: 7.56%） | **16.76%** | **3.62 µs** | 10 大前沿中位数（`195.2 KiB` gz 边缘 WASM） |
| **`tocolo-light`（指定模型，如 `"claude"`）** | **2.58%** | **1.92%** | **3.64 µs** | **全 26 家族（含 7 个闭源前沿代理）** |
| 精确 BPE 分词器（如 `tiktoken` / `tocolo`） | 0.0%（公开词表） | 0.0%（公开词表） | ~695 µs | 仅限公开词表 |

## 核心特性

- **零参数替代 `chars / 4`**：直接调用 `tokens(text)` 使用跨 10 大前沿模型中位数构造的 `Universal` 配置，对中文、日文、代码和混合文本同样准确。
- **全 26 模型家族 + 简写路由**：支持完整模型 ID、单词简写（`"gpt"`、`"claude"`、`"gemini"`、`"qwen"`、`"deepseek"`、`"glm"`、`"kimi"` 等），以及自动回退到 `universal` 的宽松匹配（`for_model` / `--loose`）。
- 压缩后的 Rust crate 大小为 **3.5 MiB**。完整版 WebAssembly 为 **7.10 MiB**，`tocolo-light/universal` 为 **317.0 KiB**（gzip 级别 9 压缩后为 **195.2 KiB**）。运行环境需要允许同步编译 WebAssembly。
- **面向 Agent 与 RAG 的 O(1) 增量能力**：
  - `Stream`（40 B）+ `ByteStream`（任意 UTF-8 字节流）+ O(1) **`Stream::resume`**（53 KiB 前缀 **1.7 ns** 恢复；Python `abi3` 单次 `tokens` 仅 **234 ns**，批量 1,000 条仅 **0.13 ms**）。
  - `Fragment`（64 B 可结合幺半群）：O(1) 拼接（**25.0 ns**）、抗奇偶抖动 `averaged_tokens`（**26.8 ns**）与 Prompt 替换 `splice`（**64.1 ns**）。
  - 单遍 O(budget) 边界感知截断与重叠分块（`char` / `word` / `line` / `paragraph` + `overlap`）与单遍 11 家族区间估算 `tokens_range`。
- **对话、工具 Schema、滑窗裁剪与多模态元数据估算**：零分配 `chat_tokens`、`tools_tokens`、`fit_messages`（O(N) 保留系统提示并裁剪最早轮次），以及 5–10 ns 的图片、音频、视频 Token 计算（`MediaEstimator` / `media::Profile`）。

## 快速上手

### Rust

```rust
use tocolo_light::{Estimator, Message, media, tokens};

let quick = tokens("你好，世界！Hello world");
let qwen = Estimator::new("qwen")?;
let n = qwen.tokens("深度学习与大语言模型推理优化");
let chat = qwen.chat_tokens([
    Message::new("system", "请简洁回答。"),
    Message::new("user", "什么是 BPE 分词？"),
]);
let img = media::Profile::new("Qwen/Qwen3.5-9B")?
    .count(media::Part::Image { width: 1024, height: 1024, detail: media::Detail::Auto })?;
```

### Python

```python
import tocolo_light as tl

print(tl.tokens("你好，世界！"))                         # 零参数通用模式
est = tl.Estimator("qwen")                              # 支持 "qwen"、"deepseek"、"glm" 等简写
print(est.truncate("很长的中文文档...", 512))            # O(budget) 单遍截断
print(est.chat_tokens([{"role": "user", "content": "你好"}]))
print(tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high").total)
```

### JavaScript / TypeScript（Node 与浏览器同步运行）

```js
import { Estimator, MediaEstimator, tokens } from "tocolo-light";

console.log(tokens("你好，世界！"));
const est = new Estimator("deepseek");
console.log(est.chatTokens([{ role: "user", content: "介绍一下注意力机制" }]));
```

### 命令行 CLI

```sh
tocolo-light '你好，世界！'
tocolo-light --dir src --top 10 -m qwen                # 代码库 Token 统计
tocolo-light --chunks 256 --overlap 32 --split word --file README.md
tocolo-light --compare --file prompt.md                # 10 大模型横向对比
tocolo-light --chat -m deepseek --json --file req.json # 对话 + tools JSON
```

## 评测结果 (`policy19`)

固定参考集使用 19 个精确分词器和 7 个近似模型。长文本测试中，7 个近似模型有 6 个的 WAPE 低于 5%。耗时在 M5 Max 上测得。

| 测试集 | 19 精确家族 WAPE | 7 闭源代理 WAPE | 首次耗时 | 预热耗时 | 相对精确分词加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday`（13,169 条，`Selective`） | **2.59%** | **2.53%** | 329 ns | 270 ns | **17.0× – 18.6×** |
| `policy19/everyday`（无参数 `Universal`） | **7.56%**（全 26: **8.89%**） | **12.27%** | 223 ns | 191 ns | **~25×** |
| `policy19/longform`（309 篇长文，`Selective`） | **1.90%** | **1.96%** | 4.17 µs | 3.64 µs | **170.7× – 190.6×** |
| 智能体 `fresh` / `shapes` / `confirm` | **1.38%** / **1.33%** / **1.33%** | — | — | — | — |

> 所有结果均为估算值。若请求有严格的上下文上限，请使用服务商的计数器，或用对应的精确分词器和模板复核完整请求。在 80 种预算的测试中，即使对上限前后 5% 范围内的结果进行复核，仍漏掉了 53 次超限。计费请以服务商记录的实际用量为准。

更多文档请见 [README.md](README.md)、[docs/bindings.md](docs/bindings.md)（10 种语言绑定）与 [docs/models.md](docs/models.md)。

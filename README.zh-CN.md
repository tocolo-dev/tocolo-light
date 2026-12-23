# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

快速、离线、零运行时依赖的 UTF-8 文本、对话消息与多模态元数据 Token 估算库。Rust 核心采用 `#![no_std]` 与 `#![forbid(unsafe_code)]`，估算路径零堆内存分配，无需下载词表、模型权重或联网。

Tocolo Light 定位于完整 BPE 分词器与 `字符数 / 4` 之间的最佳平衡点：比精确分词器快 **19×–337×**，在全部 26 个主流模型家族（覆盖 GPT、Claude、Gemini/Gemma、Qwen 3/3.5/4、DeepSeek、GLM-4/5、Kimi、Llama、Mistral、Grok、MiniMax、Command A）上的加权绝对误差仅 **1.3%–2.6%**；无需指定模型时，`Universal` 默认模式误差仅 **7.56%**（19 精确家族）/ **8.89%**（全 26 家族，对比 `字符数 / 4` 的 **34.20%**，对中文与多语言文本提升尤为显著）。

### 一览对比

| 方案 | 日常文本 WAPE | 长文档 WAPE | 长文档延迟 | 闭源前沿模型支持 |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | 仅粗略估算 |
| **`tocolo-light`（零参数 `Universal`）** | **8.89%**（19 精确: 7.56%） | **16.76%** | **0.86–4.2 µs** | 10 大前沿中位数（`192 KiB` gz 边缘 WASM） |
| **`tocolo-light`（指定模型，如 `"claude"`）** | **2.59%** | **1.90%** | **2.36 µs** | **全 26 家族（含 7 个闭源前沿代理）** |
| 精确 BPE 分词器（如 `tiktoken` / `tocolo`） | 0.0%（公开词表） | 0.0%（公开词表） | ~770 µs | 仅限公开词表 |

## 核心特性

- **零参数替代 `chars / 4`**：直接调用 `tokens(text)` 使用跨 10 大前沿模型中位数构造的 `Universal` 配置，对中文、日文、代码和混合文本同样准确。
- **全 26 模型家族 + 简写路由**：支持完整模型 ID、单词简写（`"gpt"`、`"claude"`、`"gemini"`、`"qwen"`、`"deepseek"`、`"glm"`、`"kimi"` 等），以及自动回退到 `universal` 的宽松匹配（`for_model` / `--loose`）。
- **极致体积与同步边缘 WASM**：压缩后 Rust crate 仅 **`3.5 MiB`**；完整 26 家族 + `Universal` 的浏览器 WASM 仅 **`7.09 MiB`**（低于 V8 8 MiB 同步编译上限，Node 与浏览器均可同步初始化）；边缘专用 **`tocolo-light/universal`** 仅 **`311.1 KiB`（gzip-9 仅 `192.3 KiB`）**，可直接部署到 Cloudflare Workers 免费版（1 MiB 上限，余量超过 80%）。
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

## 独立盲测基准（`policy19`）

在 Apple Silicon 上与精确参考 `tocolo v2.1.0` 对比（全部 26 个家族在日常与长文盲测中误差均 `< 5%`）：

| 测试集 | 19 精确家族 WAPE | 7 闭源代理 WAPE | 首次耗时 | 预热耗时 | 相对精确分词加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday`（13,169 条，`Selective`） | **2.59%** | **2.52%** | 284 ns | 258 ns | **19.4× – 21.1×** |
| `policy19/everyday`（无参数 `Universal`） | **7.56%**（全 26: **8.89%**） | **12.27%** | ~220 ns | ~221 ns | **~25×** |
| `policy19/longform`（309 篇长文，`Selective`） | **1.90%** | **1.96%** | 2.69 µs | 2.36 µs | **286× – 337×** |
| Agent 盲测 `fresh` / `shapes` / `confirm` | **1.38%** / **1.33%** / **1.33%** | — | ~5–8.0 µs | ~5–8.0 µs | **45×+** |

> 注意：所有结果均为离线估算值；严格上下文硬上限或计费核算请使用目标模型的精确分词器。

更多文档请见 [README.md](README.md)、[docs/bindings.md](docs/bindings.md)（10 种语言绑定）与 [docs/models.md](docs/models.md)。

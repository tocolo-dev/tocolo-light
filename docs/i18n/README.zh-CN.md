# Tocolo

[English](../../README.md) · **中文** · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

Tocolo（读作“toko-lo”）得名于 *Token Counting Locally*，用于在本地统计词元（token）数量。发送请求前，你可以检查请求是否超出上下文窗口、为嵌入模型切分文档或估算费用。Rust 库、命令行工具和各语言绑定共用同一套引擎。计数无需 API 密钥或模型权重。

[模型目录](../models.md)共收录 **504 个模型标识符**（含别名）。对于纯文本，其中 39 个可用内置编码精确计数，另有 238 个在安装对应的分词器后可精确计数，其余 227 个返回估算值。[覆盖范围与测量方法](../coverage.md)

## 在仓库根目录运行 · 输出 `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

如果 `tocolo` 目录与项目目录同级，请添加以下依赖。多次调用时请复用同一个计数器。`token_spans` 返回的字节区间的起点或终点可能落在一个 UTF-8 字符内部。

```toml
[dependencies]
tocolo = { path = "../tocolo" }
```

```rust
use tocolo::{Counter, Options};

fn main() -> Result<(), tocolo::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[构建并安装 wheel 包](../examples.md#python--nodejs--typescript)，然后比较纯文本和结构化提示词的词元数。

```python
from tocolo import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**在应用中，为每个模型创建一个计数器。** 在不同请求之间复用同一个计数器，应用退出时再关闭它。多个模型可以通过[计数器池](../application.md#counter-lifetime)共享分词器数据。

编辑长提示词时，每次都将修改后的完整文本传给 [`counter.recount(text)`](../application.md#edited-documents)。如果分词器可以安全地切分文本，计数器就会复用未修改部分的计数结果。[各语言支持的版本和方法](../bindings.md)

[从 Lexcount 迁移](../migration.md)

## 如何解读结果

- `exact` — 词元数与使用所选本地分词器处理同一文本的结果一致。
- `formula` — 根据模型规则，将图像尺寸等输入换算为词元数。
- `estimate` — 使用重建的分词器、替代模型、采样或回退规则进行估算。

请查看结果中的 `quality` 和 `method`。设置 `exact_text: true` 后，若无法精确计算纯文本的词元数，计数器会返回错误。聊天格式、工具和媒体仍可能影响服务商返回的词元总数。如果模型未列入目录，也可以[加载自己的分词器](../application.md#bring-your-own-tokenizer)。

## 更多资源

- [Rust、Python、Node.js/TypeScript、C、C++、Swift、Ruby、Go、Java/Kotlin、C#/.NET、WebAssembly 和 CLI 示例](../examples.md)
- [请求、批处理、文本切分与计费](../application.md)
- [嵌入模型的输入限制、图像、PDF、音频与视频](../multimodal.md)
- [韩语模型分词器验证结果](../studies/korean-tokenizers.md)
- [历史基准测试](../benchmarks.md) · [验证方法](../verification.md) · [参与贡献](../../CONTRIBUTING.md) · [MIT 许可证](../../LICENSE)

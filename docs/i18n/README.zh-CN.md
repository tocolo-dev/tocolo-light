# Tocolo

[English](../../README.md) · **中文** · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

Tocolo（读作“toko-lo”，取自 *Token Counting Locally*）在本地统计或估算词元（token）数量。向大语言模型发送请求前，你可以检查请求是否超出上下文窗口、估算费用，也可以按嵌入模型的输入限制切分文档。Rust 库、命令行工具和各语言绑定共用同一套引擎。计数时无需联网，也不需要 API 密钥或模型权重。

[模型目录](../models.md)收录了 **769 个模型标识符**（含别名）。对于纯文本，其中 42 个可用内置编码精确计数，另有 475 个在安装对应的分词器后可精确计数，其余 252 个返回估算值。[覆盖范围与测量方法](../coverage.md)

## 在仓库根目录运行 · 输出 `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

如果 `tocolo` 目录与项目目录同级，请在 `Cargo.toml` 中添加以下依赖。多次调用时请复用同一个计数器。`token_spans` 返回的字节区间可能从某个 UTF-8 字符的中间开始或结束。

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

[构建并安装 wheel 包](../examples.md#python--nodejs--typescript)后，试着批量统计多段文本的词元数，再查看结构化请求中各部分的用量。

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

**为每个模型创建一个计数器，在不同请求之间复用，应用退出时再关闭。** 如果[安装了分词器](../application.md#install-a-tokenizer)，请在创建计数器时指定缓存目录。多个模型可以通过[计数器池](../application.md#counter-lifetime)共享分词器数据。

编辑文档时，每次都将修改后的全文传给 [`counter.recount(text)`](../application.md#edited-documents)。计数器可能会保留上一版文本，以便在能安全切分时复用未修改部分的计数结果。请为不同文档或租户分别创建计数器。[各语言支持的版本和方法](../bindings.md)

[从 Lexcount 迁移](../migration.md)

## 如何解读结果

- `exact` — 词元数与所选本地分词器的计数结果一致。
- `formula` — 按模型的规则计算。`unit` 字段标明计数单位，例如词元、编码器位置或编解码器帧。
- `estimate` — 使用重建的分词器、替代分词器、采样或回退规则进行估算。

请查看 `text()` 结果中的 `quality` 和 `method`。`text_batch()` 只返回整数列表。如需拒绝纯文本估算值，请在 Rust 中设置 `exact_text: true`，在 Python 中设置 `exact_text=True`。聊天格式、工具和多媒体内容仍可能影响服务商返回的词元总数。如果模型未列入目录，也可以[加载自己的分词器](../application.md#bring-your-own-tokenizer)。

## 更多资源

- [Rust、Python、Node.js/TypeScript、C、C++、Swift、Ruby、Go、Java/Kotlin、C#/.NET、WebAssembly 和 CLI 示例](../examples.md)
- [请求、批处理、文本切分与计费](../application.md) · [重排序](../application.md#reranking)
- [嵌入模型的输入限制、图像、PDF、音频与视频](../multimodal.md)
- [韩语模型分词器验证结果](../studies/korean-tokenizers.md) · [한국어 사용 가이드](korean.md)
- [在 Python 中与 tiktoken 和 Hugging Face 对比性能](../benchmarks.md) · [验证方法](../verification.md) · [参与贡献](../../CONTRIBUTING.md) · [MIT 许可证](../../LICENSE)

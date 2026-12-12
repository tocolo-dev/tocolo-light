# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · **日本語** · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

Tocolo（トコロ、toko-lo）の名前は *Token Counting Locally* に由来します。ローカルでトークンを数え、送信前にリクエストがコンテキストの上限に収まるか確認したり、埋め込み用に文書を分割したり、料金を見積もったりできます。Rust ライブラリ、CLI、各言語のバインディングは同じエンジンを使います。API キーやモデルの重みは不要です。

[カタログ](../models.md)には、別名を含めて **504 件のモデル ID** を収録しています。プレーンテキストの場合、39 件は内蔵のエンコーディングで、さらに 238 件は対応するトークナイザーをインストールすると正確に数えられます。残りの 227 件は推定値を返します。[対応範囲と測定方法](../coverage.md)

## リポジトリのルートで実行 · 出力は `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

プロジェクトのディレクトリと同じ階層に `tocolo` を置き、次の依存関係を追加します。複数回呼び出すときは同じカウンターを再利用してください。`token_spans` が返すバイト範囲の始点や終点は、UTF-8 文字の途中になることがあります。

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

[wheel をビルドしてインストール](../examples.md#python--nodejs--typescript)し、プレーンテキストと構造化されたプロンプトのトークン数を比べてみましょう。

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

**アプリではモデルごとにカウンターを一度だけ開きます。** リクエスト間で再利用し、アプリの終了時に閉じます。[カウンタープール](../application.md#counter-lifetime)を使うと、複数のモデルでトークナイザーのデータを共有できます。

長いプロンプトを編集するときは、変更後の全文を毎回 [`counter.recount(text)`](../application.md#edited-documents) に渡します。トークナイザーが安全に分割できる場合は、変更のない部分の計算結果を再利用します。[言語別の対応バージョンとメソッド](../bindings.md)

[Lexcount からの移行](../migration.md)

## 結果の読み方

- `exact` — トークン数は、選択したローカルのトークナイザーで同じテキストを数えた結果と一致します。
- `formula` — 画像の寸法などをモデル固有の計算式でトークン数に換算します。
- `estimate` — 再現したトークナイザー、代替モデル、サンプリング、フォールバックなどを使った推定値です。

結果の `quality` と `method` を確認してください。`exact_text: true` を指定すると、プレーンテキストのトークン数が推定値になる場合にエラーを返します。チャットの書式やツール、メディアによって、プロバイダーが報告する合計トークン数は変わることがあります。カタログにないモデルには[独自のトークナイザーを読み込めます](../application.md#bring-your-own-tokenizer)。

## 関連資料

- [Rust、Python、Node.js/TypeScript、C、C++、Swift、Ruby、Go、Java/Kotlin、C#/.NET、WebAssembly、CLI の使用例](../examples.md)
- [リクエスト、バッチ処理、文書分割、料金計算](../application.md)
- [埋め込みモデルの上限、画像、PDF、音声、動画](../multimodal.md)
- [韓国語モデルのトークナイザー検証結果](../studies/korean-tokenizers.md)
- [過去のベンチマーク](../benchmarks.md) · [検証方法](../verification.md) · [貢献ガイド](../../CONTRIBUTING.md) · [MIT ライセンス](../../LICENSE)

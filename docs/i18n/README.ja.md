# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · **日本語** · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

Lexcount はローカルでトークン数を計算します。送信前にコンテキストの上限を確認したり、埋め込み用に文書を分割したり、料金を見積もったりできます。Rust ライブラリ、CLI、各言語のバインディングは同じエンジンを使います。計算に API キーやモデルの重みは不要です。

[カタログ](../../docs/models.md)には別名を含む **504 件のモデル ID** があります。プレーンテキストでは、39 件は内蔵のエンコーディングで、さらに 238 件は対応するトークナイザーを導入すると正確に計算できます。残りの 227 件は推定値を返します。[対応範囲と測定方法](../../docs/coverage.md)

## リポジトリのルートで実行 · 出力は `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

プロジェクトと同じ階層に lexcount を配置し、以下の依存関係を追加します。カウンターは繰り返し使えます。返されるバイト範囲の境界が UTF-8 文字の途中に来る場合があります。

```toml
[dependencies]
lexcount = { path = "../lexcount" }
```

```rust
use lexcount::{Counter, Options};

fn main() -> Result<(), lexcount::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[wheel をビルドしてインストール](../../docs/examples.md#python--nodejs--typescript)し、プレーンテキストと構造化プロンプトの計算結果を比べてみましょう。

```python
from lexcount import Counter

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

## 結果の読み方

- `exact` — 選択したローカルトークナイザーと一致するテキストのトークン数です。
- `formula` — 画像サイズなどの入力からモデル固有の規則で計算した値です。
- `estimate` — 再構成したトークナイザー、代替モデル、サンプリング、フォールバックなどによる推定値です。

結果の `quality` と `method` を確認してください。`exact_text: true` にするとプレーンテキストの推定値を拒否します。チャットの書式、ツール、メディアによってプロバイダーの合計値は変わることがあります。未登録のモデルでは[独自のトークナイザーを読み込めます](../../docs/application.md#bring-your-own-tokenizer)。

## 関連資料

- [Rust、Python、Node.js/TypeScript、C、C++、Swift、Ruby、Go、Java/Kotlin、C#/.NET、WebAssembly、CLI の使用例](../../docs/examples.md)
- [リクエスト、バッチ処理、文書分割、料金計算](../../docs/application.md)
- [埋め込みモデルの上限、画像、PDF、音声、動画](../../docs/multimodal.md)
- [韓国語モデルのトークナイザー検証結果](../../docs/studies/korean-tokenizers.md)
- [過去のベンチマーク](../../docs/benchmarks.md) · [検証方法](../../docs/verification.md) · [貢献ガイド](../../CONTRIBUTING.md) · [MIT ライセンス](../../LICENSE)

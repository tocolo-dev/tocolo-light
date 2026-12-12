# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · **日本語** · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

Tocolo（トコロ、toko-lo）は、ローカルでトークン数を計算・推定するライブラリです。名前は *Token Counting Locally* に由来します。LLM にリクエストを送る前に、コンテキストの上限に収まるかを確認し、料金を見積もれます。埋め込みモデルの入力上限に合わせて文書を分割することもできます。Rust ライブラリ、CLI、各言語のバインディングは同じエンジンを使います。計算時にはネットワーク接続、API キー、モデルの重みは不要です。

[カタログ](../models.md)には、別名を含めて **770 件のモデル ID** を収録しています。プレーンテキストのトークン数を正確に計算できるのは、内蔵のエンコーディングで対応する 42 件と、対応するトークナイザーをインストールして使う 476 件です。残りの 252 件では推定値を返します。[対応範囲と測定方法](../coverage.md)

## リポジトリのルートで実行 · 出力は `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

プロジェクトのディレクトリと同じ階層に `tocolo` を置き、`Cargo.toml` に次の依存関係を追加します。複数回呼び出すときは同じカウンターを再利用してください。`token_spans` が返すバイト範囲の始点や終点は、UTF-8 文字の途中になることがあります。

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

[wheel をビルドしてインストール](../examples.md#python--nodejs--typescript)したら、複数のテキストのトークン数をまとめて計算し、構造化されたリクエストの内訳を確認してみましょう。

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

**モデルごとにカウンターを一度だけ開き、複数のリクエストで再利用します。** [インストールしたトークナイザー](../application.md#install-a-tokenizer)を使う場合は、カウンターを開くときにキャッシュのディレクトリを指定します。アプリの終了時に閉じてください。[カウンタープール](../application.md#counter-lifetime)を使うと、複数のモデルでトークナイザーのデータを共有できます。

文書を編集するときは、変更後の全文を毎回 [`counter.recount(text)`](../application.md#edited-documents) に渡します。安全に分割できる場合は、変更のない部分の計算結果を再利用します。前回のテキストを保持することがあるので、文書やテナントごとにカウンターを分けてください。[言語別の対応バージョンとメソッド](../bindings.md)

[Lexcount からの移行](../migration.md)

## 結果の読み方

- `exact` — 選択したローカルのトークナイザーで数えた結果と一致します。
- `formula` — モデル固有のルールで計算します。トークン数、エンコーダーの位置数、コーデックのフレーム数など、結果の単位は `unit` で確認できます。
- `estimate` — 再現したトークナイザー、代替モデル、サンプリング、フォールバックなどを使った推定値です。

`text()` の結果に含まれる `quality` と `method` を確認してください。`text_batch()` は整数のリストだけを返します。プレーンテキストの推定値を受け付けない場合は、Rust では `exact_text: true`、Python では `exact_text=True` を指定します。チャットの書式やツール、メディアによって、プロバイダーが報告する合計トークン数は変わることがあります。カタログにないモデルには[独自のトークナイザーを読み込めます](../application.md#bring-your-own-tokenizer)。

## 関連資料

- [Rust、Python、Node.js/TypeScript、C、C++、Swift、Ruby、Go、Java/Kotlin、C#/.NET、WebAssembly、CLI の使用例](../examples.md)
- [リクエスト、バッチ処理、文書分割、料金計算](../application.md) · [再ランキング](../application.md#reranking)
- [埋め込みモデルの上限、画像、PDF、音声、動画](../multimodal.md)
- [韓国語モデルのトークナイザー検証結果](../studies/korean-tokenizers.md) · [한국어 사용 가이드](korean.md)
- [Python での性能比較（tiktoken・Hugging Face）](../benchmarks.md) · [検証方法](../verification.md) · [貢献ガイド](../../CONTRIBUTING.md) · [MIT ライセンス](../../LICENSE)

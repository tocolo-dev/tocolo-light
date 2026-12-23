# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

UTF-8 テキスト、チャットメッセージ列、マルチモーダルメタデータのための高速・オフライン・依存関係ゼロのトークン数推定ライブラリです。Rust コアは `#![no_std]`・`#![forbid(unsafe_code)]` で実装され、計測時のヒープ確保はゼロ、トークナイザファイルやネットワーク接続も不要です。

`policy19` のローカル検証では、モデルに合うファミリーを選んだときの加重絶対パーセント誤差（WAPE）は、日常文で **2.58%**、長文で **1.92%** でした。正確な参照値を持つ 19 ファミリーと、近似値を使う 7 ファミリーを合算した結果です。日常文では、モデル指定なしの `Universal` は **8.89%**、文字数を 4 で割る方法は **34.20%** でした。

### ひと目で比較

| 手法 | 日常文 WAPE | 長文 WAPE | 長文レイテンシ | クローズド最新モデル |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | 概算のみ |
| **`tocolo-light`（引数なし `Universal`）** | **8.89%**（19 正確: 7.56%） | **16.76%** | **3.62 µs** | 10 フロンティア中央値（`195.2 KiB` gz エッジ WASM） |
| **`tocolo-light`（モデル指定、例: `"claude"`）** | **2.58%** | **1.92%** | **3.64 µs** | **全 26 ファミリー（7 クローズド代理含む）** |
| 厳密 BPE（例: `tiktoken` / `tocolo`） | 0.0%（公開語彙） | 0.0%（公開語彙） | ~695 µs | 公開語彙のみ |

## 主な特徴

- **`chars / 4` のドロップイン代替**：引数なしの `tokens(text)` で主要 10 フロンティアモデルの中央値プロファイル `Universal` を利用できます。
- **全 26 モデルファミリー対応＋短縮名ルーティング**：正式モデル ID、短縮名（`"gpt"`, `"claude"`, `"gemini"`, `"qwen"`, `"llama"`, `"deepseek"`, `"mistral"`, `"grok"` 等）、未知のスナップショット名を安全に `universal` へフォールバックする `for_model` / `--loose` に対応。
- Rust クレートは圧縮時 **3.5 MiB** です。WebAssembly のサイズは通常版で **7.10 MiB**、`tocolo-light/universal` で **317.0 KiB**（gzip レベル 9 で **195.2 KiB**）です。実行環境で WebAssembly の同期コンパイルが許可されている必要があります。
- **エージェント＆RAG 向けプリミティブ**：
  - `Stream`（40 B）・`ByteStream`・O(1) **`Stream::resume`**（53 KiB プレフィックスを **1.7 ns** で再開；Python `abi3` で `tokens` **234 ns**、1,000 件バッチ **0.13 ms**）。
  - `Fragment`（64 B 結合モノイド）：O(1) `join`（**25.0 ns**）、`averaged_tokens`（**26.8 ns**）、`splice`（**64.1 ns**）。
  - 境界指定・オーバーラップ対応の `truncate` / `chunks`（`char` / `word` / `line` / `paragraph`）および 11 プロファイル単一パス `tokens_range`。
- **チャット・ツール定義・ウィンドウ最適化＆マルチモーダル推定**：ゼロアロケーションの `chat_tokens`、`tools_tokens`、O(N) スライディングウィンドウ `fit_messages`、さらに 5–10 ns の画像・音声・動画メタデータ推定（`MediaEstimator` / `media::Profile`）。

## クイックスタート

### Rust

```rust
use tocolo_light::{Estimator, Message, media, tokens};

let quick = tokens("こんにちは、世界！");
let est = Estimator::new("claude")?;
let n = est.tokens("日本語とコードが混在するテキストのトークン数を推定します。");
let chat = est.chat_tokens([
    Message::new("system", "簡潔に答えてください。"),
    Message::new("user", "BPE とは何ですか？"),
]);
let img = media::Profile::new("gpt-6-astra")?
    .count(media::Part::Image { width: 2048, height: 2048, detail: media::Detail::High })?;
```

### Python

```python
import tocolo_light as tl

print(tl.tokens("こんにちは、世界！"))                    # モデル指定なし Universal
est = tl.Estimator("gemini")                             # 短縮名対応
print(est.truncate("長い日本語ドキュメント...", 512))      # O(budget) 切り詰め
print(est.chat_tokens([{"role": "user", "content": "こんにちは"}]))
print(tl.MediaEstimator("google/gemini-3-flash-preview").video(320, 176, 10_000, "auto", True).total)
```

### JavaScript / TypeScript（Node・ブラウザ同期実行）

```js
import { Estimator, MediaEstimator, tokens } from "tocolo-light";

console.log(tokens("こんにちは、世界！"));
const est = new Estimator("gpt-4o");
console.log(est.chatTokens([{ role: "user", content: "要約してください" }]));
```

### CLI

```sh
tocolo-light 'こんにちは、世界！'
tocolo-light --dir src --top 10 -m claude
tocolo-light --chunks 256 --overlap 32 --split word --file README.md
tocolo-light --compare --file prompt.md
tocolo-light --chat -m claude --json --file request.json
```

## 評価結果 (`policy19`)

固定した参照データには正確なトークナイザー 19 種と近似モデル 7 種を使用しました。長文では近似モデル 7 種のうち 6 種で WAPE が 5% 未満でした。時間は M5 Max で測定しました。

| ベンチマーク | 19 正確ファミリー WAPE | 7 プロキシ WAPE | 初回レイテンシ | ウォーム | 正確比高速化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday`（13,169 件、`Selective`） | **2.59%** | **2.53%** | 329 ns | 270 ns | **17.0× – 18.6×** |
| `policy19/everyday`（引数なし `Universal`） | **7.56%**（全26: **8.89%**） | **12.27%** | 223 ns | 191 ns | **約 25×** |
| `policy19/longform`（309 文書、`Selective`） | **1.90%** | **1.96%** | 4.17 µs | 3.64 µs | **170.7× – 190.6×** |
| エージェント `fresh` / `shapes` / `confirm` | **1.38%** / **1.33%** / **1.33%** | — | — | — | — |

> すべての結果は推定値です。厳密な上限がある場合は、送信するリクエスト全体をプロバイダーのカウンターか、対応する正確なトークナイザーとテンプレートで確認してください。80 種類の上限で検証したところ、上限の前後 5% を再計測しても 53 件の超過を見逃しました。課金の確認にはプロバイダーの利用明細を使ってください。

詳細は [README.md](README.md)、[docs/bindings.md](docs/bindings.md)（10 言語バインディング）、[docs/models.md](docs/models.md) をご覧ください。

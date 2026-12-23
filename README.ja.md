# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

UTF-8 テキスト、チャットメッセージ列、マルチモーダルメタデータのための高速・オフライン・依存関係ゼロのトークン数推定ライブラリです。Rust コアは `#![no_std]`・`#![forbid(unsafe_code)]` で実装され、計測時のヒープ確保はゼロ、トークナイザファイルやネットワーク接続も不要です。

厳密な BPE トークナイザと単純な `文字数 / 4` の中間にある最適点を目指し、正確トークナイザ比 **19×–337× 高速** でありながら全 26 モデルファミリーで **1.3%–2.6% WAPE** を達成しています。モデル指定なしの `Universal` でも **7.56%**（19 正確ファミリー）/ **8.89% WAPE**（全 26 ファミリー、`文字数 / 4` の **34.20%** に対して約 4 倍高精度、特に日本語・中国語・コード混在文で大きな差が出ます）。

### ひと目で比較

| 手法 | 日常文 WAPE | 長文 WAPE | 長文レイテンシ | クローズド最新モデル |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | 概算のみ |
| **`tocolo-light`（引数なし `Universal`）** | **8.89%**（19 正確: 7.56%） | **16.76%** | **0.86–4.2 µs** | 10 フロンティア中央値（`192 KiB` gz エッジ WASM） |
| **`tocolo-light`（モデル指定、例: `"claude"`）** | **2.59%** | **1.90%** | **2.36 µs** | **全 26 ファミリー（7 クローズド代理含む）** |
| 厳密 BPE（例: `tiktoken` / `tocolo`） | 0.0%（公開語彙） | 0.0%（公開語彙） | ~770 µs | 公開語彙のみ |

## 主な特徴

- **`chars / 4` のドロップイン代替**：引数なしの `tokens(text)` で主要 10 フロンティアモデルの中央値プロファイル `Universal` を利用できます。
- **全 26 モデルファミリー対応＋短縮名ルーティング**：正式モデル ID、短縮名（`"gpt"`, `"claude"`, `"gemini"`, `"qwen"`, `"llama"`, `"deepseek"`, `"mistral"`, `"grok"` 等）、未知のスナップショット名を安全に `universal` へフォールバックする `for_model` / `--loose` に対応。
- **コンパクトな配布サイズ＆エッジ WASM**：Rust クレートは圧縮時 **`3.5 MiB`**、全 26 ファミリー＋`Universal` のブラウザ WASM は **`7.09 MiB`**（V8 8 MiB 同期コンパイル制限未満）。エッジ向けの **`tocolo-light/universal`** は **`311.1 KiB`（gzip-9 `192.3 KiB`）** で Cloudflare Workers 無料枠（1 MiB 上限）に 80% 以上の余裕をもって収まります。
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

## ホールドアウト評価結果（`policy19`）

Apple Silicon 環境で参照実装 `tocolo v2.1.0` と比較（全 26 ファミリーが日常文・長文の両方で WAPE 5% 未満）：

| ベンチマーク | 19 正確ファミリー WAPE | 7 プロキシ WAPE | 初回レイテンシ | ウォーム | 正確比高速化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday`（13,169 件、`Selective`） | **2.59%** | **2.52%** | 284 ns | 258 ns | **19.4× – 21.1×** |
| `policy19/everyday`（引数なし `Universal`） | **7.56%**（全26: **8.89%**） | **12.27%** | ~220 ns | ~221 ns | **約 25×** |
| `policy19/longform`（309 文書、`Selective`） | **1.90%** | **1.96%** | 2.69 µs | 2.36 µs | **286× – 337×** |
| Agent ブラインド `fresh` / `shapes` / `confirm` | **1.38%** / **1.33%** / **1.33%** | — | ~5–8.0 µs | ~5–8.0 µs | **45×+** |

> 注意：すべての出力は推定値です。厳密なコンテキスト上限や課金計算には対象モデルの正確なトークナイザを使用してください。

詳細は [README.md](README.md)、[docs/bindings.md](docs/bindings.md)（10 言語バインディング）、[docs/models.md](docs/models.md) をご覧ください。

# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · **日本語** · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 463 IDs · 192 Pins](https://img.shields.io/badge/catalog-463%20IDs%20%C2%B7%20192%20pins-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount** は、トークン数の計測、コンテキスト上限の確認、料金の見積もりをローカルで行います。ライブラリと CLI は同じ Rust コアを使います。計測時にネットワーク接続、API キー、モデルの重みは不要です。一部のモデルではトークナイザーのファイルを事前に用意してください。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount デュアルパス・アーキテクチャ" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **クイックナビゲーション**: [モデル一覧](../models.md) · [精度とカバレッジ](../coverage.md) · [機能ガイド](../application.md) · [アーキテクチャ](../architecture.md) · [AI エージェント向け (`llms.txt`)](../../llms.txt) · [開発者・エージェントガイド (`AGENTS.md`)](../../AGENTS.md)

## 計測方法の選び方

テキスト単体を計測するときは、`text()` が返す `quality` と `method` を確認してください。カタログには同じトークナイザーを使う別名やホスト型モデルも含まれます。`exact_text: true` を指定するとテキスト単体の推定値を拒否できます。リクエストの書式やメディアには引き続き推定値が使われることがあります。

`exact` は選択したローカルのエンコーディングによる正確な計測値です。`formula` は画像パッチ数などを公開された規則に従って計算した値です。`estimate` は再構築したトークナイザーや代替モデルなどによる推定値です。テキスト単体の計測が正確でも、サービスの請求時の値と異なる場合があります。

- **入力全体を計測する場合**は、文字列には `text()`、構造化リクエストには `count_request()` を使います。たとえば、組み込みの `gpt-4o` エンコーディングでは、会話の書式を加える前の `hello world` は 2 トークンです。Lexcount はトークン数を返し、対応するバックエンドではバイト範囲も取得できます。語彙 ID が必要な場合は `tiktoken` や Hugging Face の `tokenizers` を使ってください。
- **大きなファイル**では `estimate_sampled()` や `estimate_file_sampled()` で入力の一部を抽出して推定できます。既定の 1% はサンプリングの目標値です。短い区間にトークンが集中する場合など、実際の誤差はこれより大きくなることがあります。上限の判定には `check_context_sampled()` を使い、`provisional` を確認してください。統計的な誤判定を許容できる場合のみ `check_context_sampled_provisional()` または `count-dir --provisional-budget` を使います。

同梱カタログ（**2026 年 12 月スナップショット**: `models.dev` + SHA-256 固定の上流リビジョン）は **463 種類のモデル識別子**と **192 個の検証済みトークナイザーアーティファクト**をカバーし、OpenAI、Anthropic、Google、Qwen/Alibaba、Mistral、DeepSeek、Kimi/Moonshot、GLM/Z.ai、MiniMax、Cohere、Amazon Bedrock/Ergo、xAI、Meta、NVIDIA、LiquidAI、IBM Granite、AllenAI、Baidu、Tencent、StepFun、Reflection、InclusionAI および音声・埋め込みモデルに対応しています（**画像 205、音声 103、PDF 89、検証済みチャットテンプレート 120、料金設定 248 モデル（うち 43 モデルはロングコンテキスト段階料金対応）**）。

## 主な機能

- Rust の既定のビルドには `o200k_base` と `cl100k_base` が含まれ、カタログでバージョンを固定した 160 件の `tokenizer.json` に CMake なしで対応します。独自のトークナイザーは `Counter::from_tokenizer_bytes` で読み込み、登録済み特殊トークンの扱いは `text_with_special` で指定できます。
- **構造化リクエスト・プロンプトキャッシュ・プロファイリング・モデル比較**: 統一型 `Request` / `RequestCount` が内訳 `breakdown`（`text`、`framing`、`tools`、`response_format`、`images`、`audio`、`pdf`、`video`）に加えてトップレベルの `cached_input_tokens` と `warnings` を提供。セクション別のトークン・コスト帰属を行う `profile_request`、複数モデルの横並び比較 `lexcount compare`、および **OpenAI Chat Completions & Responses**・**Anthropic Messages**（`cache_control` プレフィックスブレークポイント追跡対応）・**Google Gemini `generateContent`**・オープンウェイト多ターンチャットテンプレート向けアダプターを備えます。*（注：値が設定された `reasoning_content` フィールドはメッセージのトークン数に含まれます。）*
- テキストの上限管理には `fits()` と `truncate()`、重複区間を含む分割には `chunk_with()`、会話の短縮には `trim_request()`、バッチの計画には `BatchPlanner` を使います。UTF-8 の 1 文字が複数のトークンに分かれる場合があります。`token_spans()` の位置はバイト単位です。
- **上書き可能なオフライン料金計算**: 1 兆分の 1 ドル（10⁻¹² USD）単位の厳密整数演算による `PriceSheet`。内蔵スナップショット、独自・マージ料金表、バッチ割引、ロングコンテキスト閾値ティアに対応します。
- 画像は寸法を指定するか、`image_bytes()` を使います。PDF はモデルに応じて、ページ数から計算するか、抽出したテキストにページごとの画像処理分を加えます。テキストを抽出できなかった場合は `scanned_warning` が付きます。OCR は行いません。
- 音声は PCM のフレーム数とサンプリング周波数を指定するか、WAV、FLAC、Ogg Opus、MP3 のデータを渡します。`--allow-resample` は指定の周波数に変換した場合のフレーム数を推定します。比較する前に `unit` を確認してください。エンコーダーの位置数やコーデックのフレーム数は、課金対象のトークン数と異なる場合があります。
- [動画](../application.md#choosing-a-video-rule)は再生時間をミリ秒で指定し、モデルに応じてフレームの設定を渡します。Lexcount は動画ファイルを読み込みません。専用の計算規則は `capabilities.video` で確認できます。フレームごとに推定できても、モデルが動画を直接受け付けるとは限りません。
- `lexcount count-dir` は `.gitignore` を考慮してファイルを並列処理します。大きなファイルには `--sampled` を使います。
- **スマートエイリアス解決**: 完全一致、大文字・小文字を区別しない一致、ゲートウェイ／プロバイダー接頭辞（`openai/gpt-4o`、`openrouter/openai/gpt-4o`、`alibaba/Qwen3-8B`）、日付付きスナップショット解決（フォールバック時は自動で `estimate` へ降格）。

## ベンチマーク

Apple M5 Max（18 コア）、Rust `1.100`、リリースビルド（`--features parallel,hf-tokenizers`）にて計測。すべて統一された**10 進 GB/s（10⁹ B/s）**の中央値を報告しています。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-vs-hf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-vs-hf-light.svg">
    <img alt="Lexcount 純 Rust 厳密計測 vs Hugging Face tokenizers 0.22" src="../assets/benchmarks-vs-hf-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-dual-path-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-dual-path-light.svg">
    <img alt="Lexcount で入力全体を処理した場合とサンプリングした場合のスループット" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> 16 MB の入力は文章とコードを繰り返したものです。1 MiB の Rust ソースコードは繰り返さずに計測しました。入力全体の計測時間には Claude などのローカル推定も含まれます。サンプリングのスループットは入力全体のサイズを経過時間で割った値で、誤差の基準はローカルでの全量計測です。名目上の 95% 区間はサンプリングの不確実性のみを表します。Hugging Face との比較では対応するトークナイザーで `encode_fast(text, false).len()` または `encode_batch_fast(..., false)` を使いました。
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>ベンチマークの詳細とサンプリング誤差</strong></summary>

### 入力全体のスループット（10 進 GB/s）

| モデル / エンジン | 82 B レイテンシ | 16 MB ASCII（1 コア） | 16 MB ASCII（18 コア） | 16 MB 混在 Unicode（18 コア） |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B`（ネイティブ `tokenizer.json` BPE） | 0.20 µs | 0.56 GB/s | **6.91 GB/s** | 4.21 GB/s |
| `Llama-3.3-70B`（ネイティブ `tokenizer.json` BPE） | 0.19 µs | 0.52 GB/s | **6.68 GB/s** | 5.16 GB/s |
| `text-embedding-3-small`（`cl100k_base`、内蔵 BPE） | 0.17 µs | 0.57 GB/s | **6.55 GB/s** | 4.25 GB/s |
| `gpt-4o`（`o200k_base`、内蔵 BPE） | 0.21 µs | 0.47 GB/s | **5.99 GB/s** | 3.78 GB/s |
| `zai-org/GLM-5.3-Flash`（ネイティブ `tokenizer.json` BPE） | 0.21 µs | 0.43 GB/s | **5.57 GB/s** | 4.35 GB/s |
| `mistral-large-2512`（ネイティブ Tekken BPE） | 0.24 µs | 0.49 GB/s | **5.56 GB/s** | 3.43 GB/s |
| `DeepSeek-V4.1-Flash`（ネイティブ 3 段 BPE） | 0.25 µs | 0.39 GB/s | **5.21 GB/s** | 1.78 GB/s |
| `claude-opus-5-5`（再構成 DFA） | 0.62 µs | 0.47 GB/s | **4.96 GB/s** | 3.29 GB/s |
| `bge-large-en-v1.5`（ネイティブ WordPiece） | 0.28 µs | 0.32 GB/s | **3.80 GB/s** | 1.15 GB/s |
| `gemma-4-12B-it`（ネイティブ Metaspace BPE） | 0.22 µs | 0.20 GB/s | **2.58 GB/s** | 2.52 GB/s |
| `Amazon-FMR/Ergo`（ネイティブ Metaspace BPE） | 0.38 µs | 0.18 GB/s | **2.38 GB/s** | 2.64 GB/s |
| `gemini-2.5-pro`（純 Rust SentencePiece BPE） | 0.60 µs | 0.12 GB/s | **1.55 GB/s** | 1.72 GB/s |
| `bge-m3`（ネイティブ Unigram Viterbi） | 0.43 µs | 0.06 GB/s | **0.82 GB/s** | 0.46 GB/s |

### プランニング・ストリーミング操作

| 操作 | 中央値 | 備考 |
| :--- | ---: | :--- |
| `text_batch`（1,024 件、`rayon`） | 0.18–0.25 ms | 約 4.0–5.5M 件/秒 |
| `fits()` O(1) 短絡評価（265 KB） | <0.001 µs | 長さの上下界でトークン化をスキップ |
| `truncate()` 単一パス先頭ヒント（265 KB → 128 tok） | 4.88–5.38 µs | 文書全体のデコード不要 |
| `chunk_with()`（271 KB → 512-tok 段落） | 1.01–3.27 ms | 単一パス O(N) `token_spans` チャンカー |
| `trim_request()`（120 ターン、12.9k → 4.3k tok） | 0.34–0.40 ms | 推定シード付き厳密探索、ツールペア安全 |
| `StreamCounter`（200 SSE 差分） | 0.08–0.09 ms | インクリメンタル境界再解析 |

プランニングとストリーミングの計測結果は[英語版の表](../../README.md#benchmarks)にすべて掲載しています。

### 層化サンプリングとディスク読み取り

| モデル | 入力全体 (16 MB) | `estimate_sampled`（16 MB RAM、32 KB 走査） | 実測誤差（95% CI） | 実 5.09 MB リポジトリ誤差 | 512 MB 異種混在ディスク（`pread`、約 1 MB RAM） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 4.95 ms (3.30 GB/s) | **0.05 ms (305.5 GB/s)** | **0.01%** (±0.04%) | **0.21%** (±0.63%) | **1.73 ms (311.1 GB/s)** |
| `gpt-4o` | 4.17 ms (3.92 GB/s) | **0.11 ms (144.8 GB/s)** | **0.01%** (±0.05%) | **0.31%** (±0.70%) | **1.87 ms (289.2 GB/s)** |
| `Qwen/Qwen3.8-27B` | 3.87 ms (4.23 GB/s) | **0.20 ms (83.5 GB/s)** | **0.01%** (±0.05%) | **0.38%** (±0.81%) | **2.25 ms (240.1 GB/s)** |
| `google/gemma-4-12B-it` | 5.97 ms (2.74 GB/s) | **0.05 ms (336.9 GB/s)** | **0.02%** (±0.05%) | **0.38%** (±0.79%) | **3.58 ms (150.8 GB/s)** |
| `gemini-2.5-pro` | 9.47 ms (1.73 GB/s) | **0.12 ms (131.0 GB/s)** | **0.02%** (±0.05%) | **0.40%** (±0.79%) | **3.80 ms (141.9 GB/s)** |
| `BAAI/bge-m3` | 32.27 ms (0.51 GB/s) | **0.19 ms (85.3 GB/s)** | **0.03%** (±0.04%) | **0.47%** (±0.77%) | **3.37 ms (160.2 GB/s)** |

</details>

## Rust クイックスタート

```toml
[dependencies]
lexcount = "2.0" # ローカルチェックアウト: lexcount = { path = "../lexcount" }
# オプション feature: cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# 最小テキスト専用 / no-fs 構成: default-features = false, features = ["bundled-openai", "portable-spm"]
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

    // バッチ計測・コンテキスト上限チェック・決定論的ビンパッキング
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // 段落境界・オーバーラップ付きチャンク分割とインクリメンタルなストリーミング計測
    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    // 上書き可能な厳密オフラインコスト見積もり
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

モデル間・スレッド間で検証済みトークナイザーを共有するには `CounterPool` を、メモリ上の固定アーティファクトには `Counter::from_artifact_bytes` を、非公開・未登録トークナイザーには `Counter::from_tokenizer_bytes` を使用します。`exact_text: true` を設定すると、プロキシやスナップショットへのフォールバックをすべて拒否します。

## 多言語バインディング

すべてのネイティブ言語バインディングは共通のバージョニングされた C ABI（`lexcount_v2_*`、[bindings/include/lexcount.h](../../bindings/include/lexcount.h)）にリンクします。`cargo build --release --locked --features ffi,parallel --lib` で共有ライブラリを 1 度ビルドすれば利用できます。

### Python & Node.js / TypeScript

チェックアウトからホスト向けネイティブパッケージをビルドします（Rust、Python 3.11+、Node 20+、npm が必要、CMake/C++ 不要）：

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "こんにちは"])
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
  const counts = counter.textBatch(["hello world", "こんにちは"]);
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
// TypeScript 5.2+ / Node 24+ では Explicit Resource Management（`using counter = ...`）にも対応。
```

Python と Node は準備時にトークナイザーをダウンロードできます。両パッケージには次の型定義があります。 [Python `.pyi`](../../bindings/python/lexcount/__init__.pyi) · [TypeScript `.d.ts`](../../bindings/node/index.d.ts)

```python
from lexcount import cache
cache.install("Qwen/Qwen3-8B", "./tokenizers")
```

```js
import { installTokenizer } from "lexcount-native/cache";
await installTokenizer("Qwen/Qwen3-8B", "./tokenizers");
```

ローカルのトークナイザーには Python の `Counter.from_tokenizer_file` または Node の `Counter.fromTokenizerFile` を使います。

### C・C++17・Swift・Ruby・Go

| 言語 | エントリポイント | 例・特徴 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | 返された JSON 文字列は `lexcount_v2_free`、ライブラリが確保した `uint64_t` 配列は `lexcount_v2_free_u64_array` で解放します。すべての呼び出しが完了してから、カウンターごとに `lexcount_v2_close` を 1 回だけ呼びます。 |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | ヘッダーオンリー RAII ラッパー（`lexcount::Counter`、`StreamCounter`、`CounterPool`） |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | SwiftPM パッケージ（`Counter`、`StreamCounter`、`CounterPool`） |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | `Fiddle` gem ラッパー（`Lexcount::Counter.open`） |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | イディオマティックな cgo ラッパー（`lexcount.Open`、`Counter`、`StreamCounter`、`CounterPool`） |

```cpp
// C++17（ヘッダーオンリー: -Ibindings/include -Ibindings/cpp -llexcount）
#include "lexcount.hpp"
auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
auto tokens = c.text_tokens("hello world"); // 2
```

```swift
// Swift（SwiftPM パッケージ: bindings/swift）
import Lexcount
let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
```

```ruby
# Ruby（bindings/ruby、fiddle gem が必要）
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go（cgo モジュール: bindings/go）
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
python3 scripts/package_wasm.py         # dist/lexcount-wasm-2.0.0.tgz を生成
python3 scripts/package_wasm.py --slim  # dist/lexcount-wasm-slim-2.0.0.tgz（OpenAI テーブル非同梱）
```

WASM は内蔵トークナイザー、`Counter.fromArtifact`、`Counter.fromTokenizer`、`textWithSpecialJson`、`estimateSampledJson`、`checkContextSampledJson`、バッチ計測、チャンク分割、`tokenSpansJson`、`profileRequestJson`、`compareTextJson`、`compareRequestJson`、`StreamCounter`、コンテキスト／コスト判定、画像・音声のバイト列を扱う `imageBytesJson` と `audioBytesJson`、動画のメタデータを扱う `videoJson`、および全構造化リクエストアダプターを公開しています。詳細は [機能ガイド — WebAssembly](../application.md#webassembly) を参照してください。 配布パッケージの `wasm` と `wasm-slim` には PDF 解析機能が含まれません。

## CLI とオフライン・トークナイザーキャッシュ

```sh
cargo install --path . --locked --features cli,parallel

# 検証済みアーティファクトの取得・確認・整理・バンドル化（--cache、LEXCOUNT_CACHE、または OS 標準キャッシュディレクトリを使用）
lexcount cache install Qwen/Qwen3-8B                               # 非公開・認証必須リポジトリでは HF_TOKEN を利用
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune --dry-run
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# モデル確認、テキスト／コードベース計測、予算・チャンク分割、サンプリング推定、プロファイル、課金、比較
lexcount info gpt-4o                                               # コンテキスト上限・対応機能・料金情報
lexcount -q text gpt-4o "hello world"                              # シェルスクリプト向けに数値のみ（`2`）を出力
lexcount --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount text gpt-4o 'hello <|endoftext|> world' --special allow-all
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount truncate gpt-4o --file prompt.txt --budget 128 -q
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount count-dir gpt-4o ./huge_dataset --sampled --max-error 0.01
lexcount profile gpt-4o --table < request.json                     # 標準・OpenAI・Anthropic・Gemini JSON を自動判別
lexcount token-spans gpt-4o "hello world"                          # トークンごとの正確な UTF-8 バイト範囲
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch           # フラグ指定（または stdin JSON）による料金計算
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

Astra の例では、2 秒間の動画を 1 回読み取る場合を扱います。動画圧縮前のコンテキスト使用量は、映像が推定 1,616 トークン、音声が 20 トークンです。音声の課金対象は入力 40 単位です。[Astra の料金計算例](../application.md#gpt-63-astra-video-reads)を参照してください。

`lexcount cache prune --dry-run` で、破損した SHA-256 ファイル、参照先のない SHA-256 ファイル、古い一時ファイルを削除前に確認できます。`--dry-run` を外すと削除を実行します。その他のファイルと空でないディレクトリは残ります。

## AI エージェントおよび自動化ツール向け

- 全 API・不変条件・バインディング・CLI コマンドのコンパクトな機械可読インデックスは [llms.txt](../../llms.txt) を参照してください。
- コード変更、モデル追加、または C ABI／バインディング拡張の前には [AGENTS.md](../../AGENTS.md) を確認してください。

## テストと検証

```sh
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib   # 39,850 入力の Claude 網羅検証を含む
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
```

[検証レポート](../verification.md) · [アーキテクチャ](../architecture.md) · [変更履歴](../../CHANGELOG.md) · [コントリビュート](../../CONTRIBUTING.md) · [セキュリティ](../../SECURITY.md) · [ライセンス](../../LICENSE) · [権利表記](../../NOTICE)

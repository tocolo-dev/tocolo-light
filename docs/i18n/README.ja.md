# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · **日本語** · [Español](README.es.md) · [Français](README.fr.md) · [한국어](README.ko.md)

Lexcount は MIT ライセンスの純粋な Rust 製ライブラリであり、**オフラインかつモデル対応のトークン数計測、リクエスト予算管理、プロンプトのプロファイリング、コスト見積もり**を提供します。Rust、Python、Node.js、TypeScript、C、C++17、Swift、Ruby、Go、WebAssembly のすべてが同一のコンパイル済みコアエンジンを共有します。計測時に**ネットワーク通信は一切発生せず**、API キー、CMake、C++ ビルドツールチェーン、モデル重みも不要です。

カタログには **455 種類のモデル識別子**と **185 個の SHA-256 検証済みトークナイザーファイル**を収録しており、OpenAI、Anthropic、Google、Qwen/Alibaba、Mistral、DeepSeek、Kimi/Moonshot、GLM/Z.ai、MiniMax、Cohere、Amazon Bedrock/Ergo、xAI、Meta、NVIDIA、LiquidAI、IBM Granite、AllenAI、Baidu、Tencent、StepFun、Reflection、InclusionAI、および音声・埋め込みモデルに対応しています（**画像 155、音声 98、PDF 73、検証済みチャットテンプレート 120、料金設定 247 モデル（うち 42 モデルはロングコンテキスト段階料金対応）**）。すべての計測結果は `quality`（`exact`・`formula`・`estimate`）と `method` を明示します。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount Dual-Path Architecture" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **クイックナビゲーション**: [モデル一覧](../models.md) · [精度とカバレッジ](../coverage.md) · [機能ガイド](../application.md) · [アーキテクチャ](../architecture.md) · [AI エージェント向け (`llms.txt`)](../../llms.txt) · [開発者・エージェントガイド (`AGENTS.md`)](../../AGENTS.md)

## 主な機能

- **100% 純 Rust ネイティブ・トークナイザーエンジン**: CMake 不要のデフォルト構成で、内蔵 `o200k_base`/`cl100k_base`、純 Rust 版 Hugging Face `tokenizer.json`（全 160 個の固定リポジトリにおける ByteLevel BPE、Metaspace BPE、WordPiece、Unigram）、純 Rust SentencePiece、Tekken/tiktoken ランク付き BPE、再構成 Claude DFA、Gemini 4、Grok、Kimi、DashScope、Inkling H200K に対応。さらに `Counter::from_tokenizer_bytes` で独自の非公開トークナイザーも読み込めます。
- **デュアルパス処理（マルチ GB/s 厳密計測 + 汎用 32B ハローサンプリング & `pread` ファイル直読）**: 厳密モードは非対称コア構成にも適応してスケール（16 MB 入力 **0.8–6.9 GB/s**、Hugging Face `tokenizers` `encode_fast` 比で単一コア **2.5×–42×**・18 コア **30×–286×** 高速、1,024 件並列バッチで **4×–26×** 高速）。超大容量文書・巨大ファイル向けに、`estimate_sampled` と `estimate_file_sampled`（ファイル全体を読まずに安全な `pread`/`seek_read` で抽出）は 32 バイトハローと 95% 信頼区間（`lower_bound_95` / `upper_bound_95`）により、16 MB で **83–337 GB/s**・全 6 エンジン実測誤差 **0.01%–0.03%**（約 32 KB のみ走査）、512 MB ディスクファイル直読でも **142–311 GB/s**（メモリ約 1 MB）を達成します。`check_context_sampled` は上限付近のみ自動で厳密計測へ昇格します。
- **特殊トークン制御とプロンプトキャッシュ**: `text_with_special` により `default` / `ordinary_only` / `allow_all` を明示指定可能。Anthropic Messages アダプターは `cache_control` ブレークポイントを解析し `cached_input_tokens` を算出します。
- **構造化リクエスト・プロファイリング・モデル比較**: 統一型 `Request` / `RequestCount` による内訳出力（`text`、`framing`、`tools`、`response_format`、`images`、`audio`、`pdf`、`video`、`warnings`）、セクション別のトークン・コスト内訳を算出する `profile_request`、複数モデルを横並び比較する `compare`、および **OpenAI Chat Completions & Responses**・**Anthropic Messages**・**Google Gemini `generateContent`**・オープンウェイト多ターンテンプレートのアダプターを備えます。
- **予算管理・チャンク分割・トリミング・スパン取得・ストリーミング**: 高速並列 `text_batch`、O(1) 短絡 `fits()`、単一パス `truncate()`、正確な UTF-8 バイト範囲を返す `token_spans()`、オーバーラップ・境界指定対応 `chunk_with()`、ツール呼び出しペアを壊さない `trim_request()`、コスト上限対応 `BatchPlanner`、`ModelLimits::check()`、SSE 差分向け O(N) `StreamCounter`。
- **上書き可能なオフライン料金計算**: 1 兆分の 1 ドル単位の厳密整数演算による `PriceSheet`。内蔵スナップショット、独自レートの上書き、バッチ割引、ロングコンテキスト閾値ティアに対応。
- **マルチモーダル入力とコードベース計測**: 画像サイズ・ヘッダ解析（バイト列・ファイル）、ネイティブ PDF 計測（スキャン PDF 警告付き）、PCM/WAV/FLAC/OGG-Opus/MP3 ヘッダ解析（リサンプリング指定可）、動画フレーム見積もり、`.gitignore` 対応の並列ディレクトリ計測（`lexcount count-dir`、大容量ファイル向け `--sampled` 対応）。
- **スマートエイリアス解決**: 完全一致、大文字小文字無視、ゲートウェイ/プロバイダー接頭辞（`openai/gpt-4o`、`openrouter/openai/gpt-4o`、`alibaba/Qwen3-8B`）、日付付きスナップショット解決（フォールバック時は自動で `estimate` へ降格）。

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

    // 段落境界・オーバーラップ付きチャンク分割とストリーミング計測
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

## 多言語バインディング

すべてのネイティブ言語バインディングは共通のバージョン管理された C ABI（`lexcount_v2_*`、[bindings/include/lexcount.h](../../bindings/include/lexcount.h)）にリンクします。`cargo build --release --locked --features ffi,parallel --lib` で共有ライブラリをビルドできます。

### Python & Node.js / TypeScript

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "こんにちは"])
    spans = model.token_spans("hello world")
    profile = model.profile_request({
        "system": [{"type": "text", "text": "簡潔に答えてください。"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "こんにちは"}]}],
    })
    print(counts, spans, profile["total"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "こんにちは"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  console.log(counter.textBatch(["hello world", "こんにちは"]));
  console.log(counter.tokenSpans("hello world"));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "こんにちは"));
} finally {
  counter.close();
}
```

Python と Node には標準ライブラリ製のオフラインキャッシュ管理モジュール（`lexcount.cache` / `lexcount-native/cache`）および型定義（[Python `.pyi`](../../bindings/python/lexcount/__init__.pyi)、[TypeScript `.d.ts`](../../bindings/node/index.d.ts)）が同梱されています。

### C・C++17・Swift・Ruby・Go

| 言語 | エントリポイント | 特徴 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | `lexcount_v2_*` C ABI を直接利用（`lexcount_v2_free` で解放） |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | ヘッダーオンリー RAII ラッパー（`lexcount::Counter` / `StreamCounter` / `CounterPool`） |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | SwiftPM パッケージ（`Counter` / `StreamCounter` / `CounterPool`） |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | 外部依存ゼロの標準 `Fiddle` ラッパー（`Lexcount::Counter.open`） |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | イディオマティックな cgo モジュール（`lexcount.Open` / `Counter` / `CounterPool`） |

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # dist/lexcount-wasm-2.0.0.tgz を生成
python3 scripts/package_wasm.py --slim  # dist/lexcount-wasm-slim-2.0.0.tgz（OpenAI テーブル非同梱）
```

詳細は [機能ガイド — WebAssembly](../application.md#webassembly) を参照してください。

## CLI とオフラインキャッシュ

```sh
cargo install --path . --locked --features cli,parallel

# エアギャップ環境向けの取得・検証・整理・バンドル化
lexcount --cache ./tokenizers cache install Qwen/Qwen3-8B
lexcount --cache ./tokenizers cache verify
lexcount --cache ./tokenizers cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# テキスト・ディレクトリ・スパン・プロファイル・比較・トリミング
lexcount count-dir gpt-4o ./src --top 10 --table
lexcount profile gpt-4o --table < request.json
lexcount token-spans gpt-4o "hello world"
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
```

## パフォーマンス（18 コア Apple Silicon、`--release --features parallel`）

`cargo run --release --features parallel --example bench_suite` で再現できます：

| モデル / エンジン | 82 B レイテンシ | 1 MB スループット | 16.6 MB スループット |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B`（ネイティブ `tokenizer.json` BPE） | 0.20 µs | 2.78 GiB/s | **6.09 GB/s** |
| `Llama-3.3-70B`（ネイティブ `tokenizer.json` BPE） | 0.19 µs | 2.65 GiB/s | **5.87 GB/s** |
| `gpt-4o`（`o200k_base` 内蔵 BPE） | 0.21 µs | 3.02 GiB/s | **5.04 GB/s** |
| `text-embedding-3-small`（`cl100k_base` 内蔵 BPE） | 0.17 µs | 3.37 GiB/s | **4.99 GB/s** |
| `DeepSeek-V4.1-Flash`（ネイティブ 3 段 BPE） | 0.26 µs | 2.55 GiB/s | **4.56 GB/s** |
| `bge-large-en-v1.5`（ネイティブ WordPiece） | 0.55 µs | 2.34 GiB/s | **3.67 GB/s** |
| `claude-opus-5-5`（再構成 DFA） | 0.58 µs | 2.50 GiB/s | **3.52 GB/s** |
| `gemma-4-12B-it`（ネイティブ Metaspace BPE） | 0.42 µs | 1.81 GiB/s | **2.17 GB/s** |
| `Amazon-FMR/Ergo`（ネイティブ Metaspace BPE） | 0.47 µs | 1.45 GiB/s | **1.97 GB/s** |
| `gemini-2.5-pro`（純 Rust SentencePiece BPE） | 0.63 µs | 1.05 GiB/s | **1.38 GB/s** |
| `bge-m3`（ネイティブ Unigram Viterbi） | 1.10 µs | 550 MiB/s | **>650 MB/s** |

## AI エージェントおよび自動化ツール向け

- 全 API・不変条件・コマンドの機械可読インデックスは [llms.txt](../../llms.txt) を参照してください。
- コード変更やモデル・バインディング追加の前には [AGENTS.md](../../AGENTS.md) を確認してください。

[検証レポート](../verification.md) · [アーキテクチャ](../architecture.md) · [変更履歴](../../CHANGELOG.md) · [コントリビュート](../../CONTRIBUTING.md) · [セキュリティ](../../SECURITY.md) · [ライセンス](../../LICENSE) · [権利表記](../../NOTICE)

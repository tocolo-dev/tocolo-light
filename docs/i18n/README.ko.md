# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · **한국어**

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 463 IDs · 192 Pins](https://img.shields.io/badge/catalog-463%20IDs%20%C2%B7%20192%20pins-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount**는 로컬에서 토큰 수를 세고 컨텍스트 한도를 확인하며 비용을 추정합니다. 라이브러리와 CLI는 같은 Rust 코어를 사용합니다. 토큰을 계산할 때 네트워크 연결, API 키, 모델 가중치가 필요하지 않습니다. 일부 모델은 토크나이저 파일을 별도로 설치해야 합니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount 이중 경로 아키텍처" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **빠른 탐색**: [모델 카탈로그](../models.md) · [정확도 및 커버리지](../coverage.md) · [기능 가이드](../application.md) · [아키텍처](../architecture.md) · [AI 에이전트용 (`llms.txt`)](../../llms.txt) · [기여자 및 에이전트 가이드 (`AGENTS.md`)](../../AGENTS.md)

## 계산 방법 선택

일반 텍스트는 `text()`가 반환하는 `quality`와 `method`를 확인하세요. 카탈로그에는 같은 토크나이저를 쓰는 별칭과 호스팅 모델이 포함됩니다. `exact_text: true`를 지정하면 일반 텍스트의 추정값을 거부합니다. 요청 형식이나 미디어에는 여전히 추정값을 사용할 수 있습니다.

`exact`는 선택한 로컬 인코딩으로 정확하게 센 값입니다. `formula`는 이미지 패치 수처럼 공개된 규칙으로 계산한 값입니다. `estimate`는 재구성한 토크나이저나 대체 모델 등을 사용한 추정값입니다. 일반 텍스트의 토큰 수가 정확해도 실제 청구량과 다를 수 있습니다.

- **입력 전체를 계산할 때** 문자열은 `text()`, 구조화된 요청은 `count_request()`를 사용하세요. 예를 들어 내장 `gpt-4o` 인코딩에서 `hello world`는 대화 형식을 추가하기 전 두 토큰입니다. Lexcount는 토큰 수를 반환하며 지원되는 백엔드에서는 바이트 범위도 제공합니다. 어휘 ID가 필요하면 `tiktoken`이나 Hugging Face의 `tokenizers`를 사용하세요.
- **대용량 파일**은 `estimate_sampled()`나 `estimate_file_sampled()`로 입력 일부를 추출해 추정할 수 있습니다. 기본값 1%는 표본 추출의 목표치입니다. 짧은 구간에 토큰이 몰린 경우 등에는 실제 오차가 더 클 수 있습니다. 한도를 확인하려면 `check_context_sampled()`를 사용하고 `provisional`을 확인하세요. 통계적 오판을 감수할 수 있을 때만 `check_context_sampled_provisional()` 또는 `count-dir --provisional-budget`을 사용하세요.

번들 카탈로그(**2026년 12월 스냅샷**: `models.dev` + SHA-256 고정 업스트림 리비전)는 OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Voyage, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI 및 음성·임베딩 체크포인트를 포함해 **463개 모델 식별자**와 **192개 고정 토크나이저 아티팩트**를 포괄하며 **이미지 205개, 오디오 103개, PDF 89개, 검증된 채팅 템플릿 120개, 요금 프로필 248개(장문 컨텍스트 구간 요금 43개 포함)**를 제공합니다.

## 핵심 기능

- 기본 Rust 빌드에는 `o200k_base`와 `cl100k_base`가 포함되며 버전이 고정된 `tokenizer.json` 항목 160개를 CMake 없이 지원합니다. 자체 토크나이저는 `Counter::from_tokenizer_bytes`로 불러오고 등록된 특수 토큰은 `text_with_special`로 처리 방식을 선택하세요.
- **구조화 요청, 프롬프트 캐싱, 프로파일링 및 다중 모델 비교**: 표준 `Request` / `RequestCount`가 항목별 분석 `breakdown`(`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`)과 최상위 필드 `cached_input_tokens` 및 `warnings`를 제공하며, `profile_request`를 통한 섹션별 토큰·비용 분석(기여도 산출), 다중 모델 나란히 비교 `lexcount compare`, 그리고 **OpenAI Chat Completions & Responses**, **Anthropic Messages**(`cache_control` 프리픽스 중단점 추적 지원), **Google Gemini `generateContent`** 및 오픈웨이트 멀티턴 채팅 템플릿 어댑터를 제공합니다. *(참고: 값이 채워진 `reasoning_content` 필드는 메시지 카운트에 포함됩니다.)*
- 텍스트 한도에는 `fits()`와 `truncate()`, 구간이 겹치는 분할에는 `chunk_with()`, 대화 길이 조정에는 `trim_request()`, 배치 계획에는 `BatchPlanner`를 사용하세요. UTF-8 문자 하나가 여러 토큰에 걸칠 수 있습니다. `token_spans()`의 위치는 바이트 단위입니다.
- **사용자 지정·재정의 가능한 오프라인 비용 분석**: 1조 분의 1달러(10⁻¹² USD) 정수 정밀도의 `PriceSheet`로 내장 스냅샷, 사용자 정의/병합 요금표, 배치 할인 및 장문 컨텍스트 임계 구간을 지원합니다.
- 이미지는 크기를 지정하거나 `image_bytes()`를 사용합니다. PDF는 모델에 따라 페이지 수를 기준으로 계산하거나 추출한 텍스트에 페이지별 이미지 처리량을 더합니다. 추출한 텍스트가 비어 있으면 `scanned_warning`이 표시됩니다. Lexcount는 OCR을 수행하지 않습니다.
- 오디오는 PCM 프레임 수와 샘플링 주파수를 지정하거나 WAV, FLAC, Ogg Opus, MP3 데이터를 전달합니다. `--allow-resample`은 모델이 요구하는 주파수로 변환했을 때의 프레임 수를 추정합니다. 결과를 비교하기 전에 `unit`을 확인하세요. 인코더 위치 수와 코덱 프레임 수는 과금 대상 토큰 수와 다를 수 있습니다.
- [동영상](../application.md#choosing-a-video-rule)은 재생 시간(밀리초)과 모델에 필요한 프레임 설정을 지정합니다. Lexcount는 동영상 파일을 열지 않습니다. 전용 계산 규칙은 `capabilities.video`에서 확인하세요. 프레임별 추정이 가능하더라도 모델이 동영상 입력을 직접 지원한다는 뜻은 아닙니다.
- `lexcount count-dir`은 `.gitignore`를 반영해 파일을 병렬로 처리합니다. 큰 파일에는 `--sampled`를 사용하세요.
- **스마트 별칭 해석**: 정확한 ID, 대소문자 무시 일치, 게이트웨이/제공자 접두사(`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`), 날짜 스냅샷 폴백(스냅샷 폴백 시 자동으로 `estimate` 등급으로 하향)을 지원합니다.

## 벤치마크

Apple M5 Max(18코어), Rust `1.100`, 릴리스 프로필(`--features parallel,hf-tokenizers`) 환경에서 측정했으며, 모든 처리량은 일관된 **10진 GB/s (10⁹ B/s)** 중앙값으로 보고합니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-vs-hf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-vs-hf-light.svg">
    <img alt="Lexcount 순수 Rust 정확 카운팅 vs Hugging Face tokenizers 0.22" src="../assets/benchmarks-vs-hf-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-dual-path-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-dual-path-light.svg">
    <img alt="Lexcount의 전체 입력 처리량과 샘플링 처리량" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> 16 MB 입력은 산문과 코드를 반복한 것이며, 1 MiB Rust 소스는 반복 없이 측정했습니다. 입력 전체의 처리 시간에는 Claude 등의 로컬 추정도 포함됩니다. 표본 추출 처리량은 전체 입력 크기를 경과 시간으로 나눈 값입니다. 오차는 로컬에서 전체 입력을 계산한 결과를 기준으로 합니다. 명목 95% 구간은 표본 추출의 불확실성만 나타냅니다. Hugging Face와 비교할 때는 대응하는 토크나이저에서 `encode_fast(text, false).len()` 또는 `encode_batch_fast(..., false)`를 사용했습니다.
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>벤치마크 세부 결과와 표본 추출 오차</strong></summary>

### 전체 입력 처리량(십진 GB/s)

| 모델 / 엔진 | 82 B 지연 시간 | 16 MB ASCII (1코어) | 16 MB ASCII (18코어) | 16 MB 혼합 Unicode (18코어) |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (네이티브 `tokenizer.json` BPE) | 0.20 µs | 0.56 GB/s | **6.91 GB/s** | 4.21 GB/s |
| `Llama-3.3-70B` (네이티브 `tokenizer.json` BPE) | 0.19 µs | 0.52 GB/s | **6.68 GB/s** | 5.16 GB/s |
| `text-embedding-3-small` (`cl100k_base`, 내장 BPE) | 0.17 µs | 0.57 GB/s | **6.55 GB/s** | 4.25 GB/s |
| `gpt-4o` (`o200k_base`, 내장 BPE) | 0.21 µs | 0.47 GB/s | **5.99 GB/s** | 3.78 GB/s |
| `zai-org/GLM-5.3-Flash` (네이티브 `tokenizer.json` BPE) | 0.21 µs | 0.43 GB/s | **5.57 GB/s** | 4.35 GB/s |
| `mistral-large-2512` (네이티브 Tekken BPE) | 0.24 µs | 0.49 GB/s | **5.56 GB/s** | 3.43 GB/s |
| `DeepSeek-V4.1-Flash` (네이티브 3단계 BPE) | 0.25 µs | 0.39 GB/s | **5.21 GB/s** | 1.78 GB/s |
| `claude-opus-5-5` (재구성 DFA) | 0.62 µs | 0.47 GB/s | **4.96 GB/s** | 3.29 GB/s |
| `bge-large-en-v1.5` (네이티브 WordPiece) | 0.28 µs | 0.32 GB/s | **3.80 GB/s** | 1.15 GB/s |
| `gemma-4-12B-it` (네이티브 Metaspace BPE) | 0.22 µs | 0.20 GB/s | **2.58 GB/s** | 2.52 GB/s |
| `Amazon-FMR/Ergo` (네이티브 Metaspace BPE) | 0.38 µs | 0.18 GB/s | **2.38 GB/s** | 2.64 GB/s |
| `gemini-2.5-pro` (순수 Rust SentencePiece BPE) | 0.60 µs | 0.12 GB/s | **1.55 GB/s** | 1.72 GB/s |
| `bge-m3` (네이티브 Unigram Viterbi) | 0.43 µs | 0.06 GB/s | **0.82 GB/s** | 0.46 GB/s |

### 플래닝 및 스트리밍 연산

| 연산 | 중앙값 | 비고 |
| :--- | ---: | :--- |
| `text_batch` (1,024건, `rayon`) | 0.18–0.25 ms | 약 4.0–5.5M docs/sec |
| `fits()` O(1) 단락 평가 (265 KB) | <0.001 µs | 길이 상·하한으로 토크나이징 생략 |
| `truncate()` 단일 패스 프리픽스 힌트 (265 KB → 128 tok) | 4.88–5.38 µs | 전체 문서 디코딩 없음 |
| `chunk_with()` (271 KB → 512-tok 단락) | 1.01–3.27 ms | 단일 패스 O(N) `token_spans` 청커 |
| `trim_request()` (120턴, 12.9k → 4.3k tok) | 0.34–0.40 ms | 추정 시드 기반 정확 탐색, 도구 쌍 보존 |
| `StreamCounter` (200 SSE 델타) | 0.08–0.09 ms | 증분 경계 재파싱 |

계획 및 스트리밍 측정 결과 전체는 [영문 벤치마크 표](../../README.md#benchmarks)에서 확인하세요.

### 층화 표본 추출 및 디스크 읽기

| 모델 | 전체 입력 (16 MB) | `estimate_sampled` (16 MB RAM, 32 KB 스캔) | 실측 오차 (95% CI) | 실제 5.09 MB 저장소 코퍼스 오차 | 512 MB 이기종 디스크 (`pread`, 약 1 MB RAM) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 4.95 ms (3.30 GB/s) | **0.05 ms (305.5 GB/s)** | **0.01%** (±0.04%) | **0.21%** (±0.63%) | **1.73 ms (311.1 GB/s)** |
| `gpt-4o` | 4.17 ms (3.92 GB/s) | **0.11 ms (144.8 GB/s)** | **0.01%** (±0.05%) | **0.31%** (±0.70%) | **1.87 ms (289.2 GB/s)** |
| `Qwen/Qwen3.8-27B` | 3.87 ms (4.23 GB/s) | **0.20 ms (83.5 GB/s)** | **0.01%** (±0.05%) | **0.38%** (±0.81%) | **2.25 ms (240.1 GB/s)** |
| `google/gemma-4-12B-it` | 5.97 ms (2.74 GB/s) | **0.05 ms (336.9 GB/s)** | **0.02%** (±0.05%) | **0.38%** (±0.79%) | **3.58 ms (150.8 GB/s)** |
| `gemini-2.5-pro` | 9.47 ms (1.73 GB/s) | **0.12 ms (131.0 GB/s)** | **0.02%** (±0.05%) | **0.40%** (±0.79%) | **3.80 ms (141.9 GB/s)** |
| `BAAI/bge-m3` | 32.27 ms (0.51 GB/s) | **0.19 ms (85.3 GB/s)** | **0.03%** (±0.04%) | **0.47%** (±0.77%) | **3.37 ms (160.2 GB/s)** |

</details>

## Rust 빠른 시작

```toml
[dependencies]
lexcount = "2.0" # 로컬 체크아웃: lexcount = { path = "../lexcount" }
# 선택적 기능: cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# 최소 텍스트 전용 / no-fs 빌드: default-features = false, features = ["bundled-openai", "portable-spm"]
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

    // 배치 카운팅, 컨텍스트 한도 검사 및 결정론적 빈 패킹
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // 겹침·단락 경계 인식 청킹 및 증분 스트리밍 델타 카운팅
    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    // 사용자 지정 가능한 정확한 오프라인 비용 추정
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

모델과 스레드 간에 검증된 토크나이저를 공유하려면 `CounterPool`을, 메모리 내 고정 아티팩트에는 `Counter::from_artifact_bytes`를, 비공개/미등록 토크나이저에는 `Counter::from_tokenizer_bytes`를 사용하세요. `exact_text: true`를 설정하면 모든 프록시나 스냅샷 폴백을 거부합니다.

## 다국어 바인딩

모든 네이티브 언어 바인딩은 동일한 버전이 지정된(versioned) C ABI(`lexcount_v2_*`, [bindings/include/lexcount.h](../../bindings/include/lexcount.h)에 정의)에 링크됩니다. 공유 라이브러리는 `cargo build --release --locked --features ffi,parallel --lib`로 한 번만 빌드하면 됩니다.

### Python 및 Node.js / TypeScript

체크아웃에서 호스트용 네이티브 패키지를 빌드합니다(Rust, Python 3.11+, Node 20+, npm 필요; CMake/C++ 불필요):

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "안녕하세요"])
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
  const counts = counter.textBatch(["hello world", "안녕하세요"]);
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
// TypeScript 5.2+ / Node 24+에서 Explicit Resource Management(`using counter = ...`)를 지원합니다.
```

Python과 Node는 준비 단계에서 토크나이저 파일을 다운로드할 수 있습니다. 두 패키지는 다음 타입 정의를 제공합니다. [Python `.pyi`](../../bindings/python/lexcount/__init__.pyi) · [TypeScript `.d.ts`](../../bindings/node/index.d.ts)

```python
from lexcount import cache
cache.install("Qwen/Qwen3-8B", "./tokenizers")
```

```js
import { installTokenizer } from "lexcount-native/cache";
await installTokenizer("Qwen/Qwen3-8B", "./tokenizers");
```

로컬 토크나이저 파일은 Python의 `Counter.from_tokenizer_file` 또는 Node의 `Counter.fromTokenizerFile`로 불러오세요.

### C, C++17, Swift, Ruby 및 Go

| 언어 | 진입점 | 예시 및 설명 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | 반환된 JSON 문자열은 `lexcount_v2_free`로, 라이브러리가 할당한 `uint64_t` 배열은 `lexcount_v2_free_u64_array`로 해제합니다. 모든 호출이 끝난 뒤 카운터마다 `lexcount_v2_close`를 한 번만 호출하세요. |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | 헤더 전용 RAII 래퍼 (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | SwiftPM 패키지 (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | `Fiddle` gem 래퍼 (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | Go 관용 스타일의 cgo 모듈 (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

```cpp
// C++17 (헤더 전용: -Ibindings/include -Ibindings/cpp -llexcount)
#include "lexcount.hpp"
auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
auto tokens = c.text_tokens("hello world"); // 2
```

```swift
// Swift (SwiftPM 패키지: bindings/swift)
import Lexcount
let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
```

```ruby
# Ruby (bindings/ruby, fiddle gem 필요)
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go (cgo 모듈: bindings/go)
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
python3 scripts/package_wasm.py         # dist/lexcount-wasm-2.0.0.tgz 생성
python3 scripts/package_wasm.py --slim  # dist/lexcount-wasm-slim-2.0.0.tgz 생성 (내장 OpenAI 테이블 제외)
```

WASM은 내장 토크나이저, `Counter.fromArtifact`, `Counter.fromTokenizer`, `textWithSpecialJson`, `estimateSampledJson`, `checkContextSampledJson`, 배치 처리, 청킹, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, `StreamCounter`, 컨텍스트/비용 검사, 이미지와 오디오 바이트를 처리하는 `imageBytesJson`과 `audioBytesJson`, 동영상 메타데이터를 처리하는 `videoJson` 및 모든 구조화 요청 어댑터를 제공합니다. 자세한 내용은 [기능 가이드 — WebAssembly](../application.md#webassembly)를 참조하세요. 배포용 `wasm`과 `wasm-slim` 패키지에는 PDF 분석 기능이 포함되지 않습니다.

## CLI 및 오프라인 토크나이저 캐시

```sh
cargo install --path . --locked --features cli,parallel

# 검증된 아티팩트 다운로드, 검증, 정리 또는 번들링 (--cache, LEXCOUNT_CACHE 또는 OS 기본 캐시 디렉터리 사용)
lexcount cache install Qwen/Qwen3-8B                               # 제한된 저장소는 설정된 HF_TOKEN을 사용
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune --dry-run
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# 모델 조회, 텍스트/코드베이스 카운팅, 예산/청킹, 샘플링 추정, 프로파일링, 비용 계산 및 비교
lexcount info gpt-4o                                               # 모델 한도, 지원 기능 및 요금
lexcount -q text gpt-4o "hello world"                              # 셸 스크립트용 숫자만 출력 (`2`)
lexcount --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount text gpt-4o 'hello <|endoftext|> world' --special allow-all
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount truncate gpt-4o --file prompt.txt --budget 128 -q
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount count-dir gpt-4o ./huge_dataset --sampled --max-error 0.01
lexcount profile gpt-4o --table < request.json                     # 표준, OpenAI, Anthropic, Gemini JSON 자동 감지
lexcount token-spans gpt-4o "hello world"                          # 토큰별 정확한 UTF-8 바이트 스팬
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch           # 플래그 직접 요금 계산 (또는 stdin JSON)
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

Astra 예시는 2초 분량의 동영상을 한 번 읽을 때를 가정합니다. 동영상 압축 전 컨텍스트 사용량은 영상 1,616토큰, 오디오 20토큰으로 추정됩니다. 오디오에 적용되는 과금 단위는 입력 40개입니다. [Astra 요금 계산 예시](../application.md#gpt-63-astra-video-reads)를 참고하세요.

`lexcount cache prune --dry-run`으로 손상되었거나 더 이상 참조되지 않는 SHA-256 파일과 오래된 임시 파일을 미리 확인하세요. `--dry-run`을 빼면 정리를 실행합니다. 다른 파일과 비어 있지 않은 디렉터리는 유지됩니다.

## AI 에이전트 및 자동화 도구

- 모든 API, 불변 조건, 바인딩 및 CLI 명령의 간결한 기계 판독형 인덱스는 [llms.txt](../../llms.txt)를 참조하세요.
- 코드 수정, 모델 추가 또는 C ABI / 바인딩 확장 전에 [AGENTS.md](../../AGENTS.md)를 먼저 확인하세요.

## 테스트 및 검증

```sh
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib   # 39,850개 입력의 Claude 전수 검증 포함
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
```

[릴리스 검증](../verification.md) · [아키텍처](../architecture.md) · [변경 로그](../../CHANGELOG.md) · [기여 가이드](../../CONTRIBUTING.md) · [보안 정책](../../SECURITY.md) · [라이선스](../../LICENSE) · [고지 사항](../../NOTICE)

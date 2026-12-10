# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · **한국어**

Lexcount는 **오프라인 모델 인식 토큰 카운팅, 요청 예산 관리, 프롬프트 프로파일링 및 비용 추정**을 위한 MIT 라이선스 순수 Rust 라이브러리입니다. Rust, Python, Node.js, TypeScript, C, C++17, Swift, Ruby, Go, WebAssembly 모두 동일한 컴파일 코어를 공유합니다. 카운팅 과정에서는 **네트워크 호출이 전혀 발생하지 않으며** API 키, CMake, C++ 빌드 툴체인 또는 모델 가중치가 필요하지 않습니다.

카탈로그는 OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI 및 음성·임베딩 모델을 포함해 **455개 모델 식별자**와 **185개 SHA-256 고정 토크나이저 아티팩트**를 지원합니다(**이미지 155개, 오디오 98개, PDF 73개, 검증된 채팅 템플릿 120개, 요금 프로필 247개(장문 컨텍스트 구간 요금 42개 포함)**). 모든 결과는 `quality`(`exact`, `formula`, `estimate`)와 `method`를 명시적으로 보고합니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount Dual-Path Architecture" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **빠른 탐색**: [모델 카탈로그](../models.md) · [정확도 및 커버리지](../coverage.md) · [기능 가이드](../application.md) · [아키텍처](../architecture.md) · [AI 에이전트용 (`llms.txt`)](../../llms.txt) · [기여자 및 에이전트 가이드 (`AGENTS.md`)](../../AGENTS.md)

## 핵심 기능

- **100% 순수 Rust 네이티브 토크나이저 엔진**: CMake 없이 기본 빌드되며, 내장 `o200k_base`/`cl100k_base`, 순수 Rust Hugging Face `tokenizer.json`(고정된 160개 저장소 전체의 ByteLevel BPE, Metaspace BPE, WordPiece, Unigram), 순수 Rust SentencePiece, Tekken/tiktoken 랭크 BPE, 재구성된 Claude DFA, Gemini 4, Grok, Kimi, DashScope, Inkling H200K를 지원하며 `Counter::from_tokenizer_bytes`로 비공개 커스텀 토크나이저도 불러올 수 있습니다.
- **이중 경로 처리량 (멀티 GB/s 정확 카운팅 + 범용 32B 헤일로 샘플링 및 `pread` 파일 직접 샘플링)**: 정확 모드는 비대칭 멀티코어에서도 매끄럽게 확장되며(16 MB 입력 **0.8–6.9 GB/s**, Hugging Face `tokenizers` `encode_fast` 대비 단일 코어 **2.5×–42×**·18코어 **30×–286×**, 1,024건 병렬 배치 **4×–26×** 빠름), 초대용량 문서·파일용 `estimate_sampled`와 `estimate_file_sampled`(전체 파일을 메모리에 올리지 않는 안전한 `pread`/`seek_read`)는 32바이트 컨텍스트 헤일로와 95% 신뢰구간(`lower_bound_95` / `upper_bound_95`)으로 16 MB에서 **83–337 GB/s**·6개 전 엔진 **0.01%–0.03%** 실측 오차(약 32 KB 스캔), 512 MB 디스크 파일에서 **142–311 GB/s**(약 1 MB RAM)를 달성합니다. `check_context_sampled`는 경계 부근에서만 자동으로 정확 카운팅으로 전환합니다.
- **특수 토큰 제어 및 프롬프트 캐싱**: `text_with_special`로 `default` / `ordinary_only` / `allow_all` 모드를 명시적으로 제어할 수 있으며, Anthropic Messages 어댑터는 `cache_control` 중단점을 추적해 `cached_input_tokens`를 보고합니다.
- **구조화 요청, 프로파일링 및 다중 모델 비교**: 표준 `Request` / `RequestCount` 항목별 분석(`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`, `warnings`), 섹션별 토큰·비용 귀속 분석(`profile_request`), 다중 모델 비교(`compare`), **OpenAI Chat Completions & Responses**, **Anthropic Messages**, **Google Gemini `generateContent`** 및 오픈웨이트 멀티턴 채팅 템플릿 어댑터를 제공합니다.
- **예산 관리, 청킹, 트리밍, 토큰 스팬 및 스트리밍**: 고속 병렬 `text_batch`, O(1) 단락 평가 `fits()`, 단일 패스 `truncate()`, 정확한 UTF-8 바이트 범위를 반환하는 `token_spans()`, 겹침·의미 경계 지원 `chunk_with()`, 도구 호출 쌍을 보존하는 `trim_request()`, 비용 상한 지원 `BatchPlanner`, `ModelLimits::check()`, 실시간 SSE 델타용 O(N) `StreamCounter`.
- **재정의 가능한 오프라인 비용 분석**: 1조 분의 1달러 단위 정수 정밀도의 `PriceSheet`로 내장 스냅샷, 사용자 정의 요금표 병합, 배치 할인, 장문 컨텍스트 구간 요금을 지원합니다.
- **멀티모달 입력 및 코드베이스 카운팅**: 이미지 크기/헤더 분석(바이트 및 파일), 네이티브 PDF 카운팅(스캔 PDF 경고 포함), PCM/WAV/FLAC/OGG-Opus/MP3 오디오 헤더 분석(선택적 리샘플링), 비디오 프레임 추정 및 `.gitignore` 인식 병렬 디렉터리 카운팅(`lexcount count-dir`, 대용량 파일용 `--sampled` 지원).
- **스마트 별칭 해석**: 정확한 ID, 대소문자 무시, 게이트웨이/제공자 접두사(`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`), 날짜 스냅샷 폴백(자동으로 `estimate`로 강등)을 지원합니다.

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

    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

## 다국어 바인딩

모든 네이티브 바인딩은 동일한 버전 관리 C ABI(`lexcount_v2_*`, [bindings/include/lexcount.h](../../bindings/include/lexcount.h))에 연결됩니다. 공유 라이브러리는 `cargo build --release --locked --features ffi,parallel --lib`로 빌드합니다.

### Python 및 Node.js / TypeScript

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "안녕하세요"])
    spans = model.token_spans("hello world")
    profile = model.profile_request({
        "system": [{"type": "text", "text": "간결하게 답하세요."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "안녕"}]}],
    })
    print(counts, spans, profile["total"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "안녕하세요"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  console.log(counter.textBatch(["hello world", "안녕하세요"]));
  console.log(counter.tokenSpans("hello world"));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "안녕하세요"));
} finally {
  counter.close();
}
```

Python 및 Node 패키지에는 표준 라이브러리 기반 오프라인 캐시 도구(`lexcount.cache`, `lexcount-native/cache`)와 완전한 타입 정의([Python `.pyi`](../../bindings/python/lexcount/__init__.pyi), [TypeScript `.d.ts`](../../bindings/node/index.d.ts))가 포함되어 있습니다.

### C, C++17, Swift, Ruby 및 Go

| 언어 | 진입점 | 설명 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | `lexcount_v2_*` C ABI 직접 호출 (`lexcount_v2_free`로 해제) |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | 헤더 전용 RAII 래퍼 (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | SwiftPM 패키지 (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | 외부 의존성 없는 표준 `Fiddle` 래퍼 (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | 관용적 cgo 모듈 (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # dist/lexcount-wasm-2.0.0.tgz 생성
python3 scripts/package_wasm.py --slim  # dist/lexcount-wasm-slim-2.0.0.tgz 생성 (내장 OpenAI 테이블 제외)
```

자세한 내용은 [기능 가이드 — WebAssembly](../application.md#webassembly)를 참조하세요.

## CLI 및 오프라인 토크나이저 캐시

```sh
cargo install --path . --locked --features cli,parallel

lexcount --cache ./tokenizers cache install Qwen/Qwen3-8B
lexcount --cache ./tokenizers cache verify
lexcount --cache ./tokenizers cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

lexcount count-dir gpt-4o ./src --top 10 --table
lexcount profile gpt-4o --table < request.json
lexcount token-spans gpt-4o "hello world"
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
```

## 성능 (18코어 Apple Silicon, `--release --features parallel`)

`cargo run --release --features parallel --example bench_suite`로 재현할 수 있습니다:

| 모델 / 엔진 | 82 B 지연 시간 | 1 MB 처리량 | 16.6 MB 처리량 |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (네이티브 `tokenizer.json` BPE) | 0.20 µs | 2.78 GiB/s | **6.09 GB/s** |
| `Llama-3.3-70B` (네이티브 `tokenizer.json` BPE) | 0.19 µs | 2.65 GiB/s | **5.87 GB/s** |
| `gpt-4o` (`o200k_base` 내장 BPE) | 0.21 µs | 3.02 GiB/s | **5.04 GB/s** |
| `text-embedding-3-small` (`cl100k_base` 내장 BPE) | 0.17 µs | 3.37 GiB/s | **4.99 GB/s** |
| `DeepSeek-V4.1-Flash` (네이티브 3단계 BPE) | 0.26 µs | 2.55 GiB/s | **4.56 GB/s** |
| `bge-large-en-v1.5` (네이티브 WordPiece) | 0.55 µs | 2.34 GiB/s | **3.67 GB/s** |
| `claude-opus-5-5` (재구성 DFA) | 0.58 µs | 2.50 GiB/s | **3.52 GB/s** |
| `gemma-4-12B-it` (네이티브 Metaspace BPE) | 0.42 µs | 1.81 GiB/s | **2.17 GB/s** |
| `Amazon-FMR/Ergo` (네이티브 Metaspace BPE) | 0.47 µs | 1.45 GiB/s | **1.97 GB/s** |
| `gemini-2.5-pro` (순수 Rust SentencePiece BPE) | 0.63 µs | 1.05 GiB/s | **1.38 GB/s** |
| `bge-m3` (네이티브 Unigram Viterbi) | 1.10 µs | 550 MiB/s | **>650 MB/s** |

## AI 에이전트 및 자동화 도구

- 모든 API, 불변 조건, 바인딩 및 CLI 명령의 기계 판독형 인덱스는 [llms.txt](../../llms.txt)를 참조하세요.
- 코드 수정, 모델 추가 또는 C ABI/바인딩 확장 전에 [AGENTS.md](../../AGENTS.md)를 먼저 확인하세요.

[릴리스 검증](../verification.md) · [아키텍처](../architecture.md) · [변경 로그](../../CHANGELOG.md) · [기여 가이드](../../CONTRIBUTING.md) · [보안 정책](../../SECURITY.md) · [라이선스](../../LICENSE) · [고지 사항](../../NOTICE)

# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · **한국어**

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 455 Models · 185 Artifacts](https://img.shields.io/badge/catalog-455%20models%20%C2%B7%20185%20artifacts-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount**는 **455개의 오픈웨이트 및 폐쇄형 모델**을 대상으로 **오프라인 모델 인식 토큰 카운팅, 정확한 UTF-8 바이트 스팬 추출, 구조화 API 요청 예산 관리, 프롬프트 프로파일링, 멀티모달 용량 산정 및 비용 추정**을 제공하는 MIT 라이선스 순수 Rust 라이브러리입니다. Rust, Python, Node.js, TypeScript, C, C++17, Swift, Ruby, Go, WebAssembly가 모두 동일한 컴파일 코어를 공유하며, 카운팅 경로에서 **네트워크 호출이 전혀 발생하지 않고** API 키, CMake, C++ 툴체인 또는 모델 가중치가 필요하지 않습니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount 이중 경로 아키텍처" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **빠른 탐색**: [모델 카탈로그](../models.md) · [정확도 및 커버리지](../coverage.md) · [기능 가이드](../application.md) · [아키텍처](../architecture.md) · [AI 에이전트용 (`llms.txt`)](../../llms.txt) · [기여자 및 에이전트 가이드 (`AGENTS.md`)](../../AGENTS.md)

## 왜 Lexcount인가요? (기존 토크나이저와의 차이점)

대부분의 토크나이저 라이브러리(`tiktoken`, Hugging Face `tokenizers`, `gigatoken`)는 **모델 추론이나 학습을 위해 텍스트를 `Vec<u32>` 토큰 ID 시퀀스로 인코딩**하도록 설계되어 있습니다. 이 때문에 애플리케이션 개발자는 폐쇄형 모델(Claude, Gemini, Grok), 채팅/도구 프레이밍, 이미지/오디오/PDF 환산, 컨텍스트 한도 검사, 과금 계산을 위해 여러 도구를 따로 조합해야 했습니다.

Lexcount는 **사전(pre-flight) 카운팅, 예산 관리, 비용 분석 계층**에 특화되어 있으며, 단일 제로-네트워크 코어에서 **상호 보완적인 두 가지 카운팅 경로**를 제공합니다.

- **경로 1 — 정확·모델 인식 코어 (`0.8–6.9 GB/s`)**: 프롬프트, API 요청, 채팅 턴, RAG 청킹, 정확한 UTF-8 `token_spans`, 실시간 SSE 델타, 과금 대사(reconciliation)용입니다. `Vec<u32>` ID 할당을 생략하고 16개 순수 Rust 토크나이저 계열을 실행하며 명시적인 `quality`(`exact`, `formula` 또는 `estimate`)를 반환합니다.
- **경로 2 — `<1%` 층화 샘플링 코어 (RAM `83–337 GB/s` · 디스크 `142–311 GB/s`)**: 수 MB 문서, 코드베이스 및 디스크의 수 GB 대용량 파일(`pread` / `seek_read`, 약 1 MB RAM)용입니다. 지터(jitter) 이진 트리 샘플링과 32바이트 컨텍스트 헤일로(halo)를 사용해 보정된 95% 신뢰 구간을 반환합니다. 엄격한 한도 검사에서는 `check_context_sampled`가 수학적으로 증명된 경계에서만 단락하고 그 외에는 경로 1로 전환하며(추정 모델에는 `provisional: true` 표시), 통계적 위험을 허용하는 호출자는 `check_context_sampled_provisional` / `--provisional-budget`를 명시적으로 선택할 수 있습니다.

| 기능 | **Lexcount** | `tiktoken` | HF `tokenizers` | `gigatoken` |
| :--- | :---: | :---: | :---: | :---: |
| **주요 목적** | 카운팅, 스팬, 예산 관리 및 요금 계산 | OpenAI ID 인코딩 | 범용 ID 인코딩 | 고속 BPE 인코딩 |
| **폐쇄형 + 오픈 모델** (OpenAI, Claude, Gemini, Grok, Qwen, Llama, Mistral, Gemma, DeepSeek…) | **455개 모델 / 16개 엔진** | OpenAI BPE 전용 | 오픈 `tokenizer.json` 전용 | BPE 어휘 전용 |
| **구조화 요청, 도구 프레이밍, 프롬프트 캐싱 및 멀티모달** (이미지/오디오/PDF/비디오) | **내장** | 미지원 | 미지원 | 미지원 |
| **오프라인 요금제, 프롬프트 프로파일링, 청킹, 트리밍 및 스트리밍** | **내장** | 미지원 | 미지원 | 미지원 |
| **서브밀리초 `<1%` 샘플링 + `pread` 디스크 카운팅 (약 1 MB RAM)** | **내장 (전 엔진)** | 미지원 | 미지원 | 미지원 |
| **순수 Rust · 0 CMake · 10개 타깃 + 브라우저 WASM** | **지원** | Rust/Python | Rust/Python/Node | Rust/Python |
| **어휘 ID `encode()` / `decode()`** | 미지원 *(의도된 설계)* | 지원 | 지원 | 지원 |

번들 카탈로그(**2026년 12월 스냅샷**: `models.dev` + SHA-256 고정 업스트림 리비전)는 OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI 및 음성·임베딩 체크포인트를 포함해 **455개 모델 식별자**와 **185개 고정 토크나이저 아티팩트**를 포괄하며 **이미지 155개, 오디오 98개, PDF 73개, 검증된 채팅 템플릿 120개, 요금 프로필 247개(장문 컨텍스트 구간 요금 42개 포함)**를 제공합니다.

## 핵심 기능

- **100% 순수 Rust 네이티브 엔진 및 특수 토큰 제어**: CMake 없이 기본 빌드되며, 내장 `o200k_base`/`cl100k_base`, 순수 Rust Hugging Face `tokenizer.json`(고정된 160개 `tokenizer.json` 아티팩트 전체의 ByteLevel BPE, Metaspace BPE, WordPiece, Unigram 100% 검증 일치), 순수 Rust SentencePiece, Tekken/tiktoken 랭크 BPE, 재구성된 Claude DFA, Gemini 4, Grok, Kimi, DashScope, Inkling H200K를 지원합니다. 또한 `Counter::from_tokenizer_bytes`로 비공개 토크나이저를 로드하고 `SpecialTokens::{Default, OrdinaryOnly, AllowAll}`(`text_with_special`)로 특수 토큰 동작을 명시적으로 제어할 수 있습니다.
- **이중 경로 처리량 (정확 멀티 GB/s + 범용 32바이트 컨텍스트 헤일로(halo) 샘플링 및 `pread` 디스크 샘플링)**: 정확 카운팅은 대칭 및 비대칭 코어에서 모두 원활하게 확장됩니다(16 MB 입력 **0.8–6.9 GB/s**; 단일 스레드 Hugging Face `tokenizers` `encode_fast` 대비 단일 코어 **2.5×–42×**, 18코어 **30×–286×** 빠름; 1,024건 배치에서 멀티스레드 `encode_batch_fast` 대비 멀티코어 **4×–26×** 빠름). 초대용량 텍스트와 디스크의 수 GB 파일에서는 `estimate_sampled`와 `estimate_file_sampled`가 16 MB RAM에서 **83–337 GB/s**(**실측 오차 0.01%–0.03%**, 32 KB 스캔), 512 MB 이기종 디스크 파일에서 **142–311 GB/s**(약 1 MB RAM)를 기록합니다.
- **구조화 요청, 프롬프트 캐싱, 프로파일링 및 다중 모델 비교**: 표준 `Request` / `RequestCount`가 항목별 분석 `breakdown`(`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`)과 최상위 필드 `cached_input_tokens` 및 `warnings`를 제공하며, `profile_request`를 통한 섹션별 토큰·비용 분석(기여도 산출), 다중 모델 나란히 비교 `compare`, 그리고 **OpenAI Chat Completions & Responses**, **Anthropic Messages**(`cache_control` 프리픽스 중단점 추적 지원), **Google Gemini `generateContent`** 및 오픈웨이트 멀티턴 채팅 템플릿 어댑터를 제공합니다. *(참고: 값이 채워진 `reasoning_content` 필드는 메시지 카운트에 포함됩니다.)*
- **예산 관리, 청킹, 트리밍, 스팬 및 스트리밍**: 고속 병렬 `text_batch`, O(1) 단락 평가 `fits()`, 단일 패스 `truncate()`, 정확한 UTF-8 바이트 `token_spans()`, 겹침 및 의미 경계 지원 `chunk_with()`, 도구 호출 쌍을 보존하는 `trim_request()`, 비용 상한 지원 `BatchPlanner`, `ModelLimits::check()`, 실시간 SSE 델타용 증분 `StreamCounter`(플러시 경계가 있는 일반 텍스트 기준 분할상환 O(N)).
- **사용자 지정·재정의 가능한 오프라인 비용 분석**: 1조 분의 1달러(10⁻¹² USD) 정수 정밀도의 `PriceSheet`로 내장 스냅샷, 사용자 정의/병합 요금표, 배치 할인 및 장문 컨텍스트 임계 구간을 지원합니다.
- **멀티모달 입력 및 코드베이스 카운팅**: 이미지 크기/헤더 분석(바이트 및 파일), 네이티브 PDF 카운팅(스캔 PDF 경고 포함), PCM/WAV/FLAC/OGG-Opus/MP3 오디오 헤더 분석(선택적 샘플레이트 리샘플링 포함), 비디오 프레임 추정 및 `.gitignore` 인식 병렬 디렉터리 카운팅(`lexcount count-dir`, 대용량 파일용 `--sampled` 지원).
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
    <img alt="Lexcount 멀티 엔진 정확 카운팅 및 이중 경로 샘플링 처리량" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> **벤치마크 투명성**: Lexcount는 `Vec<u32>` ID 배열을 할당하지 않고 정확한 토큰 수(`u64`)를 계산합니다. Hugging Face `tokenizers` v0.22에는 카운트 전용 API가 없으므로 기준선으로 `encode_fast(text, false).len()` / `encode_batch_fast(..., false)`(오프셋 추적을 생략하는 최고 속도 모드)를 호출하며, 모든 모델에서 100% 정확한 토큰 수 일치(`lexcount == hf_tokenizers`)를 검증했습니다. 로컬에서 모든 수치를 재현하려면:
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>전체 벤치마크 표 (정확 1c / 18c, 플래닝 연산, 16 MB 및 512 MB 샘플링, 실제 5.09 MB 저장소 코퍼스)</strong></summary>

### 멀티 엔진 정확 처리량 (10진 GB/s)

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
| `text_batch` (1,024건, `rayon`) | 0.18–0.24 ms | 약 4.2–5.5M docs/sec |
| `fits()` O(1) 단락 평가 (265 KB) | <0.001 µs | 길이 상·하한으로 토크나이징 생략 |
| `truncate()` 단일 패스 프리픽스 힌트 (265 KB → 128 tok) | 4.88–5.25 µs | 전체 문서 디코딩 없음 |
| `chunk_with()` (271 KB → 512-tok 단락) | 1.01–1.06 ms | 단일 패스 O(N) `token_spans` 청커 |
| `trim_request()` (120턴, 12.9k → 4.3k tok) | 0.34–0.36 ms | 추정 시드 기반 정확 탐색, 도구 쌍 보존 |
| `StreamCounter` (200 SSE 델타) | 0.08–0.09 ms | 증분 경계 재파싱 |

### 경로 2 — 층화 샘플링 (32B 헤일로 + `pread` 디스크 액세스)

| 모델 | 정확 카운팅 (16 MB RAM) | `estimate_sampled` (16 MB RAM, 32 KB 스캔) | 실측 오차 (95% CI) | 실제 5.09 MB 저장소 코퍼스 오차 | 512 MB 이기종 디스크 (`pread`, 약 1 MB RAM) |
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

Python 및 Node 패키지는 표준 라이브러리 기반 오프라인 캐시 도구(`from lexcount import cache; cache.install("Qwen/Qwen3-8B", "./tokenizers")` 또는 `import { installTokenizer } from "lexcount-native/cache"`), 완전한 타입 정의([Python `.pyi`](../../bindings/python/lexcount/__init__.pyi), [TypeScript `.d.ts`](../../bindings/node/index.d.ts)), 그리고 `from_tokenizer_bytes` / `from_tokenizer_file`도 함께 제공합니다.

### C, C++17, Swift, Ruby 및 Go

| 언어 | 진입점 | 예시 및 설명 |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | 명시적 `lexcount_v2_free`를 사용하는 직접 `lexcount_v2_*` C ABI |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | 헤더 전용 RAII 래퍼 (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | SwiftPM 패키지 (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | 외부 의존성 없는 표준 라이브러리 `Fiddle` 래퍼 (`Lexcount::Counter.open`) |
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
# Ruby (외부 의존성 없는 표준 Fiddle: bindings/ruby)
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go (cgo 모듈: bindings/go)
c, err := lexcount.Open("gpt-4o", "", true)
defer c.Close()
tokens, err := c.TextTokens("hello world") // 2
```

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # dist/lexcount-wasm-2.0.0.tgz 생성
python3 scripts/package_wasm.py --slim  # dist/lexcount-wasm-slim-2.0.0.tgz 생성 (내장 OpenAI 테이블 제외)
```

WASM은 내장 토크나이저, `Counter.fromArtifact`, `Counter.fromTokenizer`, `textWithSpecialJson`, `estimateSampledJson`, `checkContextSampledJson`, 배치 처리, 청킹, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, `StreamCounter`, 컨텍스트/비용 검사, 이미지/오디오/비디오 헤더 카운팅 및 모든 구조화 요청 어댑터를 제공합니다. 자세한 내용은 [기능 가이드 — WebAssembly](../application.md#webassembly)를 참조하세요.

## CLI 및 오프라인 토크나이저 캐시

```sh
cargo install --path . --locked --features cli,parallel

# 검증된 아티팩트 다운로드, 검증, 정리 또는 번들링 (--cache, LEXCOUNT_CACHE 또는 OS 기본 캐시 디렉터리 사용)
lexcount cache install Qwen/Qwen3-8B                               # 제한된 저장소는 설정된 HF_TOKEN을 사용
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune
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
lexcount audio-file gpt-realtime-2.1 clip.flac input --allow-resample
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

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

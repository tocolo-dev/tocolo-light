# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

UTF-8 텍스트, 채팅 메시지 목록, 멀티모달 메타데이터를 위한 초고속·오프라인·의존성 제로 토큰 수 추정 라이브러리입니다. Rust 코어는 `#![no_std]` 및 `#![forbid(unsafe_code)]`로 작성되었으며, 계산 시 힙 할당이 전혀 없고 토크나이저 파일이나 네트워크 연결도 필요하지 않습니다.

전체 BPE 토크나이저와 단순 `글자 수 / 4` 사이의 최적점을 목표로 설계되었습니다. 정확한 토크나이저 대비 **19×–337× 빠르면서도** 26개 전체 모델 패밀리에서 **1.3%–2.6% WAPE**를 달성하며, 모델을 지정하지 않는 `Universal` 모드에서도 **7.56%** (19개 정확) / **8.89% WAPE** (전체 26개, `chars / 4`의 **34.20%** 대비 약 4배 높은 정확도)를 제공합니다.

### 한눈에 비교

| 방식 | 일상 텍스트 WAPE | 장문 WAPE | 장문 지연 시간 | 비공개 프론티어 모델 |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | 대략적 추정만 가능 |
| **`tocolo-light` (무인자 `Universal`)** | **8.89%** (19 정확: 7.56%) | **16.76%** | **0.86–4.2 µs** | 10개 프론티어 중앙값 (`192 KiB` gz 엣지 WASM) |
| **`tocolo-light` (모델 지정, 예: `"claude"`)** | **2.59%** | **1.90%** | **2.36 µs** | **전체 26개 패밀리 (비공개 7개 프록시 포함)** |
| 정확한 BPE (예: `tiktoken` / `tocolo`) | 0.0% (공개 어휘) | 0.0% (공개 어휘) | ~770 µs | 공개 어휘만 지원 |

## 핵심 기능

- **`chars / 4`의 드롭인 대체**: 인자 없이 `tokens(text)`를 호출하면 주요 10개 프론티어 모델의 중앙값 프로파일 `Universal`을 바로 사용합니다.
- **26개 모델 패밀리 + 단축명 라우팅**: 전체 모델 ID, 1단어 단축명(`"gpt"`, `"claude"`, `"gemini"`, `"qwen"`, `"llama"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"` 등), 미등록 스냅샷을 안전하게 `universal`로 폴백하는 `for_model` / `--loose`를 지원합니다.
- **작은 배포 크기와 초경량 엣지 WASM**: 압축 Rust 크레이트 **`3.5 MiB`**, 전체 26개 패밀리 + `Universal` 브라우저 WASM **`7.08 MiB`**(V8 8 MiB 동기 컴파일 상한 미만). 엣지 전용 **`tocolo-light/universal`** 은 **`310.5 KiB` (gzip-9 `190.8 KiB`)** 로 Cloudflare Workers 무료 티어(1 MiB)에 80% 이상 여유를 두고 들어갑니다.
- **에이전트·RAG 프리미티브**:
  - `Stream`(40 B) + `ByteStream` + O(1) **`Stream::resume`**(53 KiB 프리픽스 **1.7 ns** 재개; Python `abi3`에서 `tokens` **234 ns**, 1,000건 배치 **0.13 ms**).
  - `Fragment`(64 B 결합 모노이드): O(1) `join`(**25.0 ns**), `averaged_tokens`(**26.8 ns**), `splice`(**64.1 ns**).
  - 경계 인식(`char`/`word`/`line`/`paragraph`) + 오버랩 RAG `chunks` 및 11개 프로파일 단일 패스 `tokens_range`.
- **채팅·도구 스키마·컨텍스트 창 관리 및 멀티모달 메타데이터**: 힙 할당 없는 `chat_tokens`, `tools_tokens`, O(N) 슬라이딩 윈도우 `fit_messages`, 5–10 ns 이미지·오디오·비디오 메타데이터 계산(`MediaEstimator` / `media::Profile`).

## 빠른 시작

### Rust

```rust
use tocolo_light::{Estimator, Message, media, tokens};

let quick = tokens("안녕하세요, 세계! Hello world");
let est = Estimator::new("claude")?;
let n = est.tokens("한국어와 코드가 섞인 프롬프트 토큰 수를 추정합니다.");
let chat = est.chat_tokens([
    Message::new("system", "간결하게 답하세요."),
    Message::new("user", "BPE 토크나이징이란 무엇인가요?"),
]);
let img = media::Profile::new("gpt-6-astra")?
    .count(media::Part::Image { width: 2048, height: 2048, detail: media::Detail::High })?;
```

### Python

```python
import tocolo_light as tl

print(tl.tokens("안녕하세요, 세계!"))                     # 인자 없는 Universal
est = tl.Estimator("gpt-4o")                              # 모델 ID 또는 단축명
print(est.truncate("긴 한국어 문서...", 512))              # O(budget) 자르기
print(est.chat_tokens([{"role": "user", "content": "안녕"}]))
print(tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high").total)
```

### JavaScript / TypeScript (Node 및 브라우저 동기 실행)

```js
import { Estimator, MediaEstimator, tokens } from "tocolo-light";

console.log(tokens("안녕하세요, 세계!"));
const est = new Estimator("claude");
console.log(est.chatTokens([{ role: "user", content: "요약해 주세요" }]));
```

### CLI

```sh
tocolo-light '안녕하세요, 세계!'
tocolo-light --dir src --top 10 -m claude
tocolo-light --chunks 256 --overlap 32 --split word --file README.md
tocolo-light --compare --file prompt.md
tocolo-light --chat -m claude --json --file request.json
```

## 블라인드 홀드아웃 벤치마크 (`policy19`)

Apple Silicon 환경에서 참조 `tocolo v2.1.0`과 비교(26개 전체 패밀리가 일상·장문 모두 WAPE 5% 미만):

| 벤치마크 | 19개 정확 패밀리 WAPE | 7개 프록시 WAPE | 첫 패스 | 웜 | 정확 대비 가속 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday` (13,169건, `Selective`) | **2.59%** | **2.52%** | 284 ns | 258 ns | **19.4× – 21.1×** |
| `policy19/everyday` (무인자 `Universal`) | **7.56%** (전체 26: **8.89%**) | **12.27%** | ~220 ns | ~221 ns | **~25×** |
| `policy19/longform` (309문서, `Selective`) | **1.90%** | **1.96%** | 2.69 µs | 2.36 µs | **286× – 337×** |
| Agent 블라인드 `fresh` / `shapes` / `confirm` | **1.38%** / **1.33%** / **1.33%** | — | ~5–8.0 µs | ~5–8.0 µs | **45×+** |

> 참고: 모든 값은 오프라인 추정치입니다. 엄격한 컨텍스트 상한이나 과금 계산에는 대상 모델의 정확한 토크나이저를 사용하세요.

자세한 문서는 [README.md](README.md), [docs/bindings.md](docs/bindings.md)(10개 언어 바인딩), [docs/models.md](docs/models.md)를 참고하세요.

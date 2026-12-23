# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

UTF-8 텍스트, 채팅 메시지 목록, 멀티모달 메타데이터를 위한 초고속·오프라인·의존성 제로 토큰 수 추정 라이브러리입니다. Rust 코어는 `#![no_std]` 및 `#![forbid(unsafe_code)]`로 작성되었으며, 계산 시 힙 할당이 전혀 없고 토크나이저 파일이나 네트워크 연결도 필요하지 않습니다.

`policy19` 로컬 평가에서 모델에 맞는 패밀리를 선택했을 때 가중 절대 백분율 오차(WAPE)는 일상 텍스트에서 **2.58%**, 장문에서 **1.92%**였습니다. 정확한 참조값이 있는 패밀리 19개와 근삿값을 쓰는 패밀리 7개를 합산한 결과입니다. 일상 텍스트에서 모델을 지정하지 않은 `Universal`의 오차는 **8.89%**, 글자 수를 4로 나눈 방식의 오차는 **34.20%**였습니다.

### 한눈에 비교

| 방식 | 일상 텍스트 WAPE | 장문 WAPE | 장문 지연 시간 | 비공개 프론티어 모델 |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | 대략적 추정만 가능 |
| **`tocolo-light` (무인자 `Universal`)** | **8.89%** (19 정확: 7.56%) | **16.76%** | **3.62 µs** | 10개 프론티어 중앙값 (`195.2 KiB` gz 엣지 WASM) |
| **`tocolo-light` (모델 지정, 예: `"claude"`)** | **2.58%** | **1.92%** | **3.64 µs** | **전체 26개 패밀리 (비공개 7개 프록시 포함)** |
| 정확한 BPE (예: `tiktoken` / `tocolo`) | 0.0% (공개 어휘) | 0.0% (공개 어휘) | ~695 µs | 공개 어휘만 지원 |

## 핵심 기능

- **`chars / 4`의 드롭인 대체**: 인자 없이 `tokens(text)`를 호출하면 주요 10개 프론티어 모델의 중앙값 프로파일 `Universal`을 바로 사용합니다.
- **26개 모델 패밀리 + 단축명 라우팅**: 전체 모델 ID, 1단어 단축명(`"gpt"`, `"claude"`, `"gemini"`, `"qwen"`, `"llama"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"` 등), 미등록 스냅샷을 안전하게 `universal`로 폴백하는 `for_model` / `--loose`를 지원합니다.
- 압축한 Rust 크레이트는 **3.5 MiB**입니다. WebAssembly 크기는 전체 버전이 **7.10 MiB**, `tocolo-light/universal`이 **317.0 KiB**(gzip 레벨 9 적용 시 **195.2 KiB**)입니다. 실행 환경에서 WebAssembly 동기 컴파일을 허용해야 합니다.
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

## 평가 결과 (`policy19`)

고정된 참조 데이터는 정확한 토크나이저 19개와 근사 모델 7개를 사용합니다. 장문에서는 근사 모델 7개 중 6개의 WAPE가 5% 미만이었습니다. 실행 시간은 M5 Max에서 측정했습니다.

| 벤치마크 | 19개 정확 패밀리 WAPE | 7개 프록시 WAPE | 첫 패스 | 웜 | 정확 대비 가속 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday` (13,169건, `Selective`) | **2.59%** | **2.53%** | 329 ns | 270 ns | **17.0× – 18.6×** |
| `policy19/everyday` (무인자 `Universal`) | **7.56%** (전체 26: **8.89%**) | **12.27%** | 223 ns | 191 ns | **~25×** |
| `policy19/longform` (309문서, `Selective`) | **1.90%** | **1.96%** | 4.17 µs | 3.64 µs | **170.7× – 190.6×** |
| 에이전트 `fresh` / `shapes` / `confirm` | **1.38%** / **1.33%** / **1.33%** | — | — | — | — |

> 모든 결과는 추정치입니다. 엄격한 한도를 지키려면 요청 전체를 제공업체의 카운터 또는 해당 모델의 정확한 토크나이저와 템플릿으로 검증하세요. 한도 80개를 시험한 결과 한도 전후 5% 구간을 다시 계산해도 초과 사례 53건을 놓쳤습니다. 과금은 제공업체가 기록한 사용량으로 확인하세요.

자세한 문서는 [README.md](README.md), [docs/bindings.md](docs/bindings.md)(10개 언어 바인딩), [docs/models.md](docs/models.md)를 참고하세요.

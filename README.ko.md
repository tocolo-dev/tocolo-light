# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

UTF-8 텍스트, 채팅 메시지 목록, 멀티모달 메타데이터를 위한 초고속·오프라인·의존성 제로 토큰 수 추정 라이브러리입니다. Rust 코어는 `#![no_std]` 및 `#![forbid(unsafe_code)]`로 작성되었으며, 계산 시 힙 할당이 전혀 없고 토크나이저 파일이나 네트워크 연결도 필요하지 않습니다.

전체 BPE 토크나이저와 단순 `글자 수 / 4` 사이의 최적점을 목표로 설계되었습니다. 정확한 토크나이저 대비 **19×–337× 빠르면서도** 26개 전체 모델 패밀리에서 **1.2%–2.8% WAPE**를 달성하며, 모델을 지정하지 않는 `Universal` 모드에서도 **8.87% WAPE**(`chars / 4`의 **34.20%** 대비 약 4배 높은 정확도, 특히 한국어·중국어·일본어·코드 혼합 텍스트에서 큰 차이를 보입니다)를 제공합니다.

## 핵심 기능

- **`chars / 4`의 드롭인 대체**: 인자 없이 `tokens(text)`를 호출하면 주요 10개 프론티어 모델의 중앙값 프로파일 `Universal`을 바로 사용합니다.
- **26개 모델 패밀리 + 단축명 라우팅**: 전체 모델 ID, 1단어 단축명(`"gpt"`, `"claude"`, `"gemini"`, `"qwen"`, `"llama"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"` 등), 미등록 스냅샷을 안전하게 `universal`로 폴백하는 `for_model` / `--loose`를 지원합니다.
- **작은 배포 크기와 동기식 브라우저 WASM**: 압축 Rust 크레이트 **`3.8 MiB`**, 전체 26개 패밀리 + `Universal`을 담은 브라우저 WASM **`7.21 MiB`**(V8 메인 스레드 8 MiB 동기 컴파일 상한 미만으로 Node와 브라우저 모두 비동기 초기화 불필요).
- **에이전트 워크로드를 위한 O(1) 프리미티브**:
  - `Stream`(40 B) 및 O(1) **`Stream::resume`**(53 KiB 프리픽스 **1.7 ns** 재개; Python `abi3`에서 **70.5 ns/push**, `ctypes` 대비 **12.4×** 빠름).
  - `Fragment`(64 B 결합 모노이드): O(1) `join`(**25.0 ns**), 패리티 안정화 `averaged_tokens`(**26.8 ns**), 53 KiB 프롬프트 `splice`(**64.1 ns**).
  - 단일 패스 O(budget) `truncate` / `chunks` 및 O(1) `fits` 검사.
- **채팅 메시지 및 멀티모달 메타데이터 추정**: 힙 할당 없는 `chat_tokens`와 해상도·재생 시간·샘플레이트만으로 5–10 ns 내에 계산하는 이미지·오디오·비디오 토큰 계산(`MediaEstimator` / `media::Profile`).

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
tocolo-light --model claude --json '안녕하세요'
tocolo-light --model gpt-4o --fits 4096 --file prompt.txt
tocolo-light --model gpt-4o --truncate 512 --file doc.md
```

## 블라인드 홀드아웃 벤치마크 (`policy19`)

Apple Silicon 환경에서 참조 `tocolo v2.1.0`과 비교(26개 전체 패밀리가 일상·장문 모두 WAPE 5% 미만):

| 벤치마크 | 19개 정확 패밀리 WAPE | 7개 프록시 WAPE | 첫 패스 | 웜 | 정확 대비 가속 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday` (13,169건, `Selective`) | **2.76%** | **2.71%** | 284 ns | 258 ns | **19.4× – 21.1×** |
| `policy19/everyday` (무인자 `Universal`) | **8.87%** (`chars/4`: 34.2%) | **9.66%** | 283 ns | 255 ns | **~20×** |
| `policy19/longform` (309문서, `Selective`) | **2.18%** | **1.66%** | 2.69 µs | 2.36 µs | **286× – 337×** |
| Agent `coding/rec` / `search/rec` | **1.31%** / **1.22%** | — | 3.58 / 10.7 µs | 3.03 / 9.50 µs | **65× – 203×** |

> 참고: 모든 값은 오프라인 추정치입니다. 엄격한 컨텍스트 상한이나 과금 계산에는 대상 모델의 정확한 토크나이저를 사용하세요.

자세한 문서는 [README.md](README.md), [docs/bindings.md](docs/bindings.md)(10개 언어 바인딩), [docs/models.md](docs/models.md)를 참고하세요.

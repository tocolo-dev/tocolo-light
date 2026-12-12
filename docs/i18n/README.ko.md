# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · **한국어**

Tocolo(토콜로, toko-lo)는 로컬에서 토큰 수를 계산하거나 추정하는 라이브러리입니다. 이름은 *Token Counting Locally*에서 따왔습니다. LLM에 요청을 보내기 전에 컨텍스트 한도를 넘는지 확인하고 비용을 예상할 수 있습니다. 임베딩 모델의 입력 한도에 맞춰 문서를 나눌 수도 있습니다. Rust 라이브러리, CLI, 언어별 바인딩은 같은 엔진을 사용합니다. 토큰을 계산할 때는 네트워크 연결이나 API 키, 모델 가중치가 필요하지 않습니다.

[카탈로그](../models.md)에는 별칭을 포함해 **756개 모델 ID**가 있습니다. 일반 텍스트의 경우 42개 ID는 내장 인코딩만으로 토큰 수를 정확히 계산할 수 있습니다. 462개 ID는 해당 토크나이저를 설치하면 정확한 값을 얻을 수 있습니다. 나머지 252개는 추정값을 반환합니다. [지원 범위와 측정 방법](../coverage.md)

## 저장소 루트에서 실행 · 출력값은 `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

프로젝트 디렉터리와 `tocolo` 디렉터리를 같은 상위 폴더에 두고 `Cargo.toml`에 다음 의존성을 추가하세요. 한 번 만든 카운터는 다음 호출에서도 재사용하세요. `token_spans`가 반환하는 바이트 범위는 UTF-8 문자 중간에서 시작하거나 끝날 수 있습니다.

```toml
[dependencies]
tocolo = { path = "../tocolo" }
```

```rust
use tocolo::{Counter, Options};

fn main() -> Result<(), tocolo::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[휠을 빌드하고 설치](../examples.md#python--nodejs--typescript)한 뒤 여러 텍스트의 토큰 수를 한 번에 계산하고 구조화된 요청의 항목별 토큰 수를 확인해 보세요.

```python
from tocolo import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**모델마다 카운터를 하나씩 만들어 여러 요청에서 재사용하세요.** [토크나이저를 설치했다면](../application.md#install-a-tokenizer) 카운터를 열 때 캐시 디렉터리를 지정하세요. 애플리케이션을 종료할 때 카운터를 닫으세요. [카운터 풀](../application.md#counter-lifetime)을 사용하면 여러 모델이 토크나이저 데이터를 공유할 수 있습니다.

문서를 편집할 때마다 수정한 전체 텍스트를 [`counter.recount(text)`](../application.md#edited-documents)에 전달하세요. 텍스트를 안전하게 나눌 수 있으면 바뀌지 않은 부분의 계산 결과를 재사용합니다. 카운터에 이전 텍스트가 남을 수 있으므로 문서나 테넌트마다 별도의 카운터를 사용하세요. [언어별 지원 버전과 메서드](../bindings.md)

[Lexcount에서 이전하기](../migration.md)

## 결과 해석

- `exact` — 선택한 로컬 토크나이저로 계산한 토큰 수와 일치합니다.
- `formula` — 모델별 공식으로 계산한 값입니다. 토큰 수, 인코더 위치 수, 코덱 프레임 수 등 결과의 단위는 `unit`에서 확인하세요.
- `estimate` — 토크나이저를 재현하거나 다른 토크나이저, 샘플링, 대체 규칙 등을 사용해 추정한 값입니다.

`text()` 결과의 `quality`와 `method`를 확인하세요. `text_batch()`는 정수 목록만 반환합니다. 일반 텍스트의 토큰 수를 정확히 계산할 수 없을 때 오류가 나도록 하려면 Rust에서는 `exact_text: true`, Python에서는 `exact_text=True`를 지정하세요. 채팅 형식, 도구, 미디어에 따라 제공업체가 보고하는 총 토큰 수는 달라질 수 있습니다. 카탈로그에 없는 모델도 [토크나이저를 직접 불러와](../application.md#bring-your-own-tokenizer) 사용할 수 있습니다.

## 더 알아보기

- [Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly 및 CLI 예제](../examples.md)
- [요청, 일괄 처리, 문서 분할 및 비용 계산](../application.md) · [검색 결과 재정렬](../application.md#reranking)
- [임베딩 모델의 입력 한도, 이미지, PDF, 오디오 및 동영상](../multimodal.md)
- [한국어 모델 토크나이저 검증 결과](../studies/korean-tokenizers.md) · [한국어 사용 가이드](korean.md)
- [Python에서 tiktoken 및 Hugging Face와 성능 비교](../benchmarks.md) · [검증 방법](../verification.md) · [기여 안내](../../CONTRIBUTING.md) · [MIT 라이선스](../../LICENSE)

# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · **한국어**

Tocolo(토콜로, toko-lo)는 *Token Counting Locally*에서 따온 이름입니다. 로컬에서 토큰 수를 계산하므로 요청을 보내기 전에 컨텍스트 한도에 맞는지 확인하고, 임베딩용 문서를 나누거나 비용을 추정할 수 있습니다. Rust 라이브러리, CLI, 언어별 바인딩은 같은 엔진을 사용합니다. API 키나 모델 가중치는 필요하지 않습니다.

[카탈로그](../models.md)에는 별칭을 포함해 **504개 모델 ID**가 있습니다. 일반 텍스트의 토큰 수는 39개 ID에서 내장 인코딩만으로 정확히 계산할 수 있습니다. 해당 토크나이저를 설치하면 238개 ID에서도 정확한 값을 얻을 수 있습니다. 나머지 227개는 추정값을 반환합니다. [지원 범위와 측정 방법](../coverage.md)

## 저장소 루트에서 실행 · 출력값은 `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

프로젝트 디렉터리와 `tocolo` 디렉터리를 같은 상위 폴더에 두고 다음 의존성을 추가하세요. 한 번 만든 카운터는 다음 호출에서도 재사용하세요. `token_spans`가 반환하는 바이트 범위는 UTF-8 문자 중간에서 시작하거나 끝날 수 있습니다.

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

[휠을 빌드하고 설치](../examples.md#python--nodejs--typescript)한 뒤 일반 텍스트와 구조화된 프롬프트의 토큰 수를 비교해 보세요.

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

**애플리케이션에서 모델별로 카운터를 하나씩 생성하세요.** 여러 요청에 같은 카운터를 재사용하고 애플리케이션을 종료할 때 닫으세요. [카운터 풀](../application.md#counter-lifetime)을 사용하면 여러 모델이 토크나이저 데이터를 공유할 수 있습니다.

긴 프롬프트를 편집할 때마다 수정한 전체 텍스트를 [`counter.recount(text)`](../application.md#edited-documents)에 전달하세요. 토크나이저가 안전하게 나눌 수 있는 구간 중 바뀌지 않은 부분은 이전 계산 결과를 재사용합니다. [언어별 지원 버전과 메서드](../bindings.md)

[Lexcount에서 이전하기](../migration.md)

## 결과 해석

- `exact` — 선택한 로컬 토크나이저로 같은 텍스트를 처리했을 때와 토큰 수가 일치합니다.
- `formula` — 이미지 크기 등의 입력값을 모델별 공식에 따라 토큰 수로 환산합니다.
- `estimate` — 재구현한 토크나이저나 대체 모델, 샘플링, 대체 규칙 등을 사용해 추정한 값입니다.

결과의 `quality`와 `method`를 확인하세요. `exact_text: true`로 설정하면 일반 텍스트의 토큰 수를 정확히 계산할 수 없을 때 오류를 반환합니다. 채팅 형식, 도구, 미디어에 따라 제공업체가 보고하는 총 토큰 수는 달라질 수 있습니다. 카탈로그에 없는 모델도 [토크나이저를 직접 불러와](../application.md#bring-your-own-tokenizer) 사용할 수 있습니다.

## 더 알아보기

- [Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly 및 CLI 예제](../examples.md)
- [요청, 일괄 처리, 문서 분할 및 비용 계산](../application.md)
- [임베딩 한도, 이미지, PDF, 오디오 및 동영상](../multimodal.md)
- [한국어 모델 토크나이저 검증 결과](../studies/korean-tokenizers.md)
- [벤치마크 기록](../benchmarks.md) · [검증 방법](../verification.md) · [기여 안내](../../CONTRIBUTING.md) · [MIT 라이선스](../../LICENSE)

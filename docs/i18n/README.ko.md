# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · [Français](README.fr.md) · **한국어**

Lexcount는 토큰을 로컬에서 계산합니다. 요청을 보내기 전에 컨텍스트 한도를 확인하고, 임베딩용 문서를 분할하고, 비용을 추정할 수 있습니다. Rust 라이브러리, CLI, 언어별 바인딩이 같은 엔진을 사용하며 토큰 계산에 API 키나 모델 가중치가 필요하지 않습니다.

[카탈로그](../../docs/models.md)에는 별칭을 포함해 **504개 모델 ID**가 있습니다. 일반 텍스트의 경우 39개는 내장 인코딩으로, 238개는 해당 토크나이저를 설치하면 정확하게 계산합니다. 나머지 227개는 추정값을 반환합니다. [지원 범위와 측정 방법](../../docs/coverage.md)

## 저장소 루트에서 실행 · 출력값은 `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

프로젝트 폴더 옆에 lexcount 저장소가 있다면 다음 의존성을 추가하세요. 카운터는 여러 번 호출할 때 재사용하세요. 바이트 범위의 경계는 UTF-8 문자 중간에 올 수도 있습니다.

```toml
[dependencies]
lexcount = { path = "../lexcount" }
```

```rust
use lexcount::{Counter, Options};

fn main() -> Result<(), lexcount::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[휠을 빌드하고 설치](../../docs/examples.md#python--nodejs--typescript)한 뒤 일반 텍스트와 구조화된 프롬프트를 비교해 보세요.

```python
from lexcount import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**애플리케이션에서 모델별로 카운터를 한 번만 여세요.** 요청마다 같은 카운터를 재사용하고 애플리케이션을 종료할 때 닫으세요. [카운터 풀](../application.md#counter-lifetime)을 사용하면 여러 모델이 토크나이저 데이터를 공유할 수 있습니다.

긴 프롬프트를 수정할 때는 편집한 전체 텍스트를 [`counter.recount(text)`](../application.md#edited-documents)에 전달하세요. 토크나이저가 안전하게 나눌 수 있는 구간 중 바뀌지 않은 부분은 이전 계산 결과를 재사용합니다. [언어별 지원 버전과 사용법](../bindings.md)

## 결과 해석

- `exact` — 선택한 로컬 토크나이저와 일치하는 텍스트 토큰 수입니다.
- `formula` — 이미지 크기 등의 입력에 모델별 계산 규칙을 적용한 값입니다.
- `estimate` — 복원한 토크나이저, 대체 모델, 샘플링 등으로 추정한 값입니다.

결과의 `quality`와 `method`를 확인하세요. `exact_text: true`로 설정하면 일반 텍스트의 추정값을 거부합니다. 채팅 형식, 도구, 미디어에 따라 제공업체의 총 토큰 수는 달라질 수 있습니다. 목록에 없는 모델도 [직접 토크나이저를 불러와](../../docs/application.md#bring-your-own-tokenizer) 사용할 수 있습니다.

## 더 알아보기

- [Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly 및 CLI 예제](../../docs/examples.md)
- [요청, 일괄 처리, 문서 분할 및 비용 계산](../../docs/application.md)
- [임베딩 한도, 이미지, PDF, 오디오 및 동영상](../../docs/multimodal.md)
- [한국어 모델 토크나이저 검증 결과](../../docs/studies/korean-tokenizers.md)
- [벤치마크 기록](../../docs/benchmarks.md) · [검증 방법](../../docs/verification.md) · [기여 안내](../../CONTRIBUTING.md) · [MIT 라이선스](../../LICENSE)

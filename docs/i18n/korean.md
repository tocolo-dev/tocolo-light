# 한국어 토큰 수 계산하기

같은 문장도 모델과 입력 형식에 따라 토큰 수가 달라집니다. 예를 들어 `값이 꽤 올랐잖아요. 괜찮으세요?`를 A.X-K2에 넣으면 본문은 8토큰입니다. 사용자 메시지 한 건에 답변을 시작하기 위한 표식까지 넣으면 17토큰입니다.

## 한 번 설치하고 오프라인에서 사용하기

저장소 루트에서 아래 명령으로 CLI를 설치하세요. Python 예제를 실행하려면 [휠 설치 안내](../examples.md#python--nodejs--typescript)를 참고하세요. 각 모델의 `cache install` 명령은 토크나이저 파일을 내려받고 크기와 SHA-256 해시를 확인합니다. 모델 가중치는 필요하지 않습니다. 파일별 [이용 조건](../../data/artifacts.json)을 먼저 확인하세요.

```sh
cargo install --path . --locked --features cli,parallel
tocolo --cache ./tokenizers cache install skt/A.X-K2
tocolo --cache ./tokenizers cache install kakaocorp/kanana-2-3b-embedding
tocolo --cache ./tokenizers cache install NGA-KR/ko-embed-midm
tocolo --cache ./tokenizers cache install nlpai-lab/KURE-Reranker-nano
```

이후에는 네트워크 연결 없이 계산할 수 있습니다. 서버에서는 모델별로 카운터를 한 번만 열고 여러 요청에 재사용하세요. `exact_text=True`로 설정하면 토크나이저가 없을 때 오류가 발생하므로 추정값을 정확한 값으로 오인할 위험을 줄일 수 있습니다.

```python
from tocolo import Counter

text = "값이 꽤 올랐잖아요. 괜찮으세요?"
with Counter("skt/A.X-K2", cache="./tokenizers", exact_text=True) as model:
    assert model.text(text)["tokens"] == 8
    assert model.user_message(text)["tokens"] == 17
```

여기서 `user_message`는 공개된 체크포인트의 기본 대화 서식을 사용합니다. 실제 서비스에서 시스템 지시문이나 도구 설명을 추가하면 토큰 수가 달라질 수 있습니다.

A.X-4.0은 토크나이저를 불러오는 방식에 따라 결과가 달라집니다. Transformers 5.23에서 모델의 `config.json`까지 함께 읽으면 테스트 문장 128개 중 80개의 토큰 수가 달라졌습니다. 이 경우 [실제로 사용하는 토크나이저를 내보내서](../studies/korean-tokenizers.md#match-the-tokenizer-your-application-uses) 비교하세요. A.X-K1과 K2에서는 같은 차이가 나타나지 않았습니다.

## 한글 정규화

겉보기에는 같은 ‘한’도 유니코드에서 한 글자(`한`) 또는 자모 세 개(`ᄒ`, `ᅡ`, `ᆫ`)로 저장할 수 있습니다. 아래 표는 첫 예문의 본문을 두 방식으로 저장해 센 결과입니다.

| 모델 | 완성형 음절(NFC) | 자모 분해(NFD) |
| --- | ---: | ---: |
| A.X-K2 | 8 | 8 |
| K-EXAONE 2.0 | 8 | 8 |
| Kanana 2 3B Embedding | 8 | 44 |
| KURE-v2 | 11 | 6 |
| KURE-v3 | 12 | 98 |
| GPT-4o | 17 | 101 |

KURE-v2에서 6토큰 중 4개는 사전에 없는 단어를 나타내는 `<unk>`입니다. 토큰 수가 줄어도 의미가 보존된다고 단정할 수 없습니다. **모델에 전달할 문자열 그대로** 세세요. 정규화가 필요하다면 문서 색인, 검색, 토큰 수 계산에 같은 규칙을 적용하세요.

## 검색과 재정렬

검색할 때는 질의와 문서를 각각 임베딩합니다. 모델에 따라 시작 또는 종료 표식이 붙습니다. 아래 예시에서 본문은 6토큰이고 시작 표식을 포함하면 7토큰입니다. 애플리케이션이 `query: ` 같은 접두사를 붙인다면 그 접두사도 입력에 포함하세요.

```python
from tocolo import Counter

query = "해외 결제 취소 후 환불 기간"
with Counter("kakaocorp/kanana-2-3b-embedding", cache="./tokenizers",
             exact_text=True) as model:
    parts = [{"type": "text", "text": query}]
    request = {"messages": [{"role": "user", "content": parts}]}
    assert model.text(query)["tokens"] == 6
    assert model.profile_request(request)["total"] == 7
```

[`NGA-KR/ko-embed-midm`](https://huggingface.co/NGA-KR/ko-embed-midm/blob/6372c063f30e4705d4863ffb8ca4b23cd0176388/config_sentence_transformers.json)은 질의에만 접두사를 붙입니다. 접두사 끝의 공백을 살려 질의와 이어 붙인 뒤 한 번에 세세요. 아래 예시에서 접두사와 질의를 따로 세면 17토큰과 15토큰이지만, 이어 붙이면 30토큰입니다. 질의는 접두사를 포함해 최대 512토큰까지 입력할 수 있습니다.

```python
from tocolo import Counter

prefix = "Instruct: Given a question, retrieve passages that answer the question\nQuery: "
query = "서울역에서 부산행 KTX는 몇 번 승강장에서 타나요?"
with Counter("NGA-KR/ko-embed-midm", cache="./tokenizers", exact_text=True) as model:
    assert model.text_tokens(prefix + query) == 30
```

검색 결과를 재정렬하는 모델은 질의와 후보 문서를 한 쌍으로 읽습니다. 같은 질의로 문서 10개를 비교하면 질의도 10번 들어갑니다. `rerank_pair`는 각 쌍에 필요한 구분자와 기본 지시문을 포함해 **길이 제한으로 잘리기 전**의 토큰 수를 계산합니다. 문서에 점수를 매기거나 순위를 정하는 기능은 없습니다.

```python
from tocolo import Counter

with Counter("nlpai-lab/KURE-Reranker-nano", cache="./tokenizers",
             exact_text=True) as model:
    pair = model.rerank_pair("서울 맛집", "한강 근처 식당을 알려 드릴게요.")
    assert pair["tokens"] == 12
    assert model.check_context(pair["tokens"])["fits"] is True
```

[모델별 검증 결과](../studies/korean-tokenizers.md) · [임베딩 입력 한도](../models.md#embeddings) · [재정렬 모델 목록](../models.md#rerankers) · [Kanana 2 O 이미지와 음성](../multimodal.md#kanana-2-o)

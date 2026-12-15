"""Independent raw-token references, with explicit evidence types for reconstructed engines."""

import random
import sys
import unicodedata
from functools import lru_cache

import sentencepiece as spm
import tiktoken
from tokenizers.models import BPE, Unigram
from tocolo import Counter
from common import (
    ROOT,
    BUNDLED_MODELS,
    FIXTURES,
    expect,
    korean_artifacts,
    read,
    require,
)

sys.path.insert(0, str(ROOT / "scripts/eval"))
from deberta_reference import deberta_tokenizer
from hf_reference import hf_tokenizer

SEED = 612455
PINS = read(ROOT / "data/artifacts.json")


@lru_cache
def corpus():
    fixed = read(FIXTURES / "vectors.json")["texts"]
    edges = [r["text"] for r in read(FIXTURES / "tokenizer_edges.json")]
    parts = [
        "\x00",
        "\r\n",
        "  ",
        "a",
        "'",
        "123",
        "İ",
        "é",
        "e\u0301",
        "👨🏾‍💻",
        "𠀀",
        "한",
        "あ",
        "ش",
        "א",
        "क्",
        "ก",
        "[MASK]",
        "<|endoftext|>",
        "_ := ",
        "½",
    ]
    rng = random.Random(SEED)
    return list(
        dict.fromkeys(
            fixed
            + edges
            + [
                "서울에서 부산까지 KTX로 2시간 30분 걸려요.",
                "한글과 漢字, ひらがな 및 English.",
                "ㅎㅏㄴㄱㅡㄹ ㅋㅋㅋ ㅠㅠ",
                "한글 한글 ㄱㅏㅁㅅㅏ합니다",
                "가격은 ₩10,000이에요. 👩🏽‍💻",
                "한국어형태소분석기\n한국어 형태소 분석기",
                "인공지능\u200b모델의\u00a0입력 길이",
            ]
            + ["".join(rng.choices(parts, k=rng.randint(1, 16))) for _ in range(180)]
        )
    )


def shrink(text, differs):
    """Delete progressively smaller character ranges while preserving the mismatch."""
    width = max(1, len(text) // 2)
    while width:
        start = 0
        while start < len(text):
            shorter = text[:start] + text[start + width :]
            if differs(shorter):
                text = shorter
            else:
                start += width
        width //= 2
    return text


@lru_cache
def korean_texts():
    """Extend current checks without changing the historical corpus()."""
    data = read(FIXTURES / "korean_text.json")["examples"]
    require(
        data["nfc"] != data["nfd"]
        and unicodedata.normalize("NFD", data["nfc"]) == data["nfd"],
        "Korean decomposition pair changed",
    )
    return list(data.values())


@lru_cache
def hangul_forms():
    """All modern Hangul syllables as NFC, NFD and a syllable plus final jamo."""
    composed = [chr(cp) for cp in range(0xAC00, 0xD7A4)]
    decomposed = [unicodedata.normalize("NFD", s) for s in composed]
    partial = [
        unicodedata.normalize("NFC", s[:2]) + s[2] for s in decomposed if len(s) == 3
    ]
    forms = composed + decomposed + partial
    require(len(forms) == len(set(forms)) == 33_117, "incomplete Hangul forms")
    return forms


@lru_cache
def budget_corpus():
    # Exercise normalization across piece boundaries separately from the frozen
    # oracle corpus so changes here do not alter historical accuracy scores.
    accents = [unicodedata.normalize("NFD", chr(i)) for i in range(192, 384)]
    edges = [
        "\u1100\u1161",
        "\u1100\u1161\u11a8",
        "\u03b9\u0308\u0301",
        "\u304b\u3099",
        "\u093c",
        "\u212b",
        "\u0344",
        "\u0301\u0323",
        "\u0958",
        "\ufeff",
        "a\u0300\u0323",
        "\u200b",
        "\ue000",
        "\u00a0",
        "\r\n",
        "e\u0301\u0301",
        "\u200d",
        "\u200c",
        "\x00",
        "  ",
        "\u00ad",
        "\u0301",
        "1\u0301",
        " A\u0300",
        " a\u0301",
        "a\u0301b",
        "<|endoftext|>",
        "<|endoftext|> hi",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>" * 2,
        "hi <|im_start|>",
        "a<|endoftext|>b",
    ]
    return list(
        dict.fromkeys(
            corpus() + korean_texts() + [s for s in accents if len(s) > 1] + edges
        )
    )


def budget_relations(counter):
    """Use the model's own full count, including on routes that return estimates."""
    texts = budget_corpus()
    comparisons = 0

    def mismatch(s, n):
        for budget in sorted({max(0, n - 1), n, n + 1}):
            if counter.fits(s, budget) != (n <= budget):
                return f"fits disagrees with count={n}, budget={budget}"
        if counter.truncate(s, n) != s:
            return f"truncate dropped fitting input at {n}"
        if s and n and counter.chunks(s, n) != [s]:
            return f"chunks split fitting input at {n}"
        return None

    for s, n in zip(texts, counter.text_batch(texts), strict=True):
        expect(counter.text(s)["tokens"], n)
        issue = mismatch(s, n)
        if issue:
            small = shrink(
                s, lambda t: mismatch(t, counter.text(t)["tokens"]) is not None
            )
            raise AssertionError(f"{issue} on {s!r}, reduced={small!r}")
        comparisons += 3 if n else 2
    return {
        "batch_cases": len(texts),
        "fit_cases": comparisons,
        "recount_cases": edit_relations(counter),
    }


def edit_relations(counter):
    """Check cache invalidation, normalization and unsupported-engine fallbacks."""
    line = "Q&A. 후속 입력 e\u0301 / 12345\t한글 🧊 <|im_start|>\r\n"
    doc = line * 180
    mid = len(doc) // 2
    revisions = [
        doc,
        doc,
        doc[:mid] + "💬" + doc[mid:],
        doc[:mid] + doc[mid + 9 :],
        "new prefix" + doc,
        doc + "suffix",
        doc.replace("\n", " "),
        "123456789" * 600,
        doc,
        "",
    ]
    for index, text in enumerate(revisions):
        if counter.recount(text) != counter.text(text):
            raise AssertionError(f"edited input {index} differs from a fresh count")
    return len(revisions)


def compare(c, texts, encode):
    actual = c.text_batch(texts)
    require(len(texts) == len(actual), "batch returned the wrong number of counts")
    for index, (text, value) in enumerate(zip(texts, actual, strict=True)):
        expected = encode(text)
        if value != expected:
            # Preserve batch semantics during shrinking. Report the original witness too.
            small = shrink(text, lambda s: c.text_batch([s])[0] != encode(s))
            raise AssertionError(
                f"case {index}: {text[:100]!r} expected={expected} actual={value}; "
                f"reduced={small!r} expected={encode(small)} actual={c.text_batch([small])[0]}"
            )


def bundled_encoding(model):
    return tiktoken.encoding_for_model(model.removeprefix("openai/"))


def compare_bundled(model):
    encoding = bundled_encoding(model)
    # Probe foreign markers too. Sharing ordinary ranks must not leak Harmony
    # controls into o200k_base (or cl100k's infill markers into either).
    markers = set().union(
        *(bundled_encoding(m).special_tokens_set for m in BUNDLED_MODELS)
    )
    with Counter(model, exact_text=True) as c:
        texts = corpus() + korean_texts()
        compare(c, texts, lambda s: len(encoding.encode_ordinary(s)))
        for text in texts:
            offsets = []
            end = 0
            for token in encoding.encode_ordinary(text):
                begin = end
                end += len(encoding.decode_single_token_bytes(token))
                offsets.append((begin, end))
            expect([list(x) for x in c.token_spans(text)], [list(x) for x in offsets])
        for token in sorted(markers):
            marker = f"é{token}한"
            ordinary = len(encoding.encode_ordinary(marker))
            expect(c.text_tokens(marker), ordinary)
            expect(c.text_with_special(marker, "ordinary_only")["tokens"], ordinary)
            expect(
                c.text_with_special(marker, "allow_all")["tokens"],
                len(encoding.encode(marker, allowed_special="all")),
            )
    return {
        "reference": "tiktoken",
        "counts": len(texts),
        "span_lists": len(texts),
        "special_policy_cases": 3 * len(markers),
    }


def check_embedding_limits(engine, assigned):
    # One set of tokenizer bytes can serve several distinct checkpoints. A
    # hosted alias may use its own limit and is outside this processor check.
    reserved = engine.num_special_tokens_to_add(False)
    checked_sequence = False
    for row in assigned:
        if row["task"] != "embedding" or row.get("artifact") != row["id"]:
            continue
        if row.get("vision") in (None, "gemma4"):
            expect(PINS[row["id"]].get("embedding_special_tokens", 0), reserved)
            if not checked_sequence:
                # The empty-sequence count alone cannot detect duplicated
                # input slots or a processor which drops non-empty text.
                for text in (" ", "[CLS]<|endoftext|>", " 서울 123" * 256):
                    raw = engine.encode(text, add_special_tokens=False).ids
                    framed = engine.encode(text, add_special_tokens=True).ids
                    expect(len(framed), len(raw) + reserved)
                checked_sequence = True
        limits = row.get("limits") or {}
        if window := limits.get("context_window"):
            cap = limits.get("max_input_tokens", window)
            require(
                cap + reserved <= window,
                f"{row['id']}: raw limit {cap} + special tokens {reserved} exceeds {window}",
            )


def segmentation_cases(engine):
    """Exercise word reuse and raw marker boundaries beyond the short corpus."""
    if isinstance(engine.model, Unigram):
        for unit in read(FIXTURES / "segmentation.json").values():
            yield unit * (4096 // len(unit.encode()) + 1)
    elif isinstance(engine.model, BPE) and engine.normalizer is not None:
        raw = {
            token.content
            for token in engine.get_added_tokens_decoder().values()
            if not token.normalized
        }
        for marker in ("<s>", "<|en|>", "<unk>"):
            if marker in raw:
                unit = marker + " you "
                yield unit * 500
                yield unit * (65536 // len(unit) + 1)
                break


def check_segmentation(counter, engine):
    def reference(text):
        return len(engine.encode(text, add_special_tokens=False).ids)

    cases = list(segmentation_cases(engine))
    for text in cases:
        n = reference(text)
        expect(counter.text_tokens(text), n)
        expect(counter.text_batch([text]), [n])
        expect(counter.recount(text)["tokens"], n)
        with counter.stream() as stream:
            data = text.encode()
            for start in range(0, len(data), 193):
                stream.feed_bytes(data[start : start + 193])
            expect(stream.finish()["tokens"], n)
        if n and len(data) < 65_536:
            expect(counter.fits(text, n - 1), False)
            require(reference(counter.truncate(text, n - 1)) < n, "over-budget prefix")
            for part in counter.chunk_with(text, max_tokens=128):
                expect(part["tokens"], reference(part["text"]))
                require(part["tokens"] <= 128, "over-budget chunk")
    return len(cases)


def compare_config(c, path, pin, model, assigned):
    fmt = pin.get("format", "tokenizer.json")
    texts = corpus() + korean_texts()
    evidence = {}
    if korean_artifacts(assigned):
        forms = hangul_forms()
        texts.extend(forms)
        evidence["hangul_forms"] = len(forms)
    if fmt in ("tokenizer.json", "canary_salm"):
        engine = hf_tokenizer(path, pin)
        engine.no_padding()
        engine.no_truncation()
        check_embedding_limits(engine, assigned)
        if fmt == "canary_salm":
            engine.add_special_tokens(["<|audioplaceholder|>"])
            texts = texts + list(
                read(ROOT / "docs/evidence/canary-results.json")["locator_cases"]
            )
        compare(c, texts, lambda s: len(engine.encode(s, add_special_tokens=False).ids))
        evidence["segmentation_cases"] = check_segmentation(c, engine)
        reference = "HF Tokenizers with checkpoint configuration"
    elif fmt == "deberta_transformers_5_23":
        engine = deberta_tokenizer(path)
        texts.extend(
            [
                "[CLS]hello[SEP]",
                "Hello [MASK]  world\n",
                "x▁<extra_id_0>y",
                "한글 e\u0301\t\t한글\r\n",
            ]
        )
        compare(c, texts, lambda s: len(engine.encode(s, add_special_tokens=False).ids))
        reference = (
            "HF Tokenizers with Transformers 5.23 DebertaV2Tokenizer preprocessing"
        )
    elif fmt == "sentencepiece":
        engine = spm.SentencePieceProcessor(model_file=str(path))
        compare(c, texts, lambda s: len(engine.encode(s)))
        reference = "Google SentencePiece"
    elif fmt == "tekken":
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        engine = Tekkenizer.from_file(path)
        compare(c, texts, lambda s: len(engine.encode(s, bos=False, eos=False)))
        reference = "mistral-common Tekken"
    elif fmt == "tiktoken" and pin.get("chunking") != "dashscope":
        import base64

        ranks = {
            base64.b64decode(piece): int(rank)
            for piece, rank in (
                line.split() for line in path.read_bytes().splitlines() if line
            )
        }
        engine = tiktoken.Encoding(
            name=model, pat_str=pin["pattern"], mergeable_ranks=ranks, special_tokens={}
        )
        # Raw ranked comparison on ordinary strings. Kimi's explicit controls have their own suite.
        texts = [
            s for s in texts if "<|" not in s and "[Kimi" not in s and "<｜" not in s
        ]
        compare(c, texts, lambda s: len(engine.encode_ordinary(s)))
        reference = "tiktoken with pinned ranks and pattern"
    elif fmt == "tml_h200k":
        vectors = read(FIXTURES / "vectors.json")["texts"]
        frozen = read(ROOT / "docs/evidence/inkling-parity.json")
        counts = frozen["families"]["h200k_base_chat"]["suites"]["regression_vectors"][
            "tinker_counts"
        ]
        expect(c.text_batch(vectors), counts)
        return {
            "reference": "archived Tinker SDK " + str(frozen["sdk_version"]),
            "counts": len(vectors),
        }
    else:
        # A composite hosted estimator can use extra processing beyond the public data file.
        # Replay the frozen implementation while retaining the independence limitation.
        frozen = read(ROOT / "docs/evidence/tokenizer-edge-results.json")["models"]
        method = c.text("")["method"]
        row = next((v for v in frozen.values() if v["method"] == method), None)
        if row is None:
            return {
                "status": "unavailable",
                "error": f"no version-matched reference for {model} ({method})",
            }
        values = [r["text"] for r in read(FIXTURES / "tokenizer_edges.json")]
        expect(c.text_batch(values), row["tokens"])
        return {
            "status": "regression_only",
            "reference": "archived local tokenizer-edge measurements",
            "counts": len(values),
            "method": method,
        }
    return {"reference": reference, "counts": len(texts), "seed": SEED, **evidence}

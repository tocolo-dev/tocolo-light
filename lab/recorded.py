"""Replay recorded usage. No provider calls, no imports from the upstream benchmark."""

import argparse
import ast
import hashlib
import json
from collections import defaultdict

import audit_runner
from boundary_report import export
from energy import digest
from profiles import BASE, PROFILES, REF, ROOT

SOURCE = ROOT / "target/experiments/panels/external/reading"
REPORT = ROOT / "docs/recorded.json"
READING = REF / "docs/evidence/reading-prompt-results.json"
COMMON = REF / "tests/fixtures/common_prompts.json"
EVIDENCE = REF / "docs/evidence/common-prompt-results.json"
PINNED = {
    READING: "e43a7c1269255d679afbc9faa09ae221c39a3795a1c1210ca78638f6585a7a68",
    COMMON: "99000136d62a844c1ea15981433156ea27d1e33bc98f85009272b85a091da2c1",
    EVIDENCE: "cbb13fb7fc8112de8b805dc8c358bdee34b970c3bd31464e209e78e693ad6dc2",
}
UPSTREAM = "https://raw.githubusercontent.com/7shi/bou-thakuranir_haat"
REVISION = "cbeeb7664c701fd4b93938d2ba5fc59fbf5c5bc2"
RESULTS = "92462495970f8cf676d94c79cdbfba8a5d8a0b5be8b848d7a6a33958c523943c"
INPUTS = {
    "all/en-gemini.jsonl": "dd62b131e1a60ec3e22c52536a55d64f96f3669c2bf6bf3fca5f4ddfc0b41271",
    "all/ja-gemini.jsonl": "64a62f7ad26e51a76b1e940c8b7ccff36a357f2b104889062ce68c2145e2a3a8",
    "questions-en.jsonl": "7e8f43b7a4f88ecf283517be3cf2d115449266b48f91b16131fae6ed9e1145cd",
    "questions-ja.jsonl": "7d0ea8cf71c8ebc0d1e04109846622116a2b55ea372cd250aa5a8d9cd38a1366",
    "qa-eval/answer.py": "2475d5eb743f14b87775f33ede4302cf15ec1de7f74673544fb2879a57b055ab",
    "qa-eval/answer_ceiling.py": "fef283016dac78769c4a1b21a2c2f851954716bed97e0198bb5c61617f6d08a3",
}
LANGUAGES = {"en": "English", "ja": "Japanese"}
GPT = ("gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra")
ROUTES = {
    **{"openai_" + name: 0 for name in GPT},
    **{"google_gemini-4-" + label: 6 for label in ("argon", "carbon", "hydrogen")},
    "google_gemini-4-neon": 24,
    "openrouter_deepseek_deepseek-v4.1-flash-1017": 12,
}


def receipt_path(lang, route):
    return f"qa-eval/results/ceiling-{route}-{lang}.jsonl"


def manifest():
    assert all(digest(p) == sha for p, sha in PINNED.items())
    data = json.loads(READING.read_bytes())
    assert data["revision"] == REVISION
    files = dict.fromkeys(INPUTS, REVISION)
    for lang in LANGUAGES:
        for route in ROUTES:
            row = data["languages"][lang]["routes"][route]
            files[receipt_path(lang, route)] = row["recording_commit"]
    return data["languages"], files


def check_sources():
    data, files = manifest()
    h = hashlib.sha256()
    for name in sorted(files):
        path = SOURCE / name
        if name in INPUTS:
            assert digest(path) == INPUTS[name], name
        else:
            h.update(
                path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
            )
    assert h.hexdigest() == RESULTS
    return data


def rows(file):
    return [
        json.loads(line)
        for line in (SOURCE / file).read_bytes().splitlines()
        if line.strip()
    ]


def prompts(lang, expected):
    # Parse just the pinned literal. Never import or execute the API client.
    code = ast.parse((SOURCE / "qa-eval/answer_ceiling.py").read_bytes())
    (prefix,) = [
        ast.literal_eval(item.value)
        for item in code.body
        if isinstance(item, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "CEILING_PREAMBLE" for t in item.targets
        )
    ]
    chapters = defaultdict(list)
    for record in rows(f"all/{lang}-gemini.jsonl"):
        if record["chapter"] and record["segment"]:
            chapters[record["chapter"]].append(
                (record["segment"], record["response"]["translation"])
            )
    formatted = {}
    for n, chunks in chapters.items():
        formatted[n] = f"[Chapter {n}]\n" + "\n\n".join(s for _, s in sorted(chunks))
    texts, ids = [], []
    for q in rows(f"questions-{lang}.jsonl"):
        use = sorted(q["chapters"])
        context = "\n\n".join(formatted[n] for n in use)
        start = prefix.format(lang_name=LANGUAGES[lang])
        texts.append(f"{start}\n\nQuestion: {q['question']}\n\nContext:\n{context}")
        ids.append(list(map(str, use)))
    assert len(set(texts)) == len(texts) == 50
    assert [hashlib.sha256(s.encode()).hexdigest() for s in texts] == expected[
        "prompt_sha256"
    ]
    return texts, ids


def receipts(lang, route, ids, expected):
    records = sorted(rows(receipt_path(lang, route)), key=lambda r: r["question_id"])
    assert [r["question_id"] for r in records] == list(range(1, 51))
    assert [r["expanded"] for r in records] == ids
    observed = [r["usage"]["input_tokens"] for r in records]
    assert all(type(n) is int and n > 0 for n in observed)
    assert observed == expected["reported"]
    return observed


def compare(predictions, truth):
    return {
        name: audit_runner.scores(vals, truth) for name, vals in predictions.items()
    }


def replay(lang, data, enc):
    texts, ids = prompts(lang, data)
    refs = [len(enc.encode_ordinary(t)) for t in texts]
    batches = {}
    model_names = defaultdict(list)
    for route, i in ROUTES.items():
        model_names[i].append(data["routes"][route]["model"])
    assert tuple(model_names[0]) == GPT
    for i, aliases in model_names.items():
        batches[i] = audit_runner.predict(i, texts, aliases=aliases)
    # Keeping the shared OpenAI estimate once avoids over-weighting aliases.
    result = {
        "prompts": len(texts),
        "o200k_range": [min(refs), max(refs)],
        "o200k": compare(batches[0][0], refs),
        "recordings": {},
    }
    for route, i in ROUTES.items():
        item = data["routes"][route]
        observed = receipts(lang, route, ids, item)
        raw = item["raw"]
        offset = [a - b for a, b in zip(observed, raw, strict=True)]
        pred, tables = batches[i]
        summary = {
            "commit": item["recording_commit"],
            "family": PROFILES[i][0],
            "archived_method": item["method"],
            "tables": tables,
            "reported_minus_archive_range": [min(offset), max(offset)],
            "archive_vs_request": audit_runner.scores(raw, observed),
        }
        if i == 0:
            assert raw == refs and set(offset) == {6}
            summary["matching_o200k_plus_six"] = len(offset)
        else:
            # These are two distinct comparisons. Neither is proof that
            # the selected Light family is the provider's tokenizer.
            summary["text_vs_request"] = compare(pred, observed)
            summary["text_vs_archive"] = compare(pred, raw)
        result["recordings"][item["model"]] = summary
    return result


def common(enc):
    items = json.loads(COMMON.read_bytes())
    report = json.loads(EVIDENCE.read_bytes())
    assert report["corpus_sha256"] == PINNED[COMMON]
    assert len(items) == 31 and [v["id"] for v in items] == report["prompts"]
    texts = [v["text"] for v in items]
    raw = [len(enc.encode_ordinary(t)) for t in texts]
    pred, _ = audit_runner.predict(0, texts, aliases=GPT[:3])
    for name in GPT[:3]:
        observed = [v["provider_input_tokens"][name] for v in items]
        assert report["models"][name]["reference_tokens"] == raw
        assert observed == [n + 6 for n in raw]
    return {
        "prompts": len(items),
        "models": list(GPT[:3]),
        "matching_o200k_plus_six": len(items) * 3,
        "o200k": compare(pred, raw),
        "o200k_range": [min(raw), max(raw)],
    }


def report():
    import tiktoken

    files = check_sources()
    enc = tiktoken.get_encoding("o200k_base")
    return {
        "reference": BASE,
        "revision": REVISION,
        "upstream_receipts_digest": RESULTS,
        "pinned": {k.name: v for k, v in PINNED.items()},
        "tiktoken": tiktoken.__version__,
        "reading": {lang: replay(lang, files[lang], enc) for lang in LANGUAGES},
        "common": common(enc),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--check-inputs", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    if args.sources:
        for name, rev in manifest()[1].items():
            print(f"{UPSTREAM}/{rev}/{name}\t{name}")
    elif args.check_inputs:
        for language, batch in check_sources().items():
            _, expanded = prompts(language, batch)
            for key in ROUTES:
                receipts(language, key, expanded, batch["routes"][key])
        print("Verified 100 prompt hashes and 1,000 recorded totals")
    else:
        export(REPORT, report(), args.check)

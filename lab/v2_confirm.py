"""Evaluate the revised v2 tables on new groups, after freezing both scorers."""

import json
import random
import tarfile
import zipfile

from profiles import ROOT
from v2_benchmark import FRESH, INITIAL, STRUCTURED
from v2_data import OUT, S
from v2_holdout import ALPACA, MLQA, build, checked, code, previous

FILES = ROOT / "target/experiments/confirmation"
QUESTIONS = "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991"
ANSWERS = "90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc"
VEGA = "12c7e136c22c058c40ad5076d667f33c2b7239ec43a9f6bc5e94f67e7f1741a5"
PROJECTS = {
    "urllib3-2.8.0": "a3963d7f3227299da29cbdf6b8016f6e4d5dcb922d45e67c1bac353fec5270f3",
    "charset-normalizer-3.5.3": "edb4c7f3edff801600c0fd7edc3cb42eb7c45d30e7c1ad0fa0c430ff7cb82551",
    "syn-2.0.119.crate": "872831b642d1a07999a962a351ed35b955ea2cfc8f3862091e2a240a84f17297",
    "serde-1.0.230.crate": "8437a8b4601ee770ce0c773480d21c760ee62f8fd64acfa662c4ab70a984f7a9",
    "regex-syntax-0.8.12.crate": "d902046e6a28a1e4c3cab97258a0ce11e994903f01c2d97a9447a0b3df85f4f6",
}


def instructions():
    data = json.loads(checked(S / "alpaca_data.json", ALPACA).read_bytes())
    # Exclude complete pairs, including any previously filtered out.
    initial = set(random.Random(42671).sample(range(len(data)), 15000))
    unseen = [x for i, x in enumerate(data) if i not in initial]
    for item in random.Random(584260).sample(unseen, 15000):
        parts = [item["instruction"], item["input"]]
        yield "prompt", "en", "\n\n".join(part for part in parts if part)
        yield "response", "en", item["output"]


def languages():
    # The source's dev files were not opened for any earlier comparison.
    with zipfile.ZipFile(checked(S / "MLQA_V1.zip", MLQA)) as z:
        for lang in ("ar", "de", "en", "es", "hi", "vi", "zh"):
            path = f"MLQA_V1/dev/dev-context-{lang}-question-{lang}.json"
            articles = json.loads(z.read(path))["data"]
            paragraphs = [p for a in articles for p in a["paragraphs"] if p["qas"]]
            rng = random.Random("v2-confirm-" + lang)
            for p in rng.sample(paragraphs, 420):
                yield "question", lang, rng.choice(p["qas"])["question"]
                yield "passage", lang, p["context"]


def projects():
    yield from code(PROJECTS, 94134)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def functions():
    # Serialize examples as raw strings, without running functions or adding
    # model-specific request framing. Choose the first allowed argument value.
    q = checked(FILES / "bfcl-simple.json", QUESTIONS)
    a = checked(FILES / "bfcl-answers.json", ANSWERS)
    with q.open() as prompts, a.open() as answers:
        for row, solution in zip(
            map(json.loads, prompts), map(json.loads, answers), strict=True
        ):
            assert row["id"] == solution["id"]
            tools = [{"type": "function", "function": d} for d in row["function"]]
            yield (
                "schema",
                "bfcl",
                compact({"messages": row["question"][0], "tools": tools}),
            )
            calls = []
            for expected in solution["ground_truth"]:
                for name, fields in expected.items():
                    arguments = {k: v[0] for k, v in fields.items() if v}
                    call = {"name": name, "arguments": compact(arguments)}
                    calls.append(
                        {"type": "function", "function": call, "id": row["id"]}
                    )
            yield "call", "bfcl", compact({"role": "assistant", "tool_calls": calls})


def records():
    rng = random.Random(77491)
    with tarfile.open(checked(FILES / "vega-datasets-2.9.0.tgz", VEGA)) as archive:
        for name in (
            "airports.csv",
            "co2-concentration.csv",
            "seattle-weather.csv",
            "windvectors.csv",
            "stocks.csv",
            "cars.json",
            "jobs.json",
            "movies.json",
            "gapminder.json",
        ):
            raw = archive.extractfile("package/data/" + name).read().decode()
            csv = name.endswith(".csv")
            rows = raw.splitlines(keepends=True) if csv else json.loads(raw)
            start = 0
            while start < len(rows):
                count = rng.choice((2, 8, 16, 64) if csv else (1, 2, 5, 16))
                chunk = rows[start : start + count]
                start += count
                if csv:
                    yield "csv", name, "".join(chunk)
                elif rng.randrange(2):
                    yield "compact", name, compact(chunk)
                else:
                    yield (
                        "indented",
                        name,
                        json.dumps(chunk, ensure_ascii=False, indent=2),
                    )


def exclude():
    yield from previous()
    for d in INITIAL + ("formats",):
        with (OUT / d / "texts.jsonl").open() as stream:
            yield from map(json.loads, stream)
    for d in STRUCTURED:
        yield from json.loads((OUT / "sizes" / f"{d}.json").read_bytes())


if __name__ == "__main__":
    build(FRESH, (instructions, languages, projects, functions, records), exclude)

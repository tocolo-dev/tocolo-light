"""Make a final comparison set from disjoint records, projects and files."""

import json
import random
import zipfile

from boundary_holdout import held_back, previous, vega_tables
from boundary_labels import RESERVED, SUITES
from v2_confirm import compact
from v2_data import OUT, S
from v2_holdout import ALPACA, MLQA, build, checked, code

PROJECTS = {
    "httpx-0.28.1": "6b49d3bb7f0aa995da547e8a2532f9b36137d319d952fd507292d6408758040f",
    "jinja2-3.1.6": "03258c05e68a3754d2c4218feb82b398c8c09f9a77a59b735b141c18ff08d2eb",
    "flask-3.1.3": "370b85ce59d16e7bafcff4b4343d3377365e4c4bd7baf12894dc0cdb814e32e4",
    "anyio-4.15.1": "0a8ae9b2829c0c9c9692155aa6a6ae8c35c1d51195db4e667433c445b99b6d88",
    "itertools-0.15.0.crate": "8b4baf93f58d4425749ca49a51c50ebab072c5df6994d08fed93541c331481dc",
    "crossbeam-channel-0.5.17.crate": "98b0cc327b5bc766e7fda9c9260cc0fa81b43a8e240440422dff70788e3f9ef1",
}


def exchanges():
    rows = json.loads(checked(S / "alpaca_data.json", ALPACA).read_bytes())
    for seed, count in ((42671, 15000), (584260, 15000), (99475, 12000)):
        rows = held_back(rows, seed, count)
    random.Random(31862).shuffle(rows)
    for i, row in enumerate(rows):
        prompt = "\n\n".join(filter(None, [row["instruction"], row["input"]]))
        if i % 2:
            yield "prompt", "en", prompt
            yield "reply", "en", row["output"]
        else:
            # Raw JSON text only. Any API-specific framing is out of scope.
            yield (
                "json_exchange",
                "en",
                compact(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": row["output"]},
                    ]
                ),
            )


def reading():
    with zipfile.ZipFile(checked(S / "MLQA_V1.zip", MLQA)) as z:
        for lang in ("ar", "de", "en", "es", "hi", "vi", "zh"):
            name = f"MLQA_V1/test/test-context-{lang}-question-{lang}.json"
            records = json.loads(z.read(name))["data"]
            rows = [p for article in records for p in article["paragraphs"] if p["qas"]]
            rows = held_back(rows, "v2-mlqa-" + lang, 640)
            rows = held_back(rows, "boundary-holdout-" + lang, 550)
            rng = random.Random("stride-test-" + lang)
            for p in rng.sample(rows, 640):
                yield "question", lang, rng.choice(p["qas"])["question"]
                yield "passage", lang, p["context"]


def source():
    for _, language, text in code(PROJECTS, 65412):
        yield language, language, text


def records():
    return vega_tables(
        73251,
        (
            "disasters.csv",
            "flights-airport.csv",
            "seattle-weather-hourly-normals.csv",
            "sp500-2000.csv",
            "weather.csv",
            "budget.json",
            "countries.json",
            "income.json",
            "football.json",
        ),
    )


def exclude():
    yield from previous()
    for name in SUITES:
        with (OUT / name / "texts.jsonl").open() as stream:
            yield from map(json.loads, stream)


if __name__ == "__main__":
    build(RESERVED, (exchanges, reading, source, records), exclude)

"""Preserve real LongBench contexts without joining, truncating or templating."""

import json
import random
import zipfile

from machine_pins import TEST

SUITE = "documents17"
ARCHIVE = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
SEED = 319516
PER_GROUP = 128
SOURCES = (
    "multifieldqa_en",
    "multifieldqa_zh",
    "qasper",
    "qmsum",
    "vcsum",
    "gov_report",
    "lcc",
    "repobench-p",
    "multi_news",
    "dureader",
    "narrativeqa",
)


def exclude():
    import confirm_inputs

    yield from confirm_inputs.exclude()
    with (TEST / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def cases():
    from app_inputs import DATA
    from v2_holdout import checked

    archive = checked(DATA / "contexts/longbench.zip", ARCHIVE)
    groups = []
    with zipfile.ZipFile(archive) as z:
        for j, name in enumerate(SOURCES):
            with z.open(f"data/{name}.jsonl") as f:
                rows = list(map(json.loads, f))
            assert len(rows) == len({r["_id"] for r in rows})
            selection = random.Random(SEED + j).sample(range(len(rows)), PER_GROUP)
            groups.extend((name, k, rows[k]["context"]) for k in selection)
    # Spread source priority over all groups before running the overlap filter.
    random.Random(SEED - 1).shuffle(groups)
    yield from groups


if __name__ == "__main__":
    from v2_holdout import build

    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((SUITE,), (cases,), exclude)

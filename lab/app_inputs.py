"""Independent assistant requests, conversations and tool schemas.

No evaluation row, label or result from this module is a fitting input.
"""

import json
import random
import tarfile

import pyarrow.parquet as pq
from panel_inputs import FILES
from v2_holdout import build, checked
from world_inputs import CAL, LAB, TEST, exclude

DATA = FILES / "external"
MASSIVE = "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8"
OASST = "24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416"
BFCL = {
    "live_multiple": "fd8ccfad4d911420d0e3341dbe2fff77d1d341da934248b9bb2bda24ab3a10c8",
    "live_simple": "1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4",
    "multiple": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "parallel": "19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84",
    "parallel_multiple": "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
    "simple_python": "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
}
NAME = "applications8"


def previous():
    yield from exclude()
    for name in (CAL, TEST):
        with (LAB / name / "texts.jsonl").open() as stream:
            yield from map(json.loads, stream)


def requests(*, additional=False):
    # Sample matching test prompts across locales. The corpus has separate
    # train, dev and test records. Do not retain any annotation or worker IDs.
    file = checked(DATA / "amazon-massive-dataset-1.0.tar.gz", MASSIVE)
    locales = set()
    ids = None
    with tarfile.open(file, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".jsonl"):
                continue
            assert member.name.startswith("1.0/data/")
            code = member.name[9:-6]
            assert code not in locales
            locales.add(code)
            entries = {}
            for row in map(json.loads, archive.extractfile(member)):
                if row["partition"] == "test":
                    assert row["locale"] == code
                    entries[row["id"]] = row["utt"]
            if ids is None:
                ids = random.Random(291188).sample(sorted(entries), 512)
                if additional:
                    remaining = sorted(set(entries).difference(ids))
                    ids = random.Random(459317).sample(remaining, 512)
            for item in ids:
                yield "command", code, entries[item]
    assert len(locales) == 51


def conversations():
    file = checked(DATA / "oasst1.parquet", OASST)
    cols = ["text", "role", "lang", "deleted", "review_result"]
    table = pq.read_table(file, columns=cols)
    assert len(table) == 4401
    for row in table.to_pylist():
        if not row["deleted"] and row["review_result"] and row["text"]:
            role = {"prompter": "prompt", "assistant": "reply"}[row["role"]]
            yield role, row["lang"], row["text"]


def tools():
    for kind, digest in BFCL.items():
        file = checked(DATA / f"BFCL_v4_{kind}.json", digest)
        with file.open() as stream:
            for example in map(json.loads, stream):
                # Measure one compact serialization of the question and
                # schema array. No inference about provider-specific framing.
                data = {k: example[k] for k in ("question", "function")}
                yield (
                    "tool",
                    kind,
                    json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                )


def cases():
    yield from requests()
    yield from conversations()
    yield from tools()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((NAME,), (cases,), previous)

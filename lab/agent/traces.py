"""Build append-only UTF-8 request traces. Treat corpus contents only as data."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cache"))
from build import digest
from cache_lab import LAB, json_out

ROOT = LAB / "agentlab"
REPORT = HERE / "results"
STEPS, ISSUES, TIMED = 8, 128, 32
MANIFEST = HERE / "issues.json"
RAW = ROOT / "openhands-0.parquet"
DIGEST = "29d038b0c34eb0e50a19730f3cf3daa5a156c2d7e9c871c01b568acbab6aae07"
REVISION = "baf3a4e4bff514d48ddc08a93a2ade5c126212c7"
URL = (
    "https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories/resolve/"
    + REVISION
    + "/data/train.raw-00000-of-00003.parquet"
)


def drops_nulls(value):
    if isinstance(value, dict):
        return {k: drops_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [drops_nulls(v) for v in value]
    return value


def line(record):
    return (
        json.dumps(
            drops_nulls(record),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )


def chunks(row):
    """One boundary just before each call to the assistant."""
    pending = [line({"tools": row["tools"]})]
    previous = None
    for message in row["messages"]:
        role = message["role"]
        if role == "assistant" and previous not in (None, "assistant"):
            yield "".join(pending)
            pending = []
        pending.append(line(message))
        previous = role


def load(path=RAW, byte_count=70817777, expected=DIGEST):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    assert path.stat().st_size == byte_count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    source = pq.ParquetFile(path)
    for batch in source.iter_batches(batch_size=8, use_threads=False):
        yield from batch.to_pylist()


def describe():
    sizes = []
    ids = set()
    roles = Counter()
    for row in load():
        ids.add(row["instance_id"])
        roles.update(str(m["role"]) for m in row["messages"])
        parts = list(chunks(row))
        lens = [len(t.encode()) for t in parts]
        if len(lens) >= 2:
            sizes.append((row["instance_id"], lens))
    print(
        len(ids),
        "distinct issues",
        len(sizes),
        "traces",
        len(roles),
        "roles",
        dict(roles),
    )
    for what, values in (
        ("turns", [len(x) for _, x in sizes]),
        ("seed", [x[0] for _, x in sizes]),
        ("final", [sum(x) for _, x in sizes]),
        ("delta", [v for _, x in sizes for v in x[1:]]),
    ):
        values.sort()
        print(
            what,
            len(values),
            [
                values[int(t * (len(values) - 1))]
                for t in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
            ],
        )
    for steps in (4, 8, 12, 16):
        for kb in (16, 32, 64, 128):
            eligible = [
                (i, x)
                for i, x in sizes
                if len(x) > steps and sum(x[:-steps]) >= kb * 1024
            ]
            if eligible:
                print(
                    steps,
                    kb,
                    len(eligible),
                    len({i for i, _ in eligible}),
                    "median prefix,added",
                    median(sum(x[:-steps]) for _, x in eligible),
                    median(sum(x[-steps:]) for _, x in eligible),
                )


def describe_lengths(data):
    def stats(arr):
        a = sorted(arr)
        return {
            "min": min(a),
            "median": median(a),
            "p95": a[(len(a) * 95 - 1) // 100],
            "max": max(a),
            "total": sum(a),
        }

    lengths = [[len(x.encode()) for x in record] for record in data]
    return {
        "issues": len(lengths),
        "prefix_bytes": stats([x[0] for x in lengths]),
        "added_bytes": stats([n for x in lengths for n in x[1:]]),
        "end_bytes": stats([sum(x) for x in lengths]),
        "over_128k": sum(sum(x) > 131072 for x in lengths),
    }


def select(rows, *, exclude=(), salt="Light-replay-1/"):
    # Choose one eligible trajectory at random (deterministically) per
    # issue. Do not select by outcome, token count or any error metric.
    def priority(text):
        return hashlib.sha256((salt + text).encode()).digest()

    picked = {}
    for i, row in enumerate(rows):
        issue = row["instance_id"]
        if issue in exclude:
            continue
        parts = list(chunks(row))
        if len(parts) <= STEPS:
            continue
        prefix = "".join(parts[:-STEPS])
        if len(prefix.encode()) < 65536:
            continue
        key = priority("trial/" + str(i))
        if issue not in picked or key < picked[issue][0]:
            picked[issue] = (key, i, [prefix, *parts[-STEPS:]])
    unique = sorted(picked, key=lambda x: priority("issue/" + x))
    return unique, picked


def build():
    unique, picked = select(load())
    chosen = unique[:ISSUES]
    assert len(chosen) == ISSUES
    records = [picked[s][2] for s in chosen]
    assert len({"".join(r) for r in records}) == ISSUES
    json_out(ROOT / "episodes.json", records)
    json_out(ROOT / "sources.json", [[s, picked[s][1]] for s in chosen])
    manifest = {
        "source": URL,
        "sha256": DIGEST,
        "eligible_issues": len(unique),
        "steps": STEPS,
        "minimum_seed_bytes": 65536,
        "source_ids_sha256": digest(ROOT / "sources.json"),
        "text_sha256": digest(ROOT / "episodes.json"),
        "all": describe_lengths(records),
        "timed": describe_lengths(records[:TIMED]),
    }
    if MANIFEST.exists():
        assert json.loads(MANIFEST.read_bytes()) == manifest
    else:
        json_out(MANIFEST, manifest)
    print(json.dumps(manifest, indent=2))


def episodes():
    source = json.loads(MANIFEST.read_bytes())
    assert digest(ROOT / "episodes.json") == source["text_sha256"]
    assert digest(ROOT / "sources.json") == source["source_ids_sha256"]
    data = json.loads((ROOT / "episodes.json").read_bytes())
    assert len(data) == ISSUES and all(len(row) == STEPS + 1 for row in data)
    assert source["all"] == describe_lengths(data)
    assert source["timed"] == describe_lengths(data[:TIMED])
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("describe", "build"))
    if not __debug__:
        raise RuntimeError("Use checks")
    if ap.parse_args().op == "describe":
        describe()
    else:
        build()

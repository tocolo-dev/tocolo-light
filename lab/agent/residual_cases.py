"""Keep selection of the third coding-issue set independent of labeling."""

import argparse
import json

import confirm_inputs
import traces
import truth
from build import digest
from cache_lab import json_out
from traces import HERE, ISSUES, STEPS, TIMED

ROOT = traces.ROOT / "residual"
MANIFEST = HERE / "reserve.json"
PINS = HERE / "reserve_truth.json"


def paths(i, timed=False):
    return ROOT / f"{'timed' if timed else 'all'}-{i}.json"


def pin(path, data):
    if path.exists():
        assert data == json.loads(path.read_bytes())
    else:
        json_out(path, data)


def selection():
    first = traces.episodes()
    second = confirm_inputs.episodes()
    used = {s for s, _ in json.loads((traces.ROOT / "sources.json").read_bytes())}
    prior = json.loads((confirm_inputs.ROOT / "sources.json").read_bytes())
    eligible, pick = traces.select(
        traces.load(confirm_inputs.SOURCE, 78471672, confirm_inputs.SHA),
        exclude=used,
        salt="Light-replay-2/",
    )
    assert prior == [[s, pick[s][1]] for s in eligible[:ISSUES]]
    used.update(s for s, _ in prior)
    chosen = eligible[ISSUES : 2 * ISSUES]
    assert len(used) == ISSUES * 2 and len(chosen) == ISSUES and used.isdisjoint(chosen)
    data = [pick[s][2] for s in chosen]
    assert len({"".join(x) for x in first + second + data}) == 3 * ISSUES
    json_out(ROOT / "episodes.json", data)
    json_out(ROOT / "sources.json", [[s, pick[s][1]] for s in chosen])
    pin(
        MANIFEST,
        {
            "source": confirm_inputs.URL,
            "sha256": confirm_inputs.SHA,
            "prior": digest(confirm_inputs.MANIFEST),
            "skip": ISSUES,
            "steps": STEPS,
            "minimum_seed_bytes": 65536,
            "source_ids_sha256": digest(ROOT / "sources.json"),
            "text_sha256": digest(ROOT / "episodes.json"),
            "all": traces.describe_lengths(data),
            "timed": traces.describe_lengths(data[:TIMED]),
        },
    )
    print("checked three disjoint sets of", ISSUES, "issues each", flush=True)


def episodes():
    spec = json.loads(MANIFEST.read_bytes())
    assert spec["prior"] == digest(confirm_inputs.MANIFEST)
    assert spec["source_ids_sha256"] == digest(ROOT / "sources.json")
    assert spec["text_sha256"] == digest(ROOT / "episodes.json")
    data = json.loads((ROOT / "episodes.json").read_bytes())
    assert traces.describe_lengths(data) == spec["all"]
    assert traces.describe_lengths(data[:TIMED]) == spec["timed"]
    return data


def metadata(i):
    truth.verify(i)
    return {
        "encoders": digest(HERE / "truth.json"),
        "corpus": digest(MANIFEST),
        "reference": digest(ROOT / f"reference-{i}.json"),
        "all": digest(paths(i)),
        "timed": digest(paths(i, True)),
    }


def verify(i):
    assert metadata(i) == json.loads(PINS.read_bytes())[str(i)]
    return json.loads((ROOT / f"reference-{i}.json").read_bytes())


def label(jobs):
    data = episodes()
    for i in truth.MODELS:
        labels = truth.sequences(i, data, jobs)
        json_out(ROOT / f"reference-{i}.json", labels)
        records = [[x, y[0][0]] for x, y in zip(data, labels, strict=True)]
        json_out(paths(i), records)
        json_out(paths(i, True), records[:TIMED])
        print("verified", i, len(labels) * (STEPS + 1), flush=True)
    pin(PINS, {str(i): metadata(i) for i in truth.MODELS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("select", "label"))
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = p.parse_args()
    if args.op == "select":
        selection()
    else:
        label(args.jobs)

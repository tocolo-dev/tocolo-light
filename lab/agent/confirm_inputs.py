"""Reserve distinct issues from a second shard. Do not inspect labels here."""

import json

import traces
from build import digest
from cache_lab import json_out

HERE = traces.HERE
ROOT = traces.ROOT / "confirmation"
SOURCE = traces.ROOT / "openhands-1.parquet"
SHA = "64a5d435b777a47e2544de1cc3bf61e5452bab1237fc43e70220e13f2f901516"
URL = traces.URL.replace("00000-of", "00001-of")
MANIFEST = HERE / "confirm.json"


def build():
    previous = traces.episodes()
    used = {s for s, _ in json.loads((traces.ROOT / "sources.json").read_bytes())}
    eligible, pick = traces.select(
        traces.load(SOURCE, 78471672, SHA), exclude=used, salt="Light-replay-2/"
    )
    print(len(eligible), "additional eligible issues", flush=True)
    assert len(eligible) >= traces.ISSUES
    chosen = eligible[: traces.ISSUES]
    assert used.isdisjoint(chosen)
    data = [pick[s][2] for s in chosen]
    assert len({"".join(x) for x in previous + data}) == 2 * traces.ISSUES
    json_out(ROOT / "episodes.json", data)
    json_out(ROOT / "sources.json", [[s, pick[s][1]] for s in chosen])
    meta = {
        "source": URL,
        "sha256": SHA,
        "exclude": digest(traces.MANIFEST),
        "eligible_issues": len(eligible),
        "steps": traces.STEPS,
        "minimum_seed_bytes": 65536,
        "source_ids_sha256": digest(ROOT / "sources.json"),
        "text_sha256": digest(ROOT / "episodes.json"),
        "all": traces.describe_lengths(data),
        "timed": traces.describe_lengths(data[: traces.TIMED]),
    }
    if MANIFEST.exists():
        assert json.loads(MANIFEST.read_bytes()) == meta
    else:
        json_out(MANIFEST, meta)
    print(json.dumps(meta, indent=2))


def episodes():
    meta = json.loads(MANIFEST.read_bytes())
    assert meta["exclude"] == digest(traces.MANIFEST)
    assert meta["text_sha256"] == digest(ROOT / "episodes.json")
    assert meta["source_ids_sha256"] == digest(ROOT / "sources.json")
    data = json.loads((ROOT / "episodes.json").read_bytes())
    assert traces.describe_lengths(data) == meta["all"]
    assert traces.describe_lengths(data[: traces.TIMED]) == meta["timed"]
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    build()

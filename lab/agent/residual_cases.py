"""Freeze successive sets of new coding issues before opening their labels."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import confirm_inputs
import traces
import truth
from build import digest
from cache_lab import json_out
from traces import HERE, ISSUES, STEPS, TIMED


def pin(path, data):
    if path.exists():
        assert data == json.loads(path.read_bytes())
    else:
        json_out(path, data)


@dataclass(frozen=True)
class Issues:
    root: Path
    manifest: Path
    pins: Path
    timed: int
    previous: "Issues | None" = None

    def paths(self, i, timed=False):
        return self.root / f"{'timed' if timed else 'all'}-{i}.json"

    @property
    def prior(self):
        return self.previous.manifest if self.previous else confirm_inputs.MANIFEST

    def selection(self):
        first = traces.episodes()
        second = confirm_inputs.episodes()
        used = {s for s, _ in json.loads((traces.ROOT / "sources.json").read_bytes())}
        eligible, pick = traces.select(
            traces.load(confirm_inputs.SOURCE, 78471672, confirm_inputs.SHA),
            exclude=used,
            salt="Light-replay-2/",
        )
        history = first + second
        folders = [confirm_inputs.ROOT]
        if self.previous:
            history += self.previous.episodes()
            folders.append(self.previous.root)
        for j, folder in enumerate(folders):
            prior = json.loads((folder / "sources.json").read_bytes())
            sample = eligible[j * ISSUES : (j + 1) * ISSUES]
            assert prior == [[s, pick[s][1]] for s in sample]
            used.update(s for s, _ in prior)
        skip = len(folders) * ISSUES
        chosen = eligible[skip : skip + ISSUES]
        assert len(used) == len(history) == skip + ISSUES
        assert len(chosen) == ISSUES and used.isdisjoint(chosen)
        data = [pick[s][2] for s in chosen]
        assert len({"".join(x) for x in history + data}) == skip + 2 * ISSUES
        json_out(self.root / "episodes.json", data)
        json_out(self.root / "sources.json", [[s, pick[s][1]] for s in chosen])
        pin(
            self.manifest,
            {
                "source": confirm_inputs.URL,
                "sha256": confirm_inputs.SHA,
                "prior": digest(self.prior),
                "skip": skip,
                "steps": STEPS,
                "minimum_seed_bytes": 65536,
                "source_ids_sha256": digest(self.root / "sources.json"),
                "text_sha256": digest(self.root / "episodes.json"),
                "all": traces.describe_lengths(data),
                "timed": traces.describe_lengths(data[: self.timed]),
            },
        )
        print("checked", len(history) + len(data), "distinct issues", flush=True)

    def episodes(self):
        spec = json.loads(self.manifest.read_bytes())
        assert spec["prior"] == digest(self.prior)
        assert spec["source_ids_sha256"] == digest(self.root / "sources.json")
        assert spec["text_sha256"] == digest(self.root / "episodes.json")
        data = json.loads((self.root / "episodes.json").read_bytes())
        assert traces.describe_lengths(data) == spec["all"]
        assert traces.describe_lengths(data[: self.timed]) == spec["timed"]
        return data

    def metadata(self, i):
        truth.verify(i)
        return {
            "encoders": digest(HERE / "truth.json"),
            "corpus": digest(self.manifest),
            "reference": digest(self.root / f"reference-{i}.json"),
            "all": digest(self.paths(i)),
            "timed": digest(self.paths(i, True)),
        }

    def verify(self, i):
        assert self.metadata(i) == json.loads(self.pins.read_bytes())[str(i)]
        return json.loads((self.root / f"reference-{i}.json").read_bytes())

    def label(self, jobs):
        data = self.episodes()
        for i in truth.MODELS:
            labels = truth.sequences(i, data, jobs)
            json_out(self.root / f"reference-{i}.json", labels)
            records = [[x, y[0][0]] for x, y in zip(data, labels, strict=True)]
            json_out(self.paths(i), records)
            json_out(self.paths(i, True), records[: self.timed])
            print("verified", i, len(labels) * (STEPS + 1), flush=True)
        pin(self.pins, {str(i): self.metadata(i) for i in truth.MODELS})


THIRD = Issues(
    traces.ROOT / "residual", HERE / "reserve.json", HERE / "reserve_truth.json", TIMED
)
FOURTH = Issues(
    traces.ROOT / "repetition",
    HERE / "warning.json",
    HERE / "warning_truth.json",
    ISSUES,
    THIRD,
)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("select", "label"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--fourth", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = p.parse_args()
    draw = FOURTH if args.fourth else THIRD
    if args.op == "select":
        draw.selection()
    else:
        draw.label(args.jobs)

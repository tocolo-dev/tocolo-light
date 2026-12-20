"""Independent references for the paired serialization studies and archival texts."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType

import adapt_labels
import language_cases as cases
import numpy as np
import truth
from adapt_inputs import read
from build import digest
from cache_lab import json_out
from language_cases import BASE, FORMATS
from residual_cases import pin
from traces import HERE, ISSUES, TIMED
from truth import MODELS


@dataclass(frozen=True)
class References:
    cases: ModuleType
    plan: Path
    prefix: str
    timed: bool = False

    def pins(self, key):
        return HERE / (self.prefix + "_" + key + ".json")

    def reference(self, key, i):
        return self.cases.ROOT / key / f"reference-{i}.json"

    def episode_file(self, key, i, timed=False):
        if timed and not self.timed:
            raise ValueError("no timing subset")
        name = "timed" if timed else "all"
        return self.cases.ROOT / key / f"{name}-{i}.json"

    def meta(self, key, i):
        truth.verify(i)
        info = {
            "selection": digest(self.plan),
            "encoders": digest(HERE / "truth.json"),
            "corpus": digest(self.cases.META),
            "profile": i,
            "reference": digest(self.reference(key, i)),
        }
        if key in FORMATS:
            info.update(steps=self.cases.STEPS, all=digest(self.episode_file(key, i)))
            if self.timed:
                info["timed"] = digest(self.episode_file(key, i, True))
        return info

    def verify(self, key, i):
        assert read(self.pins(key))[str(i)] == self.meta(key, i)
        data = read(self.reference(key, i))
        if key in FORMATS:
            assert len(data) == ISSUES and all(
                len(x) == self.cases.STEPS + 1 for x in data
            )
        else:
            entry = self.cases.meta()["suites"][key]
            assert len(data) == entry["cases"] and min(data) > 0
            if key != "xquad":
                file = BASE / key / "labels.tsv"
                assert digest(file) == entry["source"]["labels.tsv"]
                keep = read(self.cases.ROOT / key / "kept.json")
                earlier = np.loadtxt(file, usecols=(i,), dtype="i8")
                np.testing.assert_array_equal(data, earlier[keep], err_msg=f"{key}/{i}")
        return data

    def label(self, key, jobs):
        if key in FORMATS:
            data = self.cases.episodes(key)
        else:
            data = self.cases.documents(key)
        info = {}
        for i in MODELS:
            truth.verify(i)
            if key in FORMATS:
                labels = truth.sequences(i, data, jobs)
                assert len(labels) == ISSUES and all(
                    len(x) == self.cases.STEPS + 1 for x in labels
                )
                pairs = [[d, r[0][0]] for d, r in zip(data, labels, strict=True)]
                json_out(self.episode_file(key, i), pairs)
                if self.timed:
                    json_out(self.episode_file(key, i, True), pairs[:TIMED])
            else:
                block = max(16, len(data) // (jobs * 8))
                batches = [data[n : n + block] for n in range(0, len(data), block)]
                with ProcessPoolExecutor(max_workers=jobs) as pool:
                    labels = [
                        x
                        for b in pool.map(partial(adapt_labels.count, i), batches)
                        for x in b
                    ]
                assert len(labels) == len(data)
            json_out(self.reference(key, i), labels)
            info[str(i)] = self.meta(key, i)
            print("labeled", key, i, len(data), flush=True)
        # The two Qwen references agree throughout the coding replays.
        # This is a property of those texts. Check each language separately.
        if key in FORMATS:
            assert info["10"]["reference"] == info["11"]["reference"]
            assert len({m["reference"] for m in info.values()}) == 4
        else:
            refs = [read(self.reference(key, i)) for i in (10, 11)]
            differing = sum(a != b for a, b in zip(*refs, strict=True))
            assert len({m["reference"] for m in info.values()}) == 4 + int(
                differing > 0
            )
            print(key, "Qwen count differences", differing, flush=True)
        pin(self.pins(key), info)
        for i in MODELS:
            self.verify(key, i)
        print("checked", key, flush=True)


PREVIOUS = References(cases, HERE / "LANGUAGE.md", "language")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key")
    p.add_argument("--prospect", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    study = PREVIOUS
    if args.prospect:
        import prospect_cases as final

        study = References(final, final.PLAN, "prospect", True)
    names = (*FORMATS, *study.cases.SUITES)
    if args.key and args.key not in names:
        p.error("invalid key")
    for key in (args.key,) if args.key else names:
        study.label(key, args.jobs)

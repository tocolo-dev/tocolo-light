"""Matched profile and workload comparisons shared by the later draws."""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import energy
import numpy as np
from accuracy import bootstrap
from build import digest
from cache_lab import OUT, PILOT, REPORT, csv_out, json_out
from first_pass import meter, once
from isolated import SingleGate
from labels import EXACT, PROFILES, model
from report import stats, time_summary


@dataclass(frozen=True)
class Study:
    root: Path
    exe: Path
    groups: tuple[str, ...]
    methods: tuple[str, ...]
    path: Callable[..., Path]
    comparisons: tuple[str, ...]
    isolated: int = 128
    repeat: int = 2
    pressure: tuple[int, ...] = (0, 8, 32)
    gap_ms: int = 0

    def predict(self, files, i):
        result = {}
        for k in self.methods:
            with energy.worker(str(self.exe), files, k + ":" + model(i)) as (_, n, cmd):
                values = np.asarray(cmd(k, 0), dtype=np.int64)
            assert values.shape == (n,)
            result[k] = values
        if "sampled" in self.methods:
            with energy.worker(str(self.exe), files, "all:" + model(i)) as (_, n, cmd):
                flags = np.asarray(cmd("fallback", 0), dtype=np.int64)
                assert flags.shape == (n,) and set(flags) <= {0, 1}
                np.testing.assert_array_equal(cmd("sampled", 0), result["sampled"])
            result["fallback"] = flags
        return result

    def answers(self, i, g):
        with np.load(self.root / f"{i}.npz") as data:
            j = self.groups.index(g)
            a, b = data["edges"][j : j + 2]
            keys = ("y", *self.methods)
            if "sampled" in self.methods:
                keys += ("fallback",)
            return {k: data[k][a:b] for k in keys}

    def errors(self):
        summary, profiles = [], []
        intervals = {}
        for g in self.groups:
            blocks = [self.answers(i, g) for i in EXACT]
            truth = np.stack([b["y"] for b in blocks])
            estimates = {k: np.stack([b[k] for b in blocks]) for k in self.methods}
            n = truth.shape[1]
            ids = json.loads(self.path(g).with_name(g + "-ids.json").read_bytes())
            assert len(ids) == n
            intervals[g] = bootstrap(g, truth, estimates, ids, self.comparisons)
            for k, z in estimates.items():
                rows = []
                for j, i in enumerate(EXACT):
                    rows.append(
                        dict(
                            group=g,
                            method=k,
                            n=n,
                            profile=i,
                            family=PROFILES[i][0],
                            **stats(truth[j], z[j]),
                        )
                    )
                if "sampled" in self.methods:
                    for row, block in zip(rows, blocks, strict=True):
                        row["exact_fallback"] = (
                            int(block["fallback"].sum()) if k == "sampled" else ""
                        )
                profiles.extend(rows)
                passed = sum(20 * r["absolute"] <= r["tokens"] for r in rows)
                summary.append(
                    dict(
                        group=g,
                        method=k,
                        n=n,
                        profiles=len(EXACT),
                        under5_cells=passed,
                        worst=max(r["wape"] for r in rows),
                        **stats(truth, z),
                    )
                )
        csv_out(self.root.name + "_profiles.csv", profiles)
        csv_out(self.root.name + "_accuracy.csv", summary)
        json_out(REPORT / (self.root.name + "_intervals.json"), intervals)

    def sources(self):
        rows, extremes = [], []
        for g in self.groups:
            texts = json.loads(self.path(g).read_bytes())
            sources = np.array(
                [x[0] for x in json.loads(self.path(g, True).read_bytes())]
            )
            blocks = [self.answers(i, g) for i in EXACT]
            y = np.stack([b["y"] for b in blocks])
            for k in self.comparisons:
                z = np.stack([b[k] for b in blocks])
                delta = z - y
                # Preserve only the source category and magnitudes of the worst
                # misses, never a text, source record ID or file name.
                for direction, pos in (
                    ("under", delta.argmin()),
                    ("over", delta.argmax()),
                ):
                    a, b = np.unravel_index(pos, y.shape)
                    extremes.append(
                        {
                            "group": g,
                            "method": k,
                            "direction": direction,
                            "source": sources[b],
                            "profile": EXACT[a],
                            "size": len(texts[b].encode()),
                            "truth": y[a, b],
                            "estimate": z[a, b],
                            "compact": blocks[a]["compact"][b],
                            "segmented": blocks[a]["segmented"][b],
                        }
                    )
                for src in sorted(set(sources)):
                    ix = sources == src
                    rows.append(
                        dict(
                            group=g,
                            source=src,
                            n=int(ix.sum()),
                            method=k,
                            **stats(y[:, ix], z[:, ix]),
                        )
                    )
        csv_out(self.root.name + "_sources.csv", rows)
        csv_out(self.root.name + "_extremes.csv", extremes)

    def individual(self, files, i, order, truth, sequence):
        times = {}
        for k in order:
            with energy.worker(str(self.exe), files, k + ":" + model(i)) as (_, n, cmd):
                assert n == self.isolated
                result = {str(mib): cmd("burst", 256 + mib) for mib in sequence}
                assert all(len(v) == n and min(v) >= 0 for v in result.values())
                np.testing.assert_array_equal(cmd(k, 0), truth[k][:n])
                times[k] = result
        return {"times": times}

    def run(self, single, report, spec, *, output=REPORT, length_batch=1):
        assert spec == json.loads((self.root / "manifest.json").read_bytes())
        assert length_batch == spec.get("length_batch", 1) and length_batch >= 1
        gate = read = None
        if not report:
            if not single:
                read = meter()
            gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
        kind = "isolated" if single else "first"
        pairs = [(g, i) for g in self.groups for i in PILOT]
        trials = {(g, i): [] for g, i in pairs}
        repeats = len(self.methods) * (1 if single else self.repeat)
        for index in range(repeats):
            at = (3 * index) % len(pairs)
            for g, i in pairs[at:] + pairs[:at]:
                shift = (index + PILOT.index(i)) % len(self.methods)
                order = list(self.methods[shift:] + self.methods[:shift])
                position = (index + PILOT.index(i)) % len(self.pressure)
                sequence = list(self.pressure[position:] + self.pressure[:position])
                file = self.path(g)
                if single:
                    texts = json.loads(file.read_bytes())[: self.isolated]
                    file = self.root / f"inputs/{g}.json"
                    if not report:
                        json_out(file, texts)
                    assert json.loads(file.read_bytes()) == texts
                dest = self.root / kind / f"{g}-{i}-{index}.json"
                job = {
                    "group": g,
                    "profile": i,
                    "index": index,
                    "order": order,
                    "sequence": sequence if single else [64],
                    "binary": spec["binary"],
                    "input": digest(file),
                    "manifest": digest(self.root / "manifest.json"),
                }
                if not dest.exists():
                    assert not report
                    truth = self.answers(i, g)
                    if single:
                        result = gate.run(
                            lambda file=file, i=i, order=order, truth=truth, sequence=sequence: (
                                self.individual([file], i, order, truth, sequence)
                            )
                        )
                    else:
                        result = gate.run(
                            lambda file=file, i=i, order=order, truth=truth: once(
                                [file],
                                i,
                                order,
                                truth,
                                read,
                                self.exe,
                                gap_ms=self.gap_ms,
                                length_batch=length_batch,
                            )
                        )
                    json_out(dest, dict(job=job, **result))
                    print("accepted", kind, g, i, index, flush=True)
                row = json.loads(dest.read_bytes())
                assert row["job"] == job
                trials[g, i].append(row["times" if single else "results"])
        rows = []
        for (g, i), data in trials.items():
            t = self.answers(i, g)
            for k in self.methods:
                identity = {
                    "group": g,
                    "profile": i,
                    "model": model(i),
                    "method": k,
                    "rotations": len(data),
                }
                if single:
                    for mib in self.pressure:
                        values = np.median([r[k][str(mib)] for r in data], axis=0)
                        rows.append(
                            dict(
                                **identity,
                                mib=mib,
                                n=self.isolated,
                                mean_ns=round(float(values.mean()), 4),
                                median_ns=np.median(values),
                                p95_ns=np.quantile(values, 0.95, method="higher"),
                            )
                        )
                else:
                    acc = stats(t["y"], t[k])
                    if length_batch > 1:
                        reps = length_batch if k == "bytes4" else 1
                        identity["first_reps"] = reps
                        assert all(
                            r[k][phase]["reps"] == reps
                            for r in data
                            for phase in ("first", "pressure")
                        )
                    rows.append(
                        dict(
                            **identity,
                            wape=acc["wape"],
                            n=len(t["y"]),
                            **time_summary(data, k),
                        )
                    )
        csv_out(self.root.name + "_" + kind + ".csv", rows, output)

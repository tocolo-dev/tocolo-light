"""Audit the private crates, summarize their sizes and stage six readable samples."""

import argparse
import json
import platform
import statistics
import tempfile
from pathlib import Path

import small_benchmark as bench
import small_meter
import small_package as pkg
import small_reuse
from energy import digest, worker
from small_package import FAMILIES, METHODS, ROOT, TRIO

REPORT = ROOT / "docs/small.json"
SAMPLES = ROOT / "dist/research/small"
MIB = 1 << 20


def blocks():
    # Count the generic research modules separately. They retain experiments
    # and type parameters absent from the specialized, single-family builds.
    def count(name, *regions):
        lines = (ROOT / "lab" / name).read_text().splitlines()
        return sum(
            bool(s.strip()) and not s.lstrip().startswith("//")
            for lo, hi in regions
            for s in lines[lo - 1 : hi]
        )

    return {
        "boundary.rs:1-180": count("boundary.rs", (1, 180)),
        "fold.rs:1-13,78-218": count("fold.rs", (1, 13), (78, 218)),
        "multirate.rs:1-163": count("multirate.rs", (1, 163)),
        "selective.rs:1-44": count("selective.rs", (1, 44)),
    }


def example():
    """Trace two equal-length inputs through the frozen Direct lookup."""
    texts = ["red blue", "red car!"]
    raw = pkg.parameters("o200k", ("direct",), "dense")["direct.bin"]
    with tempfile.TemporaryDirectory(dir=pkg.OUT) as home:
        path = Path(home) / "example.json"
        path.write_text(json.dumps(texts))
        with worker(str(bench.study.EXE), [path], "exact:" + bench.model(0)) as (
            _,
            _,
            call,
        ):
            ref = call("regular", 0)
            predicted = call("direct4", 0)
    rows = {}
    for text, goal, result in zip(texts, ref, predicted, strict=True):
        padded = b"\xff" + text.encode()
        triples = [padded[i : i + 3] for i in range(0, len(text), 2)]
        units = [raw[int.from_bytes(key, "little")] - 64 for key in triples]
        assert result == (sum(units) + 32) // 64
        rows[text] = {"units": units, "direct": result, "reference": goal}
    return rows


def compare():
    d = json.loads(pkg.REPORT.read_bytes())
    groups = {**d["validation"], **{g: d[g] for g in bench.study.GROUPS}}
    assert list(groups) == list(bench.GROUPS)
    out = {}
    for mode, (key, _, _) in METHODS.items():
        rows = [g["methods"][key] for g in groups.values()]
        observed = {
            g: {f: v["methods"] for f, v in t.items()} for g, t in d["timings"].items()
        }
        costs = {}
        for g, families in observed.items():
            entries = list(families.values())
            speed = [v["regular"]["ns"] / v[key]["ns"] for v in entries]
            costs[g] = {
                "timed": len(entries),
                "pass_both": sum(
                    x >= 10 and v[key]["wape"] <= 5
                    for x, v in zip(speed, entries, strict=True)
                ),
                "pass_speed": sum(x >= 10 for x in speed),
                "wape": groups[g]["methods"][key]["wape"],
                **d["summaries"][g][key],
                "instructions": statistics.median(
                    v[key]["instructions"] for v in entries
                ),
            }
        out[mode] = {
            "mean_workload_wape": round(statistics.mean(q["wape"] for q in rows), 6),
            "max_family_wape": max(q["max_wape"] for q in rows),
            "pass_accuracy": sum(q["families_under_5"] for q in rows),
            "accuracy_checks": len(rows) * len(FAMILIES),
            "pass_both": sum(p["pass_both"] for p in costs.values()),
            "timed": sum(p["timed"] for p in costs.values()),
            "timings": costs,
        }
    return out


def load(family, modes, layout):
    dest = bench.locations(family, modes, layout)
    row = json.loads((dest / "size.json").read_bytes())
    assert row.pop("sources") == bench.sources()
    path = dest / row["filename"]
    assert digest(path) == row["sha256"] and path.stat().st_size == row["archive"]
    if "client" in row:
        assert digest(dest / "check") == row["client"]
    assert 0 < row["data"] < row["checkout"]
    return row


def samples():
    # The generated directories are private working examples. Never overwrite
    # edits in an earlier copy. Compare every source to the measured archive.
    import tarfile

    index = [
        "# Tocolo Light standalone examples",
        "",
        "Each folder builds offline for the o200k family. Start with Selective.",
        "Open a method to see the scorer, or the API to see the caller interface.",
        "Runtime lines include both files. The build script and tests are separate.",
        "",
        "| Method | Interface | Runtime lines | Source tree | Cargo download |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for modes in bench.MAIN:
        row = load("o200k", modes, "packed")
        dest = bench.locations("o200k", modes, "packed")
        slug = "+".join(modes)
        source = SAMPLES / slug
        if not source.exists():
            pkg.prepare(source, "o200k", modes)
        with tarfile.open(dest / row["filename"]) as archive:
            for member in archive:
                name = Path(member.name).relative_to(Path(row["filename"]).stem)
                if name == Path("Cargo.toml"):
                    continue
                if name == Path("Cargo.toml.orig"):
                    name = Path("Cargo.toml")
                assert (source / name).read_bytes() == archive.extractfile(
                    member
                ).read(), name
        name = " + ".join(m.title() for m in modes)
        lines = row["lines"]["scorer"] + row["lines"]["api"]
        index.append(
            f"| [{name}]({slug}/src/score.rs) | [API]({slug}/src/lib.rs) | {lines} | "
            f"{row['checkout'] / MIB:.2f} MiB | {row['archive'] / MIB:.2f} MiB |"
        )
        print(slug, source, flush=True)
    index.extend(
        [
            "",
            "Run a package test from this folder with",
            "`cargo test --release --offline --locked --manifest-path selective/Cargo.toml`.",
            "The [comparison](../../../docs/small.md) explains which code and data are shared.",
            "",
        ]
    )
    guide = SAMPLES / "README.md"
    text = "\n".join(index)
    if guide.exists():
        assert guide.read_text() == text
    else:
        guide.write_text(text)


def packages():
    sections = {}
    checked = 0
    sizes = {g: bench.inputs(g)[1] for g in (*bench.GROUPS, "edges")}
    count = 0
    earlier = json.loads(bench.DOC.read_bytes())["experimental_tables"]
    for family, modes, layout in bench.jobs():
        slug = "+".join(modes)
        row = load(family, modes, layout)
        count += 1
        if layout != "compact":
            core = 0
            if "direct" in modes:
                core += earlier["direct8"]["per_family_bytes"]
            if set(modes).intersection(TRIO):
                core += earlier["corrected8"]["per_family_bytes"]
            if {"selective", "balanced"}.intersection(modes):
                core += 4 * MIB
            assert row["live_tables"] == core + 2 * 128 + pkg.SCALARS
        assert row["checked"] == sum(sizes.values()) * len(modes)
        checked += row["checked"]
        sections.setdefault(layout, {}).setdefault(slug, {})[family] = row

    ranges = {}
    for layout in ("packed", "compact"):
        ranges[layout] = {}
        for modes in bench.MAIN:
            slug = "+".join(modes)
            data = sections[layout][slug]
            assert set(data) == set(FAMILIES)
            assert all(
                row["lines"] == data["o200k"]["lines"]
                and row["live_tables"] == data["o200k"]["live_tables"]
                for row in data.values()
            )
            rows = {}
            for k in ("checkout", "archive", "live_tables", "consumer"):
                values = [entry[k] for entry in data.values()]
                rows[k] = {
                    "min": min(values),
                    "median": statistics.median(values),
                    "max": max(values),
                    "total": sum(values),
                }
            ranges[layout][slug] = rows

    for family in FAMILIES:
        for layout in ("packed", "compact"):
            data = sections[layout]
            for mode in ("balanced", "+".join(TRIO)):
                assert data[mode][family]["data"] == data["selective"][family]["data"]
    return {
        "packages": count,
        "predictions_replayed": checked,
        "texts": sizes,
        "ranges": ranges,
        "artifacts": sections,
    }


def report(cpu):
    bench.frozen()
    reuse = json.loads(small_reuse.RESULT.read_bytes())
    assert reuse.pop("inputs") == bench.sources()
    assert reuse["source"] == digest(Path(small_reuse.__file__))
    metrics = small_meter.summarize()
    assert metrics == json.loads((small_meter.METER / "summary.json").read_bytes())
    return {
        "reference": bench.frozen()["reference"],
        "environment": {
            "machine": platform.machine(),
            "macos": platform.mac_ver()[0],
            "cpu": cpu or bench.run(ROOT, "sysctl", "-n", "machdep.cpu.brand_string"),
            "cargo": bench.run(ROOT, "cargo", "-V"),
            "rustc": bench.run(ROOT, "rustc", "-V"),
            "cross_checked": bench.TARGETS,
        },
        "inputs": bench.sources(),
        "audit": digest(Path(__file__)),
        "generic_module_sloc": blocks(),
        "example": example(),
        "decision": compare(),
        "shared_table_test": reuse,
        **packages(),
        "meter": metrics,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--samples", action="store_true")
    cli.add_argument("--cpu", help="Verified CPU model if sysctl is unavailable")
    args = cli.parse_args()
    if args.samples:
        samples()
        return
    body = json.dumps(report(args.cpu), indent=2) + "\n"
    if args.check:
        assert REPORT.read_text() == body
    else:
        REPORT.write_text(body)
    print(REPORT)


if __name__ == "__main__":
    main()

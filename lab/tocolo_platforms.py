"""Run the same benchmarks in Rust and Node, then verify against both Python wheels."""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path

import tokenx
from profiles import BASE, PROFILES, REF, ROOT
from tocolo_cost import (
    BUDGET,
    LAB,
    MODES,
    OUT,
    TRIALS,
    datasets,
    local_wheels,
    read,
    wape,
)


def rust():
    directory = OUT / "native"
    directory.mkdir(exist_ok=True)
    manifest = directory / "Cargo.toml"
    manifest.write_text(f"""[package]
name = "paired-bench"
version = "0.0.0"
edition = "2024"
publish = false
[workspace]
[[bin]]
name = "paired-bench"
path = {json.dumps(str(ROOT / "lab/tocolo_cost.rs"))}
[dependencies]
tocolo-light = {{path = {json.dumps(str(ROOT))}}}
tocolo = {{path = {json.dumps(str(REF))}, default-features = false, features = ["bundled-openai","portable-spm","fs","simd"]}}
serde_json = "1"
[profile.release]
lto = "thin"
strip = "symbols"
""")
    # Cargo must add the two local packages. Check that it reused the pinned registry packages.
    shutil.copyfile(REF / "Cargo.lock", directory / "Cargo.lock")
    target = directory / "target"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_NET_OFFLINE="true")
    subprocess.run(
        ["cargo", "metadata", "--offline", "--format-version", "1"],
        cwd=directory,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )

    def dependencies(root):
        packages = tomllib.loads((root / "Cargo.lock").read_text())["package"]
        return {
            (p["name"], p["version"], p["source"], p.get("checksum"))
            for p in packages
            if "source" in p
        }

    if dependencies(directory) - dependencies(REF):
        raise ValueError("Unpinned dependency in the joint Rust build")
    subprocess.run(
        ["cargo", "build", "--release", "--offline", "--locked"],
        cwd=directory,
        env=env,
        check=True,
    )
    return target / "release/paired-bench"


def node(directory, version):
    for name in ("package.json", "package-lock.json"):
        shutil.copyfile(REF / "bindings/node" / name, directory / name)
    subprocess.run(
        [
            "npm",
            "ci",
            "--offline",
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            "--no-update-notifier",
            "--logs-dir",
            str(OUT / "npm-logs"),
        ],
        cwd=directory,
        check=True,
    )
    for name, root, pattern in [
        ("regular", REF, "tocolo-native-2.1.0-*.tgz"),
        ("light", ROOT, f"tocolo-light-{version}.tgz"),
    ]:
        (kit,) = (root / "dist").glob(pattern)
        with tarfile.open(kit) as archive:
            archive.extractall(directory, filter="data")
        (directory / "package").rename(directory / name)
    kit = tokenx.TOOLS / f"tokenx-{tokenx.VERSION}.tgz"
    if hashlib.sha256(kit.read_bytes()).hexdigest() != tokenx.FILES[kit.name]:
        raise ValueError("TokenX archive does not match the release")
    with tarfile.open(kit) as archive:
        (directory / "tokenx.mjs").write_bytes(
            archive.extractfile("package/dist/index.mjs").read()
        )
    return shutil.copyfile(ROOT / "lab/tocolo_cost.mjs", directory / "bench.mjs")


def startup(data):
    """Measure a first call in a separate Node process after Node itself has loaded."""
    script = """
const kind = process.argv[1];
const path = {balanced: "./light/node.js", tokenx: "./tokenx.mjs",
              regular: "./regular/index.js", sampled: "./regular/index.js"}[kind];
const start = performance.now();
const mod = await import(path);
let counter, tokens;
if (kind === "balanced") tokens = new mod.Estimator("gpt-4o").tokens("hello world");
else if (kind === "tokenx") tokens = mod.estimateTokenCount("hello world");
else {
  counter = new mod.Counter("gpt-4o");
  tokens = kind === "regular" ? counter.textTokens("hello world")
                              : counter.estimateSampled("hello world").tokens;
}
const elapsed = performance.now() - start;
if (tokens !== 2) throw new Error("Unexpected first count");
counter?.close();
console.log(elapsed);
"""
    keys = ["balanced", "regular", "sampled", "tokenx"]
    results = {key: [] for key in keys}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        node(Path(tmp), data["light"])
        for trial in range(TRIALS):
            start = trial % len(keys)
            for key in keys[start:] + keys[:start]:
                value = subprocess.check_output(
                    ["node", "--input-type=module", "-e", script, key],
                    cwd=tmp,
                    text=True,
                )
                results[key].append(round(float(value), 5))
    (OUT / "startup.json").write_text(json.dumps(results, indent=2) + "\n")


def run(data):
    paths = []
    for name, docs, _ in datasets():
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(docs, ensure_ascii=False))
        paths.append(path)
    native = rust()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        bench = node(Path(tmp), data["light"])
        for name, command in [
            ("rust-raw", [native, *paths]),
            ("node-raw", ["node", bench, *paths]),
            (
                "node-profiles",
                [
                    "node",
                    bench,
                    "--profiles",
                    ROOT / "target/assets",
                    OUT / "python.json",
                    OUT / "english.json",
                ],
            ),
        ]:
            print("Timing", name, flush=True)
            with (OUT / f"{name}.jsonl").open("wb") as output:
                subprocess.run(command, check=True, stdout=output)


def records(name):
    with (OUT / f"{name}.jsonl").open() as lines:
        yield from map(json.loads, lines)


def medians(row):
    for key, values in row["times"].items():
        if len(values) != TRIALS or min(values) <= 0:
            raise ValueError(f"Missing timing for {key}")
        timing = {
            "wall_ns": round(statistics.median(values), 3),
            "p90_ns": round(sorted(values)[9], 3),
        }
        if "cpu" in row:
            timing["cpu_ns"] = round(statistics.median(row["cpu"][key]), 3)
            timing["passes_per_trial"] = row["repeats"][key]
        yield key, timing


def verify(data):
    import tocolo
    import tocolo_light as light

    if data["tocolo_base"] != BASE or data["light"] != light.__version__:
        raise ValueError("Stale Python results")
    published = json.loads((LAB / "tokenx/predictions.json").read_bytes())
    light_modes = [light.Estimator("gpt-4o", mode) for mode in MODES]
    with tocolo.Counter("gpt-4o") as counter:
        for (name, docs, labels), native, js in zip(
            datasets(), records("rust-raw"), records("node-raw"), strict=True
        ):
            summary = data["sets"][name]
            methods = summary["methods"]
            rows = js["checks"]
            assert len(rows) == summary["texts"] == len(docs)
            assert [r[:11] for r in rows] == native["checks"], name
            ref = [r[0] for r in rows]
            assert sum(ref) == summary["tokens"] and (labels is None or ref == labels)
            for i, (text, values) in enumerate(zip(docs, rows, strict=True)):
                counts = [counter.text_tokens(text)]
                for options in [{}, BUDGET]:
                    sample = counter.estimate_sampled(text, **options)
                    counts.extend(
                        [
                            sample["tokens"],
                            sample["sampled_bytes"],
                            int(sample["exact_fallback"]),
                        ]
                    )
                counts.extend(e.tokens(text) for e in light_modes)
                assert counts == values[:11], (name, i)
                assert values[12] == (len(text.encode("utf-16-le")) // 2 + 3) // 4
            for column, key in [(1, "sampled"), (4, "sampled1024")]:
                assert sum(r[column + 1] for r in rows) == methods[key]["scored_bytes"]
                assert sum(r[column + 2] for r in rows) == methods[key]["fallbacks"]
            for column, key in [
                (1, "sampled"),
                (4, "sampled1024"),
                *enumerate(MODES, 7),
            ]:
                assert wape([r[column] for r in rows], ref) == methods[key]["wape"]
            source = (
                "external" if name == "multilingual" else name.removeprefix("tokenx-")
            )
            if not name.endswith("KiB"):
                assert [r[11] for r in rows] == [
                    r["tokenx"] for r in published if r["set"] == source
                ]
            for m in methods.values():
                m["python"] = {
                    key: m.pop(key)
                    for key in ("wall_ns", "cpu_ns", "p90_ns", "passes_per_trial")
                }
            methods["bytes4"] = {
                "wape": wape([(len(t.encode()) + 3) // 4 for t in docs], ref)
            }
            for column, key in [(11, "tokenx"), (12, "length4")]:
                methods[key] = {"wape": wape([r[column] for r in rows], ref)}
            for lang, row in [("rust", native), ("node", js)]:
                for key, timing in medians(row):
                    methods[key][lang] = timing
            print("Matched", name, len(rows), flush=True)

    docs, labels = read("english")
    for (key, profile), row in zip(
        data["profiles"].items(), records("node-profiles"), strict=True
    ):
        assert key == row["key"]
        idx = 0 if key == "qwen3-proxy" else [p[0] for p in PROFILES].index(key)
        est = light.Estimator(profile["model"])
        assert row["checks"] == [
            [label[idx], est.tokens(doc)]
            for label, doc in zip(labels, docs, strict=True)
        ]
        profile["python"] = profile.pop("timings")
        profile["node"] = dict(medians(row))
    print("Matched all model routes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--verify-only", action="store_true", help="Verify existing raw timings"
    )
    action.add_argument(
        "--startup", action="store_true", help="Only measure first use in Node"
    )
    args = parser.parse_args()
    data = json.loads((OUT / "python.json").read_bytes())
    with local_wheels():
        if args.startup:
            startup(data)
            return
        if not args.verify_only:
            run(data)
        verify(data)
    lock = json.loads((REF / "bindings/node/package-lock.json").read_bytes())
    data.update(
        tocolo=lock["version"],
        tokenx=tokenx.VERSION,
        trials=TRIALS,
        matched_windows=BUDGET,
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        koffi=lock["packages"]["node_modules/koffi"]["version"],
    )
    (OUT / "results.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

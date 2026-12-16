"""Build pinned peers in disposable directories and time production language APIs."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tomllib

from peers import GO_SRC, OUT, SOURCES, check, summaries, write
from profiles import REF, ROOT
from tocolo_cost import LAB, MODES
from tocolo_platforms import medians, node


def go(directory):
    release = ROOT / "target/release"
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "-p",
            "tocolo-light-native",
        ],
        cwd=ROOT,
        check=True,
        env=dict(os.environ, CARGO_TARGET_DIR=str(release.parent)),
    )
    manifest = ["module cost", "go 1.23.11"]
    for name, path in [
        ("tocolo-light", ROOT / "bindings/go"),
        ("github.com/infinigence/tokenestimate", directory / GO_SRC),
        ("github.com/zlogic-libs/token-calibrator/go", directory / "calibrator/go"),
    ]:
        manifest.extend(
            [f"require {name} v0.0.0", f"replace {name} => {json.dumps(str(path))}"]
        )
    (directory / "go.mod").write_text("\n".join(manifest) + "\n")
    shutil.copyfile(ROOT / "lab/peers.go", directory / "main.go")
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    env = dict(
        os.environ,
        GOCACHE=str(ROOT / "target/check/go-cache"),
        GOWORK="off",
        GOPROXY="off",
        GOENV="off",
        GOTOOLCHAIN="local",
        CGO_ENABLED="1",
        CGO_LDFLAGS=shlex.quote(f"-L{release}"),
        **{loader: str(release)},
    )
    app = directory / "peer-go"
    subprocess.run(
        ["go", "build", "-mod=readonly", "-o", app, "."],
        cwd=directory,
        env=env,
        check=True,
    )
    return [app], env


def rust(directory):
    path = directory / "paired-rust"
    path.mkdir()
    target = OUT / "rust-target"
    shutil.copyfile(REF / "Cargo.lock", path / "Cargo.lock")
    (path / "Cargo.toml").write_text(f"""[package]
name = "peer-rust"
version = "0.0.0"
edition = "2024"
publish = false
[workspace]
[[bin]]
name = "peer-rust"
path = {json.dumps(str(ROOT / "lab/peers.rs"))}
[dependencies]
tocolo-light = {{path = {json.dumps(str(ROOT))}}}
token-calibrator = {{path = "../calibrator/rust"}}
once_cell = "=1.21.4"
serde_json = "1"
[profile.release]
lto = "thin"
strip = "symbols"
""")
    subprocess.run(
        ["cargo", "build", "--offline", "--release"],
        cwd=path,
        env=dict(os.environ, CARGO_TARGET_DIR=str(target)),
        check=True,
    )
    return [target / "release/peer-rust"], None


def javascript(directory):
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    npm = directory / "npm"
    npm.mkdir()
    bench = node(npm, version)
    compiler = ROOT / "target/typescript-5.9.3.tgz"
    check(compiler, "10e108c9cf7d5f2879053dff18515fb405abf2ccef63eaaf017d9c571687a1d3")
    with tarfile.open(compiler) as archive:
        archive.extractall(directory, filter="data")
    typescript = directory / "calibrator/ts"
    subprocess.run(
        ["node", directory / "package/bin/tsc", "--project", typescript],
        check=True,
        cwd=directory,
    )
    return ["node", bench, "--peers", typescript / "dist/index.js"], None


def validate(name, lang, result):
    profile = "kimi" if lang == "go" else "o200k"
    saved = json.loads((OUT / f"{name}-{profile}.json").read_bytes())
    texts = json.loads((OUT / f"{name}.json").read_bytes())
    counts = result["counts"]
    ref = saved["reference"]
    for k in MODES:
        assert counts[k] == saved[k], (lang, name, k)
    if "chars4" in counts:
        assert counts["chars4"] == saved["chars4"]
    if "bytes4" in counts:
        assert counts["bytes4"] == [(len(t.encode()) + 3) // 4 for t in texts]
    if lang == "node":
        src = SOURCES[name]
        earlier = json.loads((LAB / "tokenx/predictions.json").read_bytes())
        for k in ("tokenx", "length4"):
            assert counts[k] == [r[k] for r in earlier if r["set"] == src]
        assert counts["regular"] == counts["sampled"] == ref
    # Python uses ties-to-even. Other ports can differ at a rounding boundary.
    for k in ("stock", "fit"):
        diff = [abs(a - b) for a, b in zip(counts[k], saved[k], strict=True)]
        if max(diff) > 1:
            raise ValueError((lang, name, k, "Unexpected divergence", max(diff)))
    stats = {k: summaries(v, ref, saved["balanced"]) for k, v in counts.items()}
    assert set(result["times"]) == set(stats)
    for k, timing in medians(result):
        stats[k].update(timing)
    return stats


def run(directory):
    executables = {
        "go": go(directory),
        "rust": rust(directory),
        "node": javascript(directory),
    }
    versions = {
        k: subprocess.check_output(cmd, text=True).strip()
        for k, cmd in [
            ("rust", ["rustc", "--version"]),
            ("go", ["go", "version"]),
            ("node", ["node", "--version"]),
        ]
    }
    inputs = [OUT / "matrices.json", *[OUT / f"{k}.json" for k in SOURCES]]
    for i in range(1, 4):
        for lang, (command, env) in executables.items():
            raw = OUT / f"{lang}-{i}.jsonl"
            with raw.open("wb") as fh:
                subprocess.run([*command, *inputs], stdout=fh, env=env, check=True)
            with raw.open() as fh:
                sets = {
                    n: validate(n, lang, r)
                    for n, r in zip(SOURCES, map(json.loads, fh), strict=True)
                }
            write(OUT / f"{lang}-{i}.json", {"sets": sets, "version": versions[lang]})
            print(
                lang,
                i,
                {k: round(v["wall_ns"]) for k, v in sets["english"].items()},
                flush=True,
            )


def diagnostics(directory):
    """A check on three intact CJK articles and on their blank-line-delimited paragraphs."""
    import tocolo_light as light
    from peers import kimi
    from tocolo_cost import tokenx_fixtures, wape

    ref = kimi()
    names = ["cat-ja", "cat-ko", "cat-zh"]
    inputs = []
    for _, name, text, _ in tokenx_fixtures():
        if name in names:
            path = directory / f"{name}.json"
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
            write(path, [text, *paragraphs])
            inputs.append(path)
    assert [p.stem for p in inputs] == names
    app, env = go(directory)
    output = subprocess.check_output([*app, OUT / "matrices.json", *inputs], env=env)
    data = {}
    for path, row in zip(inputs, output.splitlines(), strict=True):
        docs = json.loads(path.read_bytes())
        labels = [len(ref.encode_ordinary(t)) for t in docs]
        values = json.loads(row)["counts"]
        for key in MODES:
            est = light.Estimator("kimi", key)
            assert [est.tokens(t) for t in docs] == values[key]
        r = data[path.stem] = {"tokens": labels[0], "paragraphs": len(labels) - 1}
        for key in ("balanced", "full", "estimate", "sample", "fit"):
            r[key] = [
                wape(values[key][:1], labels[:1]),
                wape(values[key][1:], labels[1:]),
            ]
        print(path.stem, r["paragraphs"], "paragraphs", flush=True)
    write(OUT / "cjk.json", data)

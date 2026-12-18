"""Measure standalone Rust sources, compressed archives and installed consumers."""

import argparse
import hashlib
import itertools
import json
import shutil
import struct
import subprocess
import tarfile
import tempfile
from functools import cache
from pathlib import Path

import energy
import numpy as np
import policy_benchmark as study
import small_package as pkg
from energy import digest, put
from language_report import read_predictions
from panel_references import model
from small_package import ALL, FAMILIES, METHODS, OUT, ROOT, TRIO

GROUPS = (*study.VALIDATE, *study.GROUPS)
SINGLES = tuple((m,) for m in ALL)
SUBSETS = tuple(s for j in range(1, 5) for s in itertools.combinations(ALL, j))
MAIN = (*SINGLES, TRIO, ALL)
INPUTS = OUT / "inputs"
CONSUMER = ROOT / "lab/small_consumer.rs"
DOC = ROOT / "docs/footprint.json"
TARGETS = ("wasm32-unknown-unknown", "x86_64-unknown-linux-gnu")


@cache
def sources():
    src = [
        ROOT / "lab/small_package.py",
        CONSUMER,
        Path(__file__),
        ROOT / "src/weights.rs",
        ROOT / "src/catalog.rs",
        ROOT / "src/v2/runs.bin",
        ROOT / "NOTICE",
        ROOT / "LICENSE",
        pkg.REPORT,
        *sorted(pkg.PARTS.glob("*.rs")),
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in src}


def edges():
    # Include all alignments at both sides of each budget, the GLM digit
    # exceptions, boundary padding, Unicode runs and breaks away from the ends.
    for n in range(1, 129):
        yield chr(n - 1) * (1 + n % 40)
    for seed in ("0", "7", "2341", " ", "東", "🎱", "\U0010ffff", "A\0😀\na12 "):
        data = (seed * (131090 // len(seed) + 1)).encode()
        for cap in (0, 128, 2048, 4096, 32768, 131072):
            for j in (-3, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9):
                yield data[: max(0, cap + j)].decode(errors="ignore")
    for seed in ("7", "!!", "2", "東", "😀"):
        for n in (4096, 8912, 131094):
            for pos in (3, 128, n // 2, n - 4):
                yield seed * pos + "x" + seed * (n - pos)
    yield ""


@cache
def inputs(group):
    if group == "edges":
        texts = list(dict.fromkeys(edges()))
        put(INPUTS / "edges.json", json.dumps(texts, ensure_ascii=False).encode())
    else:
        texts = [s for p in study.paths(group) for s in json.loads(p.read_bytes())]
    path = INPUTS / f"{group}.utf8"
    data = bytearray()
    for s in texts:
        encoded = s.encode()
        data.extend(struct.pack("<I", len(encoded)))
        data.extend(encoded)
    put(path, data)
    return path, len(texts)


@cache
def goals(group, family):
    i = FAMILIES[family]
    _, size = inputs(group)
    ops = [METHODS[m][0] for m in ALL]
    if group == "edges":
        files = [INPUTS / "edges.json"]
        with energy.worker(str(study.EXE), files, "light:" + model(i)) as (_, n, call):
            assert n == size and call("verify", 0)
            rows = np.array([call(k, 0) for k in ops], dtype="<u4")
    else:
        pred = read_predictions(
            study.DIR / f"{group}-{i}.bin",
            study.OPS,
            frozen()["parameters"][family],
            frozen()["inputs"][group],
            size,
        )
        rows = pred[[study.OPS.index(k) for k in ops]]
    path = INPUTS / f"{group}-{i}.u32"
    put(path, rows.T.tobytes())
    return path


@cache
def frozen():
    snap = study.check_frozen()
    recorded = json.loads(pkg.REPORT.read_bytes())
    assert all(snap[k] == recorded[k] for k in snap)
    return snap


def verify_intervals():
    # Independent of the mask transition code. Concatenate all triples of
    # scalar shapes. A window can start or end in the middle of any shape.
    shapes = ("A", "LC", "MCC", "HCCC")
    forms = set()
    for seq in itertools.product(shapes, repeat=3):
        word = "".join(seq)
        forms.update(word[i : i + 3] for i in range(len(word) - 2))
    kinds = np.full(256, 5, np.uint8)
    kinds[:128] = kinds[-1] = 0
    kinds[128:192] = 1
    kinds[194:224] = 2
    kinds[224:240] = 3
    kinds[240:245] = 4
    lut = np.zeros((6, 6, 6), bool)
    for form in forms:
        lut[tuple("ACLMH".index(c) for c in form)] = True
    wanted = lut[kinds, kinds[:, None], kinds[:, None, None]].ravel()
    mask = np.zeros(pkg.TRI, bool)
    for start, end in pkg.intervals():
        mask[start:end] = True
    np.testing.assert_array_equal(mask, wanted)
    return mask


def sloc(path):
    lines = path.read_text().splitlines()
    return sum(bool(t.strip()) and not t.lstrip().startswith("//") for t in lines)


def run(directory, *args):
    proc = subprocess.run(
        args,
        check=False,
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(f"{args} failed in {directory}\n{proc.stdout[-3000:]}")
    return proc.stdout.strip()


def cargo(directory, cmd, *args):
    return run(directory, "cargo", cmd, "--locked", "--offline", *args)


def manifest(directory):
    files = [p for p in directory.rglob("*") if p.is_file()]
    tables = [p for p in files if p.suffix in (".pack", ".bin")]
    lines = {
        "scorer": sloc(directory / "src/score.rs"),
        "api": sloc(directory / "src/lib.rs"),
        "build": sloc(directory / "build.rs")
        if (directory / "build.rs").exists()
        else 0,
        "tests": sloc(directory / "tests/smoke.rs"),
    }
    return {
        "lines": lines,
        "files": len(files),
        "checkout": sum(p.stat().st_size for p in files),
        "data": sum(p.stat().st_size for p in tables),
        "live_tables": sum(
            pkg.TRI if p.suffix == ".pack" else p.stat().st_size for p in tables
        ),
    }


def cases(modes):
    src = "fn choices(estimator:Estimator) -> Vec<Case> { vec![\n"
    for m in modes:
        expr = "estimator"
        if len(modes) > 1:
            expr += f".with_mode(light_text::Mode::{m.title()})"
        src += (
            f'Case{{counter:{expr},mode:"{m}",method:"{METHODS[m][1]}",'
            f"index:{ALL.index(m)}}},\n"
        )
    return src + "] }\n"


def compile_client(directory, modes):
    rlib = directory / "target/release/liblight_text.rlib"
    put(directory / "cases.rs", cases(modes).encode())
    shutil.copyfile(CONSUMER, directory / "client.rs")
    args = ["rustc", "--edition", "2024", "-C", "strip=symbols", "-O", "-Dwarnings"]
    run(directory, *args, "client.rs", "--extern", f"light_text={rlib}", "-o", "check")
    return directory / "check"


def replay(client, family, modes):
    n = 0
    for group in (*GROUPS, "edges"):
        path, size = inputs(group)
        rows = run(
            client.parent,
            client,
            "check:" + model(FAMILIES[family]),
            path,
            goals(group, family),
        )
        assert int(rows) == len(modes) * size
        n += int(rows)
    return n


def verify_build(directory, family, modes, layout, mask):
    if layout == "dense":
        return
    dense = pkg.parameters(family, modes, "dense")
    for name in ("direct.bin", "base.bin"):
        if name not in dense:
            continue
        if layout in ("zeroed", "compact"):
            (restored,) = directory.glob("tocolo-light-small-*/src/" + name)
        else:
            (restored,) = (directory / "target/release/build").rglob("out/" + name)
        data = np.frombuffer(dense[name], "u1")
        actual = np.fromfile(restored, "u1")
        if layout == "packed":
            assert digest(restored) == hashlib.sha256(dense[name]).hexdigest()
            np.testing.assert_array_equal(actual, data)
        elif layout == "compact":
            rows = np.fromfile(restored.with_name("rows.bin"), "<u4")
            keys = np.flatnonzero(mask)
            idx = rows[keys >> 8] + ((keys + 1) & 255)
            np.testing.assert_array_equal(actual[idx], data[keys])
        else:
            np.testing.assert_array_equal(actual, np.where(mask, data, np.uint8(0)))


def locations(family, modes, layout):
    return OUT / layout / family / "+".join(modes)


def package(family, modes, layout, mask):
    dest = locations(family, modes, layout)
    print(layout, family, "+".join(modes), flush=True)
    with tempfile.TemporaryDirectory(dir=OUT) as home:
        base = Path(home)
        src = base / "pkg"
        pkg.prepare(src, family, modes, layout)
        row = manifest(src)
        run(src, "cargo", "fmt", "--check")
        cargo(src, "package", "--allow-dirty", "--no-verify")
        (archive,) = (src / "target/package").glob("*.crate")
        row.update(
            filename=archive.name,
            sha256=digest(archive),
            archive=archive.stat().st_size,
        )
        # Exercise the normalized files inside the actual crate. A private
        # workspace keeps the extracted manifest independent of the parent.
        with tarfile.open(archive) as tar:
            tar.extractall(base, filter="data")
        built = base / archive.stem
        for file in src.iterdir():
            if file.is_file() and file.name != "Cargo.toml":
                assert file.read_bytes() == (built / file.name).read_bytes()
        for part in ("src", "tests"):
            for file in (src / part).iterdir():
                assert file.read_bytes() == (built / part / file.name).read_bytes()
        (base / "Cargo.toml").write_text(
            f'[workspace]\nmembers=["{archive.stem}"]\nresolver="3"\n'
        )
        shutil.copyfile(built / "Cargo.lock", base / "Cargo.lock")
        cargo(base, "build", "--release")
        verify_build(base, family, modes, layout, mask)
        if family == "o200k" or modes == ALL:
            cargo(base, "test", "--release")
            cargo(base, "clippy", "--release", "--all-targets", "--", "-D", "warnings")
        if family == "o200k" and modes in MAIN:
            for target in TARGETS:
                cargo(base, "check", "--release", "--target", target, "--lib")
        client = compile_client(base, modes)
        row["checked"] = replay(client, family, modes)
        row["consumer"] = client.stat().st_size
        # Account for the application and standard library. A much bigger
        # delta signals a duplicated include_bytes! value after inlining.
        assert row["live_tables"] < row["consumer"] < row["live_tables"] + (2 << 20)
        dest.mkdir(parents=True, exist_ok=True)
        if family == "o200k" and modes in MAIN:
            shutil.copy2(client, dest / "check")
            row["client"] = digest(client)
        shutil.copy2(archive, dest / archive.name)
        row["sources"] = sources()
        put(dest / "size.json", json.dumps(row, indent=2).encode())
    return row


def jobs():
    for modes in dict.fromkeys((*MAIN, *SUBSETS)):
        yield "o200k", modes, "packed"
    for layout in ("dense", "zeroed", "compact"):
        for modes in MAIN:
            yield "o200k", modes, layout
    for layout in ("packed", "compact"):
        for family in FAMILIES:
            if family != "o200k":
                for modes in MAIN:
                    yield family, modes, layout


def build(limit=None, resume=False):
    frozen()
    OUT.mkdir(exist_ok=True, parents=True)
    mask = verify_intervals()
    for family, modes, layout in itertools.islice(jobs(), limit):
        dest = locations(family, modes, layout)
        if resume and (dest / "size.json").exists():
            saved = json.loads((dest / "size.json").read_bytes())
            archive = dest / saved["filename"] if "filename" in saved else None
            if (
                saved.get("sources") == sources()
                and archive
                and archive.exists()
                and digest(archive) == saved["sha256"]
                and ("client" not in saved or digest(dest / "check") == saved["client"])
            ):
                continue
        package(family, modes, layout, mask)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--resume", action="store_true")
    a = cli.parse_args()
    build(a.limit, a.resume)

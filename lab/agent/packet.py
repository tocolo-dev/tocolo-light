"""Test complete 16- or 32-byte reads in an isolated copy of the Rust crate."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import recheck
import sampling_probe as probe
import staging
import web_fit
import web_screen
from adapt_inputs import read
from build import PROJECT, control, digest, put
from cache_lab import LAB, csv_out
from confirm_build import change
from labels import EXACT, model
from residual_cases import pin
from traces import HERE, REPORT, ROOT

WORK = ROOT / "packet"
CRATE = LAB / "packet-worker"
EXE = CRATE / "target/release/cascade"
OUTPUT = REPORT / "packet"
PACK = "web444"
# Number of bytes actually fetched, number of blocks in the largest
# budget, position rule and number of outstanding reads. Each row costs
# exactly two more bytes than the payload whose pairs it scores.
LAYOUTS = {
    "same": (34, 512, 0, 16),
    "p30": (32, 512, 0, 16),
    "p30x": (32, 1024, 1, 16),
    "p14": (16, 1024, 0, 16),
    "p14s": (16, 1024, 4, 16),
    "p14x": (16, 1536, 0, 16),
    "p14m": (16, 1536, 1, 16),
    "p14g": (16, 1536, 2, 16),
    "p14y": (16, 2048, 0, 16),
    "p16": (18, 1024, 4, 16),
    "p16x": (18, 1536, 0, 16),
    "p16m": (18, 1536, 1, 16),
    "p16y": (18, 2048, 0, 16),
    "p14q": (16, 1536, 0, 32),
    "p16q": (18, 1536, 0, 32),
}
METHODS = ("before", "after", "calibrated", *LAYOUTS)
CALL = "light::v3::packet::count"
SRC = HERE / "packet.rs"
SCALAR = WORK / "reference"
CHECK = WORK / "check.json"


def source():
    header = staging.main_source().split("    let path = root.join(")[0]
    branch = """
    let name=if matches!(method,"before" | "after"){"web000"}else{"web444"};
    let path=root.join(format!("agentlab/web_fit/{name}-{i}.tlp"));
    let start=Instant::now();
    let data=fs::read(path).unwrap();
    if method=="before" {
        let p=prior::v3::experimental::Pair128::from_weights(&data).unwrap();
        assert_eq!(p.profile().index(),i);
        serve(args,&[("before",&|s|p.tokens(s))],start);
        return;
    }
    let c=light::v3::experimental::Pair128::from_weights(&data).unwrap();
    assert_eq!(c.profile().index(),i);
    if method=="check"{
        let stdout=io::stdout();
        let mut out=io::BufWriter::new(stdout.lock());
        for path in args{
            let bytes=fs::read(path).unwrap();
            let mut rest=&bytes[..];
            while !rest.is_empty(){
                let n=u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
                let s=std::str::from_utf8(&rest[4..n+4]).unwrap();
                for x in [c.tokens(s),CHECKS] {
                    out.write_all(&x.to_le_bytes()).unwrap();
                }
                rest=&rest[4+n..];
            }
        }
        out.flush().unwrap();
        return;
    }
    match method {
        "after"=>serve(args,&[("after",&|s|c.tokens(s))],start),
        "calibrated"=>serve(args,&[("calibrated",&|s|c.tokens(s))],start),
        BRANCHES
        _=>panic!("unknown layout"),
    }
}
"""
    calls = {k: f"{CALL}::<{','.join(map(str, v))}>(&c,s)" for k, v in LAYOUTS.items()}
    timed = [
        f'"{k}"=>serve(args,&[("{k}",&|s|{call})],start),' for k, call in calls.items()
    ]
    return header + branch.replace("CHECKS", ",".join(calls.values())).replace(
        "BRANCHES", "\n".join(timed)
    )


def private_core():
    prior = CRATE / "prior"
    current = CRATE / "core"
    files = (
        subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                recheck.PRIOR,
                "--",
                "src",
                "build.rs",
            ],
            cwd=PROJECT,
        )
        .decode()
        .splitlines()
    )
    for p in files:
        original = control(p, recheck.PRIOR)
        put(prior / p, original)
        if p == "src/v3/mod.rs":
            original += b"\n#[allow(missing_docs)] pub mod packet;\n"
        if p == "src/v3/segmented.rs":
            original = control(p, recheck.NEXT)
        put(current / p, original)
    put(current / "src/v3/packet.rs", SRC.read_bytes())
    cargo = control("Cargo.toml", recheck.PRIOR).decode().split("[workspace]")[0]
    put(
        prior / "Cargo.toml",
        cargo.replace('name = "tocolo-light"', 'name = "before-light"').encode(),
    )
    put(current / "Cargo.toml", cargo.encode())
    put(CRATE / "src/main.rs", source().encode())
    manifest = change(recheck.MANIFEST, 'path="../../../.."', 'path="core"')
    put(CRATE / "Cargo.toml", manifest.encode())
    put(CRATE / "Cargo.lock", (HERE / "staging.lock").read_bytes())


def scalar():
    # Reuse the direct implementation, with the stratum definitions taken
    # from the layouts. It uses division at every position and no grouping.
    methods = ",".join(
        f"({width - 2},{n // 512}*blocks,{rule})"
        for width, n, rule, _ in LAYOUTS.values()
    )
    grid = (HERE / "phase_probe.rs").read_text()
    start = grid.index("for (width, count) in [")
    stop = grid.index("let take =", start)
    grid = grid[:start] + f"for (width,count,rule) in [{methods}] {{\n" + grid[stop:]
    grid = change(grid, "for rule in 0..6 {", "{")
    grid = change(
        grid,
        "let mut outputs = self.score(text);",
        "let mut outputs = self.score(text)[..2].to_vec();",
    )
    return change(probe.SRC.read_text(), "table.score(text)", "table.grid(text)") + grid


def build():
    private_core()
    opts = ["--release", "--locked", "--offline"]
    lib = [
        "-p",
        "tocolo-light",
        "--lib",
        "--no-default-features",
        "--features",
        "experimental",
    ]
    for args in (
        ["clippy", *opts, *lib, "--", "-D", "warnings"],
        ["clippy", *opts, "--bin", "cascade", "--", "-D", "warnings"],
        ["test", *opts, *lib, "packet::tests"],
        ["build", *opts, "--bin", "cascade"],
    ):
        subprocess.run(["cargo", *args], cwd=CRATE, check=True)
    put(WORK / "reference.rs", scalar().encode())
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            WORK / "reference.rs",
            "-o",
            SCALAR,
        ],
        check=True,
    )


def results(i, paths, exe=EXE):
    data = subprocess.check_output([exe, "check:" + model(i), *paths])
    return np.frombuffer(data, dtype="<i8").reshape(-1, 1 + len(LAYOUTS))


def verify(i, paths):
    v = results(i, paths)
    ref = subprocess.check_output([SCALAR, web_fit.pack(PACK, i), *paths])
    x = np.frombuffer(ref, dtype="<i8").reshape(-1, 2 + len(LAYOUTS))
    np.testing.assert_array_equal(v, x[:, 1:])
    np.testing.assert_array_equal(v[:, 0], v[:, 1])
    for a, b in (("p14x", "p14q"), ("p16x", "p16q")):
        np.testing.assert_array_equal(
            v[:, METHODS.index(a) - 2], v[:, METHODS.index(b) - 2]
        )
    return v


def predict(jobs):
    assert read(web_fit.PINS) == web_fit.meta()
    paths = [probe.path(*k) for k in probe.KEYS]
    sizes = [probe.targets(*k).shape[1] for k in probe.KEYS]
    cuts = np.cumsum([0, *sizes])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        v = np.stack(list(pool.map(lambda i: verify(i, paths), EXACT)))
    assert v.shape == (len(EXACT), sum(sizes), len(METHODS) - 2)
    for j, (p, f) in enumerate(probe.KEYS):
        block = v[:, cuts[j] : cuts[j + 1]]
        old = np.load(web_screen.array(PACK, p, f))
        for k, s in (
            ("calibrated", "current"),
            ("p16", "w16_shuffle"),
            ("p16x", "w16_plus"),
            ("p16m", "w16_plus_mirror"),
            ("p16y", "w16_double_hash"),
        ):
            np.testing.assert_array_equal(
                block[:, :, METHODS.index(k) - 2],
                old[:, :, web_screen.METHODS.index(s)],
            )
        np.save(WORK / f"{p}-{f}.npy", block)
    pin(CHECK, signature())
    print(v.size, "independently checked Rust counts")


def signature():
    assert (CRATE / "src/main.rs").read_text() == source()
    assert (WORK / "reference.rs").read_text() == scalar()
    assert (CRATE / "core/src/v3/packet.rs").read_bytes() == SRC.read_bytes()
    return {
        "binary": digest(EXE),
        "rust": digest(SRC),
        "worker": digest(CRATE / "src/main.rs"),
        "weights": digest(web_fit.PINS),
        "scalar": digest(SCALAR),
        "methods": list(METHODS),
        "inputs": digest(probe.WORK / "inputs.json"),
        "counts": {f"{p}-{f}": digest(WORK / f"{p}-{f}.npy") for p, f in probe.KEYS},
    }


def report():
    assert read(CHECK) == signature()
    rows = []
    for g, panels in web_screen.COLLECTIONS.items():
        keys = [k for k in probe.KEYS if k[0] in panels]
        y = np.concatenate([probe.targets(*k) for k in keys], axis=1)
        x = np.concatenate([np.load(WORK / f"{p}-{f}.npy") for p, f in keys], axis=1)
        old = np.concatenate(
            [np.load(probe.WORK / f"{p}-{f}-x.npy") for p, f in keys], axis=1
        )
        for j, k in enumerate(METHODS):
            rows.append(
                {
                    "group": g,
                    "layout": k,
                    **web_screen.moments(y, old if j < 2 else x[:, :, j - 2]),
                }
            )
    csv_out("development.csv", rows, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op == "build":
        build()
    else:
        if a.op == "run":
            predict(a.jobs)
        report()

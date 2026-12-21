"""Check each grouped single-lookup output against the direct scorer."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import one_fit as fit
import packet
import sampling_probe
import structure_eval as shared
import web_screen
from adapt_inputs import read
from build import digest, put
from cache_lab import csv_out
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT

LAYOUTS = {
    "s32": (32, 512),
    "m32": (32, 768),
    "l32": (32, 1024),
    "s16": (16, 1024),
    "m16": (16, 1536),
    "l16": (16, 2048),
}
METHODS = ("scan", *LAYOUTS)
OUTPUT = REPORT / "one"
CODE = fit.WORK / "verify.rs"
EXE = fit.WORK / "verify"


def call(k, layout, table="table", text="s"):
    width, n = LAYOUTS[layout]
    size = 1 << fit.BITS[k]
    span = width + 2 * int(k != 0)
    return f"one::count::<{k},{size},{span},{n}>({table},{text})"


def locations():
    src = packet.SRC.read_text()
    loc = src[src.index("struct Locations") : src.index("#[inline(never)]")]
    loc = change(loc, "struct Locations", "pub struct Locations")
    return change(loc, "fn offset(", "pub fn offset(")


def source():
    raw = sampling_probe.SRC.read_text()
    phase = "const " + raw[raw.index("fn phase(") : raw.index("impl Table")]
    scalar = (HERE / "one_reference.rs").read_text()
    fast = (HERE / "one.rs").read_text()
    parts = []
    for k, bits in enumerate(fit.BITS):
        runs = ",".join(call(k, m) for m in LAYOUTS)
        parts.append(f"""
        {k}=>{{
            let table:&[u8;{1 << bits}]=data[8..].try_into().unwrap();
            let ref_counts=direct::<{k}>(s.as_bytes(),table);
            let counts=[{runs}];
            assert_eq!(ref_counts[1..],counts.map(|v|i64::try_from(v).unwrap()));
            ref_counts
        }},
        """)
    body = r"""
fn main(){
    let mut args=std::env::args().skip(1);
    let data=std::fs::read(args.next().unwrap()).unwrap();
    let mut out=std::io::BufWriter::new(std::io::stdout().lock());
    for path in args{
        let bytes=std::fs::read(path).unwrap();
        let mut rest=&bytes[..];
        while !rest.is_empty(){
            let size=u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            let s=std::str::from_utf8(&rest[4..size+4]).unwrap();
            rest=&rest[size+4..];
            let scores=match data[2]{
                MATCH_ARMS
                _=>unreachable!()
            };
            for c in scores{
                out.write_all(&c.to_le_bytes()).unwrap();
            }
        }
    }
    out.flush().unwrap();
}
"""
    return (
        "#![forbid(unsafe_code)]\nuse std::io::Write;\n"
        + phase
        + scalar
        + "\nmod packet { use super::phase;\n"
        + locations()
        + "}\nmod one {\n"
        + fast
        + "}\n"
        + body.replace("MATCH_ARMS", "\n".join(parts))
    )


def array(k):
    return fit.WORK / f"counts-{k}.npy"


def signature():
    assert CODE.read_text() == source()
    return {
        "fit": digest(fit.PINS),
        "source": digest(CODE),
        "exe": digest(EXE),
        "keys": [list(k) for k in shared.KEYS],
        "paths": [digest(shared.sources(*k)) for k in shared.KEYS],
        "scores": {name: digest(array(k)) for k, name in enumerate(fit.TABLES)},
    }


def run(i, k, paths, n):
    data = subprocess.check_output([EXE, fit.pack(k, i), *paths])
    return np.frombuffer(data, dtype="<i8").reshape(n, len(METHODS))


def generate(jobs):
    assert fit.meta() == read(fit.PINS)
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )
    paths = [shared.sources(*k) for k in shared.KEYS]
    n = sum(shared.reference(*k).shape[1] for k in shared.KEYS)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k, name in enumerate(fit.TABLES):
            scores = np.stack(
                list(pool.map(partial(run, k=k, paths=paths, n=n), EXACT))
            )
            print(name, scores[:, :, 1:].size, "checked", flush=True)
            np.save(array(k), scores)
    pin(fit.WORK / "answers.json", signature())


def report():
    assert read(fit.WORK / "answers.json") == signature()
    rows = []
    labels = [shared.reference(*k) for k in shared.KEYS]
    cuts = np.cumsum([0, *[a.shape[1] for a in labels]])
    for k, name in enumerate(fit.TABLES):
        values = np.load(array(k))
        for g, panels in shared.GROUPS.items():
            idx = [j for j, (p, _) in enumerate(shared.KEYS) if p in panels]
            x = np.concatenate([values[:, cuts[j] : cuts[j + 1]] for j in idx], axis=1)
            y = np.concatenate([labels[j] for j in idx], axis=1)
            for j, m in enumerate(METHODS):
                rows.append(
                    dict(
                        group=g, fit=name, layout=m, **web_screen.moments(y, x[:, :, j])
                    )
                )
    csv_out("accuracy.csv", rows, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "run":
        generate(args.jobs)
    report()

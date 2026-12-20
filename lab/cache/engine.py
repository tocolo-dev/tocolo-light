"""A second development screen. Isolate instruction scheduling and tiny tables."""

import argparse
import json
import random

import numpy as np
from accuracy import metrics
from build import control
from cache_lab import HERE, LAB, csv_out, json_out, worker
from labels import inputs
from sweep import IDS, serve
from sweep import measure as sweep
from thermal import DEV
from trim import GROUPS, RUST

DIR = LAB / "engine"
EXE = DIR / "target/release/climb"
SCORES = ("d16", "z16", "h16", "r16", "d15", "d17", "z18")
SHORT = {
    "guarded": 1,
    "straight": 2,
    "deferred": 3,
    "positions": 4,
    "narrow": 5,
    "staged": 6,
}
LONG = {f"unroll{n}": (n, False) for n in (4, 8, 16, 32)}
LONG.update({f"share{n}": (n, True) for n in (4, 8, 16, 32)})
KERNELS = ("compact", *SHORT, *LONG)
TINY = {
    f"{k}-{label}": (k, s)
    for k in SCORES
    for s, label in enumerate(("alone", "long", "book", "direct"))
}
PLAN = (*KERNELS, *TINY)


def rust_modules(path, src):
    if path in (
        "src/v3/mod.rs",
        "src/v3/segmented.rs",
        "src/v3/experimental.rs",
        "src/v3/compact.rs",
    ):
        src = control(path, RUST).decode()
    if path == "src/v3/segmented.rs":
        return src.replace("fn load(", "pub(super) fn load(").replace(
            "fn spaces(", "pub(super) fn spaces("
        )
    if path == "src/v3/mod.rs":
        return src + "\npub use compact::{engine::Path,l1::Small};\n"
    if path == "src/v3/compact.rs":
        for m in ("engine", "l1"):
            src += (
                "\n#[allow(missing_docs)] pub mod "
                + m
                + " {\n"
                + (HERE / f"{m}.rs").read_text()
                + "\n}\n"
            )
    return src


def build():
    raw = (HERE / "thermal_worker.rs").read_text()
    src = raw[: raw.index("    let scores = ")]
    src = src.replace(
        "experimental::Segmented, thermal::Scores", "experimental::Compact, Path, Small"
    )
    src += """
    let file=fs::read(lab.join(format!("packs/{}.tlc",p.name()))).unwrap();
    let counter=Compact::from_weights(&file).unwrap();
    let words=fs::read(lab.join(format!("train/words-{id}-14.bin"))).unwrap();
    """
    for key in SCORES:
        src += f'let {key}=fs::read(lab.join(format!("scores/l1/p16+{key}-{{id}}.bin"))).unwrap();\n'
    ops = []
    for j, k in enumerate(PLAN):
        if k == "compact":
            expr = "counter"
        elif k in SHORT:
            expr = f"Path::<{SHORT[k]},0,false>(counter)"
        elif k in LONG:
            n, pack = LONG[k]
            expr = f"Path::<0,{n},{str(pack).lower()}>(counter)"
        else:
            key, mode = TINY[k]
            kind = "dzhr".index(key[0])
            expr = f"Small::<{1 << int(key[1:])},{kind},{mode}>::new(counter,&words,&{key})"
        src += f"let item{j}={expr};\n"
        ops.append(f'("{k}",&|s|item{j}.tokens(s)),\n')
    src += raw[raw.index("    let mut texts") : raw.index('        ("old",')]
    src += "".join(ops) + "];\n" + raw[raw.index("    let lookup:") :]
    worker("engine", src, rust_modules)


def synthetic():
    rng = random.Random(8712)
    values = ["", "a", "1", "é", "!", "é" * 256, "1" * 2048]
    for n in (
        *range(1, 170),
        255,
        512,
        2048,
        4096,
        4102,
        4103,
        4104,
        8192,
        32768,
        131072,
    ):
        for alphabet in (
            "  abc",
            "a",
            " \t",
            " a4☑",
            "abcdef123456789  ",
            " ",
            "a    ",
        ):
            values.append("".join(rng.choices(alphabet, k=n)))
    file = DIR / "stress.json"
    json_out(file, values)
    return file


def assess():
    paths = [f for _, g in DEV for f in inputs(g)]
    stress = synthetic()
    rows = []
    for i in IDS:
        ref = np.load(LAB / f"validation/{i}.npz")
        with serve(i, [*paths, stress], EXE) as (size, cmd):
            old = cmd("counts", "compact")
            n = len(ref["y"])
            np.testing.assert_array_equal(old[:n], ref["compact"])
            for k in KERNELS[1:]:
                np.testing.assert_array_equal(old, cmd("counts", k), err_msg=k)
            z = {k: cmd("counts", k)[:n] for k in TINY}
        print("unchanged", i, len(KERNELS) - 1, size, flush=True)
        z["compact"] = old[:n]
        np.savez(DIR / f"{i}.npz", slices=ref["slices"], **z)
        lengths = np.array(
            [len(t.encode()) for p in paths for t in json.loads(p.read_bytes())]
        )
        for k, results in z.items():
            if k in TINY:
                key, mode = TINY[k]
                mask = lengths <= 128 if mode == 1 else lengths > 128
                wanted = ref["compact"] if mode == 1 else z[key + "-alone"]
                np.testing.assert_array_equal(results[mask], wanted[mask])
            for j, (_, g) in enumerate(DEV):
                a, b = ref["slices"][j : j + 2]
                m = metrics(ref["y"][a:b], results[a:b])
                rows.append(dict(profile=i, group=g, method=k, **m))
    csv_out("error.csv", rows, DIR)


def measure():
    small = ("d15-direct", "d16-alone", "z16-alone", "d16-book", "d17-book", "z18-book")
    plan = {
        g: ("compact", *(SHORT if g in GROUPS[:3] else LONG), *small) for g in GROUPS
    }
    sweep(DIR, plan, 777773, identical=KERNELS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "assess", "measure"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    {"build": build, "assess": assess, "measure": measure}[ap.parse_args().op]()

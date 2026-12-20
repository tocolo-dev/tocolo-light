"""Test thinner corrections, more slots and a very short ASCII specialization."""

import argparse

import numpy as np
from accuracy import metrics
from build import control
from cache_lab import HERE, LAB, csv_out, worker
from labels import inputs
from sweep import IDS, serve
from sweep import measure as sweep
from thermal import DEV
from wide import KEYS

RUST = "fd0f2216c585ac105342946e5e098ef9580c6f35"
DIR = LAB / "trim"
EXE = DIR / "target/release/climb"
ASCII = ("u14+d16", "u14+v14+d16", "u14+v14+h16+d17")
PLAN = (
    *KEYS,
    "half",
    "stagger",
    "drop",
    "three",
    "omit",
    "base",
    "ascii80",
    "ascii96",
    "ascii224",
)
GROUPS = ("short_commands", "short_clinc", "short_prompts", "short_mixed", "contexts")


def build():
    module = (HERE / "trim.rs").read_text()

    def change(path, src):
        if path in (
            "src/v3/mod.rs",
            "src/v3/segmented.rs",
            "src/v3/experimental.rs",
            "src/v3/compact.rs",
        ):
            src = control(path, RUST).decode()
        if path == "src/v3/segmented.rs":
            return src.replace("fn load(", "pub(super) fn load(")
        if path == "src/v3/mod.rs":
            return src + "\n#[allow(missing_docs)] pub mod trim {\n" + module + "\n}\n"
        return src

    raw = (HERE / "thermal_worker.rs").read_text()
    source = raw[: raw.index("    let scores = ")]
    source = source.replace(
        "experimental::Segmented, thermal::Scores",
        "experimental::Compact, trim::{Trial,Ascii}",
    )
    source += """
    let file=fs::read(lab.join(format!("packs/{}.tlc",p.name()))).unwrap();
    let counter=Compact::from_weights(&file).unwrap();
    """
    operations = []
    for j, k in enumerate(PLAN):
        if k in KEYS:
            folder = "ranked" if k == "p16+d20" else "wide"
            n = int(k[-2:])
            skip = 7 if "z" in k else 0
            source += f'let raw{j}=fs::read(lab.join(format!("scores/{folder}/{k}-{{id}}.bin"))).unwrap();\n'
            source += f"let m{j}=Trial::<{1 << n},{skip}>::new(counter,&raw{j});\n"
            fn = f"m{j}.tokens(s)"
        elif k.startswith("ascii"):
            idx = j - (len(PLAN) - len(ASCII))
            source += f'let raw{j}=fs::read(lab.join(format!("scores/latin/{ASCII[idx]}-{{id}}.bin"))).unwrap();\n'
            source += f"let m{j}=Ascii::new(counter,&raw{j});\n"
            fn = f"m{j}.tokens::<{idx}>(s)"
        else:
            source += (
                f"let m{j}=Trial::<1048576,{j - len(KEYS) + 1}>::new(counter,&raw1);\n"
            )
            fn = f"m{j}.tokens(s)"
        operations.append(f'("{k}",&|s|{fn}),\n')
    source += raw[raw.index("    let mut texts") : raw.index('        ("old",')]
    source += "".join(operations) + "];\n" + raw[raw.index("    let lookup:") :]
    worker("trim", source, change)


def assess():
    paths = [p for _, g in DEV for p in inputs(g)]
    rows = []
    for i in IDS:
        ref = np.load(LAB / f"validation/{i}.npz")
        with serve(i, paths, EXE) as (n, cmd):
            assert n == len(ref["y"])
            scores = {k: cmd("counts", k) for k in PLAN}
        np.testing.assert_array_equal(ref["compact"], scores["p16+d20"])
        np.savez(DIR / f"trial-{i}.npz", slices=ref["slices"], **scores)
        for k in PLAN:
            values = []
            for j, (_, g) in enumerate(DEV):
                a, b = ref["slices"][j : j + 2]
                info = metrics(ref["y"][a:b], scores[k][a:b])
                values.append(round(info["wape"], 2))
                rows.append(dict(profile=i, method=k, group=g, **info))
            print(i, k, values, flush=True)
    csv_out("error.csv", rows, DIR)


def measure():
    sweep(DIR, {g: PLAN for g in GROUPS}, 83513, legacy=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "assess", "measure"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"build": build, "assess": assess, "measure": measure}[p.parse_args().op]()

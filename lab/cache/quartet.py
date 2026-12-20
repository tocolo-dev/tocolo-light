"""Compare costs of four-byte corrections against tiny long pairs and Compact."""

import argparse
import json

import numpy as np
from accuracy import metrics
from cache_lab import HERE, LAB, csv_out, worker
from engine import rust_modules
from labels import inputs
from sweep import IDS, serve
from sweep import measure as sweep
from thermal import DEV

KEYS = ("a16", "b16", "c16", "d16", "a18", "b18", "c18", "d18", "c20", "d20")
PAIRS = ("h16", "d16", "z16", "d17", "z18")
METHODS = ("compact", "shared", *KEYS, *["pair" + k for k in PAIRS])
DIR = LAB / "quartet-screen"
EXE = DIR / "target/release/climb"
TIMED = ("short_mixed", "repeat_rust", "contexts")


def build():
    def insert(path, src):
        src = rust_modules(path, src)
        if path == "src/v3/mod.rs":
            src += "\npub use compact::quartet::Quartet;\n"
        if path == "src/v3/compact.rs":
            src += (
                "\n#[allow(missing_docs)]pub mod quartet {\n"
                + (HERE / "quartet.rs").read_text()
                + "\n}\n"
            )
        return src

    template = (HERE / "thermal_worker.rs").read_text()
    src = template[: template.index("    let scores = ")]
    src = src.replace(
        "experimental::Segmented, thermal::Scores",
        "experimental::Compact, Quartet, Path, Small",
    )
    src += """
    let data=fs::read(lab.join(format!("packs/{}.tlc",p.name()))).unwrap();
    let counter=Compact::from_weights(&data).unwrap();
    let words=fs::read(lab.join(format!("train/words-{id}-14.bin"))).unwrap();
    let shared=Path::<0,16,true>(counter);
    """
    ops = ['("compact",&|s|counter.tokens(s)),', '("shared",&|s|shared.tokens(s)),']
    for j, k in enumerate(KEYS):
        kind = "abcd".index(k[0])
        src += f'let raw{j}=fs::read(lab.join(format!("quartets/small/{k}-{{id}}.bin"))).unwrap();\n'
        src += f"let m{j}=Quartet::<{1 << int(k[1:])},{kind}>::new(counter,&raw{j});\n"
        ops.append(f'("{k}",&|s|m{j}.tokens(s)),')
    for j, k in enumerate(PAIRS):
        kind = "dzhr".index(k[0])
        src += f'let pair{j}=fs::read(lab.join(format!("scores/l1/p16+{k}-{{id}}.bin"))).unwrap();\n'
        src += f"let p{j}=Small::<{1 << int(k[1:])},{kind},1>::new(counter,&words,&pair{j});\n"
        ops.append(f'("pair{k}",&|s|p{j}.tokens(s)),')
    src += template[
        template.index("    let mut texts") : template.index('        ("old",')
    ]
    src += "\n".join(ops) + "];\n" + template[template.index("    let lookup:") :]
    worker("quartet-screen", src, insert)


def verify_full(i, texts, estimates):
    # Check the actual four-byte formula independently on entire inputs
    # between 129 bytes and the first 4 KiB sampling cap.
    from quartet_fit import address, signed

    take = np.array([128 < len(t) <= 4096 and len(set(t)) > 10 for t in texts])
    selected = [t for t, yes in zip(texts, take, strict=True) if yes]
    n = np.array(list(map(len, selected)))
    assert len(selected) > 100
    start = np.cumsum(n + 8) - n - 6
    raw = b"\xff" * 2 + (b"\xff" * 8).join(selected) + b"\xff" * 8
    data = np.ndarray((len(raw) - 7,), "<u8", raw, strides=(1,))
    steps = (n - 6) // 4
    edges = np.r_[0, steps.cumsum()]
    ix = np.repeat(start - 4 * edges[:-1], steps) + np.arange(edges[-1]) * 4
    w = data[ix] & np.uint64(0xFFFFFFFFFFFF)
    left = signed(i, data[start - 2])
    remaining = n - 4 * steps
    right = np.zeros(len(left))
    for j in range(4):
        right += np.where(
            2 * j < remaining - 2, signed(i, data[start + 4 * steps + 2 * j]), 0
        )
    for k in KEYS:
        t = np.fromfile(LAB / f"quartets/small/{k}-{i}.bin", "u1")
        slots = address(k[0], w, int(k[1:]))
        middle = (
            t[(w >> 8) & 65535].astype("i4")
            + t[(w >> 24) & 65535]
            - 128
            + t[65536:].view("i1")[slots]
        )
        value = np.add.reduceat(middle, edges[:-1]) / 64 + left + right
        q = np.clip(np.floor(value + 0.5), 1, n)
        np.testing.assert_array_equal(q, estimates[k][take], err_msg=k)
    print("checked complete quartets", i, len(n), flush=True)


def assess():
    files = [p for _, g in DEV for p in inputs(g)]
    texts = [s.encode() for p in files for s in json.loads(p.read_bytes())]
    sizes = np.array(list(map(len, texts)))
    rows = []
    for i in IDS:
        ref = np.load(LAB / f"validation/{i}.npz")
        with serve(i, files, EXE) as (n, cmd):
            assert n == len(ref["y"])
            z = {k: cmd("counts", k) for k in METHODS}
        np.testing.assert_array_equal(z["compact"], ref["compact"])
        np.testing.assert_array_equal(z["shared"], z["compact"])
        for k in PAIRS:
            with np.load(LAB / f"engine/{i}.npz") as old:
                np.testing.assert_array_equal(z["pair" + k], old[k + "-long"])
        verify_full(i, texts, z)
        np.savez(DIR / f"{i}.npz", **z, slices=ref["slices"])
        for k, v in z.items():
            np.testing.assert_array_equal(v[sizes <= 128], ref["compact"][sizes <= 128])
            for j, (_, g) in enumerate(DEV):
                a, b = ref["slices"][j : j + 2]
                rows.append(
                    dict(profile=i, group=g, method=k, **metrics(ref["y"][a:b], v[a:b]))
                )
            for tag, mask in (
                ("129-512", (sizes > 128) & (sizes <= 512)),
                ("513-4096", (sizes > 512) & (sizes <= 4096)),
                ("4097+", sizes > 4096),
            ):
                rows.append(
                    dict(
                        profile=i,
                        group=tag,
                        method=k,
                        **metrics(ref["y"][mask], v[mask]),
                    )
                )
    csv_out("errors.csv", rows, DIR)


def measure():
    sweep(DIR, {g: METHODS for g in TIMED}, 173908)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "assess", "measure"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"build": build, "assess": assess, "measure": measure}[ap.parse_args().op]()

"""Distill counts of isolated ideographs and ordered pairs into a bit matrix."""

import argparse
import json
import re
import subprocess
from collections import Counter

import numerals
import preview
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from panel_references import model
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native

DIR = OUT / "han"
NATIVE = OUT / "han-native"
EXE = NATIVE / "target/release/v2-benchmark"
PARAMETERS = ROOT / "lab/han_parameters.json"
INPUTS = ("ranks.bin", "training.json", "labels.bin")
MODEL = ("pairs", "linear")
SLOTS = 4096
SYMBOLS = 0x5200
FIELDS = 12
SCALE = 4096


def build():
    core = preview.core(NATIVE, revised=True)
    preview.enable_splice(core)
    numerals.install(core)
    target = core / "src/v2"
    put(target / "han.rs", (ROOT / "lab/han.rs").read_bytes())
    mod = target / "mod.rs"
    put(mod, mod.read_bytes() + b"\npub mod han;\n")
    return native(True, folder=NATIVE, light=core, source="han_bench.rs")


def write(path, data, check):
    if check:
        if path.read_bytes() != data:
            raise ValueError("Regeneration changed " + path.name)
    else:
        put(path, data)


def training(check):
    import machine_fit
    import numpy as np

    # Never derive character frequencies or coefficients from evaluation.
    (texts, truth, _), _ = machine_fit.data()
    assert len(texts) == 894014
    freq = Counter()
    chosen = []
    rx = re.compile("[\u4e00-\u9fff]")
    strings = []
    for j, raw in enumerate(texts):
        if raw.isascii():
            continue
        s = raw.decode()
        chars = rx.findall(s)
        freq.update(chars)
        if 24 <= len(raw) <= 4096 and 6 * len(chars) >= len(raw):
            chosen.append(j)
            strings.append(s)
    common = sorted(freq, key=lambda c: (-freq[c], ord(c)))[: SLOTS - 1]
    assert len(common) == SLOTS - 1
    codes = np.asarray(list(map(ord, common)), dtype="<u2")
    selected = truth[chosen][:, EXACT]
    labels = selected.astype("<u4")
    np.testing.assert_array_equal(selected, labels)
    assert (labels > 0).all()
    write(DIR / "ranks.bin", codes.tobytes(), check)
    write(
        DIR / "training.json", json.dumps(strings, ensure_ascii=False).encode(), check
    )
    write(DIR / "labels.bin", labels.tobytes(), check)
    print(
        len(strings),
        "prefiltered training rows",
        sum(freq[c] for c in common),
        "of",
        freq.total(),
        "ideographs",
        flush=True,
    )


def path(i, kind):
    return DIR / f"{kind}-{PROFILES[i][0]}.bin"


def probe(i, check):
    data = subprocess.check_output([EXE, "probe:" + model(i)])
    assert len(data) == SYMBOLS * 2 + SLOTS * SLOTS // 8
    words = data[SYMBOLS * 2 :]
    assert not any(words[: SLOTS // 8])
    assert all((x & 1) == 0 for x in words[:: SLOTS // 8])
    write(path(i, "pairs"), data, check)


def solve(matrix, target, with_pairs):
    import numpy as np

    # Use count errors with a smooth transition from squared to
    # absolute loss. A single unusual document should not dictate a
    # coefficient shared by the entire writing system.
    a = np.column_stack((matrix, np.ones(len(target)))).astype(np.float64)
    center = np.array([1, 1, 0, -1, 0, 0, 0.28, 0.33, 0.2, 0.65, 1, 1.5, 0])
    if not with_pairs:
        a[:, 2:5] = 0
        center[2:5] = 0
    y = np.asarray(target, dtype=np.float64)
    scale = np.maximum(16, y)
    w = 1 / scale
    eye = 2 * np.eye(a.shape[1])
    for _ in range(12):
        at = a.T * w
        coeff = np.linalg.solve(at @ a + eye, at @ y + eye @ center)
        w = 1 / (scale * np.maximum(1, np.abs(a @ coeff - y) / (0.6 * np.sqrt(scale))))
    assert np.isfinite(coeff).all()
    q = np.rint(SCALE * coeff)
    assert (abs(q) < 32768).all()
    return q.astype("<i2")


def recount(text, data):
    """Independent scalar reconstruction of an unsampled calibration row."""
    f = [0] * FIELDS
    previous = edge = used = 0
    start = 1
    for c in text:
        x = ord(c)
        if 0x4E00 <= x < 0xA000:
            pos = 2 * (x - 0x4E00)
            cost, code = divmod(int.from_bytes(data[pos : pos + 2], "little"), SLOTS)
            f[0] += 1
            f[1] += cost
            slot, shift = divmod(previous * SLOTS + code, 8)
            joined = (data[2 * SYMBOLS + slot] >> shift) & 1
            f[2] += joined
            used = int(bool(joined and not used))
            f[3] += used
            f[4] += int(bool(edge and joined))
            f[5] += start
            previous, edge, start = code, joined, 0
        else:
            previous = edge = used = 0
            start = 1
            if c.isascii():
                slot = (
                    6
                    if c.isalpha()
                    else 7
                    if c.isdigit()
                    else 8
                    if c in " \t\r\n"
                    else 9
                )
            else:
                slot = 10 if 0x3000 <= x <= 0x303F or 0xFF01 <= x <= 0xFF60 else 11
            f[slot] += 1
    return f


def fit(i, check):
    import numpy as np

    raw = subprocess.check_output([EXE, "features:" + model(i)])
    matrix = np.frombuffer(raw, dtype="<i4").reshape(-1, FIELDS + 1)
    labels = np.fromfile(DIR / "labels.bin", dtype="<u4").reshape(-1, len(EXACT))
    idx, x = matrix[:, 0], matrix[:, 1:]
    assert (np.diff(idx) > 0).all() and idx[0] >= 0 and idx[-1] < len(labels)
    assert (x >= 0).all() and len(x) > 1000
    assert (x[:, 2] >= x[:, 3]).all() and (x[:, 2] >= x[:, 4]).all()
    strings = json.loads((DIR / "training.json").read_bytes())
    data = path(i, "pairs").read_bytes()
    np.testing.assert_array_equal([recount(strings[j], data) for j in idx], x)
    y = labels[idx, EXACT.index(i)]
    data = b"".join(solve(x, y, k).tobytes() for k in (False, True))
    write(path(i, "linear"), data, check)
    write(path(i, "features"), raw, check)
    print(
        PROFILES[i][0], len(idx), "eligible rows", digest(path(i, "linear")), flush=True
    )


def manifest():
    return {
        "reference": BASE,
        "training": {name: digest(DIR / name) for name in INPUTS},
        "sources": {
            name: digest(ROOT / "lab" / name)
            for name in (
                "han_fit.py",
                "arch_checks.py",
                "han_calibrate.rs",
                "han.rs",
                "machine_fit.py",
                "machine_inputs.json",
            )
        },
        "parameters": {
            PROFILES[i][0]: {
                kind: digest(path(i, kind)) for kind in (*MODEL, "features")
            }
            for i in EXACT
        },
    }


def verify(i):
    values = json.loads(PARAMETERS.read_bytes())["parameters"][PROFILES[i][0]]
    result = {kind: digest(path(i, kind)) for kind in MODEL}
    for kind, sha in result.items():
        if values[kind] != sha:
            raise ValueError(f"Unexpected {kind} table for family {i}")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=("test", "build", "training", "probes", "fit", "parameters"),
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        if task in ("build", "test"):
            build()
            if task == "test":
                test_native(NATIVE)
        elif task == "training":
            training(args.check)
        elif task == "parameters":
            export(PARAMETERS, manifest(), args.check)
        else:
            for i in EXACT:
                print(task, PROFILES[i][0], flush=True)
                (probe if task == "probes" else fit)(i, args.check)

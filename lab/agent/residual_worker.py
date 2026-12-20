"""Load precomputed sparse pairs beside the unmodified Rust checkpoint."""

import argparse

import agent_counts as ac
import confirm_build
import energy
import linked
import numpy as np
import residual_fit as fit
import residual_screen as screen
from build import digest, put
from cache_lab import LAB
from labels import model
from traces import HERE

CRATE = LAB / "sparse-agent"
EXE = CRATE / "target/release/cascade"
MASKS = {2: 0x55, 4: 0x11, 8: 0x01}
VARIANTS = (
    "three",
    "none_two_2",
    "mean_two_2",
    "none_four_3",
    "none_four_4",
    "groups_shared_4_3",
)


def shape(variant):
    if variant == "three":
        return 0x77, 1
    step, gain, _ = screen.RULES[variant.split("_", 1)[1]]
    return MASKS[step], gain


def source():
    cases = []
    traits = {(MASKS[m], int(2 * g)) for m, g, _ in screen.RULES.values() if m > 1}
    traits.add((0x77, 2))
    for period, gain in sorted(traits):
        p = f"{period}-{gain}"
        cases.append(f"""
        "update-{p}" | "empty-{p}" => {{
            let path=args.next().unwrap();
            sparse::replay::<{period},{gain}>(&run, Path::new(&path), name.starts_with("update-"));
        }}
        """)
    marker = '        "regular" | "sampled" | "stream" | "exact_add" =>'
    main = confirm_build.change(linked.source(), marker, "".join(cases) + marker)
    return main + "\nmod sparse;\n"


def build():
    put(CRATE / "src/sparse.rs", (HERE / "sparse.rs").read_bytes())
    linked.build(CRATE, source)


def encoded(i, variant):
    base, extra = fit.scores(i)
    if variant == "three":
        adjusted = np.rint(extra * (4 / 3)).clip(-128, 127)
        return (base + 64).astype("u1").tobytes() + adjusted.astype("i1").tobytes()
    method, rule = variant.split("_", 1)
    step, gain, shared = screen.RULES[rule]
    if method == "none":
        skipped = selected = base
        shared = True
    else:
        skipped, selected = screen.tables(base, fit.read(method, i), screen.RULES[rule])
    assert step > 1 and gain * 2 == int(gain * 2)

    def table(x):
        assert x.min() >= -64 and x.max() <= 191
        return (x + 64).astype("u1").tobytes()

    data = table(skipped)
    if shared:
        np.testing.assert_array_equal(skipped, selected)
    else:
        data += table(selected)
    return data + extra.astype("i1").tobytes()


def pack(i, variant):
    return fit.OUT / "packs" / f"{variant}-{i}.bin"


def pin(i, variants, *, write=False):
    ac.pack(i)
    hashes = {}
    for variant in variants:
        file = pack(i, variant)
        data = encoded(i, variant)
        if write:
            put(file, data)
        assert file.read_bytes() == data
        hashes[variant] = digest(file)
    return hashes


def worker(i, variant, file, *, empty=False):
    period, gain = shape(variant)
    prefix = "empty" if empty else "update"
    k = f"{prefix}-{period}-{int(2 * gain)}"
    return energy.worker(str(EXE), [file, pack(i, variant)], k + ":" + model(i))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    build()

"""Distill the paired scorer to an indexed byte per lane on the same training set."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import family_fit
import family_labels
import passage_fit
import structure_fit
import tail_fit
import variance_fit
import web_fit
from adapt_inputs import read
from build import digest, put
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, ROOT

PLAN = HERE / "ONE_LOOKUP.md"
PINS = HERE / "one_fits.json"
WORK = ROOT / "one"
BITS = (16, 18, 18, 19, 19, 18)
TABLES = ("pair", "low2", "high2", "low3", "high3", "fold2")


def pack(key, i):
    return WORK / f"one{key}-{i}.bin"


def path(key):
    return WORK / f"train{key}.rs"


def source(key):
    # Reuse the exact training reader, weighting and optimizer. Only a single
    # column gets one observation. The previous two lookups shared a target.
    text = tail_fit.source()
    text = (
        text[: text.index("fn decode(")]
        + text[text.index("fn each<") : text.index("fn main() {")]
    )
    text = change(
        text,
        "const SIDE: usize = 1 << 16;",
        f"const BITS:u8={BITS[key]}; const KEY:u8={key}; const SIDE:usize=1<<BITS;",
    )
    text = change(text, "const COLS: usize = SIDE * 2;", "const COLS: usize = SIDE;")
    text = change(text, ".clamp(-16, 16)", ".clamp(-32, 32)")
    left = text.index("let p = (w & 65535)")
    right = text.index("if counts[j] == 0", left)
    text = text[:left] + "{ let j=index(w);\n" + text[right:]
    return text + (HERE / "one_fit.rs").read_text()


def compile_one(k):
    src = path(k)
    put(src, source(k).encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", src, "-o", src.with_suffix("")],
        check=True,
    )


def fit(jobs):
    assert variance_fit.choice() == "t16p10"
    passage_fit.main("check", jobs)
    web_fit.inputs()
    with ThreadPoolExecutor(max_workers=min(jobs, len(BITS))) as pool:
        list(pool.map(compile_one, range(len(BITS))))
    for k in range(len(BITS)):
        subprocess.run(
            [
                path(k).with_suffix(""),
                family_labels.DESIGN,
                family_fit.BASE,
                WORK,
                web_fit.WORK,
                structure_fit.WORK,
                passage_fit.WORK,
                str(jobs),
                *map(str, EXACT),
            ],
            check=True,
        )
    pin(PINS, meta())


def meta():
    for k, bits in enumerate(BITS):
        assert path(k).read_text() == source(k)
        for i in EXACT:
            data = pack(k, i).read_bytes()
            assert len(data) == 8 + (1 << bits)
            assert data[:8] == bytes([79, bits, k, 0, i, 0, 0, 0])
    return {
        "plan": digest(PLAN),
        "weights": digest(passage_fit.PINS),
        "training": digest(passage_fit.GOLD),
        "source": [digest(path(k)) for k in range(len(BITS))],
        "tables": {
            name: {str(i): digest(pack(k, i)) for i in EXACT}
            for k, name in enumerate(TABLES)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("fit", "check"))
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op == "fit":
        fit(a.jobs)
    assert read(PINS) == meta()
    print("verified", len(BITS) * len(EXACT), "tables")

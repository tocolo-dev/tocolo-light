"""Test steeper inverse-density weights in the offline solver only."""

import argparse
import subprocess

import adapt_fit as original
import cpu_use
import literal_fit as fit
import literal_screen as screen
from adapt_inputs import read
from build import digest, put
from confirm_build import change
from first_pass import meter
from residual_cases import pin
from traces import HERE
from truth import MODELS

ROOT = fit.ROOT / "density"
PINS = HERE / "density.json"
POWERS = (3, 4, 5)
RULES = tuple(
    f"{group}{exponent}-{penalty}"
    for group in ("all", "text")
    for exponent in POWERS
    for penalty in (1, 4, 16)
)
KEYS = ("relative-4", *RULES)
SOLVER = ROOT / "solve"


def source():
    # Restrict the larger exponents to the lower density side for the
    # 'text' variants. Give the joined examples extra weight there.
    extra = []
    for e in POWERS:
        extra.append(f'"all{e}" => relative.powi({e}).clamp(0.0625, 12.0),')
        extra.append(
            f'"text{e}" => {{ let base = relative * relative; '
            f"if JOINED.contains(&(j/2)) {{ (3.0*base*relative.max(1.0).powi({e - 2})).min(12.0) }} else {{base}} }},"
        )
    marker = '"base" => 1.0,'
    return change(fit.solver(), marker, "\n".join([marker, *extra]))


def table(k, i):
    if k in fit.RULES:
        return fit.table(k, i)
    assert k in RULES
    return ROOT / "tables" / f"{k}-{i}.tlp"


def info():
    return {
        "parent": digest(fit.PINS),
        "source": digest(ROOT / "solve.rs"),
        "tables": {k: {str(i): digest(table(k, i)) for i in MODELS} for k in RULES},
    }


def check():
    fit.check()
    assert read(PINS) == info()
    assert source() == (ROOT / "solve.rs").read_text()
    assert digest(ROOT / "errors.bin") == digest(fit.ROOT / "errors.bin")
    for k in RULES:
        raw = b"".join(table(k, i).read_bytes()[8:] for i in MODELS)
        assert raw == (ROOT / f"{k}.bin").read_bytes()
        assert len(raw) == 131072 * 5


def train(jobs, observe):
    fit.check()
    put(ROOT / "solve.rs", source().encode())
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            ROOT / "solve.rs",
            "-o",
            SOLVER,
        ],
        check=True,
    )
    cmd = [SOLVER, fit.DATA, original.BASE, ROOT, str(jobs), *RULES]
    if observe:
        print("Measuring parallel development work only", jobs, "workers", flush=True)
        cpu_use.observe(meter(), cmd)
    else:
        subprocess.run(cmd, check=True)
    for k in RULES:
        raw = (ROOT / f"{k}.bin").read_bytes()
        for j, i in enumerate(MODELS):
            put(
                table(k, i),
                original.original(i).read_bytes()[:8]
                + raw[131072 * j : 131072 * (j + 1)],
            )
    pin(PINS, info())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("fit", "screen", "check"))
    p.add_argument("--observe", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if args.op == "fit":
        train(args.jobs, args.observe)
    check()
    if args.op == "screen":
        screen.compare(args.jobs, KEYS, table, "density")
        screen.summary(KEYS, "density")

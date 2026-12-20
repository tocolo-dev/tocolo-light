"""Single-request startup cost with one file or a borrowed embedded pack."""

import argparse
import json
import subprocess

import stand
from build import put
from cache_lab import LAB, PILOT
from labels import PROFILES
from launch import Startup
from stand_run import ROOT, STUDY, signature

FAMILIES = ("compact", *stand.SIZES)
METHODS = ("regular", "bytes4", *FAMILIES, *("embedded_" + k for k in FAMILIES))
PANELS = ("questions", "passages", "dialogues")
TEST = Startup(
    LAB / "standlaunch",
    stand.CRATE / "target/release/sweep",
    METHODS,
    PANELS,
    2,
    STUDY.path,
    STUDY.answers,
    gap_ms=6,
)


def embedded(k):
    choices = []
    for i in PILOT:
        if k == "compact":
            src = f"packs/{PROFILES[i][0]}.tlc"
            typename = "Compact"
        else:
            src = "plain/" + stand.filename(i, k)
            dims = ",".join(map(str, stand.dimensions(k)))
            typename = f"light::v3::plain::Plain::<{dims}>"
        choices.append(f'{i}=>include_bytes!("../../../{src}"),')
    code = "".join(choices)
    return f"""
    "embedded_{k}"=>{{
        let p=Estimator::new(model).unwrap().profile();
        let data:&[u8]=match p.index() {{ {code} _=>unreachable!() }};
        let c={typename}::new(black_box(data)).unwrap();
        assert_eq!(p,c.profile());
        serve(args,&[("embedded_{k}",&|s|c.tokens(s))],start);
    }}
    """.replace("Compact::new(", "Compact::from_weights(")


def build():
    stand.assemble(True)
    template = stand.main_source()
    marker = '        "compact" => {'
    assert template.count(marker) == 1
    methods = "".join(map(embedded, FAMILIES))
    put(
        stand.CRATE / "src/bin/sweep.rs",
        template.replace(marker, methods + marker).encode(),
    )
    for op in ("build", "clippy"):
        extra = ["--", "-D", "warnings"] if op == "clippy" else []
        subprocess.run(
            [
                "cargo",
                op,
                "-j1",
                "--release",
                "--locked",
                "--offline",
                "--bin",
                "sweep",
                *extra,
            ],
            cwd=stand.CRATE,
            check=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "measure", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    action = ap.parse_args().op
    if action == "build":
        build()
    else:
        assert signature() == json.loads((ROOT / "manifest.json").read_bytes())
        TEST.run(action == "measure")

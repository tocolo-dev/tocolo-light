"""Verify the integrated Rust Pair128 implementation against the lab prototype."""

import argparse
import json

import compare
import energy
import numpy as np
import stand
import stand_inputs as seventh
import stand_run
from build import control
from cache_lab import HERE, LAB, PROJECT, export_core
from evaluate import verify
from labels import EXACT, model
from transfer import GROUPS as SIXTH
from transfer import path as sixth_file

CRATE = LAB / "pair-worker"
EXE = CRATE / "target/release/cascade"
BRANCH = r"""
        "pair128" | "recentered" | "check128" | "half" => {
            use light::v3::experimental::{Pair128, PAIR128_METHOD};
            let p=Estimator::new(model).unwrap().profile();
            let file=if name=="recentered" {
                format!("center/packs/{}.tlp",p.name())
            } else {
                format!("plain/{}-plain128.tlp",p.name())
            };
            let data=fs::read(lab.join(file)).unwrap();
            let c=Pair128::from_weights(&data).unwrap();
            assert_eq!(c.profile(),p);
            if name=="half" {
                return serve(args,&[("half",&|s|c.half(s))],start);
            }
            if name=="check128" {
                return serve(args,&[("check128",&|s| {
                    let r=c.estimate(s);
                    assert_eq!(r.method,PAIR128_METHOD);
                    assert_eq!(r.quality,"estimate");
                    assert_eq!(r.family,p);
                    assert_eq!(r.total_bytes,s.len());
                    assert_eq!(r.mode,light::v3::Mode::Selective);
                    assert_eq!(r.sampled_bytes,r.mode.payload(s.len()));
                    assert_eq!(r.tokens,c.tokens(s));
                    r.tokens
                })],start);
            }
            let label=if name=="pair128" {"pair128"} else {"recentered"};
            serve(args,&[(label,&|s|c.tokens(s))],start);
        }
"""


def source(path, _src):
    # Rebuild the recorded worker from before the public stream landed.
    # Release binaries fingerprint the code, including source locations.
    revision = "ba7da99c0017babc392d6c7cd809973b18776ecb"
    # Leave the public counting path intact. The lab-only copy of the
    # traversal changes just the payload cap for the sampling ablation.
    if path in {"src/v3/mod.rs", "src/v3/experimental.rs", "src/v3/segmented.rs"}:
        text = control(path, revision=revision).decode()
    else:
        text = (PROJECT / path).read_text()
    if path == "src/v3/segmented.rs":
        start = text.index("    fn count(&self, text:")
        end = text.index("    fn report(&self", start)
        body = text[start:end]
        assert body.count("let cap = budget(n);") == 1
        half = body.replace("fn count(", "fn half_budget(").replace(
            "let cap = budget(n);", "let cap = budget(n) / 2;"
        )
        text = text[:end] + half + text[end:]
    if path == "src/v3/pair128.rs":
        method = """
        /// Private study of a halved sampling cap.
        pub fn half(&self, text: &str) -> u64 {
            self.half_budget(text)
        }
        """
        spot = text.index("    /// One header")
        text = text[:spot] + method + text[spot:]
    return text


def build():
    export_core(CRATE, source)
    template = (HERE / "compare.rs").read_text()
    marker = '        "compact" => {'
    assert template.count(marker) == 1
    compare.build(CRATE, template.replace(marker, BRANCH + marker))


def values(exe, files, i, k):
    with energy.worker(str(exe), files, k + ":" + model(i)) as (_, n, cmd):
        result = np.asarray(cmd(k, 0))
        assert result.shape == (n,)
    return result


def parity():
    verify()
    stand.assemble(True)
    files = [sixth_file(g) for g in SIXTH]
    artificial = LAB / "synthetic/plain.json"
    assert json.loads(artificial.read_bytes()) == list(stand_run.synthetic())
    files.append(artificial)
    last = [seventh.path(g) for g in seventh.GROUPS]
    texts = [t for p in files + last for t in json.loads(p.read_bytes())]
    half = stand_run.plan(texts, limit=2048)
    same = (half[0] <= 2055) | np.array([len(set(t)) == 1 for t in texts])
    count = 0
    for i in EXACT:
        expected = values(stand.EXE, files, i, "plain128")
        with np.load(stand_run.ROOT / f"{i}.npz") as data:
            expected = np.r_[expected, data["plain128"]]
            np.testing.assert_array_equal(
                values(EXE, last, i, "compact"), data["compact"]
            )
            np.testing.assert_array_equal(
                values(EXE, last, i, "segmented"), data["segmented"]
            )
        np.testing.assert_array_equal(
            values(EXE, files + last, i, "check128"), expected
        )
        smaller = values(EXE, files + last, i, "half")
        stand_run.independent(half, i, "plain128", smaller)
        np.testing.assert_array_equal(smaller[same], expected[same])
        count += len(expected)
        print("matched", i, len(expected), flush=True)
    print("Total", count, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "check"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if ap.parse_args().op == "build":
        build()
    else:
        parity()

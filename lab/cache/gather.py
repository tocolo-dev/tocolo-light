"""Keep every sample position and score. Test grouping sparse input reads."""

import argparse
import json

import compare
import numpy as np
import pair_check
import scale
from application import GAP_MS
from build import digest
from cache_lab import HERE, LAB, PILOT, export_core, json_out
from study import Study

CRATE = LAB / "gather-worker"
EXE = CRATE / "target/release/cascade"
ROOT = LAB / "gather"
GROUPS = (
    "size16384",
    "size65536",
    "size131072",
    "size262144",
    "size524288",
    "rust",
    "dialogues",
)
WAYS = ("stage", "lane", "edges", "queue")
VARIANTS = {
    k + ("_half" if small else ""): (way, small)
    for way, k in enumerate(WAYS, 1)
    for small in (False, True)
}


class Grouped(Study):
    def answers(self, i, g):
        z = scale.STUDY.answers(i, g)
        for k, (_, small) in VARIANTS.items():
            z[k] = z["half" if small else "pair128"]
        return z


STUDY = Grouped(
    ROOT,
    EXE,
    GROUPS,
    ("regular", "pair128", "half", *VARIANTS),
    scale.path,
    (),
    repeat=1,
    gap_ms=GAP_MS,
)


def source(path, src):
    text = pair_check.source(path, src)
    if path == "src/v3/mod.rs":
        text += "\nmod gather {\n" + (HERE / "gather.rs").read_text() + "\n}\n"
    if path == "src/v3/segmented.rs":
        start = text.index("    fn count(&self, text:")
        end = text.index("    fn half_budget(", start)
        body = text[start:end].replace(
            "fn count(", "fn grouped<const WAY: u8, const HALF: bool>("
        )
        body = body.replace(
            "let cap = budget(n);", "let cap = budget(n) >> usize::from(HALF);"
        )
        old = "(0..count).map(|i| self.section::<2>(chunk(i))).sum()"
        assert body.count(old) == 1
        body = body.replace(old, "super::gather::scan::<WAY>(self, count, chunk)")
        text = text[:end] + body + text[end:]
    if path == "src/v3/pair128.rs":
        method = """
        /// Compare equivalent input load orders in the private lab build.
        pub fn read_group<const WAY: u8, const HALF: bool>(&self, text: &str) -> u64 {
            self.grouped::<WAY, HALF>(text)
        }
        """
        spot = text.index("    /// One header")
        text = text[:spot] + method + text[spot:]
    return text


def build():
    export_core(CRATE, source)
    src = (HERE / "compare.rs").read_text()
    before = "    let start = Instant::now();\n    match name {"
    marker = '        "compact" => {'
    assert src.count(before) == src.count(marker) == 1
    src = src.replace(before, scale.POOL + before)
    ops = []
    for k, (way, small) in VARIANTS.items():
        ops.append(f"""
        "{k}" => {{
            let p=Estimator::new(model).unwrap().profile();
            let file=format!("plain/{{}}-plain128.tlp",p.name());
            let data=fs::read(lab.join(file)).unwrap();
            let c=light::v3::experimental::Pair128::from_weights(&data).unwrap();
            assert_eq!(c.profile(), p);
            serve(args,&[("{k}",&|s|c.read_group::<{way},{str(small).lower()}>(s))],start);
        }}
        """)
    src = src.replace(marker, "".join(ops) + pair_check.BRANCH + marker)
    compare.build(CRATE, src, rayon=True)


def signature():
    assert scale.signature() == json.loads((scale.ROOT / "manifest.json").read_bytes())
    return {
        "scale": digest(scale.ROOT / "manifest.json"),
        "binary": digest(EXE),
        "methods": list(STUDY.methods),
        "groups": list(STUDY.groups),
        "gap_ms": GAP_MS,
        "threads": 4,
    }


def parity(spec):
    # Include the entire size sweep, real forum, article, code and dialogue
    # panels, plus synthetic boundaries, even when not timed.
    files = [scale.path(g) for g in scale.STUDY.groups]
    files.append(LAB / "synthetic/plain.json")
    cases = 0
    for i in PILOT:
        with np.load(scale.ROOT / f"{i}.npz") as reference:
            expected = {}
            for small, key in ((False, "pair128"), (True, "half")):
                z = pair_check.values(EXE, files, i, key)
                np.testing.assert_array_equal(z[: len(reference[key])], reference[key])
                expected[small] = z
        for k, (_, small) in VARIANTS.items():
            actual = pair_check.values(EXE, files, i, k)
            np.testing.assert_array_equal(actual, expected[small], err_msg=k)
        cases += len(expected[False])
        print("verified profile", i, flush=True)
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        assert spec == json.loads(manifest.read_bytes())
    else:
        json_out(manifest, spec)
    print(
        "matched",
        cases,
        "strings and profiles for each of",
        len(VARIANTS),
        "versions",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "check", "first", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    op = ap.parse_args().op
    if op == "build":
        build()
    elif op == "check":
        parity(signature())
    else:
        STUDY.run(False, op == "report", signature())

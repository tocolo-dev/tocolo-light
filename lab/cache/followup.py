"""Build isolated post-screen Rust methods, all against the frozen Compact data."""

import argparse
import hashlib
import json

import compare
from build import control, digest, put
from cache_lab import HERE, LAB, export_core, json_out
from labels import EXACT, PROFILES

SOURCE = "fd0f2216c585ac105342946e5e098ef9580c6f35"
CRATE = LAB / "transfer-worker"
EXE = CRATE / "target/release/cascade"
DEST = LAB / "extra"
METHODS = ("regular", "compact", "shared", "pair", "quartet")
PREFIX = """        // These two five-byte contexts overlap. One load supplies both.
        if Self::SHARED && STEP == 2 {
            while b.len() >= 38 {
                for i in 0..8 {
                    let w = load(b, i * 4);
                    sum += self.point(w) + self.point(w >> 16);
                }
                b = &b[32..];
                points += 16;
            }
        }
"""


def optimized(path):
    src = control(path, SOURCE).decode()
    if path == "src/v3/compact.rs":
        marker = "impl SegmentScores for Compact<'_> {"
        assert src.count(marker) == 1
        return src.replace(marker, marker + "\n    const SHARED: bool = true;\n")
    if path == "src/v3/segmented.rs":
        start = "pub(super) trait SegmentScores {"
        marker = "        while b.len() >= 7 * STEP + 8 {"
        assert src.count(marker) == src.count(start) == 1
        return src.replace(marker, PREFIX + marker).replace(
            start, start + "\n    const SHARED: bool = false;"
        )
    raise ValueError(path)


def source(path, src):
    if path == "src/v3/compact.rs":
        return optimized(path)
    if path == "src/v3/segmented.rs":
        return optimized(path).replace("fn load(", "pub(super) fn load(")
    if path == "src/v3/mod.rs":
        src = control(path, SOURCE).decode()
        names = {
            "prior": control("src/v3/compact.rs", SOURCE).decode(),
            "stream": (HERE / "stream.rs").read_text(),
        }
        for module, body in names.items():
            src += (
                "\n#[allow(missing_docs, dead_code)]pub mod "
                + module
                + " {\n"
                + body
                + "\n}\n"
            )
        return src
    if path == "src/v3/experimental.rs":
        return control(path, SOURCE).decode()
    return src


def build():
    export_core(CRATE, source)
    main = (HERE / "compare.rs").read_text()
    marker = '        "compact" => {'
    assert main.count(marker) == 1
    insert = """
        "compact" => {
            let data=small();
            let c=light::v3::prior::Compact::from_weights(&data).unwrap();
            assert_eq!(c.profile(),Estimator::new(model).unwrap().profile());
            serve(args,&[("compact",&|s|c.tokens(s))],start);
        }
        "shared" => {
            let data=small();
            let c=Compact::from_weights(&data).unwrap();
            assert_eq!(c.profile(),Estimator::new(model).unwrap().profile());
            serve(args,&[("shared",&|s|c.tokens(s))],start);
        }
    """
    for k in ("pair", "quartet"):
        insert += """
        "KEY" => {
            let data=small();
            let c=Compact::from_weights(&data).unwrap();
            assert_eq!(c.profile(),Estimator::new(model).unwrap().profile());
            let name=c.profile().name();
            let extra=fs::read(lab.join(format!("extra/{name}-KEY.bin"))).unwrap();
            let f=light::v3::stream::Stream::<FOUR>::new(c,&extra);
            serve(args,&[("KEY",&|s|f.tokens(s))],start);
        }
        """.replace("KEY", k).replace("FOUR", str(k == "quartet").lower())
    main = (
        main[: main.index(marker)] + insert + main[main.index('        "sel" => {') :]
    )
    compare.build(CRATE, main)


def pack(i, k):
    if k == "quartet":
        data = (LAB / f"quartets/final/b16-{i}.bin").read_bytes()
    else:
        assert k == "pair"
        raw = (LAB / f"scores/long/p16+h16-{i}.bin").read_bytes()
        data = raw[:65536] + raw[65536:].translate(bytes(x ^ 128 for x in range(256)))
    assert len(data) == 131072
    return data


def assemble(check):
    manifest = HERE / "long_packs.json"
    expected = json.loads(manifest.read_bytes()) if manifest.exists() else None
    hashes = {}
    for i in EXACT:
        for k in ("pair", "quartet"):
            dest = DEST / f"{PROFILES[i][0]}-{k}.bin"
            raw = pack(i, k)
            if expected is not None:
                assert hashlib.sha256(raw).hexdigest() == expected[dest.name]
            if check:
                assert dest.read_bytes() == raw
            else:
                put(dest, raw)
            hashes[dest.name] = digest(dest)
    if check or expected is not None:
        assert hashes == expected
    else:
        json_out(manifest, hashes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "assemble", "check"))
    if not __debug__:
        raise RuntimeError("Use checks")
    action = ap.parse_args().op
    if action == "build":
        build()
    else:
        assemble(action == "check")

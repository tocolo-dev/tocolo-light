"""Assemble cache-sized packs and build an isolated first-pass comparison."""

import argparse
import hashlib
import json

import compare
from build import control, digest, put
from cache_lab import HERE, LAB, export_core, json_out
from followup import SOURCE, optimized
from labels import EXACT, PROFILES
from stand_screen import load

CRATE = LAB / "stand-worker"
EXE = CRATE / "target/release/cascade"
PACKS = LAB / "plain"
SIZES = {
    "plain32": (14, 14, 0),
    "plain48": (14, 14, 14),
    "plain80": (16, 14, 0),
    "plain96": (16, 14, 14),
    "plain128": (16, 0, 16),
}
METHODS = ("regular", "compact", "segmented", *SIZES, "bytes4")


def dimensions(k):
    return tuple(1 << bits if bits else 0 for bits in SIZES[k])


def spec(k):
    b, t, f = SIZES[k]
    parts = ["p16" if b == 16 else "u14"]
    if t:
        parts.append(f"r{t}")
    if f:
        parts.append(f"h{f}")
    return "+".join(parts)


def filename(i, k):
    return f"{PROFILES[i][0]}-{k}.tlp"


def pack(i, k):
    method = spec(k)
    folder = "long" if k == "plain128" else "plainfull"
    return b"P" + bytes((*SIZES[k], i, 0, 0, 0)) + load(i, folder, method)


def assemble(check):
    path = HERE / "plain_packs.json"
    expected = json.loads(path.read_bytes()) if path.exists() else None
    hashes = {}
    for i in EXACT:
        for k in SIZES:
            data = pack(i, k)
            file = PACKS / filename(i, k)
            assert len(data) == sum(dimensions(k)) + 8 == 1024 * int(k[5:]) + 8
            if expected is not None:
                assert hashlib.sha256(data).hexdigest() == expected[file.name]
            if check:
                assert file.read_bytes() == data
            else:
                put(file, data)
            hashes[file.name] = digest(file)
    if check or expected is not None:
        assert hashes == expected
    else:
        json_out(path, hashes)


def source(path, src):
    if path == "src/v3/segmented.rs":
        # Shared loads apply only to Plain. Compact and Segmented retain
        # the original section implementation via the default const false.
        return optimized(path)
    if path == "src/v3/mod.rs":
        return (
            control(path, SOURCE).decode()
            + "\n#[allow(missing_docs)] pub mod plain {\n"
            + (HERE / "plain.rs").read_text()
            + "\n}\n"
        )
    if path in ("src/v3/compact.rs", "src/v3/experimental.rs"):
        return control(path, SOURCE).decode()
    return src


def main_source():
    template = (HERE / "compare.rs").read_text()
    marker = '        "compact" => {'
    assert template.count(marker) == 1
    branches = []
    checks = []
    for k in SIZES:
        dims = ",".join(map(str, dimensions(k)))
        prelude = f"""
            type Scorer<'a> = light::v3::plain::Plain<'a,{dims}>;
            let profile = Estimator::new(model).unwrap().profile();
            let file = format!("plain/{{}}-{k}.tlp", profile.name());
            let data = fs::read(lab.join(file)).unwrap();
            let c = Scorer::new(&data).unwrap();
            assert_eq!(c.profile(),profile);
        """
        branches.append(
            f'"{k}" => {{ {prelude} serve(args,&[("{k}",&|s|c.tokens(s))],start); }}'
        )
        checks.append(f'''"check-{k}" => {{
            {prelude}
            assert!(Scorer::new(&data[1..]).is_none());
            let mut bad=data.clone();
            for idx in 0..8 {{
                bad[idx] ^= 128;
                assert!(Scorer::new(&bad).is_none());
                bad[idx] ^= 128;
            }}
            serve(args,&[("{k}",&|s| {{
                let r=c.estimate(s);
                assert_eq!(r.family,profile);
                assert_eq!(r.quality,"estimate");
                assert_eq!(r.mode,light::v3::Mode::Selective);
                assert_eq!(r.method,"tocolo-light-plain");
                assert_eq!(r.total_bytes,s.len());
                assert_eq!(r.sampled_bytes,r.mode.payload(s.len()));
                assert_eq!(r.tokens,c.tokens(s));
                r.tokens
            }})],start);
        }}''')
    return template.replace(marker, "\n".join(branches + checks) + "\n" + marker)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("assemble", "check", "build"))
    if not __debug__:
        raise RuntimeError("Use checks")
    action = ap.parse_args().op
    if action == "build":
        export_core(CRATE, source)
        compare.build(CRATE, main_source())
    else:
        assemble(action == "check")

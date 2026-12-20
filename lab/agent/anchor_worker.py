"""Build the model-blind variants next to the same Rust baselines."""

import argparse

import anchor_cases as cases
import energy
import linked
import prospect_cases as previous
from build import digest
from cache_lab import LAB
from confirm_build import change
from labels import model
from traces import HERE

CRATE = LAB / "anchor-agent"
EXE = CRATE / "target/release/cascade"
SHARED = ("scaled", "scaled_scan", "shared", "shared_auto", "shared_scan")
SELECTED = ("nearest", "near_scale")
METHODS = ("density", "bytes_add", *SHARED, *SELECTED)
OFFSET = ("scaled", "nearest", "near_scale")


def source():
    src = linked.source()
    src = change(
        src, 'let lab = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();', ""
    )
    src = change(
        src, 'let file = format!("plain/{}-plain128.tlp", profile.name());', ""
    )
    src = change(src, "fs::read(lab.join(file))", "fs::read(args.next().unwrap())")
    branches = """
        "density" => run.ratio(),
        "scaled" | "scaled_scan" | "shared" | "shared_auto" | "shared_scan" => {
            // Temporary layout adapter for the two headerless 64 KiB arrays.
            // No shared pack is accepted or advertised as a named model.
            let mut data = Vec::with_capacity(Pair128::WEIGHT_BYTES);
            data.extend_from_slice(&[b'P',16,0,16,0,0,0,0]);
            data.extend(fs::read(args.next().unwrap()).unwrap());
            let table=Pair128::from_weights(&data).unwrap();
            match name {
                "shared"=>run.linked(table,"rolling"),
                "shared_auto"=>run.linked(table,"auto"),
                "shared_scan"=>run.linked(table,"scan"),
                _=>run.scale(&[table],name=="scaled_scan"),
            }
        }
        "nearest" | "near_scale" => {
            let data: Vec<_>=args.map(|p|fs::read(p).unwrap()).collect();
            let tables:Vec<_>=data.iter().map(|b|Pair128::from_weights(b).unwrap()).collect();
            assert_eq!(tables.len(),3);
            if name=="nearest"{run.select(&tables)}else{run.scale(&tables,false)}
        }
    """
    src = change(
        src,
        '    match name {\n        "regular"',
        "    match name {\n" + branches + '        "regular"',
    )
    return src + "\n" + (HERE / "anchor.rs").read_text()


def verify():
    assert source() == (CRATE / "src/main.rs").read_text()
    assert digest(CRATE / "Cargo.lock") == digest(HERE / "Cargo.lock")
    return digest(EXE)


def pack(i):
    return previous.table(previous.CHOICE, i)


def worker(i, k, path):
    args = [path]
    if k in SELECTED:
        args.extend(map(pack, cases.ROUTES))
    elif k in SHARED:
        args.append(cases.BASE / "shared.bin")
    elif k in ("rolling", "auto", "scan"):
        args.append(pack(i))
    # Clear model identity even at the worker boundary.
    tag = "unknown" if k in METHODS else model(i)
    return energy.worker(str(EXE), args, k + ":" + tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "check"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if p.parse_args().op == "build":
        linked.build(CRATE, source)
    print("checked native anchor worker", verify())

"""Log actual table addresses in a private copy of the Rust control."""

import argparse
import json
import subprocess

import numpy as np
from cache_lab import GROUPS, LAB, OUT, PILOT, csv_out, worker
from labels import PROFILES, group_counts, inputs

FOLDER = LAB / "addresses"
MAIN = r"""
#![forbid(unsafe_code)]
use std::{env,fs};
use light::v3::experimental::Segmented;
fn main() {
    let args = env::args().collect::<Vec<_>>();
    let b = fs::read(&args[1]).unwrap();
    let table = Segmented::from_weights(&b).unwrap();
    let t: Vec<String> = serde_json::from_slice(&fs::read(&args[2]).unwrap()).unwrap();
    let counts = t.iter().map(|s| table.tokens(s)).collect::<Vec<_>>();
    table.flush(&args[3]);
    println!("{}", serde_json::to_string(&counts).unwrap());
}
"""
HELPER = r"""
extern crate std;
std::thread_local! {
    static TRACE: std::cell::RefCell<std::vec::Vec<u8>> = const {
        std::cell::RefCell::new(std::vec::Vec::new())
    };
}
fn visit(at: usize) {
    TRACE.with(|t| t.borrow_mut().extend_from_slice(&(at as u32).to_le_bytes()));
}
impl Segmented<'_> {
    /// Write the table addresses for this test only.
    pub fn flush(&self, path: &str) {
        TRACE.with(|t| std::fs::write(path, t.borrow().as_slice()).unwrap());
    }
}
"""


def instrument(path, src):
    if path != "src/v3/segmented.rs":
        return src
    for needle, insert in (
        (
            "i64::from(self.base[",
            "visit(x as usize & 0xff_ffff); visit(TABLE + index);",
        ),
        ("let entry = u32::", "visit(2 * TABLE + 4 * (h >> 44) as usize);"),
    ):
        assert src.count(needle) == 1
        src = src.replace(needle, insert + "\n        " + needle)
    return src + HELPER


def trace():
    binary = worker("trace", MAIN, instrument)
    FOLDER.mkdir(exist_ok=True)
    out = []
    for i in PILOT:
        pack = OUT / "packs" / (PROFILES[i][0] + ".tlw")
        for g in GROUPS:
            (file,) = inputs(g)
            path = FOLDER / f"{g}-{i}.bin"
            actual = json.loads(subprocess.check_output([binary, pack, file, path]))
            np.testing.assert_array_equal(
                actual, group_counts("short", i, g)["segmented"]
            )
            a = np.fromfile(path, "<u4")
            rows = {
                "base": a[a < 2**24],
                "correction": a[(a >= 2**24) & (a < 2**25)],
                "words": a[a >= 2**25],
                "total": a,
            }
            for key, v in rows.items():
                # The three arrays are modeled as line aligned. The pack header
                # or a different allocator alignment may shift line crossings.
                lines = len(np.unique(v >> 7))
                out.append(
                    {
                        "profile": i,
                        "group": g,
                        "table": key,
                        "n": len(actual),
                        "loads": len(v),
                        "distinct_entries": len(np.unique(v)),
                        "lines_128b": lines,
                        "touched_kib": lines / 8,
                        "pages_16k": len(np.unique(v >> 14)),
                    }
                )
            print(i, g, out[-1], flush=True)
    csv_out("footprint.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    trace()

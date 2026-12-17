"""Study joint four-byte estimation, layout, and a branch-free tag check."""

import argparse
import subprocess

import field_benchmark as field
import stencil_benchmark as pilot
from boundary_labels import OUT
from energy import digest, private_crate, put
from language_benchmark import capture
from profiles import PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "lean-native"
DIR = OUT / "lean"
GROUPS = (field.GROUP, *field.VALIDATE)
JOBS = tuple(
    (g, i)
    for g in ("field", "syntax", "transfer", "practical", "challenge", "128000")
    for i in REPRESENTATIVE
)
OPS = (
    "direct",
    "tech_direct",
    "tech_stride",
    "new_fast",
    "new_balanced",
    "block_plain",
    "block_tag",
    "select",
    "mask",
    "reverse",
    "word",
    "word_mask",
    "block_direct",
    "mask3",
    "joint_three",
    "joint_five",
    "select_three",
    "select_five",
)

paths = field.paths


def profiles(group):
    return REPRESENTATIVE if group in ("8192", "128000") else pilot.PILOT


def weights(i):
    family = PROFILES[i][0]
    return {
        k: digest(OUT / f"{k}-{family}.bin")
        for k in (
            "technical-corrected",
            "technical-delta",
            "command-direct",
            "technical-direct",
            "technical-stride",
            "block-tag",
            "block-plain",
            "block-direct",
            "joint-three",
            "joint-five",
        )
    }


def timed(group):
    if group in ("syntax", "transfer", "field"):
        return (*OPS, "regular")
    return (
        *(
            k
            for k in OPS
            if k
            not in (
                "direct",
                "block_direct",
                "select_three",
                "select_five",
                "reverse",
                "mask",
                "word_mask",
                "block_tag",
            )
        ),
        "regular",
    )


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def choices(text):
    # Keep the frozen block source intact. In the private build, add a
    # defaulted compile-time switch so all variants share the very same loop.
    changes = (
        (
            "pub struct Block<'a, const SHORT: usize, const LONG: usize>",
            "pub struct Block<'a, const SHORT: usize, const LONG: usize, const PICK: usize = 0>",
        ),
        (
            "impl<'a, const SHORT: usize, const LONG: usize> Block<'a, SHORT, LONG>",
            "impl<'a, const SHORT: usize, const LONG: usize, const PICK: usize> Block<'a, SHORT, LONG, PICK>",
        ),
        (
            "let raw = self.extra[(h >> 43) as usize];",
            """if PICK == 4 || PICK == 5 {
                let p = &self.extra[(h >> 43) as usize];
                let v = u16::from_le_bytes(*p.first_chunk::<2>().unwrap());
                let tag = (h >> 35) as u8;
                let delta = if PICK == 4 {
                    select::signed::<1>(v, tag)
                } else {
                    select::signed::<2>(v, tag)
                };
                let left = self.pair(x as u32);
                let right = if both { self.pair((x >> 16) as u32) } else { 0 };
                return left + right + delta;
            }
            let raw = self.extra[(h >> 43) as usize];""",
        ),
        (
            "if v as u8 == (h >> 35) as u8 {",
            """if PICK != 0 {
                select::signed::<PICK>(v, (h >> 35) as u8) as i8
            } else if v as u8 == (h >> 35) as u8 {""",
        ),
    )
    for a, b in changes:
        if text.count(a) != 1:
            raise ValueError("Unexpected block implementation")
        text = text.replace(a, b)
    return text + "\nmod select;\n"


def build():
    core = private_crate(
        NATIVE,
        boundary=True,
        stride=True,
        modules=("six", "fold", "block"),
        extensions=(("boundary", "stream"),),
        exposed=(("boundary", "stream"),),
    )
    target = core / "src/v2/block.rs"
    put(target, choices(target.read_text()).encode())
    put(target.parent / "block/select.rs", (ROOT / "lab/select.rs").read_bytes())
    return native(True, folder=NATIVE, light=core, source="lean_bench.rs")


def test():
    for cmd in (
        ["test", "--release", "-p", "tocolo-light", "--lib"],
        [
            "clippy",
            "--release",
            "--features",
            "parallel",
            "--bin",
            "v2-benchmark",
            "--",
            "-D",
            "warnings",
        ],
        [
            "clippy",
            "--release",
            "-p",
            "tocolo-light",
            "--lib",
            "--tests",
            "--",
            "-D",
            "warnings",
        ],
    ):
        subprocess.run(["cargo", cmd[0], "--offline", *cmd[1:]], cwd=NATIVE, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("test", "validation", "measure"))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "test":
            build()
            test()
        elif task == "validation":
            exe = build()
            for g in GROUPS:
                capture(exe, g, paths(g), OPS, weights, DIR, profiles(g), light)
            (DIR / "executable.sha256").write_text(digest(exe) + "\n")
        else:
            exe = NATIVE / "target/release/v2-benchmark"
            assert digest(exe) == (DIR / "executable.sha256").read_text().strip()
            record(exe, JOBS, args.resume, weights, runfile, paths, timed)

"""Freeze the checks for formatting and measure the cost of falling back."""

import argparse
import functools
import itertools
import json

import policy_benchmark as prior
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from guard_references import DIR, GROUPS, SOURCE, pinned
from language_benchmark import capture, check_inputs
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "guard-native"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
VALIDATE = (*prior.GROUPS, *prior.VALIDATE)
JOBS = tuple(
    (g, i)
    for g in ("everyday", "longform", "reading", "field", "syntax", *GROUPS)
    for i in REPRESENTATIVE
)
CONTROLS = (
    "bytes4",
    "chars4",
    "next_fast",
    "next_balanced",
    "sparse",
    "dense",
    "policy_fast",
    "policy_detailed",
    "selective",
)
ALTERNATIVES = (
    "coverage_fast",
    "coverage",
    "consensus",
    "veto",
    "split_fast",
    "split",
    "adaptive",
)
SAME = ("split_fast_cached", "split_cached")
OPS = (*CONTROLS, *ALTERNATIVES, *SAME, "route_fast", "route_balanced", "possible")
PIECES = ("sparse", "dense")


def paths(group):
    if group in GROUPS:
        return [DIR / (group + ".json")]
    return prior.paths(group)


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(group):
    assert group in (*VALIDATE, *GROUPS)
    return (*CONTROLS, *ALTERNATIVES, *SAME, "regular")


def possible(raw):
    n = len(raw)
    if not 12 <= n <= 4096 or (raw[0] | raw[n // 2] | raw[-1]) < 128:
        return False
    # Compare literal byte slices independently of the Rust shifts.
    return any(
        raw[i : i + 4] == raw[i + 4 : i + 8] or raw[i : i + 5] == raw[i + 3 : i + 8]
        for i in range(0, n - 7, 4)
    )


def segment(text):
    start = 0
    pos = 0
    for c, run in itertools.groupby(text):
        end = pos + sum(1 for _ in run)
        if (end - pos) * len(c.encode()) >= 12:
            if start < pos:
                yield text[start:pos]
            yield text[pos:end]
            start = end
        pos = end
    if start < len(text):
        yield text[start:]


@functools.cache
def layout(group):
    texts = [s for f in paths(group) for s in json.loads(f.read_bytes())]
    sizes = []
    flags = []
    pieces = []
    split = {}
    for j, s in enumerate(texts):
        b = s.encode()
        sizes.append(len(b))
        flags.append(possible(b))
        if not flags[-1]:
            continue
        parts = list(segment(s))
        assert all(parts) and "".join(parts) == s
        if len(parts) > 1:
            split[j] = slice(len(pieces), len(pieces) + len(parts))
            pieces.extend(parts)
    return texts, sizes, flags, pieces, split


def partfile(group):
    return DIR / f"parts-{group}.json"


def build():
    # Copy only the source tree of the existing, checked worker.
    # Add the new module and apply the coverage rule to its cached loop.
    prior.check_frozen()
    origin = prior.NATIVE / "light"
    core = NATIVE / "light"
    for path in (
        origin / "Cargo.toml",
        origin / "build.rs",
        *(origin / "src").rglob("*"),
    ):
        if path.is_file():
            put(core / path.relative_to(origin), path.read_bytes())
    v2 = core / "src/v2"
    mod = v2 / "mod.rs"
    put(mod, mod.read_bytes() + b"\npub mod guard;\n")
    put(v2 / "guard.rs", (ROOT / "lab/guard.rs").read_bytes())
    scan = v2 / "han/scan.rs"
    original = (ROOT / "lab/han_scan.rs").read_text()
    assert original == scan.read_text()
    # Preserve the original entry point and its equality checks.
    header = "pub fn tokens<const CAP: usize, const BLOCKS: bool>(&self, text: &str) -> Option<u64> {"
    assert original.count(header) == 1
    original = original.replace(
        header,
        header
        + """
        self.checked::<CAP,BLOCKS,false>(text)
    }

    /// Optionally require three quarters Han coverage on complete scans.
    #[inline]
    pub fn checked<const CAP: usize, const BLOCKS: bool, const STRICT: bool>(&self, text: &str) -> Option<u64> {""",
    )
    condition = "6 * (score.han as usize) < score.bytes"
    assert original.count(condition) == 1
    stricter = (
        condition + " || (STRICT && n <= CAP && 4 * (score.han as usize) < score.bytes)"
    )
    put(scan, original.replace(condition, stricter).encode())
    return native(True, folder=NATIVE, light=core, source="guard_bench.rs")


def snapshot():
    check_inputs(SOURCE, pinned())
    previous = prior.check_frozen()
    sources = (
        "guard.rs",
        "guard_bench.rs",
        "guard_inputs.py",
        "guard_references.py",
        "guard_benchmark.py",
        "guard_report.py",
        "han.rs",
        "han_scan.rs",
        "policy.rs",
        "policy_report.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "controls": digest(prior.FROZEN),
        "executable": digest(EXE),
        "parameters": previous["parameters"],
        "sources": {k: digest(ROOT / "lab" / k) for k in sources},
        "input_manifest": pinned(),
        "inputs": {
            g: {p.name: digest(p) for p in paths(g)} for g in (*VALIDATE, *GROUPS)
        },
        "independent": digest(DIR / "counts.json"),
        "operations": list(OPS),
    }


def check_frozen():
    snap = json.loads(FROZEN.read_bytes())
    assert snap == snapshot()
    return snap


def run(task, check, resume):
    if task == "test":
        build()
        test_native(NATIVE)
        return
    if task == "freeze":
        if not check:
            build()
        export(FROZEN, snapshot(), check)
        return
    snap = check_frozen()
    if task == "measure":
        record(EXE, JOBS, resume, prior.weights, runfile, paths, timed)
    else:

        def key(i):
            return snap["parameters"][PROFILES[i][0]]

        for g in VALIDATE if task == "validation" else GROUPS:
            capture(EXE, g, paths(g), OPS, key, DIR, EXACT, light)
            pieces = layout(g)[3]
            if pieces:
                # A separate, unmodified Rust process prices the Python
                # fragments, providing an independent check on the split.
                put(partfile(g), json.dumps(pieces, ensure_ascii=False).encode())
                capture(
                    prior.EXE,
                    "parts-" + g,
                    [partfile(g)],
                    PIECES,
                    key,
                    DIR,
                    EXACT,
                    light,
                )
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("test", "freeze", "validation", "score", "measure")
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    for stage in args.tasks:
        run(stage, args.check, args.resume)

"""Add the sampling study to a copy of the fully checked earlier Rust experiment."""

import lexicon_benchmark as prior
from arch_checks import test_native
from boundary_labels import OUT
from energy import put
from profiles import ROOT
from v2_benchmark import native

NATIVE = OUT / "grid-native"
EXE = NATIVE / "target/release/v2-benchmark"


def build():
    prior.check_frozen()
    source = prior.NATIVE / "light"
    core = NATIVE / "light"
    for file in (
        source / "Cargo.toml",
        source / "build.rs",
        *(source / "src").rglob("*"),
    ):
        if file.is_file():
            put(core / file.relative_to(source), file.read_bytes())
    folder = core / "src/v2"
    mod = folder / "fold.rs"
    put(mod, mod.read_bytes() + b"\npub mod grid;\n")
    put(folder / "fold/grid.rs", (ROOT / "lab/grid.rs").read_bytes())
    native(True, folder=NATIVE, light=core, source="grid_bench.rs")
    test_native(NATIVE)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    build()

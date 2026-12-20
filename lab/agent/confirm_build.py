"""Private Rust worker for the fixed-budget and prefix-bias confirmation."""

import subprocess

import native
from build import put, verify_export
from cache_lab import LAB, export_core
from traces import HERE

CRATE = LAB / "confirm-worker"
EXE = CRATE / "target/release/cascade"
WHOLE = {"probe2": (2048, 32), "probe4": (4096, 32), "probe8": (8192, 64)}
UPDATES = {
    "correct": (0, 32),
    "quick1": (1024, 64),
    "quick2": (2048, 32),
    "quick4": (4096, 32),
}


def change(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


def rolling():
    # Build the regular implementation as the default instantiation.
    rust = (HERE / "state.rs").read_text()
    rust = change(
        rust,
        "pub struct Rolling<'a, const STEP: usize>",
        "pub struct Rolling<'a, const STEP:usize,const CAP:usize=0,const WIDTH:usize=32>",
    )
    rust = change(
        rust,
        "impl<'a, const STEP: usize> Rolling<'a, STEP>",
        "impl<'a,const STEP:usize,const CAP:usize,const WIDTH:usize> Rolling<'a,STEP,CAP,WIDTH>",
    )
    rust = change(
        rust,
        "total += i128::from(self.table.section::<STEP>(body));",
        "total += interior::<STEP,CAP,WIDTH>(&self.table,body);",
    )
    return rust + "\n" + (HERE / "bounded.rs").read_text()


def main():
    rust = (HERE / "replay.rs").read_text()
    method = """
    fn adjust<const SIZE:usize,const WIDTH:usize>(&self,c:Pair128<'_>){
        use light::v3::append::Adjusted;
        self.serve(||None,|state,_,chunk,known|{
            if let Some(base)=known{
                *state=Some(Adjusted::<SIZE,WIDTH>::resume(c,chunk,base).unwrap());
                base
            }else{
                state.as_mut().unwrap().push(chunk).unwrap()
            }
        })
    }
    """
    rust = change(rust, "impl Replay {", "impl Replay {" + method)
    branches = ""
    for name, (cap, width) in WHOLE.items():
        branches += f'"{name}"=>run.recount(|s|light::v3::append::fixed::<{cap},{width}>(c,s)),\n'
    for name, (cap, width) in UPDATES.items():
        branches += f'"{name}"=>run.adjust::<{cap},{width}>(c),\n'
    marker = '                "pair" => run.recount(|s| c.tokens(s)),'
    return change(rust, marker, branches + marker)


def build():
    verify_export()
    export_core(CRATE, native.source)
    put(CRATE / "core/src/v3/append.rs", rolling().encode())
    put(CRATE / "src/main.rs", main().encode())
    put(CRATE / "src/checks.rs", (HERE / "checks.rs").read_bytes())
    put(CRATE / "Cargo.toml", native.MANIFEST.encode())
    put(CRATE / "Cargo.lock", (HERE / "Cargo.lock").read_bytes())
    flags = ["--release", "--locked", "--offline"]
    for cmd in [
        ["clippy", *flags, "--all-targets", "--", "-D", "warnings"],
        ["test", *flags, "--bin", "cascade"],
        ["build", *flags, "--bin", "cascade"],
    ]:
        subprocess.run(["cargo", *cmd], cwd=CRATE, check=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    build()

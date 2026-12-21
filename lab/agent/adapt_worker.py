"""Build the original private agent scorer with bounded diagnostics added."""

import argparse
import subprocess

import adapt_budget as budget
import confirm_build
import energy
import linked
import native
from build import control, digest, put, verify_export
from cache_lab import LAB, PROJECT
from labels import model
from traces import HERE
from truth import table

CRATE = LAB / "adapt-agent"
EXE = CRATE / "target/release/cascade"
FIXED = {"fixed1": (1024, 16), "fixed2": (2048, 32), "fixed4": (4096, 32)}
CAPPED = {"cap1": (1024, 32), "cap2": (2048, 64), "cap4": (4096, 16)}
KERNELS = {
    "pair": ("standard", "pair"),
    "rolling": ("standard", "rolling"),
    "auto": ("standard", "auto"),
    "scan": ("standard", "scan"),
    "fit_pair": ("balanced", "pair"),
    "fit_roll": ("balanced", "rolling"),
    "fit_auto": ("balanced", "auto"),
    "fit_scan": ("balanced", "scan"),
    "agent_roll": ("agent", "rolling"),
    "blend_roll": ("blend", "rolling"),
    **{k: ("balanced", k) for k in (*FIXED, *CAPPED)},
}
WHOLE = (
    "regular",
    "sampled",
    "hf",
    "legacy",
    "bytes4",
    "pair",
    "fit_pair",
    "fit_scan",
    *FIXED,
)
UPDATE = (
    "regular",
    "stream",
    "hf_add",
    "legacy",
    "rolling",
    "fit_roll",
    "fit_auto",
    "fit_scan",
    "bytes_add",
    "cap1",
    "cap2",
)
METHODS = tuple(dict.fromkeys((*WHOLE, *UPDATE, *KERNELS, "chars4", "exact_add")))
SEEDED = (
    "rolling",
    "fit_roll",
    "agent_roll",
    "blend_roll",
    "bytes_add",
    "hf_add",
    "exact_add",
    *CAPPED,
)


def source():
    text = linked.source()
    change = confirm_build.change
    text = change(
        text, 'let lab = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();', ""
    )
    text = change(
        text, 'let file = format!("plain/{}-plain128.tlp", profile.name());', ""
    )
    text = change(text, "fs::read(lab.join(file))", "fs::read(args.next().unwrap())")
    marker = '                "pair" => run.recount(|s| c.tokens(s)),'
    extra = ""
    for key, (size, width) in FIXED.items():
        extra += f'"{key}"=>run.recount(|s|light::v3::append::fixed::<{size},{width}>(c,s)),\n'
    for key, (size, width) in CAPPED.items():
        extra += f'"{key}"=>run.capped::<{size},{width}>(c),\n'
    text = change(text, marker, extra + marker)
    return text + "\n" + (HERE / "adapt_worker.rs").read_text()


def stage():
    # Keep historical comparisons reproducible after grouped reads.
    # Only the staged private copy uses the original sampled loop.
    manifest = (PROJECT / "Cargo.toml").read_text().split("[workspace]")[0]
    files = {
        "core/Cargo.toml": manifest.encode(),
        "Cargo.toml": native.MANIFEST.encode(),
        "Cargo.lock": (HERE / "Cargo.lock").read_bytes(),
        "src/main.rs": source().encode(),
    }
    for p in (PROJECT / "build.rs", *(PROJECT / "src").rglob("*")):
        if p.is_file():
            key = "core/" + str(p.relative_to(PROJECT))
            if key == "core/src/v3/segmented.rs":
                files[key] = control(
                    "src/v3/segmented.rs", "7317016f35922184c1af1e40c0cb333164b133fe"
                )
            else:
                files[key] = p.read_bytes()
    files["core/src/v3/mod.rs"] += b"\n#[allow(missing_docs)] pub mod append;\n"
    files["core/src/v3/append.rs"] = confirm_build.rolling().encode()
    return files


def check():
    for name, data in stage().items():
        assert (CRATE / name).read_bytes() == data, name
    return digest(EXE)


def build():
    verify_export()
    assert len(WHOLE) == len(UPDATE) == 11
    for name, data in stage().items():
        put(CRATE / name, data)
    flags = ["--release", "--locked", "--offline"]
    for cmd in [
        ["clippy", *flags, "--all-targets", "--", "-D", "warnings"],
        ["test", *flags, "--bin", "cascade"],
        ["build", *flags, "--bin", "cascade"],
    ]:
        subprocess.run(["cargo", *cmd], check=True, cwd=CRATE)
    print("verified worker", check())


def paths(i, k, file):
    if k in KERNELS:
        return [file, budget.path(KERNELS[k][0], i)]
    if k.startswith("hf"):
        return [file, table(i)]
    return [file]


def worker(i, k, file):
    kernel = KERNELS[k][1] if k in KERNELS else k
    return energy.worker(str(EXE), paths(i, k, file), kernel + ":" + model(i))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "check"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if p.parse_args().op == "build":
        build()
    else:
        print(check())

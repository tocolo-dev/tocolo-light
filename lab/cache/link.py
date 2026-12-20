"""Inspect an actual linked Light-only application. Never load full Tocolo here."""

import argparse
import subprocess

import stand
from build import put
from cache_lab import HERE, LAB, csv_out, export_core

CARGO = """[workspace]
[package]
name="plain"
version="0.0.0"
edition="2024"
publish=false
[dependencies]
light={package="tocolo-light",path="core",default-features=false,features=["experimental"]}
[profile.release]
lto="thin"
strip="symbols"
"""


def slim(path, src):
    src = stand.source(path, src)
    if path != "src/sample.rs":
        return src
    # Both private demo crates have v3 enabled.
    start = src.index(
        '    #[cfg(any(feature = "v2", feature = "v3"))]\n    pub(crate) fn for_family('
    )
    end = src.index('    #[cfg(feature = "v3")]\n    pub(crate) fn for_rate', start)
    return src[:start] + src[end:] + "\n" + (HERE / "rate_slice.rs").read_text()


def build(name, transform):
    folder = LAB / name
    export_core(folder, transform)
    put(folder / "src/main.rs", (HERE / "plain_cli.rs").read_bytes())
    put(folder / "Cargo.toml", CARGO.encode())
    subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=folder, check=True)
    for op in ("build", "clippy"):
        opts = ["--", "-D", "warnings"] if op == "clippy" else []
        subprocess.run(
            ["cargo", op, "--offline", "--locked", "--release", "-j1", *opts],
            cwd=folder,
            check=True,
        )
    release = folder / "target/release"
    artifact = (release / "plain").read_bytes()
    paths = sorted(release.glob("build/tocolo-light*/**/out/rates.bin"))
    assert paths
    params = {p.name: p.read_bytes() for p in paths[0].parent.glob("*.bin")}
    rates = params["rates.bin"]
    assert len(rates) == 26 * 29072 * 2
    params["stand_rates.bin"] = b"".join(
        rates[start : start + 512] for start in range(316 * 2, len(rates), 29072 * 2)
    )
    data = {"variant": name, "executable": len(artifact)}
    for k in (
        "rates",
        "runs_index",
        "runs_pages",
        "v3_univ_run",
        "v3_fams",
        "density",
        "stand_rates",
    ):
        blob = params.get(k + ".bin")
        data[k] = len(blob) if blob and blob in artifact else 0
    print(data, flush=True)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    rows = [build("plain-demo", stand.source), build("plain-cli", slim)]
    assert rows[0]["rates"] and not rows[1]["rates"]
    assert rows[1]["stand_rates"] == 26 * 512
    subprocess.run(
        [
            "cargo",
            "test",
            "--manifest-path",
            "core/Cargo.toml",
            "--offline",
            "--release",
            "-j1",
            "--lib",
            "--no-default-features",
            "--features",
            "experimental",
            "all_family_rates_agree",
        ],
        cwd=LAB / "plain-cli",
        check=True,
    )
    csv_out("linked.csv", rows)

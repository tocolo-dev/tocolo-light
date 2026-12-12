"""Test clean JVM and .NET packages with the native library shipped in a wheel."""

from pathlib import Path
import argparse
import subprocess
import sys
import tempfile
import zipfile

from common import ROOT, require
from release_identity import standalone_wheel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wheel", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "target/managed")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        build = Path(temp)
        with zipfile.ZipFile(standalone_wheel(args.wheel)) as archive:
            filename = {
                "darwin": "liblexcount.dylib",
                "win32": "lexcount.dll",
                "linux": "liblexcount.so",
            }[sys.platform]
            library = build / filename
            library.write_bytes(archive.read(f"lexcount/{filename}"))

        def run(script, *arguments):
            subprocess.run(
                [sys.executable, ROOT / "bindings" / script, *arguments],
                check=True,
                cwd=build,
            )

        refs = ROOT / "target/verification/references"
        run("jvm/fetch_kotlin.py", refs)
        run("jvm/fetch_jna.py", refs)
        for name, extra in (("jvm", []), ("jvm-jna", ["--jna", refs])):
            run(
                "jvm/build.py",
                "--out",
                build / name,
                "--test",
                "--library",
                library,
                "--kotlin",
                refs,
                *extra,
            )
        run("dotnet/verify.py", "--library", library, "--work-dir", build / "dotnet")
        jars = list(build.glob("jvm*/*.jar"))
        packages = list((build / "dotnet/feed").glob("*.nupkg"))
        require(len(jars) == 4 and len(packages) == 1, "missing managed archives")
        for package in [*jars, *packages]:
            package.replace(out / package.name)


if __name__ == "__main__":
    main()

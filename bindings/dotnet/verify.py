"""Build a NuGet package and run a fresh, local-feed-only consumer."""

import argparse
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package", type=Path, help="Use a prebuilt NuGet archive"
    )
    parser.add_argument("--framework", choices=("net10.0", "net11.0"), default="net10.0")
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument(
        "--cache", type=Path, help="Include a verified Qwen3-8B artifact"
    )
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    cache = str(args.cache.resolve(strict=True)) if args.cache else ""
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        parser.error("--work-dir must be empty to test a fresh installation")
    env = {
        **os.environ,
        "DOTNET_CLI_HOME": str(work / "home"),
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE": "true",
        "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false",
        "DOTNET_NOLOGO": "1",
        "NUGET_PACKAGES": str(work / "packages"),
        "LEXCOUNT_LIBRARY": str(library),
    }

    def dotnet(*command):
        subprocess.run(["dotnet", *command], cwd=work, env=env, check=True)

    feed = work / "feed"
    feed.mkdir()
    config = work / "NuGet.Config"
    config.write_text(
        '<configuration><packageSources><clear/><add key="local" value="feed"/>'
        "</packageSources></configuration>",
        encoding="utf-8",
    )
    flags = [
        "-c",
        "Release",
        "--disable-build-servers",
        f"-p:RestoreConfigFile={config}",
        "-p:NuGetAudit=false",
    ]
    project = ROOT / "Lexcount" / "Lexcount.csproj"
    version = ET.parse(project).findtext("PropertyGroup/Version")
    package = feed / f"Lexcount.{version}.nupkg"
    if args.package:
        shutil.copyfile(args.package.resolve(strict=True), package)
    else:
        dotnet("pack", project, *flags, "-o", feed, "--artifacts-path", work / "build")
    with zipfile.ZipFile(package) as archive:
        for entry in ("README.md", "LICENSE", "lib/net10.0/Lexcount.Managed.xml"):
            archive.getinfo(entry)
        assembly = archive.read("lib/net10.0/Lexcount.Managed.dll")

    # Restore from the archive, never via a ProjectReference or the user's NuGet cache.
    consumer = work / "consumer"
    consumer.mkdir()
    for source in (ROOT / "Consumer").iterdir():
        if source.suffix in (".cs", ".csproj"):
            shutil.copyfile(source, consumer / source.name)
    app = work / "app"
    dotnet(
        "build",
        consumer / "Lexcount.Consumer.csproj",
        *flags,
        # Override both properties so restore and compilation use the same target.
        f"-p:TargetFrameworks={args.framework}",
        f"-p:TargetFramework={args.framework}",
        f"-p:LexcountVersion={version}",
        "-o",
        app,
    )
    if (app / "Lexcount.Managed.dll").read_bytes() != assembly:
        raise ValueError("Consumer did not use the packaged assembly")
    scratch = work / "test-cache"
    scratch.mkdir()
    dotnet(
        app / "Lexcount.Consumer.dll",
        "--self-test",
        ROOT.parents[1] / "tests" / "fixtures",
        scratch,
        cache,
    )


if __name__ == "__main__":
    main()

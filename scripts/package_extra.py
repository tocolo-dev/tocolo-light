"""Build and test host-specific Ruby, JVM and .NET artifacts without publishing."""

import argparse
import hashlib
import os
import platform
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from check_links import check_packaged_links
from package import DIST, LIB, ROOT, TARGET, VERSION, cargo, require_checks
from test_bindings import TOOLS, VECTORS, msbuild_path, run

RELEASE = TARGET / "release"
ARCH = platform.machine().lower()
if ARCH == "aarch64":
    ARCH = "arm64"
if ARCH == "amd64":
    ARCH = "x86_64"
OS = {"darwin": "darwin", "linux": "linux"}.get(sys.platform)
RID = (
    ("osx" if OS == "darwin" else "linux")
    + "-"
    + ("arm64" if ARCH == "arm64" else "x64")
)


def copy_licenses(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for filename in ["LICENSE", "NOTICE"]:
        shutil.copyfile(ROOT / filename, folder / filename)


def ruby(path):
    tag = (
        ARCH + "-darwin"
        if OS == "darwin"
        else ("aarch64" if ARCH == "arm64" else ARCH) + "-linux"
    )
    src = ROOT / "bindings/ruby"
    copy_licenses(path)
    spec = "tocolo-light.gemspec"
    shutil.copyfile(src / spec, path / spec)
    (path / "lib").mkdir()
    for file in [src / "lib/tocolo_light.rb", RELEASE / LIB]:
        shutil.copyfile(file, path / "lib" / file.name)
    run(
        "gem",
        "build",
        spec,
        cwd=path,
        TOCOLO_RUBY_PLATFORM=tag,
        TOCOLO_RUBY_LIB="lib/" + LIB,
    )
    artifact = path / f"tocolo-light-{VERSION}-{tag}.gem"
    home = path / "installed"
    env = {"GEM_HOME": home, "GEM_PATH": home}
    run(
        "gem",
        "install",
        artifact,
        "--local",
        "--no-document",
        "--install-dir",
        home,
        cwd=path,
        **env,
    )
    run("ruby", ROOT / "tests/ruby.rb", cwd=path, **env)
    return artifact


def jvm(path):
    jna = Path(os.environ.get("JNA_JAR", TOOLS / "jna-jpms-5.19.1.jar")).resolve()
    kotlin = Path(os.environ.get("KOTLIN_HOME", TOOLS / "kotlinc")).resolve()
    arch = "aarch64" if ARCH == "arm64" else "x86-64"
    prefix = f"{OS}-{arch}"
    classes = path / "main"
    (classes / prefix).mkdir(parents=True)
    copy_licenses(classes / "META-INF")
    shutil.copyfile(RELEASE / LIB, classes / prefix / LIB)
    src = ROOT / "bindings/jvm"
    assert ET.parse(src / "pom.xml").findtext("{*}version") == VERSION
    javac = ["javac", "-encoding", "UTF-8", "--release", "17", "-Xlint:all", "-Werror"]
    run(
        *javac,
        "-d",
        classes,
        "-cp",
        jna,
        src / "src/main/java/tocolo/light/Estimator.java",
        cwd=path,
    )
    artifact = path / f"tocolo-light-{VERSION}-{prefix}.jar"
    run("jar", "--create", "--file", artifact, "-C", classes, ".", cwd=path)
    cp = os.pathsep.join(map(str, [artifact, jna]))
    tmp = path / "jna"
    tmp.mkdir()
    java = ["java", f"-Djna.tmpdir={tmp}", "-Djna.nosys=true", "-cp"]
    run(
        *javac,
        "-d",
        path / "test",
        "-cp",
        cp,
        ROOT / "tests/JavaContract.java",
        cwd=path,
    )
    run(*java, cp + os.pathsep + str(path / "test"), "JavaContract", VECTORS, cwd=path)
    test = path / "kotlin.jar"
    run(
        kotlin / "bin/kotlinc",
        "-jvm-target",
        "17",
        "-classpath",
        cp,
        "-d",
        test,
        ROOT / "tests/KotlinContract.kt",
        cwd=path,
    )
    run(
        *java,
        os.pathsep.join([cp, str(kotlin / "lib/kotlin-stdlib.jar"), str(test)]),
        "KotlinContractKt",
        VECTORS,
        cwd=path,
    )
    return artifact


def dotnet(path):
    sdk = os.environ.get("DOTNET", "dotnet")
    sdk = Path(sdk).resolve() if os.path.sep in sdk else sdk
    env = {
        "DOTNET_CLI_HOME": path / "home",
        "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": 1,
        "DOTNET_NOLOGO": 1,
        "DOTNET_CLI_TELEMETRY_OPTOUT": 1,
        "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false",
        "NUGET_PACKAGES": path / "nuget",
    }
    args = [
        "--configuration",
        "Release",
        "--disable-build-servers",
        "-p:NuGetAudit=false",
        f"-p:RestoreConfigFile={msbuild_path(ROOT / 'tests/dotnet/NuGet.Config')}",
    ]
    feed = path / "local"
    feed.mkdir()
    run(
        sdk,
        "pack",
        ROOT / "bindings/dotnet/Tocolo.Light.csproj",
        *args,
        "--artifacts-path",
        msbuild_path(path / "pack"),
        f"-p:TocoloNative={msbuild_path(RELEASE / LIB)}",
        f"-p:TocoloRid={RID}",
        "--output",
        msbuild_path(feed),
        cwd=path,
        **env,
    )
    artifact = feed / f"Tocolo.Light.{VERSION}.nupkg"
    with zipfile.ZipFile(artifact) as archive:
        check_packaged_links(archive.namelist(), archive.read)
        for notice in ("LICENSE", "NOTICE", "README.md"):
            origin = ROOT / "bindings/dotnet" if notice == "README.md" else ROOT
            if archive.read(notice) != (origin / notice).read_bytes():
                raise SystemExit(f"NuGet metadata mismatch for {notice}")
        for name in archive.namelist():
            if name.endswith(".dll") and str(ROOT).encode() in archive.read(name):
                raise SystemExit(f"Build root embedded in {name}")
    out = path / "test"
    run(
        sdk,
        "build",
        ROOT / "tests/dotnet/Contract.csproj",
        *args,
        "--artifacts-path",
        msbuild_path(out),
        f"-p:TocoloVersion={VERSION}",
        "--source",
        feed,
        cwd=path,
        **env,
    )
    run(sdk, out / "bin/Contract/release/Contract.dll", VECTORS, cwd=path, **env)
    return artifact


def main():
    require_checks()
    parser = argparse.ArgumentParser(description=__doc__)
    lanes = {"ruby": ruby, "jvm": jvm, "dotnet": dotnet}
    parser.add_argument("--only", choices=lanes)
    args = parser.parse_args()
    if OS is None or ARCH not in ("x86_64", "arm64"):
        raise SystemExit("Unsupported target for host-specific packages")
    os.environ.pop("TOCOLO_LIGHT_LIBRARY", None)
    DIST.mkdir(exist_ok=True)
    cargo("--offline", "--release", "-p", "tocolo-light-native")
    for lane in [args.only] if args.only else lanes:
        with tempfile.TemporaryDirectory(dir=TARGET) as path:
            file = lanes[lane](Path(path))
            shutil.copyfile(file, DIST / file.name)
            print(hashlib.sha256(file.read_bytes()).hexdigest(), file.name, flush=True)


if __name__ == "__main__":
    main()

"""Build the JVM binding offline and optionally exercise the packaged JAR."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import tomllib
import zipfile
from pathlib import Path

from fetch_kotlin import ARCHIVE, verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
JAVAC = ["javac", "--release", "22", "-encoding", "UTF-8", "-Xlint:all", "-Werror"]
JAVA = ["java", "--enable-native-access=ALL-UNNAMED"]


def pack(path, files):
    # Stable timestamps, manifest and entry ordering. No compiler or native binaries.
    with zipfile.ZipFile(path, "w") as jar:
        manifest = f"Manifest-Version: 1.0\r\nImplementation-Version: {VERSION}\r\n\r\n"
        jar.writestr(zipfile.ZipInfo("META-INF/MANIFEST.MF"), manifest)
        jar.writestr(zipfile.ZipInfo("META-INF/LICENSE"), (ROOT / "LICENSE").read_bytes())
        for source in sorted(files.rglob("*")):
            if source.is_file():
                name = source.relative_to(files).as_posix()
                jar.writestr(zipfile.ZipInfo(name), source.read_bytes(), zipfile.ZIP_DEFLATED)


def test_kotlin(work, jar, library, directory):
    archive = directory / ARCHIVE
    verify(archive)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(work)
    home = work / "kotlinc"
    classes = work / "kotlin-test"
    subprocess.run(
        [
            "java", "-cp", home / "lib/*", "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
            "-kotlin-home", home, "-jvm-target", "22", "-Werror", "-cp", jar,
            "-d", classes, HERE / "src/test/kotlin/KotlinConsumer.kt",
        ],
        cwd=work,
        check=True,
    )
    cp = os.pathsep.join(map(str, [jar, classes, home / "lib/kotlin-stdlib.jar"]))
    subprocess.run([*JAVA, "-cp", cp, "KotlinConsumerKt", library], cwd=work, check=True)


def test(work, jar, args):
    classes = work / "test-classes"
    subprocess.run(
        [
            *JAVAC, "-cp", jar, "-d", classes, HERE / "src/test/java/JavaConsumer.java",
            ROOT / "verification/bindings/JvmBridge.java",
        ],
        cwd=work,
        check=True,
    )
    cp = os.pathsep.join(map(str, [jar, classes]))
    library = args.library.resolve(strict=True)
    cmd = [*JAVA, "-cp", cp, "JavaConsumer", library, ROOT / "tests/fixtures"]
    if args.cache:
        artifacts = json.loads((ROOT / "data/artifacts.json").read_text(encoding="utf-8"))
        pin = artifacts["sentence-transformers/all-MiniLM-L6-v2"]
        cmd.extend([args.cache.resolve(strict=True), pin["sha256"]])
    subprocess.run(cmd, cwd=work, check=True)
    if args.kotlin:
        test_kotlin(work, jar, library, args.kotlin)
    # Keep the bridge separate from the distributable.
    shutil.copytree(classes, jar.parent / "test-classes", dirs_exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "target/jvm")
    parser.add_argument("--test", action="store_true", help="run consumers, compile the bridge")
    parser.add_argument("--library", type=Path, help="native library to exercise")
    parser.add_argument("--cache", type=Path, help="also exercise the pinned MiniLM artifact")
    parser.add_argument("--kotlin", type=Path, help="also run Kotlin using a verified compiler archive")
    args = parser.parse_args()
    if args.test and not args.library:
        parser.error("--test requires --library")
    if not args.test and (args.library or args.cache or args.kotlin):
        parser.error("--library, --cache and --kotlin require --test")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        source = HERE / "src/main/java"
        classes = work / "classes"
        subprocess.run(
            [
                *JAVAC, "--module-version", VERSION, "-d", classes,
                *sorted(source.rglob("*.java")),
            ],
            check=True,
            cwd=work,
        )
        jar = out / f"lexcount-{VERSION}.jar"
        pack(jar, classes)
        pack(out / f"lexcount-{VERSION}-sources.jar", source)
        if args.test:
            test(work, jar, args)
        print(f"Built {jar}")


if __name__ == "__main__":
    main()

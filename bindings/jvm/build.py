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

from dependencies import JNA, KOTLIN

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"][
    "version"
]


def javac(release):
    return [
        "javac",
        "--release",
        release,
        "-encoding",
        "UTF-8",
        "-Xlint:all",
        "-Werror",
    ]


def classpath(paths):
    return os.pathsep.join(map(str, paths))


JAVA = ["java", "--enable-native-access=ALL-UNNAMED", "-Djna.nosys=true"]


def pack(path, files):
    # Stable timestamps, manifest and entry ordering. No compiler or native binaries.
    with zipfile.ZipFile(path, "w") as jar:
        manifest = f"Manifest-Version: 1.0\r\nImplementation-Version: {VERSION}\r\n\r\n"
        jar.writestr(zipfile.ZipInfo("META-INF/MANIFEST.MF"), manifest)
        jar.writestr(
            zipfile.ZipInfo("META-INF/LICENSE"), (ROOT / "LICENSE").read_bytes()
        )
        for source in sorted(files.rglob("*")):
            if source.is_file():
                name = source.relative_to(files).as_posix()
                jar.writestr(
                    zipfile.ZipInfo(name), source.read_bytes(), zipfile.ZIP_DEFLATED
                )


def test_kotlin(work, jars, library, directory, release):
    archive = KOTLIN.verify(directory)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(work)
    home = work / "kotlinc"
    classes = work / "kotlin-test"
    subprocess.run(
        [
            "java",
            "-cp",
            home / "lib/*",
            "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
            "-kotlin-home",
            home,
            "-jvm-target",
            release,
            "-Werror",
            "-cp",
            classpath(jars),
            "-d",
            classes,
            HERE / "src/test/kotlin/KotlinConsumer.kt",
        ],
        cwd=work,
        check=True,
    )
    cp = classpath([*jars, classes, home / "lib/kotlin-stdlib.jar"])
    subprocess.run(
        [*JAVA, "-cp", cp, "KotlinConsumerKt", library], cwd=work, check=True
    )


def test(work, jars, args, release):
    classes = work / "test-classes"
    subprocess.run(
        [
            *javac(release),
            "-cp",
            classpath(jars),
            "-d",
            classes,
            HERE / "src/test/java/JavaConsumer.java",
            ROOT / "verification/bindings/JvmBridge.java",
        ],
        cwd=work,
        check=True,
    )
    cp = classpath([*jars, classes])
    library = args.library.resolve(strict=True)
    cmd = [*JAVA, "-cp", cp, "JavaConsumer", library, ROOT / "tests/fixtures"]
    if args.cache:
        artifacts = json.loads(
            (ROOT / "data/artifacts.json").read_text(encoding="utf-8")
        )
        pin = artifacts["sentence-transformers/all-MiniLM-L6-v2"]
        cmd.extend([args.cache.resolve(strict=True), pin["sha256"]])
    subprocess.run(cmd, cwd=work, check=True)
    module = "com.sun.jna" if args.jna else "io.lexcount"
    subprocess.run(
        [
            "java",
            "-Djna.nosys=true",
            f"--enable-native-access={module}",
            "--module-path",
            classpath(jars),
            "--add-modules",
            "io.lexcount",
            "-cp",
            classes,
            "JavaConsumer",
            library,
            ROOT / "tests/fixtures",
        ],
        cwd=work,
        check=True,
    )
    if args.kotlin:
        test_kotlin(work, jars, library, args.kotlin, release)
    # Keep the bridge separate from the distributable.
    output = args.out.resolve()
    shutil.copytree(classes, output / "test-classes", dirs_exist_ok=True)
    # Point the offline replay at exactly the verified dependencies.
    (output / "test-classpath.txt").write_text(
        classpath([*jars, output / "test-classes"]), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "target/jvm")
    parser.add_argument(
        "--test", action="store_true", help="run consumers, compile the bridge"
    )
    parser.add_argument("--library", type=Path, help="native library to exercise")
    parser.add_argument(
        "--cache", type=Path, help="also exercise the pinned MiniLM artifact"
    )
    parser.add_argument(
        "--kotlin", type=Path, help="also run Kotlin using a verified compiler archive"
    )
    parser.add_argument(
        "--jna",
        type=Path,
        help="Build the Java 17 compatibility JAR using the pinned JNA directory",
    )
    parser.add_argument(
        "--prebuilt",
        type=Path,
        help="Test the existing JAR from this directory without rebuilding it",
    )
    args = parser.parse_args()
    if args.prebuilt and not args.test:
        parser.error("--prebuilt requires --test")
    if args.test and not args.library:
        parser.error("--test requires --library")
    if not args.test and (args.library or args.cache or args.kotlin):
        parser.error("--library, --cache and --kotlin require --test")

    jna = JNA.verify(args.jna) if args.jna else None
    release = "17" if jna else "22"
    name = "lexcount-jna" if jna else "lexcount"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        if args.prebuilt:
            jar = (args.prebuilt / f"{name}-{VERSION}.jar").resolve(strict=True)
            test(work, [jar, jna] if jna else [jar], args, release)
            print(f"Tested {jar}")
            return
        source = work / "source"
        shutil.copytree(HERE / "src/main/java", source)
        if jna:
            # Only the module descriptor and native transport differ.
            shutil.copytree(HERE / "src/jna/java", source, dirs_exist_ok=True)
        classes = work / "classes"
        subprocess.run(
            [
                *javac(release),
                "--module-version",
                VERSION,
                "-d",
                classes,
                *(["--module-path", jna] if jna else []),
                *sorted(source.rglob("*.java")),
            ],
            check=True,
            cwd=work,
        )
        jar = out / f"{name}-{VERSION}.jar"
        pack(jar, classes)
        pack(out / f"{name}-{VERSION}-sources.jar", source)
        if args.test:
            test(work, [jar, jna] if jna else [jar], args, release)
        print(f"Built {jar}")


if __name__ == "__main__":
    main()

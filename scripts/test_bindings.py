"""Build and run native adapters on a Unix host. Tests use local toolchains only."""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from package import DIST, LIB, ROOT, TARGET, VERSION, cargo, require_checks

CHECK = TARGET / "check"
RELEASE = TARGET / "release"
VECTORS = ROOT / "tests/contract.tsv"
TOOLS = TARGET / "tools"


def run(*command, cwd=ROOT, **extra):
    subprocess.run(
        command,
        cwd=cwd,
        check=True,
        env=dict(os.environ, **{k: str(v) for k, v in extra.items()}),
    )


def c():
    for cc, std, language in [("cc", "c11", "c"), ("c++", "c++17", "cpp")]:
        path = CHECK / f"test_{language}"
        run(
            cc,
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-Ibindings/include",
            "-Ibindings/cpp",
            f"tests/native.{language}",
            f"-L{RELEASE}",
            "-ltocolo_light",
            f"-Wl,-rpath,{RELEASE}",
            "-o",
            path,
        )
        run(path, VECTORS) if language == "cpp" else run(path)


def go(*, race=False):
    # Pass the search directory separately to the compiler and loader. cgo
    # splits CGO_LDFLAGS using its own quoting rules. A checkout containing
    # spaces or apostrophes must still select the just-built library.
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    env = dict(
        cwd=ROOT / "bindings/go",
        GOCACHE=CHECK / "go-cache",
        GOWORK="off",
        GOPROXY="off",
        GOENV="off",
        GOTOOLCHAIN="local",
        CGO_ENABLED="1",
        CGO_LDFLAGS="",
        LIBRARY_PATH=RELEASE,
        **{loader: RELEASE},
    )
    run("go", "test", "-count=1", "-v", "./...", **env)
    if race:
        print("Running go vet and go test -race", flush=True)
        run("go", "vet", "./...", **env)
        run("go", "test", "-count=1", "-race", "./...", **env)


def ruby():
    run(
        "ruby",
        "-Ibindings/ruby/lib",
        "tests/ruby.rb",
        TOCOLO_LIGHT_LIBRARY=RELEASE / LIB,
    )


def swift():
    run(
        "swift",
        "test",
        "--package-path",
        ROOT / "bindings/swift",
        "--scratch-path",
        CHECK / "swift",
        "--cache-path",
        CHECK / "swift-cache",
        "--config-path",
        CHECK / "swift-config",
        "--security-path",
        CHECK / "swift-security",
        "-Xlinker",
        f"-L{RELEASE}",
        "-Xlinker",
        "-rpath",
        "-Xlinker",
        RELEASE,
        SWIFTPM_MODULECACHE_OVERRIDE=CHECK / "swift-module",
        CLANG_MODULE_CACHE_PATH=CHECK / "clang-module",
    )


def jvm():
    jna = Path(os.environ.get("JNA_JAR", TOOLS / "jna-jpms-5.19.1.jar")).resolve()
    kotlin = Path(os.environ.get("KOTLIN_HOME", TOOLS / "kotlinc")).resolve()
    java_only = os.environ.get("ALLOW_JAVA_ONLY") == "1"
    if not jna.is_file() or (not java_only and not (kotlin / "bin/kotlinc").is_file()):
        raise SystemExit("Set JNA_JAR and KOTLIN_HOME as described in docs/bindings.md")
    classes = CHECK / "java"
    classes.mkdir(exist_ok=True)
    tmp = CHECK / "jna"
    tmp.mkdir(exist_ok=True)
    jar = CHECK / "tocolo-light.jar"
    run(
        "javac",
        "-encoding",
        "UTF-8",
        "-Xlint:all",
        "-Werror",
        "--release",
        "17",
        "-d",
        classes,
        "-cp",
        jna,
        ROOT / "bindings/jvm/src/main/java/tocolo/light/Estimator.java",
        ROOT / "tests/JavaContract.java",
    )
    run("jar", "--create", "--file", jar, "-C", classes, "tocolo")
    classpath = os.pathsep.join(map(str, [jna, jar]))
    java = ["java", f"-Djna.library.path={RELEASE}", f"-Djna.tmpdir={tmp}", "-cp"]
    run(*java, classpath + os.pathsep + str(classes), "JavaContract", VECTORS)
    if not (kotlin / "bin/kotlinc").is_file():
        return
    test_jar = CHECK / "kotlin.jar"
    run(
        kotlin / "bin/kotlinc",
        "-jvm-target",
        "17",
        "-classpath",
        classpath,
        "-d",
        test_jar,
        "tests/KotlinContract.kt",
    )
    run(
        *java,
        os.pathsep.join(
            [classpath, str(kotlin / "lib/kotlin-stdlib.jar"), str(test_jar)]
        ),
        "KotlinContractKt",
        VECTORS,
    )


def msbuild_path(path):
    # MSBuild expands output paths inside single-quoted item transforms.
    # With a literal apostrophe it can report success but copy dependencies
    # to a directory named after the unevaluated expression. Only escape
    # property values, never filesystem or process arguments in general.
    return str(path).replace("%", "%25").replace("'", "%27")


def dotnet():
    sdk = os.environ.get("DOTNET", "dotnet")
    env = {
        "DOTNET_CLI_HOME": CHECK / "dotnet-home",
        "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": 1,
        "DOTNET_NOLOGO": 1,
        "DOTNET_CLI_TELEMETRY_OPTOUT": 1,
        "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false",
        "NUGET_PACKAGES": CHECK / "nuget",
    }
    out = CHECK / "dotnet"
    run(
        sdk,
        "build",
        "tests/dotnet/Contract.csproj",
        "--configuration",
        "Release",
        "--configfile",
        "tests/dotnet/NuGet.Config",
        "--artifacts-path",
        msbuild_path(out),
        "--disable-build-servers",
        "-p:NuGetAudit=false",
        **env,
    )
    app = out / "bin/Contract/release"
    shutil.copyfile(RELEASE / LIB, app / LIB)
    run(sdk, app / "Contract.dll", VECTORS, **env)


def browser():
    module = CHECK / "browser.mjs"
    slim = CHECK / "universal.mjs"
    with tarfile.open(DIST / f"tocolo-light-{VERSION}.tgz") as archive:
        module.write_bytes(archive.extractfile("package/index.js").read())
        slim.write_bytes(archive.extractfile("package/universal.js").read())
    run("node", "tests/browser.mjs", module, slim)


def main():
    require_checks()
    lanes = {fn.__name__: fn for fn in (c, go, ruby, swift, jvm, dotnet, browser)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go-race", action="store_true", help="Also run go vet and go test -race")
    parser.add_argument("lanes", choices=[*lanes, "all"], nargs="+")
    args = parser.parse_args()
    selected = list(lanes) if "all" in args.lanes else args.lanes
    if args.go_race and "go" not in selected:
        parser.error("--go-race requires the go lane")
    CHECK.mkdir(parents=True, exist_ok=True)
    run(sys.executable, "scripts/headers.py", "--check")
    if any(lane != "browser" for lane in selected):
        cargo("--offline", "--release", "-p", "tocolo-light-native")
    for name in selected:
        print(f"Running {name} on {platform.system()} {platform.machine()}", flush=True)
        if name == "go":
            go(race=args.go_race)
        else:
            lanes[name]()


if __name__ == "__main__":
    main()

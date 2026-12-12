"""Replay one versioned case pack in clean package consumers on the current host."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

from common import (
    FIXTURES,
    ROOT,
    check_runtime_pin,
    expect,
    operation_cases,
    outcome,
    quickstart,
    read,
    require,
    sha,
)
from release_identity import archive_for, standalone_wheel
from release_identity import version as release_version

BRIDGES = ROOT / "verification/bindings"


def offline_prefix(env=None):
    if sys.platform == "darwin":
        return ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)"]
    if sys.platform.startswith("linux"):
        env = os.environ if env is None else env
        if env.get("TOCOLO_VERIFY_SUDO_NETNS") == "1":
            # Ubuntu can restrict unprivileged user namespaces. Drop privileges
            # inside a new network namespace before starting the consumer.
            preserve = (
                "PATH",
                "HOME",
                "PYTHONPATH",
                "TOCOLO_LIBRARY",
                "TOCOLO_CACHE",
                "JAVA_HOME",
                "DOTNET_ROOT",
                "DOTNET_CLI_HOME",
                "LANG",
                "LC_ALL",
                "TOCOLO_TEST_CACHE",
                "TIKTOKEN_CACHE_DIR",
                "GEM_HOME",
                "GEM_PATH",
                "CGO_LDFLAGS",
                "LD_LIBRARY_PATH",
                "ELAN_HOME",
                "TMPDIR",
            )
            return [
                "sudo",
                "-n",
                "/usr/bin/unshare",
                "--net",
                "--",
                "/usr/bin/setpriv",
                "--reuid",
                str(os.getuid()),
                "--regid",
                str(os.getgid()),
                "--clear-groups",
                "--no-new-privs",
                "--",
                "/usr/bin/env",
                "-i",
                *[f"{k}={env[k]}" for k in preserve if k in env],
            ]
        return ["unshare", "--user", "--map-root-user", "--net", "--"]
    raise RuntimeError("an offline process sandbox is required for this lane")


def execute(cmd, directory, env, *, offline=False):
    args = [os.fspath(x) for x in cmd]
    proc = subprocess.run(
        (offline_prefix(env) if offline else []) + args,
        cwd=directory,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )
    if proc.returncode:
        raise RuntimeError(
            f"{Path(args[0]).name} exited {proc.returncode}: {(proc.stdout + proc.stderr)[-1000:]}"
        )
    return proc.stdout


def check_example(output, expected):
    """Check the quickstart output and the catalog embedded in this exact archive."""
    answer, payload = output.split("\n", 1)
    expect(answer.strip(), expected)
    models, artifacts = json.loads(payload)
    expect(models, read(ROOT / "data/models.json"))
    pins = read(ROOT / "data/artifacts.json")
    expect(sorted(artifacts), sorted(pins))
    for repo, pin in pins.items():
        check_runtime_pin(repo, artifacts[repo], pin)


def python_example(py, directory, env):
    """Exercise the description actually installed from the wheel."""
    description = execute(
        [
            py,
            "-I",
            "-c",
            "from importlib.metadata import metadata; print(metadata('tocolo-native')['Description'])",
        ],
        directory,
        env,
        offline=True,
    )
    code = quickstart("python", ROOT / "bindings/python")
    require(code in description, "Python quickstart missing from installed wheel")
    code += "\nimport json, tocolo\nprint(json.dumps([tocolo.models(), tocolo.artifacts()]))"
    check_example(
        execute([py, "-I", "-c", code], directory, env, offline=True), "2 exact"
    )


def js_example(name, directory, env):
    code = quickstart("js", directory / "node_modules" / name)
    if name != "tocolo-native":
        code = (
            'import { readFileSync } from "node:fs";\n'
            f'const wasmBytes = readFileSync(new URL(import.meta.resolve("{name}/tocolo_bg.wasm")));\n'
            + code
        )
        exports = "JSON.parse(pkg.modelsJson()), JSON.parse(pkg.artifactsJson())"
    else:
        exports = "pkg.models(), pkg.artifacts()"
    code += (
        f'\nimport * as pkg from "{name}";\nconsole.log(JSON.stringify([{exports}]));'
    )
    output = execute(
        ["node", "--input-type=module", "-e", code], directory, env, offline=True
    )
    expected = {
        "tocolo-native": "2 0",
        "tocolo-wasm": "2n",
        "tocolo-wasm-slim": "3 estimate",
    }
    check_example(output, expected[name])


def rejection_message(stderr):
    """Some bridges return a JSON error, others print the exception message."""
    if not stderr.lstrip().startswith("{"):
        return stderr
    rejection = json.loads(stderr)
    message = rejection.get("error")
    require(isinstance(message, str), "invalid consumer error response")
    return message


def case_result(bridge, case, cache, directory, env, *, wasm=None):
    p = dict(case["payload"])
    if "path" in p:
        p["path"] = str(FIXTURES / p["path"])
    args = [*bridge, case["model"], str(cache), json.dumps(p, ensure_ascii=False)]
    error = case.get("error")
    if wasm:
        ids, pins, slim = wasm
        # Install the canonical file, but open the counter with the requested
        # ID so aliases and per-snapshot tariffs are exercised on WASM too.
        model = ids[case.get("canonical_model", case["model"])]
        artifact = model.get("artifact")
        args.append(pins[artifact]["sha256"] if artifact else "")
        if (
            slim
            and not artifact
            and model["backend"]
            in ("cl100k_base", "o200k_base", "proxy", "measured_o200k")
        ):
            error = "bundled"
        elif p["op"] == "estimate_file_sampled":
            case = {"expected": {"estimate_file_sampled_available": False}}
        elif p["op"] == "pdf_file":
            # Verify the deliberate feature exclusion, not an incidental JS
            # TypeError mentioning a missing method.
            case = {"expected": {"pdf_bytes_available": False}}
    process = subprocess.run(
        offline_prefix(env) + list(map(str, args)),
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if process.returncode == 42:
        message = rejection_message(process.stderr)
    elif process.returncode == 0:
        obj = json.loads(process.stdout)
        require(
            not isinstance(obj, dict) or "error" not in obj,
            f"consumer returned an error as success: {str(obj)[:300]}",
        )
        message = None
    else:
        raise RuntimeError(
            f"consumer exit {process.returncode}: {process.stderr[-700:]}"
        )
    if error:
        require(
            message and error.lower() in message.lower(),
            f"expected {error!r}, received {message!r}",
        )
        return {"expected_error": error}
    require(message is None, f"unexpected error: {message}")
    expect(obj, case["expected"])
    for field in case.get("absent", []):
        require(field not in obj, f"unexpected {field}")
    if "warning" in case:
        require(any(case["warning"] in w for w in obj["warnings"]), "missing warning")


def check_types(cache, directory, env):
    """Compile and run a strict consumer against the installed npm package."""
    pin = next(
        item
        for item in read(ROOT / "verification/references.json")
        if item["file"].startswith("typescript-")
    )
    archive = cache.parent / "references" / pin["file"]
    expect(sha(archive), pin["sha256"])
    tools = directory / "compiler"
    tools.mkdir(exist_ok=True)
    execute(
        [
            "npm",
            "install",
            "--offline",
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            "--prefix",
            tools,
            "--cache",
            tools / "cache",
            archive.resolve(),
        ],
        directory,
        env,
        offline=True,
    )
    # The native bridge runs plain JS. Compile the same successful wire inputs
    # so new operations cannot ship without a corresponding TypeScript overload.
    source = directory / "typescript.mts"
    with source.open("w", encoding="utf-8") as out:
        out.write((BRIDGES / "typescript.mts").read_text(encoding="utf-8"))
        # These payloads require different models, assets and files at runtime.
        # The JS bridge executes each in the right environment.
        print("function wireTypes(counter: Counter) {", file=out)
        for case in operation_cases():
            if "expected" in case:
                print(f"  counter.count({json.dumps(case['payload'])});", file=out)
        print("}", file=out)
    execute(
        [
            "node",
            tools / "node_modules/typescript/bin/tsc",
            "--strict",
            "--target",
            "ES2022",
            "--lib",
            "esnext",
            "--module",
            "NodeNext",
            source,
        ],
        directory,
        env,
        offline=True,
    )
    execute(["node", source.with_suffix(".mjs")], directory, env, offline=True)


def run(cache):
    cases = operation_cases()
    ids = {m["id"]: m for m in read(ROOT / "data/models.json")}
    pins = read(ROOT / "data/artifacts.json")
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "PYTHONPATH",
            "TOCOLO_LIBRARY",
            "TOCOLO_ACCELERATOR",
            "TOCOLO_CACHE",
            "NODE_PATH",
            "RUBYLIB",
            "GEM_HOME",
            "GEM_PATH",
        )
    }
    env["TOCOLO_TEST_CACHE"] = str(cache)
    version = release_version()
    with tempfile.TemporaryDirectory(prefix="tocolo-consumer-") as temp:
        directory = Path(temp).resolve()
        require(
            not directory.is_relative_to(ROOT), "consumer directory is inside checkout"
        )
        results = {}

        def suite(name, bridge, custom=None, wasm=None):
            return {
                c["id"]: outcome(
                    partial(
                        case_result,
                        bridge,
                        c,
                        cache,
                        directory,
                        custom or env,
                        wasm=wasm,
                    )
                )
                for c in cases
            }

        def python():
            wheel = archive_for("wheel", version)
            venv = directory / "python"
            execute([sys.executable, "-m", "venv", venv], directory, env)
            py = venv / "bin/python"
            execute([py, "-m", "pip", "install", "--no-index", wheel], directory, env)
            execute(
                [py, "-I", ROOT / "tests/native_python.py"],
                directory,
                env,
                offline=True,
            )
            execute(
                [py, "-I", "-c", quickstart("python")], directory, env, offline=True
            )
            python_example(py, directory, env)
            execute(
                [py, "-I", BRIDGES / "python-types.py"], directory, env, offline=True
            )
            result = {
                "digest": sha(wheel),
                "cases": suite("python", [py, "-I", BRIDGES / "python.py"]),
            }
            standalone = standalone_wheel(wheel)
            if standalone != wheel:
                execute(
                    [
                        py,
                        "-I",
                        "-X",
                        "faulthandler",
                        ROOT / "tests/accelerated_python.py",
                    ],
                    directory,
                    env,
                    offline=True,
                )
                # Exercise the supported switch to a standalone library. Downstream C,
                # JVM, .NET, Go, Swift and Ruby consumers load that image below.
                execute(
                    [
                        py,
                        "-m",
                        "pip",
                        "install",
                        "--no-index",
                        "--force-reinstall",
                        standalone,
                    ],
                    directory,
                    env,
                )
                execute(
                    [py, "-I", ROOT / "tests/native_python.py"],
                    directory,
                    env,
                    offline=True,
                )
                python_example(py, directory, env)
                result["ctypes_digest"] = sha(standalone)
            return result

        results["wheel"] = outcome(python)

        def js(name):
            archive = archive_for(name, version)
            execute(
                [
                    "npm",
                    "install",
                    "--prefix",
                    directory,
                    "--ignore-scripts",
                    "--no-audit",
                    "--no-fund",
                    archive,
                ],
                directory,
                env,
            )
            js_example(name, directory, env)
            if name == "tocolo-native":
                execute(
                    ["node", ROOT / "tests/native_node.mjs"],
                    directory,
                    env,
                    offline=True,
                )
                check_types(cache, directory, env)
                bridge, wasm = ["node", BRIDGES / "node.mjs"], None
            else:
                bridge, wasm = (
                    ["node", BRIDGES / "wasm.mjs", name],
                    (ids, pins, name.endswith("-slim")),
                )
            return {"digest": sha(archive), "cases": suite(name, bridge, wasm=wasm)}

        for name in ("tocolo-native", "tocolo-wasm", "tocolo-wasm-slim"):
            results[name] = outcome(partial(js, name))
        # Native consumers link the shipped wheel's library, with their public headers and source packages copied out.
        libs = list(
            (directory / "python").rglob(
                "libtocolo.dylib" if sys.platform == "darwin" else "libtocolo.so"
            )
        )
        if len(libs) != 1:
            for name in ("c", "cpp", "go", "swift", "ruby", "jvm", "jvm-jna", "dotnet"):
                results[name] = {
                    "status": "unavailable",
                    "error": "wheel library unavailable",
                }
            return results
        native = libs[0]
        managed_env = dict(
            env,
            TOCOLO_LIBRARY=str(native),
            DOTNET_CLI_HOME=str(directory / "cli-home"),
        )

        # Always exercise the decoder and unit contract with the installed wheel.
        # Developer machines without a provisioned library skip these two probes.
        require(cache.is_dir(), "operation contract requires the artifact cache")
        execute(
            [
                directory / "python/bin/python",
                "-I",
                "-m",
                "unittest",
                "discover",
                "-s",
                ROOT / "scripts/verification",
                "-p",
                "test_operations.py",
            ],
            directory,
            managed_env,
            offline=True,
        )

        def jvm(compat=False):
            name = "jvm-jna" if compat else "jvm"
            build = directory / name
            refs = cache.parent / "references"
            execute(
                [
                    sys.executable,
                    ROOT / "bindings/jvm/build.py",
                    "--test",
                    "--out",
                    build,
                    "--library",
                    native,
                    "--cache",
                    cache,
                    "--kotlin",
                    refs,
                    *(["--jna", refs] if compat else []),
                ],
                directory,
                managed_env,
                offline=True,
            )
            jar = build / f"{'tocolo-jna' if compat else 'tocolo'}-{version}.jar"
            classpath = (build / "test-classpath.txt").read_text(encoding="utf-8")
            bridge = [
                "java",
                "--enable-native-access=ALL-UNNAMED",
                "-Djna.nosys=true",
                "-cp",
                classpath,
                "JvmBridge",
            ]
            return {
                "digest": sha(jar),
                "library_sha256": sha(native),
                "cases": suite(name, bridge, managed_env),
            }

        def dotnet():
            build = directory / "dotnet"
            execute(
                [
                    sys.executable,
                    ROOT / "bindings/dotnet/verify.py",
                    "--work-dir",
                    build,
                    "--library",
                    native,
                    "--cache",
                    cache,
                ],
                directory,
                managed_env,
                offline=True,
            )
            bridge = ["dotnet", build / "app/Tocolo.Consumer.dll"]
            return {
                "digest": sha(build / f"feed/Tocolo.{version}.nupkg"),
                "library_sha256": sha(native),
                "cases": suite("dotnet", bridge, managed_env),
            }

        results["jvm"] = outcome(jvm)
        results["jvm-jna"] = outcome(lambda: jvm(True))
        results["dotnet"] = outcome(dotnet)
        lib = native.parent
        link = [f"-L{lib}", "-ltocolo", f"-Wl,-rpath,{lib}"]
        includes = directory / "include"
        shutil.copytree(ROOT / "bindings/include", includes)
        shutil.copy(ROOT / "bindings/cpp/tocolo.hpp", includes)

        def compiled(name, compiler, flags, src, smoke=None, linker=link):
            def build(source, binary):
                execute(
                    [compiler, *flags, "-I", includes, source, *linker, "-o", binary],
                    directory,
                    env,
                )

            if smoke:
                test = directory / ("test-" + name)
                build(ROOT / "tests" / smoke, test)
                execute([test], directory, env, offline=True)
            binary = directory / (name + "-consumer")
            build(BRIDGES / src, binary)
            return {"library_sha256": sha(native), "cases": suite(name, [binary])}

        results["c"] = outcome(
            lambda: compiled("c", "cc", ["-std=c11"], "c.c", "native_c.c")
        )
        results["cpp"] = outcome(
            lambda: compiled("cpp", "c++", ["-std=c++17"], "cpp.cpp", "native_cpp.cpp")
        )

        def go():
            module = directory / "gomodule"
            shutil.copytree(ROOT / "bindings/go", module)
            custom = dict(env, CGO_LDFLAGS=" ".join(link))
            execute(["go", "test", "-count=1", "./..."], module, custom, offline=True)
            app = directory / "goconsumer"
            app.mkdir()
            (app / "go.mod").write_text(
                f"module example.com/consumer\n\ngo 1.22\nrequire example.com/tocolo/bindings/go/v2 v{version}\nreplace example.com/tocolo/bindings/go/v2 => ../gomodule\n"
            )
            shutil.copy(BRIDGES / "go.go", app / "main.go")
            execute(
                ["go", "build", "-o", directory / "go-consumer", "."],
                app,
                custom,
                offline=True,
            )
            return {"cases": suite("go", [directory / "go-consumer"])}

        results["go"] = outcome(go)

        def ruby():
            src = directory / "ruby-source"
            shutil.copytree(ROOT / "bindings/ruby", src)
            package = directory / "tocolo.gem"
            execute(["gem", "build", "tocolo.gemspec", "-o", package], src, env)
            custom = dict(
                env,
                GEM_HOME=str(directory / "gems"),
                GEM_PATH=str(directory / "gems"),
                TOCOLO_LIBRARY=str(native),
            )
            # Make the pinned dependency available to the offline resolver.
            # Install only the candidate gem so missing dependency metadata fails.
            pin = next(
                p
                for p in read(ROOT / "verification/references.json")
                if p["file"].startswith("fiddle-")
            )
            fiddle = cache.parent / "references" / pin["file"]
            expect(sha(fiddle), pin["sha256"])
            shutil.copy2(fiddle, directory)
            execute(
                [
                    "gem",
                    "install",
                    "--local",
                    "--no-document",
                    "--install-dir",
                    custom["GEM_HOME"],
                    package,
                ],
                directory,
                custom,
                offline=True,
            )
            execute(
                [
                    "ruby",
                    "-e",
                    (
                        'require "tocolo"; deps = Gem.loaded_specs.fetch("tocolo").runtime_dependencies; '
                        'abort "undeclared fiddle" unless deps.any? { |d| d.name == "fiddle" }'
                    ),
                ],
                directory,
                custom,
                offline=True,
            )
            execute(
                ["ruby", ROOT / "tests/native_ruby.rb", "--installed"],
                directory,
                custom,
                offline=True,
            )
            return {
                "digest": sha(package),
                "clean_import": {"status": "passed"},
                "cases": suite("ruby", ["ruby", BRIDGES / "ruby.rb"], custom),
            }

        results["ruby"] = outcome(ruby)

        def swift():
            src = directory / "swift"
            shutil.copytree(ROOT / "bindings/swift/Sources", src)
            shim = src / "CTocolo"
            dyn = "dylib" if sys.platform == "darwin" else "so"
            execute(
                [
                    "swiftc",
                    "-O",
                    "-emit-module",
                    "-emit-library",
                    "-module-name",
                    "Tocolo",
                    "-I",
                    shim,
                    src / "Tocolo/Tocolo.swift",
                    *link[:2],
                    "-o",
                    directory / ("libTocoloSwift." + dyn),
                ],
                directory,
                env,
            )
            return compiled(
                "swift",
                "swiftc",
                ["-O", "-I", directory, "-I", shim],
                "swift.swift",
                "native_swift.swift",
                [
                    "-L",
                    directory,
                    "-lTocoloSwift",
                    *link[:2],
                    "-Xlinker",
                    "-rpath",
                    "-Xlinker",
                    directory,
                    "-Xlinker",
                    "-rpath",
                    "-Xlinker",
                    lib,
                ],
            )

        results["swift"] = outcome(swift)
    return results

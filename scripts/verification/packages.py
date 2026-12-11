"""Replay one versioned case pack in clean package consumers on the current host."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import FIXTURES, ROOT, expect, outcome, read, require, sha

BRIDGES = ROOT / "verification/bindings"


def offline_prefix(env=None):
    if sys.platform == "darwin":
        return ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)"]
    if sys.platform.startswith("linux"):
        env = os.environ if env is None else env
        if env.get("LEXCOUNT_VERIFY_SUDO_NETNS") == "1":
            # Ubuntu can restrict unprivileged user namespaces. Drop privileges
            # inside a new network namespace before starting the consumer.
            preserve = (
                "PATH",
                "HOME",
                "PYTHONPATH",
                "LEXCOUNT_LIBRARY",
                "LEXCOUNT_CACHE",
                "LEXCOUNT_TEST_CACHE",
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
        timeout=300,
    )
    if proc.returncode:
        raise RuntimeError(
            f"{Path(args[0]).name} exited {proc.returncode}: {(proc.stdout + proc.stderr)[-1000:]}"
        )
    return proc.stdout


def case_result(bridge, case, cache, directory, env, *, wasm=None):
    p = dict(case["payload"])
    if p["op"] == "pdf_file":
        p["path"] = str(FIXTURES / p["path"])
    args = [*bridge, case["model"], str(cache), json.dumps(p, ensure_ascii=False)]
    error = case.get("error")
    if wasm:
        ids, pins, slim = wasm
        model = ids[case["model"]]
        artifact = model.get("artifact")
        args.append(pins[artifact]["sha256"] if artifact else "")
        if (
            slim
            and not artifact
            and model["backend"]
            in ("cl100k_base", "o200k_base", "proxy", "measured_o200k")
        ):
            error = "bundled"
        elif p["op"] == "pdf_file":
            error = "pdf"  # Browser builds omit the filesystem/PDF parser.
    process = subprocess.run(
        offline_prefix(env) + list(map(str, args)),
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if process.returncode == 42:
        message = process.stderr
    elif process.returncode == 0:
        obj = json.loads(process.stdout)
        message = obj.get("error") if isinstance(obj, dict) else None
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


def run(cache):
    cases = read(FIXTURES / "contracts/operations.json")
    ids = {m["id"]: m for m in read(ROOT / "data/models.json")}
    pins = read(ROOT / "data/artifacts.json")
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "PYTHONPATH",
            "LEXCOUNT_LIBRARY",
            "LEXCOUNT_CACHE",
            "NODE_PATH",
            "RUBYLIB",
            "GEM_HOME",
            "GEM_PATH",
        )
    }
    env["LEXCOUNT_TEST_CACHE"] = str(cache)
    dist = ROOT / "dist"
    with tempfile.TemporaryDirectory(prefix="lexcount-consumer-") as temp:
        directory = Path(temp).resolve()
        require(
            not directory.is_relative_to(ROOT), "consumer directory is inside checkout"
        )
        results = {}

        def suite(name, bridge, custom=None, wasm=None):
            return {
                c["id"]: outcome(
                    lambda: case_result(
                        bridge, c, cache, directory, custom or env, wasm=wasm
                    )
                )
                for c in cases
            }

        def python():
            (wheel,) = dist.glob("*.whl")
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
            return {
                "digest": sha(wheel),
                "cases": suite("python", [py, "-I", BRIDGES / "python.py"]),
            }

        results["wheel"] = outcome(python)

        def js(name, pattern):
            (archive,) = dist.glob(pattern)
            execute(
                ["npm", "install", "--no-audit", "--no-fund", archive], directory, env
            )
            if name == "lexcount-native":
                execute(
                    ["node", ROOT / "tests/native_node.mjs"],
                    directory,
                    env,
                    offline=True,
                )
                bridge, wasm = ["node", BRIDGES / "node.mjs"], None
            else:
                bridge, wasm = (
                    ["node", BRIDGES / "wasm.mjs", name],
                    (ids, pins, name.endswith("-slim")),
                )
            return {"digest": sha(archive), "cases": suite(name, bridge, wasm=wasm)}

        for name, pattern in [
            ("lexcount-native", "lexcount-native-*.tgz"),
            ("lexcount-wasm", "lexcount-wasm-[0-9]*.tgz"),
            ("lexcount-wasm-slim", "lexcount-wasm-slim-*.tgz"),
        ]:
            results[name] = outcome(lambda: js(name, pattern))
        # Native consumers link the shipped wheel's library, with their public headers and source packages copied out.
        libs = list(
            (directory / "python").rglob(
                "liblexcount.dylib" if sys.platform == "darwin" else "liblexcount.so"
            )
        )
        if len(libs) != 1:
            for name in ("c", "cpp", "go", "swift", "ruby"):
                results[name] = {
                    "status": "unavailable",
                    "error": "wheel library unavailable",
                }
            return results
        native = libs[0]
        lib = native.parent
        link = [f"-L{lib}", "-llexcount", f"-Wl,-rpath,{lib}"]
        includes = directory / "include"
        shutil.copytree(ROOT / "bindings/include", includes)
        shutil.copy(ROOT / "bindings/cpp/lexcount.hpp", includes)

        def compiled(name, compiler, flags, src):
            binary = directory / name
            execute(
                [compiler, *flags, "-I", includes, src, *link, "-o", binary],
                directory,
                env,
            )
            return {"library_sha256": sha(native), "cases": suite(name, [binary])}

        results["c"] = outcome(
            lambda: compiled("c", "cc", ["-std=c11"], BRIDGES / "c.c")
        )
        results["cpp"] = outcome(
            lambda: compiled("cpp", "c++", ["-std=c++17"], BRIDGES / "cpp.cpp")
        )

        def go():
            module = directory / "gomodule"
            shutil.copytree(ROOT / "bindings/go", module)
            custom = dict(env, CGO_LDFLAGS=" ".join(link))
            execute(["go", "test", "-count=1", "./..."], module, custom, offline=True)
            app = directory / "goconsumer"
            app.mkdir()
            (app / "go.mod").write_text(
                "module example.com/consumer\n\ngo 1.22\nrequire github.com/lexcount/lexcount/bindings/go/v2 v2.0.0\nreplace github.com/lexcount/lexcount/bindings/go/v2 => ../gomodule\n"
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
            package = directory / "lexcount.gem"
            execute(["gem", "build", "lexcount.gemspec", "-o", package], src, env)
            custom = dict(
                env,
                GEM_HOME=str(directory / "gems"),
                GEM_PATH=str(directory / "gems"),
                LEXCOUNT_LIBRARY=str(native),
            )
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
            load = outcome(
                lambda: (
                    execute(
                        ["ruby", "-e", 'require "lexcount"'],
                        directory,
                        custom,
                        offline=True,
                    )
                    and None
                )
            )
            result = {"digest": sha(package), "clean_import": load}
            if load["status"] == "passed":
                result["cases"] = suite("ruby", ["ruby", BRIDGES / "ruby.rb"], custom)
            else:
                # Diagnose a missing Ruby 4 dependency while retaining the failing release verdict.
                result["status"] = "failed"
                result["error"] = load["error"]
                control = cache.parent / "references/fiddle-1.1.8.gem"

                def control_cases():
                    expect(
                        sha(control),
                        "7fa8ee3627271497f3add5503acdbc3f40b32f610fc1cf49634f083ef3f32eee",
                    )
                    execute(
                        [
                            "gem",
                            "install",
                            "--local",
                            "--no-document",
                            "--install-dir",
                            custom["GEM_HOME"],
                            control,
                        ],
                        directory,
                        custom,
                        offline=True,
                    )
                    return {
                        "cases": suite(
                            "ruby with explicit Fiddle",
                            ["ruby", BRIDGES / "ruby.rb"],
                            custom,
                        )
                    }

                result["explicit_fiddle_control"] = outcome(control_cases)
            return result

        results["ruby"] = outcome(ruby)

        def swift():
            src = directory / "swift"
            shutil.copytree(ROOT / "bindings/swift/Sources", src)
            shim = src / "CLexcount"
            dyn = "dylib" if sys.platform == "darwin" else "so"
            execute(
                [
                    "swiftc",
                    "-O",
                    "-emit-module",
                    "-emit-library",
                    "-module-name",
                    "Lexcount",
                    "-I",
                    shim,
                    src / "Lexcount/Lexcount.swift",
                    *link[:2],
                    "-o",
                    directory / ("libLexcountSwift." + dyn),
                ],
                directory,
                env,
            )
            app = directory / "swift-consumer"
            execute(
                [
                    "swiftc",
                    "-O",
                    "-I",
                    directory,
                    "-I",
                    shim,
                    BRIDGES / "swift.swift",
                    "-L",
                    directory,
                    "-lLexcountSwift",
                    *link[:2],
                    "-Xlinker",
                    "-rpath",
                    "-Xlinker",
                    directory,
                    "-Xlinker",
                    "-rpath",
                    "-Xlinker",
                    lib,
                    "-o",
                    app,
                ],
                directory,
                env,
            )
            return {"cases": suite("swift", [app])}

        results["swift"] = outcome(swift)
    return results

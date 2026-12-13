"""Install the private loader and its matching local tarball without registry access."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from common import ROOT, require
from release_identity import version


def main():
    npm = shutil.which("npm")
    require(npm, "npm is required")
    env = os.environ.copy()
    for key in ("TOCOLO_LIBRARY", "LEXCOUNT_LIBRARY", "NODE_PATH", "NODE_OPTIONS"):
        env.pop(key, None)
    host, arch = json.loads(subprocess.check_output(
        ["node", "-p", "JSON.stringify([process.platform, process.arch])"], env=env
    ))
    name = f"native-{host}-{arch}" + ("-gnu" if host == "linux" else "")
    root = ROOT / "dist/npm"
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp).resolve()
        (app / "package.json").write_text('{"private":true}', encoding="utf-8")
        subprocess.run([
            npm, "install", "--prefix", app, "--offline", "--ignore-scripts", "--no-audit", "--no-fund",
            root / f"tocolo-native-{version()}.tgz", root / f"{name}-{version()}.tgz",
        ], cwd=app, env=env, check=True)
        subprocess.run(["node", ROOT / "tests/native_node.mjs"], cwd=app, env=env, check=True)
        package = app / "node_modules/@tocolo-local" / name
        manifest = package / "package.json"
        meta = json.loads(manifest.read_text(encoding="utf-8"))

        def rejected():
            result = subprocess.run(
                ["node", "--input-type=module", "-e",
                 "import { Counter } from 'tocolo-native'; new Counter('gpt-4o')"],
                cwd=app, env=env, capture_output=True, text=True,
            )
            require(result.returncode != 0 and f"Install @tocolo-local/{name}@" in result.stderr,
                    "missing or incompatible native dependency silently accepted")

        for change in (
            {"version": "0.0.0"},
            {"cpu": ["unknown"]},
            {"cpu": [arch, "unknown"]},
            {"os": [host, "unknown"]},
        ):
            manifest.write_text(json.dumps(meta | change), encoding="utf-8")
            rejected()
        package.rename(app / "removed")
        rejected()


if __name__ == "__main__":
    main()

"""Build an independent consumer, resolving dependencies without Tocolo's lockfile."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib

from common import ROOT, quickstart, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crate", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tocolo-downstream-") as temp:
        app = Path(temp)
        (app / "src").mkdir()
        shutil.copy(ROOT / "verification/bindings/consumer.rs", app / "src/lib.rs")
        (app / "src/main.rs").write_text(
            quickstart("rust", args.crate), encoding="utf-8"
        )
        (app / "Cargo.toml").write_text(
            '[workspace]\n[package]\nname = "tocolo-consumer"\nversion = "0.0.0"\n'
            'edition = "2024"\nrust-version = "1.91"\n[dependencies]\n'
            f"tocolo = {{ path = {json.dumps(args.crate.resolve().as_posix(), ensure_ascii=False)} }}\n",
            encoding="utf-8",
        )
        env = dict(
            os.environ,
            TOCOLO_TEST_CACHE=str(Path(os.environ["TOCOLO_TEST_CACHE"]).resolve()),
        )
        env.setdefault("CARGO_TARGET_DIR", str(ROOT / "target"))
        # Each dependency previously made an independent downstream
        # consumer unresolvable. Then run the ordinary fresh-lock build.
        manifest = app / "Cargo.toml"
        original = manifest.read_text(encoding="utf-8")
        for extra in ('unicode-normalization = "0.1.26"', 'unicode-segmentation = "1.14.0"', ""):
            manifest.write_text(original + extra + "\n", encoding="utf-8")
            subprocess.run(["cargo", "generate-lockfile"], cwd=app, env=env, check=True)
        lock = app / "Cargo.lock"
        print("Consumer lock SHA-256", sha(lock), flush=True)
        for row in tomllib.loads(lock.read_text())["package"]:
            if row["name"].startswith(("unicode-", "unicode_")):
                print(row["name"], row["version"], flush=True)
        subprocess.run(["cargo", "run", "--locked"], cwd=app, env=env, check=True)
        subprocess.run(
            ["cargo", "test", "--locked", "--lib"], cwd=app, env=env, check=True
        )


if __name__ == "__main__":
    main()

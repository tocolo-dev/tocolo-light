"""Install the wasm-bindgen CLI matching the repository lockfile."""

from pathlib import Path
import subprocess
import tomllib


def main():
    lock = Path(__file__).resolve().parents[1] / "Cargo.lock"
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    (version,) = [p["version"] for p in packages if p["name"] == "wasm-bindgen"]
    subprocess.run(
        [
            "cargo",
            "install",
            "--locked",
            "wasm-bindgen-cli",
            "--version",
            "=" + version,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

"""Serialization and assertions shared by the local contract checks."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise AssertionError(message)


def expect(actual, expected):
    """Match explicitly promised fields, tolerating unrelated new result fields."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"expected an object, got {actual!r}")
        for key, value in expected.items():
            require(key in actual, f"missing field {key} in {actual!r}")
            try:
                expect(actual[key], value)
            except AssertionError as exc:
                raise AssertionError(f"{key}: {exc}") from exc
    else:
        require(
            type(actual) is type(expected) and actual == expected,
            f"expected {expected!r}, got {actual!r}",
        )


def outcome(test):
    try:
        detail = test()
        return {"status": "passed", **(detail or {})}
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def rejects(operation, fragment):
    try:
        operation()
    except ValueError as exc:
        require(
            fragment.lower() in str(exc).lower(), f"expected {fragment!r}, got {exc}"
        )
    else:
        raise AssertionError(f"expected error containing {fragment!r}")

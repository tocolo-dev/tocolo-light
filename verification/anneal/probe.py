"""Run the pinned Anneal manifest policy on two controls and the production manifest."""

import hashlib
import json
import platform
import subprocess
from pathlib import Path

if platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("This pilot requires x86-64 Linux")
minimal = '[package]\nname="control"\nversion="0.1.0"\n'
Path("allowed.toml").write_text(minimal)
Path("rejected.toml").write_text(minimal + "[profile.release]\noverflow-checks=true\n")


def check(name):
    p = subprocess.run(["./admission", name], capture_output=True, text=True)
    return {"exit": p.returncode, "diagnostic": (p.stderr or p.stdout).strip()}


ok, bad, actual = [
    check(name) for name in ("allowed.toml", "rejected.toml", "Cargo.toml")
]
assert ok["exit"] == 0 and bad == {"exit": 1, "diagnostic": "table [profile]"}, (
    ok,
    bad,
)
print(
    json.dumps(
        {
            "platform": platform.platform(),
            "positive_control": ok,
            "negative_control": bad,
            "candidate": actual,
            "manifest_sha256": hashlib.sha256(
                Path("Cargo.toml").read_bytes()
            ).hexdigest(),
            "probe_binary_sha256": hashlib.sha256(
                Path("admission").read_bytes()
            ).hexdigest(),
        }
    )
)

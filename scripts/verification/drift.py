"""Look for upstream evidence changes without overwriting frozen references or executing new code."""

import hashlib
import json
import subprocess
from common import ROOT, read


def fetch(url):
    return subprocess.check_output(
        [
            "curl",
            "--disable",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--retry",
            "2",
            "--max-time",
            "45",
            url,
        ]
    )


def run(refs):
    results = {}
    pins = read(ROOT / "data/artifacts.json")
    for model, name in [
        ("Qwen/Qwen3-VL-30B-A3B-Instruct", "qwen3vl"),
        ("Qwen/Qwen3.5-27B", "qwen35"),
    ]:
        try:
            current = json.loads(fetch("https://huggingface.co/api/models/" + model))[
                "sha"
            ]
            config = json.loads(
                fetch(
                    f"https://huggingface.co/{model}/raw/{current}/preprocessor_config.json"
                )
            )
            frozen = read(refs / (name + ".json"))
            diff = {
                k: {"pinned": frozen.get(k), "current": config.get(k)}
                for k in (
                    "size",
                    "patch_size",
                    "merge_size",
                    "temporal_patch_size",
                    "image_processor_type",
                )
                if config.get(k) != frozen.get(k)
            }
            results[model] = {
                "status": "review" if diff else "passed",
                "pinned_revision": pins[model]["revision"],
                "upstream_revision": current,
                "counting_configuration_changes": diff,
            }
        except Exception as exc:
            results[model] = {"status": "unavailable", "error": str(exc)}
    path = "google/genai/local_tokenizer.py"
    try:
        version = json.loads(
            fetch(
                "https://api.github.com/repos/googleapis/python-genai/commits?path="
                + path
                + "&per_page=1"
            )
        )[0]["sha"]
        data = fetch(
            f"https://raw.githubusercontent.com/googleapis/python-genai/{version}/{path}"
        )
        digest = hashlib.sha256(data).hexdigest()
        pinned = "f7cf0985af5b1630b45e1ae151720c13976b8b832f9d482e6f885c3cc60cd1ef"
        results["google-genai"] = {
            "status": "passed" if digest == pinned else "review",
            "pinned_revision": "d4c3c9efa278a0022392baf8386b0a0e4dec5125",
            "upstream_revision": version,
            "pinned_sha256": pinned,
            "upstream_sha256": digest,
        }
    except Exception as exc:
        results["google-genai"] = {"status": "unavailable", "error": str(exc)}
    return results

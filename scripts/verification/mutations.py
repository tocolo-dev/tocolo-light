"""Change one production decision at a time in an isolated source copy and require its named check to fail."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from common import ROOT, require

MUTATIONS = [
    (
        "cjk-endpoint",
        "src/backends/wordpiece.rs",
        "0x4E00..=0x9FFF",
        "0x4E00..=0x9FFE",
        ["--lib"],
        "bert_cjk_policy_covers_every_unicode_scalar",
    ),
    (
        "qwen-rounding",
        "src/media.rs",
        "((h as f64 / f).round_ties_even()",
        "((h as f64 / f).round()",
        ["--test", "planning"],
        "qwen_vision_smart_resize_grid_ties_to_even_and_aspect_ratio",
    ),
    (
        "remote-history",
        "src/request/openai.rs",
        ".previous_response_id\n            .as_deref()",
        ".previous_response_id\n            .as_deref().filter(|_| false)",
        ["--test", "planning"],
        "remote_context_references_rejected_offline_and_gemini_schema_matches_sdk",
    ),
    (
        "budget-equality",
        "src/budget.rs",
        "context_overflow.map(|n| n == 0)",
        "context_overflow.map(|n| n == 0 && self.context_window != Some(total))",
        [],
        "three-valued admission verdict",
    ),
]


def run(out, kani_env):
    results = {}
    with tempfile.TemporaryDirectory(prefix="lexcount-mutations-") as tmp:
        clone = Path(tmp)
        # Include the actual working-tree changes, even before their first commit.
        paths = (
            subprocess.check_output(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=ROOT,
            )
            .decode()
            .split("\0")
        )
        for rel in filter(None, paths):
            src = ROOT / rel
            if src.is_file():
                (clone / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, clone / rel)
        for name, file, before, after, target, test in MUTATIONS:
            path = clone / file
            original = path.read_text()
            require(
                original.count(before) == 1,
                f"mutation {name} needs review for this source revision",
            )
            is_kani = name == "budget-equality"
            cmd = (
                [
                    "cargo",
                    "kani",
                    "--harness",
                    "context_decision_agrees_with_widened_arithmetic",
                    "--output-format",
                    "terse",
                ]
                if is_kani
                else ["cargo", "test", "--locked", "--release", *target, test]
            )
            env = dict(kani_env if is_kani else os.environ)
            env["CARGO_TARGET_DIR"] = str(
                out / ("mutant-kani" if is_kani else "mutant-rust")
            )
            cwd = clone / "verification/kani" if is_kani else clone

            def check(phase):
                proc = subprocess.run(
                    cmd,
                    cwd=cwd,
                    env=env,
                    timeout=600,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                (out / "logs" / f"mutation-{name}-{phase}.log").write_text(proc.stdout)
                if phase == "mutant":
                    return proc.returncode != 0 and (
                        f'Failed Checks: "{test}"' in proc.stdout
                        if is_kani
                        else any(
                            test in line and line.endswith(" ... FAILED")
                            for line in proc.stdout.splitlines()
                        )
                    )
                return proc.returncode == 0 and (
                    "1 successfully verified harnesses" in proc.stdout
                    if is_kani
                    else any(
                        test in line and line.endswith(" ... ok")
                        for line in proc.stdout.splitlines()
                    )
                )

            try:
                baseline = check("original")
                path.write_text(original.replace(before, after))
                killed = check("mutant")
            finally:
                path.write_text(original)
            restored = check("restored")
            results[name] = {
                "status": "passed" if baseline and killed and restored else "failed",
                "original_passed": baseline,
                "specific_failure_detected": killed,
                "restored_passed": restored,
                "file": file,
                "contract": test,
            }
    return results

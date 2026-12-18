"""Can Direct drop its own table and use the uncorrected Fast base?"""

import json
import tempfile
from pathlib import Path

import energy
import numpy as np
import policy_report
import small_benchmark as bench
import small_package as pkg
from panel_references import model
from small_package import FAMILIES, OUT

RESULT = OUT / "reuse.json"


def wape(pred, y):
    return float(100 * np.abs(pred - y).sum() / y.sum())


def family_check(family, snap, mask):
    i = FAMILIES[family]
    together = pkg.parameters(family, pkg.ALL, "dense")
    first, second = [
        np.frombuffer(together[k + ".bin"], "u1") for k in ("direct", "base")
    ]
    result = {
        "different_live_entries": int(np.count_nonzero((first != second) & mask)),
        "scores": {},
    }
    with tempfile.TemporaryDirectory(dir=OUT) as home:
        folder = Path(home) / "direct"
        modes = ("direct",)
        pkg.prepare(folder, family, modes, "dense")
        # Change exactly one asset after preparing the ordinary package.
        table = folder / "src/direct.bin"
        assert table.read_bytes() == together["direct.bin"]
        table.write_bytes(together["base.bin"])
        bench.cargo(folder, "build", "--release")
        client = bench.compile_client(folder, modes)
        for group in bench.GROUPS:
            y, p = policy_report.reference(
                group, i, snap["parameters"][family], snap["inputs"][group]
            )
            with energy.worker(
                str(client), [bench.inputs(group)[0]], "time:" + model(i)
            ) as (_, n, call):
                assert n == len(y) and call("verify", 0)
                changed = np.asarray(call("direct", 0), dtype=np.int64)
            assert changed.shape == y.shape
            assert (changed > 0).all()
            baseline = p["direct4"]

            result["scores"][group] = {
                "direct": wape(baseline, y),
                "reuse": wape(changed, y),
                "different": int((changed != baseline).sum()),
            }
    return result


def report():
    snap = bench.frozen()
    mask = bench.verify_intervals()
    rows = {}
    for family in FAMILIES:
        print(family, flush=True)
        rows[family] = family_check(family, snap, mask)
    original = json.loads(pkg.REPORT.read_bytes())
    summary = {}
    for group in bench.GROUPS:
        pairs = [v["scores"][group] for v in rows.values()]
        d = (
            original[group]
            if group in bench.study.GROUPS
            else original["validation"][group]
        )
        before = np.array([q["direct"] for q in pairs])
        after = np.array([q["reuse"] for q in pairs])
        assert round(float(before.mean()), 5) == d["methods"]["direct4"]["wape"]
        summary[group] = {
            "direct": round(float(before.mean()), 5),
            "reuse": round(float(after.mean()), 5),
            "families_improved": int((after < before).sum()),
            "families_at_5": int((after <= 5).sum()),
            "changed": sum(q["different"] for q in pairs),
        }
        print(group, summary[group], flush=True)
    return {
        "source": energy.digest(Path(__file__)),
        "inputs": bench.sources(),
        "retained_entries": int(mask.sum()),
        "different_entries": {k: v["different_live_entries"] for k, v in rows.items()},
        "workloads": summary,
    }


if __name__ == "__main__":
    energy.put(RESULT, json.dumps(report(), indent=2).encode())

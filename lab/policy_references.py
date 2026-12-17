"""Pin the final policy panels and check their counts before running Light."""

import argparse
import json

from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from kimi_bridge import KIMI, pieces
from language_benchmark import pack, verify
from machine_pins import FILES
from panel_references import reference
from peers import HASHES, TOOLS, check
from policy_inputs import LONG, SOURCE
from profiles import PROFILES, ROOT

DIR = OUT / "policies"
PINS = ROOT / "lab/policy_inputs.json"
GROUPS = ("everyday", "longform")


def pinned():
    return json.loads(PINS.read_bytes())


def labels():
    return [k for _, k, _ in json.loads((SOURCE / "groups.json").read_bytes())]


def select(group):
    assert group in GROUPS
    return [(k in LONG) == (group == "longform") for k in labels()]


def references():
    verify(SOURCE, pinned(), DIR)
    texts = json.loads((DIR / "inputs.json").read_bytes())
    checks = json.loads((DIR / "counts.json").read_bytes())
    check(TOOLS / "tokenization_kimi.py", HASHES["tokenization_kimi.py"])
    checks["kimi_definition"] = HASHES["tokenization_kimi.py"]
    route = (SOURCE / "methods.tsv").read_text().splitlines()[KIMI].split("\t")[-1]
    engine, count = reference(KIMI, route)
    kimi = checks["checks"][PROFILES[KIMI][0]]
    assert kimi["engine"] == engine
    values = []
    cuts = 0
    for text in texts:
        segments = list(pieces(text))
        assert "".join(segments) == text
        values.append(sum(count(part) for part in segments))
        cuts += len(segments) - 1
    path = DIR / f"truth-{KIMI}.bin"
    if not cuts:
        assert pack(values) == path.read_bytes()
    put(path, pack(values))
    with (SOURCE / "labels.tsv").open() as f:
        gaps = [
            abs(n - int(row.split()[KIMI])) for n, row in zip(values, f, strict=True)
        ]
    kimi.update(
        sha256=digest(path),
        differences=sum(x > 0 for x in gaps),
        absolute_gap=sum(gaps),
        additional_cuts=cuts,
    )
    put(DIR / "counts.json", json.dumps(checks).encode())
    assert all(not row["differences"] for row in checks["checks"].values()), checks[
        "checks"
    ]
    for g in GROUPS:
        selected = [s for s, keep in zip(texts, select(g), strict=True) if keep]
        assert selected
        put(DIR / (g + ".json"), json.dumps(selected, ensure_ascii=False).encode())
        print(g, len(selected), sum(len(s.encode()) for s in selected), "bytes")
    print("All counts verified, Kimi cuts", cuts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("pins", "references"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "pins":
            export(PINS, {k: digest(SOURCE / k) for k in FILES}, args.check)
        else:
            references()

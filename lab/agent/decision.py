"""Prepare decision-only comparisons and independent expected paths."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import energy
import family_fit
import headroom
import linked
import numpy as np
from adapt_inputs import read
from build import PIN, digest, verify_export
from cache_lab import LAB, csv_out, json_out
from labels import EXACT, model
from residual_cases import pin
from traces import HERE, REPORT, ROOT
from truth import MODELS, encoder

BUDGETS = {"coding": 32768, "web": 65536}
METHODS = (
    "fits",
    "stream",
    "bytes",
    "half",
    "quarter",
    "fresh",
    "reserve10",
    "combined",
    "add",
    "bytes_add",
    "combined_add",
)
WITH_PACK = ("fresh", "reserve10", "combined", "combined_add")
CRATE = LAB / "decision-agent"
EXE = CRATE / "target/release/cascade"
SOURCE = HERE / "decision.rs"
PINS = HERE / "decisions.json"
DIR = ROOT / "decisions"
OUTPUT = REPORT / "decisions"


def build():
    linked.build(crate=CRATE, main=SOURCE.read_text)


def files(panel, i):
    root = DIR / panel
    return root / f"cases-{i}.json", root / f"expected-{i}.json"


def worker(panel, i, k):
    inputs = [files(panel, i)[0]]
    if k in WITH_PACK:
        inputs.append(family_fit.pack(i))
    return energy.worker(str(EXE), inputs, k + ":" + model(i))


def meta():
    return {
        "protocol": digest(HERE / "DECISIONS.md"),
        "preview": digest(headroom.PINS),
        "source": digest(SOURCE),
        "setup": digest(HERE / "decision.py"),
        "rust": digest(EXE),
        "reference": PIN,
        "lock": digest(HERE / "Cargo.lock"),
        "tables": digest(family_fit.PINS),
        "methods": list(METHODS),
        "budgets": BUDGETS,
        "data": {
            p: {str(i): [digest(f) for f in files(p, i)] for i in MODELS}
            for p in BUDGETS
        },
    }


def targets(h, d, e, n, charge):
    # The independent implementation uses headroom thresholds to decide
    # when either type of fits should have been called.
    right = int(d <= h)
    full = 4 | right
    addition = 8 | int(charge <= h)
    spare = 10 * e <= 9 * h
    return {
        "fits": full,
        "stream": right,
        "bytes": 1 if n <= h else full,
        "half": 1 if n <= 2 * h else full,
        "quarter": 1 if n <= 4 * h else full,
        "fresh": 2 | (1 if e <= h else full),
        "reserve10": 2 | (1 if spare else full),
        "combined": 1 if n <= h else (3 if spare else 2 | full),
        "add": addition,
        "bytes_add": 1 if n <= h else addition,
        "combined_add": 1 if n <= h else (3 if spare else 2 | addition),
    }


def prepare(panel, jobs):
    episodes = headroom.episodes(panel, "records")
    p, d, e, n, _ = headroom.preview(panel, "records", jobs)
    limit = BUDGETS[panel]

    def one(i):
        encode = encoder(i)
        j = list(EXACT).index(i)
        sessions = []
        ordered = []
        for row, parts in enumerate(episodes):
            prior = p[j, row]
            take = int((prior <= limit).sum())
            assert (np.diff(prior) > 0).all()
            if take == 0:
                continue
            assert prior[take - 1] <= limit
            sessions.append([parts[: take + 1], prior[:take].tolist()])
            for step in range(take):
                charge = len(encode(parts[step + 1]))
                key = (j, row, step)
                actual = int(d[key])
                remaining = limit - int(p[key])
                policies = targets(remaining, actual, int(e[key]), int(n[key]), charge)
                ordered.append((step, row, actual, charge, policies))
        ordered.sort(key=lambda t: t[:2])
        assert ordered and len(ordered) == (p[j] <= limit).sum()
        expected = {
            "counts": [v[0] for _, v in sessions],
            "growth": [r[2] for r in ordered],
            "separate": [r[3] for r in ordered],
            "answers": {k: [r[4][k] for r in ordered] for k in METHODS},
        }
        inputs, answers = files(panel, i)
        json_out(inputs, [limit, sessions])
        json_out(answers, expected)
        print(panel, i, len(sessions), len(ordered), "prepared", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        list(executor.map(one, MODELS))


def validate(panel, i, check):
    data = read(files(panel, i)[1])
    sessions, answers = data["counts"], data["answers"]
    add = np.array(data["separate"])
    growth = np.array(data["growth"])
    assert tuple(answers) == METHODS and (growth > 0).all() and len(sessions) > 0
    ref = np.array(answers["stream"])
    assert set(ref.tolist()) <= {0, 1} and ref.shape == add.shape == growth.shape
    for k in METHODS:
        if check:
            with worker(panel, i, k) as (_, n, cmd):
                assert n == len(ref) and cmd("seed", 1) > 0 and cmd("advance", 1) > 0
                assert cmd("values", 0) == answers[k], (panel, i, k)
                if k == "stream":
                    assert cmd("initial", 0) == sessions
        v = np.array(answers[k])
        a = v & 1
        record = {
            "panel": panel,
            "profile": i,
            "budget": BUDGETS[panel],
            "method": k,
            "histories": len(sessions),
            "decisions": len(v),
            "crossings": int((ref == 0).sum()),
            "light": int(((v & 2) > 0).sum()),
            "full": int(((v & 4) > 0).sum()),
            "added": int(((v & 8) > 0).sum()),
            "missed": int((a > ref).sum()),
            "false_alarm": int((a < ref).sum()),
            "different_counts": int((add != growth).sum()),
            "max_join_error": int(abs(add - growth).max()),
        }
        if k in ("fits", "stream"):
            np.testing.assert_array_equal(a, ref)
        yield record
    print(panel, i, "checked", len(ref) * len(METHODS), "decisions", flush=True)


def main(mode, jobs):
    verify_export()
    if mode == "build":
        build()
        return
    assert SOURCE.read_bytes() == (CRATE / "src/main.rs").read_bytes()
    family_fit.check()
    if mode == "prepare":
        for p in BUDGETS:
            prepare(p, jobs)
        return
    if mode == "report":
        assert read(PINS) == meta()
    rows = []
    for p in BUDGETS:
        for i in MODELS:
            rows.extend(validate(p, i, mode == "check"))
    pin(PINS, meta())
    csv_out("paths.csv", rows, OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "check", "report", "build"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    main(args.op, args.jobs)

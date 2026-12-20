"""Validate the example as a standalone CLI, including intermediate writes."""

import argparse
import itertools
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agent_counts as ac
import language_cases as cases
import language_eval as experiment
from cache_lab import PROJECT
from truth import MODELS

BINARY = PROJECT / "target/release/examples/append"


def execute(args, data):
    return subprocess.run([BINARY, *args], check=False, capture_output=True, input=data)


def reject(args, data=b""):
    result = execute(args, data)
    assert (
        result.returncode
        and b"Error:" in result.stderr
        and b"panic" not in result.stderr
    )


def check(study, form, tmp, issues, jobs):
    source = study.panel(form)
    episodes = source.episodes()
    tag = "dual" if study.ref.timed else "mixed"
    modes = tuple(tag + "_" + kind for kind in ("scan", "auto", "roll"))

    def profile(i):
        successes = 0
        expected = ac.read(i, source)
        pack = study.table(study.ref.cases.CHOICE, i)
        for j, episode in enumerate(episodes[:issues]):
            seed, *additions = [s.encode() for s in episode]
            assert all(b.endswith(b"\n") for b in (seed, *additions))
            prefix = tmp / f"prefix-{i}"
            prefix.write_bytes(seed)
            known = str(expected["truth"][j, 0])
            for k, args in zip(modes, ([], [prefix], [prefix, known]), strict=True):
                data = (b"" if args else seed) + b"".join(additions)
                result = execute([pack, *args], data)
                result.check_returncode()
                header, *lines = result.stdout.splitlines()
                assert header == b"total_bytes\testimated_tokens\tchange"
                assert len(lines) == 1 + data.count(b"\n")
                rows = [list(map(int, l.split(b"\t"))) for l in lines]
                assert rows[0][2] == 0
                for a, b in itertools.pairwise(rows):
                    assert b[0] > a[0] and b[1] - a[1] == b[2]
                n = 0 if args else seed.count(b"\n")
                size = len(seed)
                for t, part in enumerate([b"", *additions]):
                    n += part.count(b"\n")
                    size += len(part)
                    assert rows[n][:2] == [size, expected[k][j, t]]
                    successes += 1
        return successes

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return sum(pool.map(profile, MODELS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--issues", type=int, default=4)
    ap.add_argument("--prospect", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if not __debug__ or not 1 <= args.issues <= 128:
        raise ValueError("Enable checks and select 1 through 128 issues")
    study = experiment.prospect() if args.prospect else experiment.INITIAL
    with tempfile.TemporaryDirectory(dir=study.ref.cases.ROOT) as name:
        path = Path(name)
        count = sum(
            check(study, f, path, args.issues, args.jobs) for f in cases.FORMATS
        )
        pack = study.table(study.ref.cases.CHOICE, MODELS[0])
        seed = path / "prefix"
        seed.write_bytes(b"x")
        for a in (
            [],
            [seed],
            [pack, path / "absent"],
            [pack, seed, "invalid"],
            [pack, seed, "0"],
            [pack, seed, "2"],
            [pack, seed, "1", "extra"],
        ):
            reject(a)
        reject([pack], b"\xff")
        assert execute([pack], b"").stdout.endswith(b"0\t0\t0\n")
        out = execute([pack], "a\r\n東京\ng".encode())
        out.check_returncode()
        assert [int(r.split()[0]) for r in out.stdout.splitlines()[1:]] == [
            0,
            3,
            10,
            11,
        ]
        print(
            count,
            "boundaries matched with all three initializations and both serializations",
        )

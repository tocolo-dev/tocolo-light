"""Build and verify the alternative Pair128 calibration. No evaluation data."""

import argparse
import hashlib
import json

import center_fit
import numpy as np
import stand
from build import digest, put
from cache_lab import HERE, json_out
from center_fit import GRID, OUT, PILOT
from labels import EXACT, PROFILES

# Choose using the development screen, before labeling the reserved draw.
SELECTED = ("log", 0.005)
MANIFEST = HERE / "center_packs.json"


def pack(i):
    return OUT / "packs" / (PROFILES[i][0] + ".tlp")


def assemble(check):
    stand.assemble(True)
    assert SELECTED in GRID
    policy, penalty = SELECTED
    expected = json.loads(MANIFEST.read_bytes()) if MANIFEST.exists() else None
    hashes = {}
    for i in EXACT:
        prior = (stand.PACKS / stand.filename(i, "plain128")).read_bytes()
        payload = (OUT / f"{policy}-{penalty:g}-{i}.bin").read_bytes()
        assert len(payload) == 131072
        assert payload[65536:] == prior[8 + 65536 :]
        before = np.frombuffer(prior, "u1", 65536, offset=8)
        after = np.frombuffer(payload, "u1", 65536)
        changes = np.abs(after.astype("i4") - before)
        assert 0 < changes.max() <= 8
        data = prior[:8] + payload
        file = pack(i)
        if expected is not None:
            assert hashlib.sha256(data).hexdigest() == expected[file.name]
        if check:
            assert file.read_bytes() == data
        else:
            put(file, data)
            print(file.name, np.count_nonzero(changes), flush=True)
        hashes[file.name] = digest(file)
    if check or expected is not None:
        assert hashes == expected
    else:
        json_out(MANIFEST, hashes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("aggregate", "pilot", "assemble", "check"))
    if not __debug__:
        raise RuntimeError("Use checks")
    op = ap.parse_args().op
    if op == "aggregate":
        OUT.mkdir(parents=True, exist_ok=True)
        center_fit.aggregate()
    elif op == "pilot":
        center_fit.fit_aggregates(PILOT, GRID)
    elif op == "assemble":
        center_fit.fit_aggregates(tuple(i for i in EXACT if i not in PILOT), [SELECTED])
        assemble(False)
    else:
        assemble(True)

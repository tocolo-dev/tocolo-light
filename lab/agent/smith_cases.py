"""Reserve a distinct set of tool requests from owners outside the earlier coding panels."""

import json
from collections import Counter

import adapt_inputs as old
import family_labels
import recheck_cases as base
import search_cases
import tail_inputs
import traces
from adapt_inputs import fingerprint, read
from build import digest
from residual_cases import pin
from traces import HERE, STEPS

PLAN = HERE / "SMITH.md"
META = HERE / "smith_cases.json"
URL = "https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/resolve/08e109b4a59eaeebf80e4675cd125d42e7ac99a4/data/tool-00000-of-00008.parquet"
SOURCE = base.BASE / "smith-0.parquet"
SIZE = 248851790
SHA = "ac76e9efe75978f83d4daec98a55604587dd58b0f1509364893b8778cbf5b487"


def owner(key):
    return key.split("__", 1)[0].casefold()


def earlier():
    ids, full = base.prior_coding()
    positions = read(base.BASE / "coding/indices.json")
    assert len(positions) == len(set(positions)) == 37
    ids.update(r["instance_id"] for j, r in enumerate(old.load(2)) if j in positions)
    assert len(ids) == 2190 + len(positions)
    for f in base.FORMATS:
        full.update(fingerprint("".join(e)) for e in base.episodes("coding", f))
    return set(map(owner, ids)), full


def ranked():
    blocked, full = earlier()
    used = {fingerprint(s) for s, _ in family_labels.rows()}
    used.update(map(fingerprint, tail_inputs.training()))
    keys = set()
    inventory = Counter()
    eligible = []
    fields = ("role", "content", "tool_calls", "tool_call_ids")
    for j, r in enumerate(traces.load(SOURCE, SIZE, SHA)):
        k = r["instance_id"]
        if owner(k) in blocked or k in keys:
            inventory["owner_or_repeat"] += 1
            continue
        messages = json.loads(r["messages"])
        public = [{name: m[name] for name in fields if name in m} for m in messages]
        parts = list(search_cases.pieces(public))
        if len(parts) <= STEPS or sum(len(t.encode()) for t in parts) < 32768:
            inventory["short"] += 1
            continue
        chunks = ["".join(parts[:-STEPS]), *parts[-STEPS:]]
        renders = {"records": chunks, "plain": list(map(search_cases.plain, chunks))}
        hashes = {fingerprint("".join(v)) for v in renders.values()}
        if (
            hashes & used
            or hashes & full
            or any(fingerprint(s) in used for v in renders.values() for s in v)
        ):
            inventory["overlap"] += 1
            continue
        full.update(hashes)
        keys.add(k)
        eligible.append(
            (
                fingerprint("Light-smith/" + k),
                j,
                {
                    f: json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode()
                    for f, v in renders.items()
                },
                owner(k),
            )
        )
    inventory["eligible"] = len(eligible)
    return sorted(eligible), inventory, blocked


def select():
    eligible, inventory, blocked = ranked()
    chosen = eligible[:512]
    assert sum(inventory.values()) == 3013 and len(chosen) > 0
    owners = Counter(x[-1] for x in chosen)
    assert not (owners.keys() & blocked)
    inputs = base.save("smith", [r[:3] for r in chosen])
    pin(
        META,
        {
            "plan": digest(PLAN),
            "previous": digest(base.META),
            "url": URL,
            "sha": SHA,
            "sources": dict(inventory),
            "owners_excluded": len(blocked),
            "owners": len(owners),
            "largest_owner": max(owners.values()),
            "inputs": inputs,
        },
    )
    print(inventory, len(chosen), "issues", len(owners), "owners", flush=True)


def episodes(f):
    meta = read(META)
    assert meta["plan"] == digest(PLAN) and meta["previous"] == digest(base.META)
    assert meta["url"] == URL and meta["sha"] == SHA
    return base.load_episodes("smith", f, meta["inputs"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    select()
    for fmt in base.FORMATS:
        episodes(fmt)

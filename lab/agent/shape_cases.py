"""Reserve remaining cases before teaching the existing tables new synthetic formats."""

import json
from itertools import chain

import medium_cases as medium
import nonascii_cases
import passage_fit
import recheck_cases as base
import smith_cases
from adapt_inputs import fingerprint, read
from build import digest
from residual_cases import pin
from traces import HERE

PLAN = HERE / "SHAPES.md"
META = HERE / "shape_cases.json"
CHOICE = HERE / "shape_choice.json"
PANELS = {"code": 512, "search": 160, "multibyte": 256}


def reserve(name, old, rows, blocked):
    earlier = list(
        chain.from_iterable(read(base.BASE / p / "indices.json") for p in old)
    )
    selected = []
    skipped = 0
    seen = []
    for row in rows:
        if len(seen) < len(earlier) and row[1] == earlier[len(seen)]:
            seen.append(row[1])
            continue
        forms = [json.loads(b) for b in row[2].values()]
        if any(
            fingerprint(s) in blocked
            for items in forms
            for s in (*items, "".join(items))
        ):
            skipped += 1
            continue
        assert len(seen) == len(earlier)
        selected.append(row[:3])
        if len(selected) == PANELS[name]:
            break
    assert seen == earlier and len(selected) == PANELS[name]
    assert set(earlier).isdisjoint(r[1] for r in selected)
    return dict(base.save("shapes-" + name, selected), skipped=skipped)


def identity():
    return {
        "plan": digest(PLAN),
        "previous": digest(medium.META),
        "nonascii": digest(nonascii_cases.META),
        "training": digest(passage_fit.INPUTS),
    }


def select():
    blocked = medium.extras()
    for f in base.FORMATS:
        for s in (r for k in medium.PANELS for r in medium.episodes(k, f)):
            blocked.add(fingerprint("".join(s)))
    data = {}
    data["code"] = reserve(
        "code", ("smith", "new-tools"), smith_cases.ranked()[0], blocked
    )
    data["search"] = reserve(
        "search", (*base.SPLITS, "new-pages"), medium.original_search(), blocked
    )
    data["multibyte"] = reserve(
        "multibyte", ("transfer",), nonascii_cases.ranked()[0], blocked
    )
    pin(META, dict(identity(), inputs=data))


def episodes(name, f):
    m = read(META)
    assert all(m[k] == v for k, v in identity().items())
    return base.load_episodes("shapes-" + name, f, m["inputs"][name])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    select()
    for p, n in PANELS.items():
        for f in base.FORMATS:
            assert len(episodes(p, f)) == n

"""Reserve disjoint questions and issues for the medium-length follow-up."""

import json

import family_labels
import passage_fit
import recheck_cases as base
import smith_cases as smith
import structure_fit
import tail_inputs
import web_fit
from adapt_inputs import fingerprint, read
from build import digest
from residual_cases import pin
from traces import HERE

PLAN = HERE / "MEDIUM.md"
META = HERE / "medium_cases.json"
CHOICE = HERE / "medium_choice.json"
PANELS = {"tools": 1024, "pages": 512}


def extras():
    return {
        fingerprint(t)
        for p in (web_fit.WORK / "texts.json", structure_fit.TEXT, passage_fit.TEXT)
        for t in read(p)
    }


def original_search():
    used = {fingerprint(s) for s, _ in family_labels.rows()}
    used.update(map(fingerprint, tail_inputs.training()))
    ids, full = base.prior_coding()
    seen = base.previous_questions(full)
    base.eligible(True, used, full, ids)
    rows, stats = base.eligible(False, used, full, seen)
    assert stats == read(base.META)["search_stats"]
    return rows


def reserve(panel, ranked, old, blocked):
    previous = [i for name in old for i in read(base.BASE / name / "indices.json")]
    assert [r[1] for r in ranked[: len(previous)]] == previous
    rows = []
    for row in ranked[len(previous) :]:
        forms = [json.loads(b) for b in row[2].values()]
        if any(
            fingerprint(s) in blocked
            for pieces in forms
            for s in [*pieces, "".join(pieces)]
        ):
            continue
        rows.append(row)
        if len(rows) == PANELS[panel]:
            break
    assert len(rows) == PANELS[panel]
    assert set(previous).isdisjoint(r[1] for r in rows)
    return base.save("new-" + panel, [r[:3] for r in rows])


def identity():
    return {
        "plan": digest(PLAN),
        "previous": [digest(smith.META), digest(base.META)],
        "training": digest(passage_fit.INPUTS),
    }


def select():
    blocked = extras()
    ranked, stats, _ = smith.ranked()
    assert dict(stats) == read(smith.META)["sources"]
    tools = reserve("tools", ranked, ["smith"], blocked)
    del ranked
    pages = reserve("pages", original_search(), list(base.SPLITS), blocked)
    pin(META, {**identity(), "inputs": {"tools": tools, "pages": pages}})


def episodes(p, f):
    m = read(META)
    assert all(m[k] == v for k, v in identity().items())
    return base.load_episodes("new-" + p, f, m["inputs"][p])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    select()
    for p, size in PANELS.items():
        for f in base.FORMATS:
            assert len(episodes(p, f)) == size

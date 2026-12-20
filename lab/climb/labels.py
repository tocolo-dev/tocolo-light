"""Run offline controls and validate raw counts. No training code is imported."""

import argparse
import json
import os
import random
from pathlib import Path

import energy
import numpy as np
import policy_benchmark as pb
from build import FIELD, OUT, digest
from kimi_bridge import pieces
from panel_references import model, reference
from profiles import PROFILES

DATA = Path(os.environ["TOCOLO_LIGHT_DATA"]).resolve()
REVIEW = Path(os.environ["REVIEW_CACHE"]).resolve()
EXE = FIELD / "target/release/shootout"
EDIT = FIELD / "target/release/reuse"
EXACT = pb.EXACT
PILOT = (0, 5, 8, 11)
VALID = (*pb.GROUPS, *pb.VALIDATE)
PRIOR = ("reserve_cmd", "reserve_long", "reserve_mix", "reserve_code")
FINAL = ("commands", "mixed", "documents", "rust")
POLICIES = [
    "bytes4",
    "chars4",
    "direct4",
    "next_fast",
    "selective",
    "next_balanced",
    "tiny",
    "fast",
    "sel",
    "balanced",
    "full",
    "universal",
    "dual",
    "edit",
    "specialized",
    "five",
    "single",
    "five64",
    "fivewide",
    "six",
    "hybrid",
    "precise",
    "sprint",
    "brief",
]
SIZES = (64, 256, 1024, 4096, 16384, 65536, 131072, 262144, 524288)


def oracle(i):
    routes = (DATA / "target/lab/v2/policy19/methods.tsv").read_text().splitlines()
    route = routes[i].split("\t")[-1]
    _, count = reference(i, route)
    if i == 15:
        return lambda text: sum(count(x) for x in pieces(text))
    return count


def inputs(group):
    if group in VALID:
        return list(pb.paths(group))
    if group in PRIOR:
        return [REVIEW / "fresh" / f"{group}.json"]
    if group == "edits":
        return [REVIEW / "edit_holdout/texts.json"]
    if group == "contexts" or group.startswith(("test_", "repeat_", "short_")):
        kind, _, tail = group.partition("_")
        name = tail or kind
        folder = {
            "test": "reserve",
            "repeat": "replication",
            "short": "short_inputs",
            "contexts": "context_inputs",
        }[kind]
        manifest = json.loads(
            (Path(__file__).with_name(folder + ".json")).read_bytes()
        )["inputs"][name]
        file = OUT / folder / f"{name}.json"
        assert manifest["text_sha256"] == digest(file)
        assert manifest["ids_sha256"] == digest(OUT / folder / f"{name}-ids.json")
        return [file]
    if group.startswith("size"):
        return [OUT / "sizes" / f"{group}.json"]
    raise ValueError(group)


def make_sizes():
    # Matched UTF-8 prefixes of continuous prose, code, multilingual text
    # and a mixture. Start each series at a different source document.
    directory = OUT / "sizes"
    directory.mkdir(parents=True, exist_ok=True)
    chat = json.loads(inputs("reserve_mix")[0].read_bytes())
    tags = json.loads((REVIEW / "fresh/reserve_mix-meta.json").read_bytes())
    replies = [t for t, (kind, _) in zip(chat, tags, strict=True) if kind == "dialogue"]
    code = json.loads(inputs("reserve_code")[0].read_bytes())
    stories = json.loads(inputs("reserve_long")[0].read_bytes())
    mixed = json.loads(inputs("everyday")[0].read_bytes())
    streams = []
    for i, source in enumerate((replies, code, stories, mixed)):
        order = source.copy()
        random.Random(521309 + i).shuffle(order)
        corpus = ("\n\n".join(order) + "\n\n").encode()
        assert len(corpus) >= max(SIZES)
        streams.append(corpus)
    for size in SIZES:
        out = []
        count = max(3, min(128, (1 << 19) // size))
        for i in range(count):
            for corpus in streams:
                start = i * len(corpus) // count
                piece = (
                    corpus[start : start + size]
                    + corpus[: max(0, start + size - len(corpus))]
                )
                out.append(piece.decode(errors="ignore"))
        assert all(size - 6 <= len(t.encode()) <= size for t in out)
        (directory / f"size{size}.json").write_bytes(
            json.dumps(out, ensure_ascii=False).encode()
        )


def validation(i, g):
    if g in PRIOR:
        meta = json.loads((REVIEW / "results/fresh_input_manifest.json").read_bytes())[
            "sets"
        ]
        keys = list(meta)
        start = sum(meta[k]["n"] for k in keys[: keys.index(g)])
        arr = np.load(REVIEW / f"fresh/group-{i}.npz")
        return {k: v[start : start + meta[g]["n"]] for k, v in arr.items()}
    if g == "edits":
        return dict(np.load(REVIEW / f"edit_holdout/{i}.npz"))
    return dict(np.load(REVIEW / f"results/{g}-{i}.npz"))


def run(
    groups,
    ids,
    tag,
    *,
    independent=False,
    executable=EXE,
    policies=POLICIES,
    check_sample=True,
):
    dest = OUT / tag
    dest.mkdir(exist_ok=True)
    groups = tuple(groups)
    paths = [p for g in groups for p in inputs(g)]
    signature = {
        "executable": digest(executable),
        "groups": groups,
        "data": [digest(p) for p in paths],
    }
    methods = list(policies)
    if independent:
        methods.append("regular")
        if check_sample:
            methods.extend(["sampled", "fallback"])
    signature["methods"] = methods
    manifest = json.dumps(signature, sort_keys=True, indent=2) + "\n"
    seal = dest / "manifest.json"
    if seal.exists():
        assert seal.read_text() == manifest, "Worker or data changed, use a new folder"
    else:
        seal.write_text(manifest)
    for i in ids:
        archive = dest / f"{i}.npz"
        if archive.exists():
            continue
        print(tag, PROFILES[i][0], flush=True)
        if independent:
            count = oracle(i)
            labels = []
            for g in groups:
                texts = [t for p in inputs(g) for t in json.loads(p.read_bytes())]
                labels.append({"y": np.asarray([count(t) for t in texts], np.int64)})
            del count
        else:
            labels = [validation(i, g) for g in groups]
        offsets = np.cumsum([0, *[len(d["y"]) for d in labels]])
        out = {"slices": offsets, "y": np.concatenate([d["y"] for d in labels])}
        with energy.worker(str(executable), paths, model(i)) as (_, n, call):
            assert n == offsets[-1]
            for k in methods:
                z = np.asarray(call(k, 0), np.int64)
                assert len(z) == n
                for j, (g, d) in enumerate(zip(groups, labels, strict=True)):
                    key = "y" if k == "regular" else k
                    if key in d:
                        np.testing.assert_array_equal(
                            z[offsets[j] : offsets[j + 1]],
                            d[key],
                            err_msg=f"{i} {g} {k}",
                        )
                out[k] = z
        if independent and check_sample:
            fallback = out["fallback"].astype(bool)
            np.testing.assert_array_equal(out["sampled"][fallback], out["y"][fallback])
        np.savez(archive, **out)


def group_counts(tag, i, g):
    folder = OUT / tag
    j = json.loads((folder / "manifest.json").read_bytes())["groups"].index(g)
    with np.load(folder / f"{i}.npz") as rows:
        start, end = rows["slices"][j : j + 2]
        return {k: rows[k][start:end] for k in rows.files if k != "slices"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "sizes", "sealed"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use checks")
    if args.stage == "validate":
        run((*VALID, *PRIOR, "edits"), EXACT, "validation")
    elif args.stage == "sizes":
        make_sizes()
        run([f"size{n}" for n in SIZES], (0,), "by_size", independent=True)
    else:
        pinned = Path(__file__).with_name("reserve.json").read_bytes()
        assert (OUT / "reserve/manifest.json").read_bytes() == pinned
        run(["test_" + k for k in FINAL], EXACT, "heldout", independent=True)

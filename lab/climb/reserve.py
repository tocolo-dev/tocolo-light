"""Reserve fresh text before looking at results. No labels or estimates here.

Use the same immutable local archives and calibration root as the policy lab.
Also set REVIEW_CACHE to the prior local v3 review replay for its extra
exclusions. Never execute files from the data archives.
"""

import hashlib
import json
import os
import random
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import field_inputs
import lexicon_inputs
import policy_inputs
import pyarrow.parquet as pq
import transfer_inputs
from app_inputs import DATA, MASSIVE
from v2_benchmark import LAB
from v2_data import protect
from v2_holdout import checked

HERE = Path(__file__).resolve().parents[2]
HOLDOUT = HERE / "target/climb/reserve"
PRIOR = (policy_inputs.SEED, 20261219, 832311)
SEED = 7600193
LOCALES = (
    "ar-SA",
    "de-DE",
    "en-US",
    "es-ES",
    "fr-FR",
    "hi-IN",
    "ja-JP",
    "ko-KR",
    "ru-RU",
    "sw-KE",
    "tr-TR",
    "zh-CN",
)
CRATES = {
    "futures-util-0.3.34": "0d50a92467f8ba5dd6e3ee5d4bd04d73ab2e4e1c44474a0674821dfce14b79bc",
    "rustix-1.1.6": "e5e76742e5294153d4dde1207dbec5bdd81eef6fabdc0d2118babadabfd858aa",
    "bytes-1.12.2": "776dfebd015e2d8732c684a2c71003674ccb49457b539b9e82151ba38e96dd7c",
    "rand-0.10.4": "8f6fa277c67e6ea590466f04c3fe82cb509f0864fe470643e5570de9514a9b11",
    "flate2-1.1.11": "626d4928326b646e70f65ed36fc7cf9f206bdb68a0019ee7c6b4709da4e084c4",
}


def canonical(s):
    return unicodedata.normalize("NFC", " ".join(s.split())).casefold()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def old_texts():
    # This includes earlier validation panels as well as all eight fitting splits.
    for path in sorted(LAB.glob("*/texts.jsonl")):
        with path.open() as f:
            yield from map(json.loads, f)
    yield from protect()
    r = Path(os.environ["REVIEW_CACHE"])
    for group in ("reserve_mix", "reserve_long", "reserve_cmd", "reserve_code"):
        yield from json.loads((r / "fresh" / (group + ".json")).read_bytes())
    for name in ("edit_holdout", "block_edits"):
        yield from json.loads((r / name / "texts.json").read_bytes())


def unused(total, first, count, reserved):
    used = set(random.Random(first).sample(range(total), count))
    pool = sorted(set(range(total)) - used)
    for seed in PRIOR:
        used.update(random.Random(seed + first).sample(pool, reserved))
    left = sorted(set(range(total)) - used)
    random.Random(first + SEED).shuffle(left)
    return left


def mixed():
    # One item per original ID. Exclude whole draws even if texts were rejected.
    chat = pq.read_table(
        transfer_inputs.file("ultrachat.parquet"), columns=["messages"]
    )
    ixs = unused(len(chat), 861388, 3512, 1800)[:2400]
    for n, (i, row) in enumerate(zip(ixs, chat.take(ixs).to_pylist(), strict=True)):
        turns = row["messages"]
        if n % 3 == 2:
            yield (
                "dialogue",
                i,
                json.dumps(turns, ensure_ascii=False, separators=(",", ":")),
            )
        else:
            yield ("user", "reply")[n % 3], i, turns[n % 3]["content"]
    sql = json.loads(field_inputs.path("sql.json").read_bytes())
    for n, i in enumerate(unused(len(sql), 1532, 6400, 1024)[:3000]):
        k = ("answer", "question", "context")[n % 3]
        yield "sql_" + k, i, sql[i][k]
    with field_inputs.path("corpus.jsonl").open() as f:
        forum = list(map(json.loads, f))
    for n, i in enumerate(unused(len(forum), 47264, 5000, 1024)[:1800]):
        k = ("title", "text")[n % 2]
        yield "forum_" + k, i, forum[i][k]


def commands(locales=LOCALES):
    path = checked(DATA / "amazon-massive-dataset-1.0.tar.gz", MASSIVE)
    byloc = {}
    with tarfile.open(path, mode="r|gz") as tar:
        for item in tar:
            locale = item.name.removesuffix(".jsonl").split("/")[-1]
            if item.isfile() and locale in locales:
                byloc[locale] = {
                    r["id"]: r["utt"]
                    for r in map(json.loads, tar.extractfile(item))
                    if r["partition"] == "train"
                }
    keys = sorted(byloc["en-US"])
    assert all(sorted(byloc[lang]) == keys for lang in locales)
    used = set(random.Random("command-source-train").sample(keys, 1536)) | set(
        lexicon_inputs.chosen(keys)
    )
    pool = sorted(set(keys) - used)
    for seed in PRIOR[1:]:
        used.update(random.Random(seed + 510).sample(pool, 2000))
    left = sorted(set(keys) - used)
    random.Random(SEED + 510).shuffle(left)
    for i in left:
        yield [(lang, i, byloc[lang][i]) for lang in locales]


def long_texts():
    for j, k in enumerate(policy_inputs.LONG):
        name = k + ".jsonl"
        path = checked(DATA / "routes" / name, policy_inputs.SOURCE_HASHES[name])
        with path.open() as f:
            rows = list(map(json.loads, f))
        ids = range(len(rows))
        used = set()
        for seed in PRIOR:
            used.update(random.Random(seed + j).sample(ids, 128))
        left = sorted(set(ids) - used)
        random.Random(SEED + j).shuffle(left)
        for i in left[:120]:
            yield k, i, rows[i]["context"]


def code(crates=CRATES):
    # Independent Rust packages from the local Cargo cache. One file per ID.
    cache = (
        Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry/cache"
    )
    for name, sha in crates.items():
        path = checked(next(cache.glob(f"*/{name}.crate")), sha)
        with tarfile.open(path, mode="r|gz") as tar:
            for item in tar:
                if not (
                    item.isfile() and item.name.endswith(".rs") and "/src/" in item.name
                ):
                    continue
                if 256 <= item.size <= 131072:
                    yield name, item.name, tar.extractfile(item).read().decode()


def selection(exclusions, commands_with_ids, count, groups):
    # Exclude previous pieces using a 96-character
    # contiguous overlap, with aligned 24-character probes on the older side.
    def block(s):
        key = canonical(s)
        seen.add(key)
        fragments.update(hash(key[j : j + 96]) for j in range(0, len(key) - 95, 24))

    def clean(s):
        key = canonical(s)
        return (
            key
            and key not in seen
            and not any(
                hash(key[j : j + 96]) in fragments for j in range(len(key) - 95)
            )
        )

    seen = set()
    fragments = set()
    for s in exclusions:
        block(s)
    print("Exclusions ready", len(seen), len(fragments), flush=True)
    output = defaultdict(list)
    for rows in commands_with_ids:
        if len({canonical(s) for _, _, s in rows}) == len(rows) and all(
            clean(s) for _, _, s in rows
        ):
            output["commands"].extend(rows)
            for _, _, s in rows:
                block(s)
            if len(output["commands"]) >= count * len(rows):
                break
    for name, source, cap in groups:
        n = Counter()
        for k, i, s in source():
            if n[k] < cap and clean(s):
                output[name].append((k, i, s))
                block(s)
                n[k] += 1
    return output


def save(folder, seed, groups, expected=("commands", "mixed", "documents", "rust")):
    if not __debug__:
        raise RuntimeError("Enable integrity checks")
    folder.mkdir(exist_ok=True, parents=True)
    manifest = {"seed": seed, "inputs": {}}
    for k, rows in groups.items():
        random.Random(seed + len(k)).shuffle(rows)
        texts = [s for _, _, s in rows]
        meta = [(a, b) for a, b, _ in rows]
        path = folder / (k + ".json")
        ids = folder / (k + "-ids.json")
        path.write_bytes(json.dumps(texts, ensure_ascii=False).encode())
        ids.write_bytes(json.dumps(meta, ensure_ascii=False).encode())
        manifest["inputs"][k] = {
            "n": len(rows),
            "sources": Counter(a for a, _, _ in rows),
            "bytes": sum(len(s.encode()) for s in texts),
            "text_sha256": digest(path),
            "ids_sha256": digest(ids),
        }
        print(k, manifest["inputs"][k], flush=True)
    assert set(manifest["inputs"]) == set(expected)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    groups = selection(
        old_texts(),
        commands(),
        256,
        (
            ("mixed", mixed, 320),
            ("documents", long_texts, 48),
            ("rust", code, 96),
        ),
    )
    save(HOLDOUT, SEED, groups)


if __name__ == "__main__":
    main()

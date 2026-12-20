"""Reserve intact long contexts outside the prior LongBench draws."""

import json
import random
import zipfile

import document_inputs
import replication_inputs as second
import reserve as first
import short_inputs as third
from app_inputs import DATA
from build import HERE, OUT, digest
from v2_holdout import checked

FOLDER = OUT / "context_inputs"
SEED = 701547


def exclusions():
    yield from third.used()
    third_meta = json.loads((HERE / "short_inputs.json").read_bytes())["inputs"]
    for group, meta in third_meta.items():
        path = third.FOLDER / (group + ".json")
        assert digest(path) == meta["text_sha256"]
        yield from json.loads(path.read_bytes())


def contexts():
    archive = checked(DATA / "contexts/longbench.zip", document_inputs.ARCHIVE)
    old = {(name, index) for name, index, _ in document_inputs.cases()}
    with zipfile.ZipFile(archive) as z:
        for j, name in enumerate(document_inputs.SOURCES):
            assert name not in second.LONG
            with z.open(f"data/{name}.jsonl") as stream:
                rows = list(map(json.loads, stream))
            pool = [i for i in range(len(rows)) if (name, i) not in old]
            random.Random(SEED + j).shuffle(pool)
            for i in pool:
                text = rows[i]["context"]
                if 4096 < len(text.encode()) <= 131072:
                    yield name, rows[i]["_id"], text


def main():
    if not __debug__:
        raise RuntimeError("Enable integrity checks")
    groups = first.selection(exclusions(), (), 0, (("contexts", contexts, 16),))
    first.save(FOLDER, SEED, groups, ("contexts",))
    pin = HERE / "context_inputs.json"
    if pin.exists():
        assert pin.read_bytes() == (FOLDER / "manifest.json").read_bytes()


if __name__ == "__main__":
    main()

"""Independent raw counts, applying Kimi's published run and length limits."""

import json

from boundary_count import EXACT
from boundary_labels import OUT
from document_inputs import SUITE
from energy import digest, put
from kimi_bridge import KIMI, pieces
from language_benchmark import check_inputs, pack
from panel_references import reference
from peers import HASHES, TOOLS, check
from profiles import PROFILES
from v2_benchmark import LAB

SOURCE = LAB / SUITE
DIR = OUT / "documents"
PINNED = {
    "texts.jsonl": "5050c3525d1bf8a13e501fd5612b359eda32aea0676b3f4b5820c976f58866bf",
    "groups.json": "799c41ceab77229c8eddf388c941086145bab6a6e549ed4de68db73258e34479",
    "labels.tsv": "02c9d9e2b2895da2055fab8f004915944852714012630938bdf0b2eec33d303d",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
    "excluded.json": "b18dff3059814541e6fd7cf9d5c0aaee5c203da58ce5e083975d251e21fc1b45",
}


def verify():
    import tiktoken
    import tokenizers

    check_inputs(SOURCE, PINNED)
    check(TOOLS / "tokenization_kimi.py", HASHES["tokenization_kimi.py"])
    with (SOURCE / "texts.jsonl").open() as f:
        texts = list(map(json.loads, f))
    put(DIR / "inputs.json", json.dumps(texts, ensure_ascii=False).encode())
    methods = (SOURCE / "methods.tsv").read_text().splitlines()
    rows = [
        list(map(int, row.split()))
        for row in (SOURCE / "labels.tsv").read_text().splitlines()
    ]
    checks = {}
    for i in EXACT:
        family, name, quality = PROFILES[i]
        route = methods[i].split("\t")
        assert route[:2] == [name, quality]
        engine, count = reference(i, route[-1])
        independent = []
        splits = 0
        for text in texts:
            chunks = list(pieces(text)) if i == KIMI else [text]
            assert "".join(chunks) == text
            splits += len(chunks) - 1
            independent.append(sum(count(part) for part in chunks))
        del count
        file = DIR / f"truth-{i}.bin"
        put(file, pack(independent))
        gaps = [abs(x - y[i]) for x, y in zip(independent, rows, strict=True)]
        checks[family] = {
            "engine": engine,
            "documents": len(texts),
            "sha256": digest(file),
            "differences": sum(x > 0 for x in gaps),
            "absolute_gap": sum(gaps),
            "additional_cuts": splits,
        }
        print(
            family,
            len(texts),
            checks[family]["differences"],
            sum(gaps),
            splits,
            flush=True,
        )
    info = {
        "checks": checks,
        "kimi_definition": HASHES["tokenization_kimi.py"],
        "tiktoken": tiktoken.__version__,
        "tokenizers": tokenizers.__version__,
    }
    put(DIR / "counts.json", json.dumps(info).encode())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    verify()

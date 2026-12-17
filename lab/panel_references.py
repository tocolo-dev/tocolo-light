"""Count the new panel independently, with no special tokens or templates."""

import base64
import json

from boundary_count import EXACT
from boundary_labels import OUT
from energy import digest, put
from profiles import PROFILES, REF, ROOT
from v2_benchmark import LAB

NAMES = ("tydi5", "dialogue5", "math5", "rust5")
PANEL = OUT / "panel"
CURRENT = "gpt-5.5"


def inputs():
    combined = []
    for name in NAMES:
        with (LAB / name / "texts.jsonl").open() as stream:
            texts = list(map(json.loads, stream))
        put(OUT / f"{name}.json", json.dumps(texts, ensure_ascii=False).encode())
        combined.extend(texts)
    return combined


def model(i):
    return CURRENT if i == 0 else PROFILES[i][1]


def bpe(method, path, name):
    import tiktoken

    if method == "tekken":
        artifact = json.loads(path.read_bytes())
        config = artifact["config"]
        pattern = config["pattern"]
        size = config["default_vocab_size"] - config["default_num_special_tokens"]
        vocab = artifact["vocab"][:size]
        ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in vocab}
        assert len(ranks) == size and set(ranks.values()) == set(range(size))
    else:
        assert method == "tiktoken"
        artifact = json.loads((REF / "data/artifacts.json").read_bytes())[name]
        assert artifact["sha256"] == path.name
        pattern = artifact["pattern"]
        ranks = {
            base64.b64decode(token): int(rank)
            for token, rank in (line.split() for line in path.read_bytes().splitlines())
        }

    return tiktoken.Encoding(
        name=name, pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
    )


def reference(i, route):
    import tiktoken
    import tokenizers

    name = model(i)
    if i in (0, 1):
        enc = tiktoken.encoding_for_model(name)
        assert enc.name == route
    else:
        method, key = route.split(":")
        path = ROOT / "target/assets" / key
        assert digest(path) == key
        if method == "tokenizer.json":
            tok = tokenizers.Tokenizer.from_file(str(path))
            tok.no_padding()
            tok.no_truncation()
            return "tokenizers", lambda s: len(tok.encode(s, add_special_tokens=False))
        enc = bpe(method, path, name)
    return "tiktoken", lambda s: len(enc.encode_ordinary(s))


def labels(filename="labels.tsv"):
    return [
        list(map(int, row.split()))
        for name in NAMES
        for row in (LAB / name / filename).read_text().splitlines()
    ]


def run():
    import tiktoken
    import tokenizers

    texts = inputs()
    routes = (LAB / NAMES[0] / "methods.tsv").read_bytes()
    assert all((LAB / n / "methods.tsv").read_bytes() == routes for n in NAMES)
    truth = labels()
    assert len(truth) == len(texts) and all(len(x) == len(PROFILES) for x in truth)
    result = {
        "tiktoken": tiktoken.__version__,
        "tokenizers": tokenizers.__version__,
        "documents": len(texts),
        "routes_digest": digest(LAB / NAMES[0] / "methods.tsv"),
        "files": {
            name: {
                k: digest(LAB / name / k)
                for k in ("texts.jsonl", "labels.tsv", "groups.json")
            }
            for name in NAMES
        },
        "checks": {},
    }
    for i in EXACT:
        name, quality, route = routes.decode().splitlines()[i].split("\t")
        family, original, kind = PROFILES[i]
        assert original == name and quality == kind == "exact"
        library, count = reference(i, route)
        errors = []
        for row, text in zip(truth, texts, strict=True):
            n = count(text)
            if n != row[i]:
                errors.append(n - row[i])
                row[i] = n
        result["checks"][family] = {
            "model": model(i),
            "reference": route,
            "engine": library,
            "differences": len(errors),
            "absolute_gap": sum(map(abs, errors)),
            "max_gap": max(map(abs, errors), default=0),
            "tokens": sum(row[i] for row in truth),
        }
        print(family, library, len(errors), sum(map(abs, errors)), flush=True)
        del count
    # Use the independently encoded counts for accuracy. Carry the seven
    # estimates through in separate columns for agreement tests only.
    table = "".join("\t".join(map(str, row)) + "\n" for row in truth).encode()
    put(PANEL / "references.tsv", table)
    result["digest"] = digest(PANEL / "references.tsv")
    put(PANEL / "verified.json", json.dumps(result, sort_keys=True).encode())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    run()

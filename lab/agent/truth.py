"""Independent IDs and raw counts. No experimental estimator is used here."""

import argparse
import hashlib
import json
import sys
from array import array
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "climb"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cache"))
from build import digest, put
from cache_lab import json_out
from labels import DATA, PROFILES, model
from panel_references import bpe
from traces import HERE, MANIFEST, ROOT, TIMED, episodes

MODELS = (0, 5, 8, 10, 11)
ROUTES = DATA / "target/lab/v2/policy19/methods.tsv"
ASSETS = DATA / "target/assets"


def route(i):
    name, quality, kind = ROUTES.read_text().splitlines()[i].split("\t")
    assert name == PROFILES[i][1] and quality == "exact"
    if i == 0:
        assert kind == "o200k_base"
        return kind, None
    fmt, key = kind.split(":")
    path = ASSETS / key
    assert digest(path) == key
    return fmt, path


def table(i):
    fmt, path = route(i)
    return path if fmt == "tokenizer.json" else ROOT / f"converted-{i}.json"


def make_config(i, enc):
    """Map ordinary mergeable ranks to byte-level BPE with no special IDs."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    # Map visible bytes to their corresponding Unicode code points. Assign
    # control and spacing bytes unused code points in ascending byte order.
    kept = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    symbols = iter(map(chr, range(256, 512)))
    alphabet = [chr(n) if n in kept else next(symbols) for n in range(256)]
    ranks = enc._mergeable_ranks
    assert sorted(ranks.values()) == list(range(len(ranks)))
    names = {b: "".join(alphabet[c] for c in b) for b in ranks}
    vocab = {}
    merges = []
    for b in sorted(ranks, key=ranks.get):
        vocab[names[b]] = ranks[b]
        if len(b) < 2:
            continue
        sides = [
            (b[:k], b[k:])
            for k in range(1, len(b))
            if b[:k] in ranks and b[k:] in ranks
        ]
        for left, right in sorted(sides, key=lambda x: (ranks[x[0]], ranks[x[1]])):
            merges.append((names[left], names[right]))
    tok = Tokenizer(models.BPE(vocab, merges, ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(enc._pat_str), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    put(table(i), tok.to_str().encode())


def encoder(i, *, convert=False):
    fmt, source = route(i)
    if fmt == "tokenizer.json":
        import tokenizers

        tok = tokenizers.Tokenizer.from_file(str(source))
        tok.no_padding()
        tok.no_truncation()
        return lambda s: tok.encode(s, add_special_tokens=False).ids
    if i == 0:
        import tiktoken

        enc = tiktoken.encoding_for_model(model(i))
        assert enc.name == fmt
    else:
        assert fmt == "tiktoken"
        enc = bpe(fmt, source, model(i))
    if convert:
        make_config(i, enc)
    return enc.encode_ordinary


def ids(text, encode):
    words = array("I", encode(text))
    assert words.itemsize == 4 and words
    if sys.byteorder != "little":
        words.byteswap()
    return [len(words), hashlib.sha256(words).hexdigest()]


def requests(parts):
    body = ""
    for part in parts:
        body += part
        yield body


def metadata(i):
    import tiktoken
    import tokenizers

    fmt, source = route(i)
    return {
        "model": model(i),
        "family": PROFILES[i][0],
        "encoding": fmt,
        "source_sha256": digest(source) if source is not None else fmt,
        "tokenizers": tokenizers.__version__,
        "tiktoken": tiktoken.__version__,
        "config_sha256": digest(table(i)),
        "corpus": digest(MANIFEST),
        "all": digest(root_file(i)),
        "timed": digest(root_file(i, True)),
        "reference": digest(ROOT / f"reference-{i}.json"),
    }


def root_file(i, timed=False):
    return ROOT / (("timed" if timed else "all") + f"-{i}.json")


def verify(i):
    manifest = json.loads((HERE / "truth.json").read_bytes())
    assert metadata(i) == manifest[str(i)]
    return json.loads((ROOT / f"reference-{i}.json").read_bytes())


@lru_cache(maxsize=1)
def reader(i):
    return encoder(i)


def sequence(i, parts):
    encode = reader(i)
    return [ids(s, encode) for s in requests(parts)]


def sequences(i, data, jobs):
    if jobs == 1:
        return [sequence(i, parts) for parts in data]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(partial(sequence, i), data))


def label(i, data, jobs=1):
    if route(i)[0] != "tokenizer.json":
        encoder(i, convert=True)
    labels = sequences(i, data, jobs)
    json_out(ROOT / f"reference-{i}.json", labels)
    records = [[x, y[0][0]] for x, y in zip(data, labels, strict=True)]
    for timer in (True, False):
        rows = records[:TIMED] if timer else records
        put(
            root_file(i, timer),
            json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode(),
        )
    print(i, metadata(i)["reference"], flush=True)


def freeze():
    info = {str(i): metadata(i) for i in MODELS}
    path = HERE / "truth.json"
    if path.exists():
        assert info == json.loads(path.read_bytes())
    else:
        json_out(path, info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("label", "freeze", "configs"))
    ap.add_argument("--index", type=int, choices=MODELS)
    ap.add_argument(
        "--jobs", type=int, default=1, help="Concurrent independent reference episodes"
    )
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if args.op == "freeze":
        freeze()
    elif args.op == "configs":
        for i in MODELS:
            encoder(i, convert=True)
            print(model(i), route(i)[0], digest(table(i)), flush=True)
    else:
        data = episodes()
        for i in MODELS if args.index is None else (args.index,):
            label(i, data, args.jobs)
        if args.index is None:
            freeze()

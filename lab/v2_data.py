"""Materialize the v2 calibration split from audited, pinned, local inputs.

Never run code from a data archive. Protected sets are used for exclusion
only. The oracle receives just the retained raw training strings.
"""

import bz2
import gzip
import hashlib
import itertools
import json
import os
import random
import re
import string
import subprocess
import zipfile
from collections import Counter

import msgpack
import pyarrow.parquet as pq
from profiles import PROFILES, ROOT
from reference import oracle

L = ROOT / "target/lab"
OUT = L / "v2"
S = ROOT / "target/experiments/sources"
SOURCES = {
    "pg23950.txt": "ed422e10c16c19af7ca7b09ca0320012e60776b3d7cb054769b8f7d9a19aea7d",
    "ara.tsv.bz2": "c00068bafb102f11dd67cfe3af1ef1c75b9830bd68719735d938142b216a792c",
    "cmn.tsv.bz2": "1cd5a2b08087461ca741ebc99241356d48991a667c73f67333e988426245ed7a",
    "deu.tsv.bz2": "7c808178b65a257a0a26bf4d063b3f0ace0f7a2188542b6db4ecd30a58d4c88f",
    "ell.tsv.bz2": "a06a02cded394f99946224a13c37783aa2ef4f38263264af2c72b8e23c2cfa95",
    "eng.tsv.bz2": "95f3a21d112ecd4a90f5169120054607165fc3c8444f3247a92e6e4a3eb67272",
    "fra.tsv.bz2": "49e9868c345c0e4ca672735e0d8a3bb2a916080ba4e5a193ff4462fbf5f3df36",
    "hin.tsv.bz2": "1bc68cacee2961d3e39d31ae9b0d660c88333c3086f5271328081a2c5e5393c7",
    "jpn.tsv.bz2": "a8c1d6bf8d68bc566c4f563ac68dd8946ccbd8ddc2a76d84ba37243518582b37",
    "kor.tsv.bz2": "02940a9a70ce4ea1aaa44b4504aeedf1175170e4157af68e6f0b0d40fc3effed",
    "ron.tsv.bz2": "63f2c3fa7e0922e851e52e030e75763d848f33cdc6715ad19b244f4e23b1b6fa",
    "rus.tsv.bz2": "a800dab81765a6f7ce74331daa1dddfc22003830e0f2dfdc92890709bd9f2c7d",
    "spa.tsv.bz2": "b3f3d9f18d67da9710273b37b82f9c72e067944fb40ec1b2f80adc12375fc1b1",
    "tha.tsv.bz2": "364ae97ffacd1cca0ce199dc52bbe7f578fbd6aabe5ea5972c5035f07946999f",
    "tur.tsv.bz2": "c904729b5313c12a726b1245590c5cecc3c8d7eb0af98efd3ae39218c6dee9c4",
    "vie.tsv.bz2": "a0125e3b17c0c6c308f0d47504ab25b994e8575c7fd5544a58758153c5687be2",
    "wiki2.parquet": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "wordfreq.whl": "4b1c6ecffc6198be3396d5cf871c4423ca71c907c231348d352dd54d62b97473",
}


def load_split(name):
    path = L / name
    groups = json.loads((path / "groups.json").read_bytes())
    with (path / "texts.jsonl").open() as texts:
        for meta, raw in zip(groups, texts, strict=True):
            yield *meta, json.loads(raw)


def protect():
    for name in ["train", "test", "english", "external", "long"]:
        for split, _, _, text in load_split(name):
            if split != "fit":
                yield text
    for part in ("tokenx-samples", "tokenx-holdout"):
        yield from json.loads((L / "cost" / f"{part}.json").read_bytes())
    for line in (ROOT / "tests/accuracy.tsv").read_text().splitlines()[1:]:
        yield line.rsplit("\t", 1)[-1]
    for line in (ROOT / "tests/contract.tsv").read_text().splitlines():
        _, _, raw, repeat, *_ = line.split("\t")
        if raw != "-":
            yield bytes.fromhex(raw).decode() * int(repeat)


def normalize(t):
    return " ".join(t.lower().split())


def fragments(t):
    s = normalize(t)
    return (s[i : i + 96] for i in range(0, len(s) - 95, 24))


def overlaps(t, protected):
    s = normalize(t)
    return any(s[i : i + 96] in protected for i in range(len(s) - 95))


def candidates():
    for split, kind, lang, text in load_split("train"):
        if split == "fit":
            yield lang, kind, text
    yield from probes()
    yield from sentences()
    yield from paragraphs()
    yield from dialogue()
    yield from coverage()
    yield from technical()


def archives():
    return [
        S / name
        for name in SOURCES
        if name.endswith(".tsv.bz2") and not name.startswith("eng.")
    ]


def vocab():
    wheel = S / "wordfreq.whl"
    langs = [
        "en",
        "es",
        "de",
        "fr",
        "it",
        "pt",
        "ru",
        "el",
        "ar",
        "hi",
        "tr",
        "ro",
        "vi",
        "zh",
        "ja",
        "ko",
        "fa",
        "he",
        "bn",
        "pl",
        "nl",
        "uk",
        "fi",
        "ur",
        "ta",
        "id",
    ]
    with zipfile.ZipFile(wheel) as z:
        for lang in langs:
            part = next(
                s for s in z.namelist() if s.endswith(f"/small_{lang}.msgpack.gz")
            )
            arr = msgpack.unpackb(gzip.decompress(z.read(part)))
            top = (
                30000
                if lang == "en"
                else 8500
                if lang
                in (
                    "de",
                    "fr",
                    "ru",
                    "es",
                    "zh",
                    "ar",
                    "hi",
                    "ro",
                    "tr",
                    "vi",
                    "ja",
                    "el",
                    "ko",
                )
                else 3600
            )
            terms = [
                (v, i)
                for i, block in enumerate(arr[1:], 1)
                for v in block
                if v.isalpha() and len(v) <= 25
            ][:top]
            yield lang, terms


def probes():
    rng = random.Random(8675309)
    for lang, terms in vocab():
        space = "" if lang in ("ja", "zh") else " "
        for j, (s, _) in enumerate(terms):
            yield lang, "inner", space + s
            if j < 900 or (lang == "en" and j < 8000):
                yield lang, "start", s
            if j < 1600 or (lang == "en" and j < 17000):
                cap = s.title()
                yield lang, "cap", space + cap
                if j < 2400:
                    yield lang, "capstart", cap
        # Short groups supply interior costs, including punctuation and script changes.
        terms, weights = zip(*terms)
        cumulative = list(itertools.accumulate(10 ** (-i * 0.009) for i in weights))
        for _ in range(5200 if lang == "en" else 1450):
            words = rng.choices(
                terms, cum_weights=cumulative, k=rng.choice([4, 7, 13, 20, 32])
            )
            case = rng.random()
            if case < 0.68:
                words[0] = words[0].title()
            for j in range(1, len(words)):
                opt = rng.random()
                if opt < 0.044:
                    words[j] = words[j].title()
                elif opt < 0.065:
                    words[j] = str(rng.randint(0, 2026))
                elif opt < 0.097:
                    words[j - 1] += ","
            yield (
                lang,
                "mix",
                space.join(words) + rng.choice(["", ".", "?", "", ":", "."]),
            )


def sentences():
    for file in archives():
        code = file.name[:3]
        rng = random.Random("v2-" + code)
        # Keep memory use independent of archive size.
        n = 0
        samples = []
        with bz2.open(file, "rt", encoding="utf-8") as stream:
            for line in stream:
                _sid, lang, sentence = line.rstrip("\n").split("\t", 2)
                if lang != code or not 16 <= len(sentence) <= 256:
                    continue
                n += 1
                if n <= 7400:
                    samples.append(sentence)
                elif (j := rng.randrange(n)) < len(samples):
                    samples[j] = sentence
        rng.shuffle(samples)
        sep = "" if code in ("jpn", "cmn") else " "
        for j in range(0, len(samples), 4):
            yield code, "sentence", sep.join(samples[j : j + 4])


def paragraphs():
    rng = random.Random(123)
    file = S / "wiki2.parquet"
    for text in pq.read_table(file).column("text").to_pylist():
        text = text.strip()
        if text.startswith("=") or len(text) < 50:
            continue
        text = re.sub(r" @([.,-])@ ", r"\1", text)
        text = re.sub(r" ([.,?!;:%)\]’])", r"\1", text)
        text = re.sub(r"([(\[]) ", r"\1", text)
        text = text.replace(" 's", "'s")
        if len(text) > 420 and rng.random() < 0.55:
            t = text.split(". ")
            if len(t) > 1:
                for i in range(0, len(t), 2):
                    yield (
                        "en",
                        "wiki",
                        ". ".join(t[i : i + 2]) + ("." if i + 2 < len(t) else ""),
                    )
                continue
        yield "en", "wiki", text


def dialogue():
    rng = random.Random(3104)
    corpus = S / "eng.tsv.bz2"
    seen = 0
    texts = []
    with bz2.open(corpus, "rt", encoding="utf-8") as stream:
        for line in stream:
            _, lang, sentence = line.rstrip("\n").split("\t", 2)
            if not 16 <= len(sentence) <= 256:
                continue
            seen += 1
            if seen <= 42000:
                texts.append(sentence)
            elif (j := rng.randrange(seen)) < len(texts):
                texts[j] = sentence
    for t in texts:
        yield "en", "dialogue", t
    for file in archives():
        s = []
        with bz2.open(file, "rt", encoding="utf-8") as stream:
            for j, line in enumerate(stream):
                if j >= 16000:
                    break
                _, lang, t = line.rstrip("\n").split("\t", 2)
                if 16 <= len(t) <= 160:
                    s.append(t)
        rng.shuffle(s)
        for t in s[:1500]:
            yield lang, "dialogue", t
    rng = random.Random(8828)
    for _ in range(3200):
        n = rng.randint(1, 9)
        seq = [str(rng.randrange(10**n)).zfill(n) for _ in range(rng.randrange(2, 48))]
        sep = rng.choice([" ", ", ", "\n", ".", " | ", ":", "-", "  ", '"', "\t", "; "])
        yield "mix", "values", rng.choice(["[", "", "", "", "| "]) + sep.join(seq)
    for _ in range(2600):
        ch = rng.choice(
            [
                string.ascii_letters,
                string.digits + "abcdef",
                string.ascii_letters + string.digits + "+/",
                string.ascii_lowercase,
                string.ascii_uppercase,
                string.punctuation,
            ]
        )
        yield (
            "mix",
            "gibberish",
            "".join(rng.choices(ch, k=rng.choice([12, 26, 40, 64, 128, 192, 400]))),
        )
    for start, end in [
        (0x4E00, 0xA000),
        (0xAC00, 0xD7A4),
        (0x1F300, 0x1FB00),
        (0x3040, 0x3100),
        (0x0B80, 0x1000),
        (0x400, 0x500),
        (0x2000, 0x2BFF),
        (0x30000, 0x31000),
    ]:
        for _ in range(500):
            yield (
                "misc",
                "symbol",
                "".join(
                    chr(rng.randint(start, end - 1)) for _ in range(rng.randint(5, 32))
                ),
            )
    for ch in string.ascii_letters + string.punctuation + " \t\n":
        for n in (3, 5, 10, 14, 23, 77):
            yield "ascii", "repeat", ch * n + " test." + ch * n
    for word in [
        "fine",
        "final",
        "case",
        "read",
        "hello",
        "return",
        "before",
        "class",
        "JSON",
        "API",
        "note",
        "public",
        "OK",
        "cache",
        "input",
        "hello world",
    ]:
        for end in (".", "!", "?", " ", ":", "", ",\n", "():", "\n"):
            for start in ("", " ", "(", '"', "# ", "  - "):
                yield "en", "edges", start + word + end


def coverage():
    rng = random.Random(157521)
    for n in range(1600):
        k = rng.randrange(4, 96)
        chars = [chr(i) for i in (*range(9), 11, 12, *range(14, 32), 127)]
        if n % 2:
            chars += list("abcABC012 ,!" + string.punctuation)
        yield "ascii", "control", "".join(rng.choices(chars, k=k))
    # Avoid equating unobserved scripts with well-merged common ones.
    for a, b in [
        (0x80, 0x500),
        (0x500, 0x1000),
        (0x1000, 0x2000),
        (0x2000, 0x3000),
        (0x3000, 0x4E00),
        (0x4E00, 0x9FFF),
        (0xA000, 0xD7FF),
        (0xE000, 0xFFFF),
        (0x10000, 0x1FFFF),
        (0x20000, 0x40000),
        (0x40000, 0x110000),
    ]:
        # Both isolated and embedded runs of varying lengths. A fixed
        # length lets the model put an entire script's cost on one edge.
        for j in range(1600):
            base = rng.randrange(a, b - 64)
            n = rng.choice([1, 2, 3, 5, 8, 13, 21, 34, 55])
            run = "".join(chr(rng.randrange(base, base + 64)) for _ in range(n))
            left = rng.choice(["", "", "", " ", "id=", "a", "[", "test "])
            right = rng.choice(["", "", "", " ", "]", ".", " example"])
            yield "misc", "rare", left + run + right
    for a, b in [(0x1F300, 0x1FB00), (0x2600, 0x27FF)]:
        for code in range(a, b):
            icon = chr(code)
            yield "misc", "icon", icon
            yield "misc", "icon", icon * rng.choice([3, 5, 8, 13])
            yield "misc", "icon", " " + icon + " " + icon + icon
            yield "misc", "icon", icon + "\ufe0f " + icon + "\ufe0f"
    for i in range(1400):
        k = rng.randrange(2, 20)
        s = " ".join(
            "".join(
                rng.choices(string.ascii_lowercase, k=rng.randint(2, 13))
            ).capitalize()
            for _ in range(k)
        )
        yield "en", "nonword", s
    for i in range(1600):
        s = rng.choice(
            [
                "abcdefghijklmnopqrstuvwxyz",
                "0123456789abcdef",
                "!@#$%^&*(",
                "() <>/{}\\|?[-=+]",
                "01",
                "0123456789",
                ".=-* ",
            ]
        )
        seq = "".join(rng.choices(s, k=rng.randrange(2, 12)))
        yield "ascii", "period", seq * rng.randrange(4, 16)


def technical():
    from v2_sources import files

    rng = random.Random(84723)
    fit_source = {
        "types-node-22.20.1.tgz": "6f99aae8d4a2bdecdce5a41a922b10943316edd4e6e6d4350f442d6c1688485f",
        "babel-parser-7.29.0.tgz": "89bc234c7ac873834db12920f1714de720ffc89b782ce5149894d68389810c31",
        "pydantic-2.12.5": "d43304410ce2ee1a687c75ff291e0142768ce68fb4670dfa02dbadebde0daa51",
        "requests-2.32.5": "108daee1eb5735f739746abae06a9b3b0f510a67fc927363eeee8d4614ad72a6",
    }
    for package, digest in fit_source.items():
        for name, body in files(package, digest):
            if len(body) < 100 or name.endswith(".md"):
                continue
            start = 0
            while start < len(body):
                size = rng.choice((64, 128, 256, 512, 640, 1024))
                chunk = body[start : start + size]
                if len(chunk) > 36:
                    yield name, "program", chunk
                start += size
    lines = (S / "pg23950.txt").read_text().splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("*** START OF"))
    end = next(i for i, x in enumerate(lines) if x.startswith("*** END OF"))
    body = "\n".join(lines[first + 1 : end]).strip()
    start = 0
    while start < len(body):
        size = rng.choice((50, 95, 150, 256, 500))
        yield "zh", "classical", body[start : start + size]
        start += size


def build():
    for name, digest in SOURCES.items():
        if hashlib.sha256((S / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} under {S}")
    out = OUT / "fit"
    out.mkdir(exist_ok=True, parents=True)
    seen = set(protect())
    blocked = set(itertools.chain.from_iterable(map(fragments, seen)))
    drop = Counter()
    kinds = []
    with (out / "texts.jsonl").open("w") as raw:
        for _source, kind, text in candidates():
            if not text or text in seen:
                drop["blank_or_duplicate"] += 1
                continue
            if overlaps(text, blocked):
                drop["overlapping_passage"] += 1
                continue
            seen.add(text)
            kinds.append(kind)
            print(json.dumps(text, ensure_ascii=False), file=raw)
    (out / "groups.json").write_text(json.dumps(kinds))
    print(len(kinds), drop, flush=True)
    with (
        (out / "texts.jsonl").open("rb") as inp,
        (out / "labels.tsv").open("wb") as labels,
        (out / "methods.tsv").open("wb") as log,
    ):
        subprocess.run(
            oracle(),
            stdin=inp,
            stdout=labels,
            stderr=log,
            env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
            check=True,
        )
    with (out / "labels.tsv").open() as labels:
        if sum(len(row.split()) == len(PROFILES) for row in labels) != len(kinds):
            raise ValueError("Missing labels")
    for file in sorted(out.iterdir()):
        print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()

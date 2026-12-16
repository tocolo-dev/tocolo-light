"""Create the development set and separate unseen-source evaluation sets offline."""

import gettext
import json
import os
import string
import struct
import subprocess
import sys
import tarfile
import unicodedata
import zipfile
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from random import Random

from profiles import PROFILES, REF, ROOT
from reference import oracle

OUT = ROOT / "target/lab"
OUT.mkdir(parents=True, exist_ok=True)
PRNG = Random(442831)
seen = set()
data = []


def add(split, kind, source, text):
    if text not in seen:
        data.append((split, kind, source, text))
        seen.add(text)


def sample(
    split, kind, source, text, n, sizes=(24, 56, 100, 192, 380, 600, 1024, 1800)
):
    for _ in range(n):
        size = PRNG.choice(sizes)
        start = PRNG.randint(0, max(0, len(text) - size))
        add(split, kind, source, text[start : start + size])


def archive(name, digest):
    path = ROOT / "target" / name
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Check the SHA-256 of {path}")
    return tarfile.open(path)


def build_fit():
    # A pinned text from a crate in Tocolo's Cargo.lock. No book text is packaged.
    with archive(
        "esaxx-rs-0.1.10.crate",
        "d817e038c30374a4bcb22f94d0a8a0e216958d4c3dcde369b1439fec4bdda6e6",
    ) as ar:
        book = (
            ar.extractfile("esaxx-rs-0.1.10/data/eighty.txt")
            .read()
            .decode("utf-8-sig")
            .replace("\r", "")
        )
    for split, chunk in [("fit", book[4500:260000]), ("dev", book[261000:-22000])]:
        sample(split, "prose", "book", chunk, 1150 if split == "fit" else 160)
        plain = " ".join(chunk.split())
        sample(split, "prose", "book", plain, 900 if split == "fit" else 140)
        for line in chunk.split("\n\n"):
            if len(line) > 20 and PRNG.randrange(4) == 1:
                add(split, "prose", "book", " ".join(line.split()))
    sources = [
        ("src", "*.rs", "rust"),
        ("scripts", "*.py", "python"),
        ("docs", "*.md", "technical"),
        ("bindings", "*", "source"),
        ("data", "*.json", "json"),
        ("site", "*", "web"),
    ]
    for folder, pattern, kind in sources:
        for path in sorted((REF / folder).rglob(pattern)):
            name = str(path.relative_to(REF))
            if not path.is_file() or path.suffix not in {
                ".md",
                ".py",
                ".rs",
                ".js",
                ".mjs",
                ".ts",
                ".html",
                ".css",
                ".json",
                ".go",
                ".swift",
                ".rb",
                ".h",
                ".hpp",
                ".cs",
                ".java",
                ".kt",
            }:
                continue
            if any(
                s in name
                for s in (
                    "evidence",
                    "test",
                    "/eval/",
                    "fixture",
                    "site/data",
                    "verification",
                    "generated",
                )
            ):
                continue
            body = path.read_text()
            split = (
                "dev"
                if int(sha256(name.encode()).hexdigest()[:4], 16) % 6 == 1
                else "fit"
            )
            sample(split, kind, name, body, min(100, 1 + len(body) // 450))
            if kind == "technical":
                for para in body.split("\n\n"):
                    if 25 < len(para) < 750 and not para.startswith(("#", "|", "```")):
                        add(split, "technical", name, para.strip())
    for line in (ROOT / "lab/languages.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        lang, left, right = line.split("|")
        for split, body in [("fit", left), ("dev", right)]:
            add(split, "language", lang, body)
            sample(
                split,
                "language",
                lang,
                body,
                28 if split == "fit" else 4,
                (4, 10, 15, 22, 35, 53, 68, 92),
            )
            if lang in ["vi", "fr", "es", "ko", "zh", "ja", "de"]:
                sample(split, "language", lang, unicodedata.normalize("NFD", body), 12)
            for fragment in body.split():
                if len(fragment) < 30 and PRNG.randrange(2) == 1:
                    add(split, "word", lang, fragment)
    for split, count in [("fit", 500), ("dev", 90)]:
        for i in range(count):
            n = PRNG.choice([2, 4, 9, 13, 21, 36, 62, 128, 208, 350, 720])
            for label, alphabet in [
                ("ascii", string.ascii_lowercase),
                ("upper", string.ascii_uppercase),
                ("uuid", "0123456789abcdef"),
                ("digits", string.digits),
                ("punct", string.punctuation),
                ("mixed", string.printable[:95]),
            ]:
                add(split, "random", label, "".join(PRNG.choices(alphabet, k=n)))
            add(split, "random", "base64", b64encode(PRNG.randbytes(n)).decode())
            nums = [
                PRNG.randrange(10 ** PRNG.randrange(1, 10))
                for _ in range(PRNG.randint(2, 40))
            ]
            add(
                split,
                "numeric",
                "joined",
                PRNG.choice([".", ",", ", ", ":", "-", " ", "\t", "</td><td>"]).join(
                    map(str, nums)
                ),
            )
            rows = [
                {
                    "id": x,
                    "value": round(PRNG.random() * 125, 4),
                    "label": PRNG.choice(
                        ["ice cream", "newsItem", "item_42", "books", "june"]
                    ),
                    "ok": bool(x % 2),
                }
                for x in nums[: PRNG.randint(1, 14)]
            ]
            add(
                split,
                "json",
                "objects",
                json.dumps(
                    rows,
                    indent=PRNG.choice([None, 2, 4]),
                    separators=PRNG.choice([(",", ": "), (",", ":")]),
                ),
            )
            details = [
                f"2025-11-{x % 28 + 1:02d}T14:20:{x % 60:02d}.{x % 1000:03d}Z [INFO] GET /api/v2/store/{x}?sort=asc 200 {x % 452}ms"
                for x in nums[:7]
            ]
            add(split, "logs", "web", "\n".join(details))
    for symbol in [
        " ",
        "\r\n",
        "\t",
        "\n",
        "    \n",
        " \t",
        "a",
        "A",
        "z",
        "0",
        "6",
        "x",
        "X",
        "_",
        "-",
        ".",
        "=",
        "*",
        "+",
        "/",
        "#",
        "!",
        "你",
        "❤",
        "😀",
    ]:
        for n in [
            1,
            2,
            3,
            4,
            5,
            8,
            10,
            11,
            16,
            24,
            31,
            43,
            64,
            80,
            97,
            128,
            150,
            225,
            402,
        ]:
            add("fit", "runs", symbol, symbol * n)
    for n in range(500):
        a = PRNG.choice(["\n", "\r\n", " ", "\t", " \t", "  ", "\n    "])
        b = PRNG.choice(["\n", " ", "\t", "  ", "\n\n"])
        text = a * PRNG.randint(1, 20) + b * PRNG.randint(1, 20)
        add("fit", "whitespace", "spaces", text)
    for n in range(1, 9):
        for c in string.ascii_letters + string.punctuation + string.digits:
            add("fit", "short", "char", c * n)
    for n in range(300):
        word = "".join(PRNG.choices(string.ascii_letters, k=PRNG.randint(2, 10)))
        add(
            "fit",
            "short",
            "variable",
            PRNG.choice([" ", ".", "_", "-", ":", '("', "\t"]) + word,
        )
    # Select common short sentences and individual words for short-input calibration.
    short = (REF / "docs/application.md").read_text() + book[4500:250000]
    for item in PRNG.sample(short.split(), 2600):
        if len(item) <= 18 and item.isalpha():
            add("fit", "word", "english", item)

    # Exercise transitions that rarely occur in editorial text, including
    # punctuation, camelCase, non-English letter boundaries and formatting.
    chars = 'eT8 \n\t_"-.(+:\r山عü🎉'
    for a in chars:
        for b in chars:
            if a != b:
                add("fit", "transition", "pair", (a + b) * 5)
                add("fit", "transition", "pair", a + b)
    for a in string.printable[:95] + "\n\t\r":
        add("fit", "mono", a, a * 768)
    words = [w.lower() for w in short.split() if w.isascii() and w.isalpha()]
    for _ in range(1800):
        tokens = PRNG.choices(words, k=PRNG.choice([1, 2, 3, 4, 6, 8, 12, 16, 25]))
        sep = PRNG.choice(
            [
                "",
                "  ",
                " ",
                " ",
                " ",
                "\n",
                "\t",
                "-",
                ".",
                "_",
                "/",
                "::",
                ", ",
                " : ",
                " = ",
            ]
        )
        if PRNG.randrange(4) == 0:
            tokens = [w.upper() if PRNG.randrange(2) else w.title() for w in tokens]
        if PRNG.randrange(3) == 0:
            tokens[0] = tokens[0].title()
        phrase = sep.join(tokens) + PRNG.choice(
            ["", "", "", ".", "!", "?", "\n", "..."]
        )
        add("fit", "phrases", "generated", phrase)
    for line in (ROOT / "lab/languages.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        lang, body, _ = line.split("|")
        for _ in range(10):
            fragment = body[: PRNG.randint(1, len(body))]
            add(
                "fit",
                "language",
                lang,
                PRNG.choice(["", "Table 3: ", "2024: ", "Extract: "])
                + PRNG.choice([" ", ", ", " - ", "\n", ""]).join(fragment.split())
                + PRNG.choice(["", "\n", "!", " (OK)"]),
            )
    for n in range(600):
        word = PRNG.choice(words)
        pad = PRNG.choice([" ", "\t", "\n", "\r\n", "\n    ", "   "]) * PRNG.randint(
            1, 10
        )
        add(
            "fit",
            "whitespace",
            "wrapped",
            PRNG.choice([word, "", word.capitalize()])
            + pad
            + PRNG.choice([word, "", word.title()]),
        )
    for n in range(300):
        add(
            "fit",
            "whitespace",
            "lines",
            "".join(PRNG.choices("  \n\r\t", k=PRNG.randint(5, 75))),
        )


def translations(directory, filename, locales):
    for lang in locales.split():
        path = directory / lang / "LC_MESSAGES" / filename
        with path.open("rb") as f:
            catalog = gettext.GNUTranslations(f)._catalog
        strings = [
            catalog[k] for k in sorted(k for k in catalog if k and isinstance(k, str))
        ]
        if lang == "fr":
            yield "en", sorted(k for k in catalog if k and isinstance(k, str))
        yield lang, strings


def broaden():
    # Technical and everyday English are different from nineteenth-century
    # literature. Keep all calibration passages separate from short.txt.
    text = (ROOT / "lab/prose.txt").read_text()
    for line in text.splitlines():
        add("fit", "writing", "original", line)
        for sentence in line.split(". "):
            add("fit", "writing", "original", sentence)
    sample(
        "fit", "writing", "original", text, 220, (50, 115, 210, 300, 510, 1000, 1300)
    )
    # Short ordinary questions and labels are much less likely to split than
    # equally long identifiers. Include both lowercase and title starts.
    words = [w.lower() for w in text.split() if w.isalpha()]
    for _ in range(2400):
        i = PRNG.randrange(len(words) - 8)
        phrase = " ".join(words[i : i + PRNG.randint(1, 7)])
        if PRNG.randrange(2):
            phrase = phrase.capitalize()
        add(
            "fit",
            "brief",
            "original",
            phrase + PRNG.choice(["", "", "", "", ".", "?", "!"]),
        )
    # Include variation in case, punctuation, script and word order.
    for lang, items in translations(
        Path(os.environ["LIGHT_GLIB"]),
        "glib20.mo",
        "ar bg bn cs da de el es fa fi fr he hi hu id it ja ka kn ko mr nl pl pt_BR ro ru sv ta te th tr uk vi zh_CN zh_TW",
    ):
        rng = Random("glib20/" + lang)
        rng.shuffle(items)
        for start in range(0, min(len(items), 1080), 12):
            count = rng.choice([1, 2, 4, 7, 12])
            phrases = items[start : start + count]
            body = (
                rng.choice([" ", "\n", "\n\n"])
                .join(phrases)
                .replace("%s", "file")
                .replace("%d", "36")
            )
            add("fit", "messages", lang, body)
            if start % 60 == 0:
                add(
                    "fit",
                    "messages",
                    lang,
                    " ".join(w for w in body.split() if w.isalpha()),
                )
    # Include ordinary Go programs, documentation comments and technical prose.
    dist = Path(os.environ["LIGHT_GO"])
    for filename in [
        "src/net/http/request.go",
        "src/net/http/client.go",
        "src/net/http/server.go",
        "src/encoding/json/encode.go",
        "src/time/time.go",
        "src/strings/strings.go",
        "src/fmt/print.go",
        "src/slices/slices.go",
        "src/unicode/utf8/utf8.go",
        "doc/go_mem.html",
        "doc/go_spec.html",
        "doc/godebug.md",
    ]:
        body = (dist / filename).read_text()
        sample("fit", "go", filename, body, 65)
        if filename.endswith(".go"):
            parts = [
                s.strip()[3:]
                for s in body.splitlines()
                if s.strip().startswith("// ") and len(s) > 25
            ]
            prose = " ".join(parts)
            sample("fit", "comments", filename, prose, 30)
            sample(
                "fit",
                "comments",
                filename,
                "\n".join("    /** " + s + " */" for s in parts),
                30,
            )


def natural_languages():
    """Sample formal prose as a counterweight to translated software strings."""
    path = ROOT / "target/udhr2.zip"
    if (
        sha256(path.read_bytes()).hexdigest()
        != "0796c314b09a930c989c6f9d93d226af9af13feccd88496e196c743dd266c7f3"
    ):
        raise SystemExit("Unexpected UDHR archive")
    langs = (
        "arb ben bul cat ces cmn_hans cmn_hant dan deu ell_monotonic eng est fin fra guj heb hin "
        "hrv hun ind ita jpn kan kat kor mal mar nep nld nob pan pes_1 pol por_BR ron rus "
        "spa swh swe tam tha tur ukr urd vie"
    )
    with zipfile.ZipFile(path) as files:
        for lang in langs.split():
            raw = files.read("udhr2/" + lang + ".txt").decode("utf-8-sig")
            paragraphs = [x.strip() for x in raw.splitlines() if len(x.strip()) > 18]
            boundary = len(paragraphs) * 4 // 5
            for split, parts in [
                ("fit", paragraphs[:boundary]),
                ("dev", paragraphs[boundary:]),
            ]:
                for body in parts:
                    add(split, "translated", lang, body)
                for i in range(0, len(parts) - 2, 3):
                    add(split, "translated", lang, " ".join(parts[i : i + 3]))
                sample(
                    split,
                    "translated",
                    lang,
                    " ".join(parts),
                    30 if split == "fit" else 6,
                    (10, 16, 32, 50, 75, 105, 140, 180, 240, 360),
                )


def build_test():
    for i, line in enumerate((ROOT / "lab/short.txt").read_text().splitlines()):
        add("test", "short", str(i), line)
    for name, kind in [("common_prompts", "prompts"), ("tokenizer_edges", "edges")]:
        for row in json.loads((REF / f"tests/fixtures/{name}.json").read_bytes()):
            add("test", kind, row["id"], row["text"])
    for name, text in json.loads(
        (REF / "tests/fixtures/korean_text.json").read_bytes()
    )["examples"].items():
        add("test", "korean", name, text)
    with archive(
        "typescript-5.9.3.tgz",
        "10e108c9cf7d5f2879053dff18515fb405abf2ccef63eaaf017d9c571687a1d3",
    ) as ar:
        for name in sorted(ar.getnames()):
            if name.endswith("diagnosticMessages.generated.json"):
                lang = name.split("/")[2]
                items = list(json.loads(ar.extractfile(name).read()).values())
                for i in range(0, 1200, 30):
                    add(
                        "test",
                        "diagnostics",
                        lang,
                        "\n".join(items[i : i + PRNG.choice([1, 4, 10, 25])]),
                    )
            elif name in (
                "package/lib/typescript.js",
                "package/lib/lib.dom.d.ts",
                "package/lib/lib.es5.d.ts",
            ):
                text = ar.extractfile(name).read().decode()
                for block in range(60):
                    size = len(text) // 60
                    start = block * size + PRNG.randint(0, size // 3)
                    length = min(
                        2 * size // 3, PRNG.choice((120, 320, 650, 1500, 3700, 12300))
                    )
                    add("test", "typescript", name, text[start : start + length])
    source = ROOT / "target/xtext-0.40.0.zip"
    if (
        sha256(source.read_bytes()).hexdigest()
        != "07757384728d0f52dd85c1f3f163405e6396b2b0fb7eb7d6b610f2a711d69ee3"
    ):
        raise SystemExit("Unexpected x/text archive")
    with zipfile.ZipFile(source) as files:
        for name in sorted(files.namelist()):
            if not name.endswith("-utf-8.txt") or "gb-levels" in name:
                continue
            body = files.read(name).decode("utf-8-sig")
            start = 0
            while start + 100 < len(body):
                width = PRNG.choice((160, 330, 600, 1200))
                add(
                    "test",
                    "literature",
                    name.split("/")[-1],
                    body[start : start + width],
                )
                start += width
    path = ROOT / "target/Isaac.Newton-Opticks.txt"
    if (
        sha256(path.read_bytes()).hexdigest()
        != "d4a9ac22462b35e7821a4f2706c211093da678620a8f9997989ee7cf8d507bbd"
    ):
        raise SystemExit("Unexpected Opticks file")
    book = path.read_text()
    for i in range(30):
        start = (i + 1) * (len(book) // 32)
        add(
            "test",
            "literature",
            path.name,
            book[start : start + PRNG.choice([250, 750, 1800, 3300])],
        )


def write(name, profiles):
    out = OUT / name
    out.mkdir(exist_ok=True)
    docs = [row[3] for row in data]
    groups = [list(row[:3]) for row in data]
    buf = b"".join((json.dumps(s, ensure_ascii=False) + "\n").encode() for s in docs)
    (out / "texts.jsonl").write_bytes(buf)
    (out / "groups.json").write_text(json.dumps(groups, ensure_ascii=False))
    with open(out / "texts.bin", "wb") as f:
        for s in docs:
            encoded = s.encode()
            f.write(struct.pack("<I", len(encoded)))
            f.write(encoded)
    print(
        len(docs),
        "documents",
        sum(len(s.encode()) for s in docs),
        "bytes",
        sha256(buf).hexdigest(),
        flush=True,
    )
    with open(out / "labels.tsv", "wb") as f, open(out / "methods.tsv", "wb") as log:
        subprocess.run(
            oracle(profiles),
            input=buf,
            stdout=f,
            stderr=log,
            check=True,
            env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
        )
    print("Labeled", out)


if __name__ == "__main__":
    if "test" in sys.argv:
        build_test()
    else:
        build_fit()
        broaden()
        natural_languages()
    write(
        ("test" if "test" in sys.argv else "train")
        + ("-bundled" if "--bundled" in sys.argv else ""),
        PROFILES[:4] if "--bundled" in sys.argv else PROFILES,
    )

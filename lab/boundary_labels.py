"""Recover byte lengths of reference tokens for the two calibration splits.

Use the pre-staged tiktoken cache. Never write text or token IDs to the
repository. Learning and evaluation use separate source lists.
"""

import hashlib
import json

from profiles import PROFILES
from v2_benchmark import DATA, LAB

OUT = DATA / "boundary"
PROFILES_USED = (0, 1)
SUITES = ("dialogue3", "multilingual3", "rust3", "tables3")
RESERVED = ("exchange4", "reading4", "source4", "records4")
LENGTHS = {
    (
        "fit",
        "o200k",
    ): "dd4a7ef5e157d48aef3171bb5887b0223f3ab161a5a5792a5139acae77054006",
    (
        "formats",
        "o200k",
    ): "638dba3d5e279aa07644de45f11ba5539c61aaf4a8f9ac414ccccbfb1accf8ef",
    (
        "fit",
        "cl100k",
    ): "3dcbb27aba801affa6b61fe0d95102f26d3d49e27b773c9c27bb3876a2183eb8",
    (
        "formats",
        "cl100k",
    ): "546c3047f7f43ecc267dd5c8065af56ed4ddffb70fa4eb15654859110e1a43a1",
}


def recover(profile):
    import tiktoken

    family = PROFILES[profile][0]
    encoding = tiktoken.get_encoding(f"{family}_base")
    pieces = {}
    for token in range(encoding.n_vocab):
        try:
            pieces[token] = encoding.decode_single_token_bytes(token)
        except KeyError:
            continue
    for split in ("fit", "formats"):
        folder = LAB / split
        lengths = bytearray()
        with (
            (folder / "texts.jsonl").open() as texts,
            (folder / "labels.tsv").open() as labels,
        ):
            for raw, row in zip(texts, labels, strict=True):
                text = json.loads(raw)
                ids = encoding.encode_ordinary(text)
                if len(ids) != int(row.split()[profile]):
                    raise ValueError(f"Reference mismatch on {family}/{split}")
                words = [pieces[i] for i in ids]
                if b"".join(words) != text.encode():
                    raise ValueError("Encoded bytes did not round trip")
                lengths.extend(map(len, words))
        if hashlib.sha256(lengths).hexdigest() != LENGTHS[split, family]:
            raise ValueError("Changed reference lengths")
        (OUT / f"{split}-{family}.lengths").write_bytes(lengths)
        print(family, split, len(lengths), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for profile in PROFILES_USED:
        recover(profile)

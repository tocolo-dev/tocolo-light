"""Compare two in-process builds against pinned assets, including every user-defined literal.

Use --native for a build with native-spm and --portable for portable-spm alone.
Pass the Atlas parquet and its pinned format_wrappers package for the archive replay.
"""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from lexcount import Counter

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "can1357/oh-my-pi-gemini4": "gemini-4-argon",
    "google/gemma_pytorch": "gemini-2.5-pro",
    "google/gemma_pytorch-gemma2": "gemini-4-neon",
    "gradium/phonon-31m-en": "gradium/phonon-31m-en",
    "mistralai/mistral-common-v1": "mistral-embed",
    "nvidia/parakeet-tdt-0.6b-v2": "nvidia/parakeet-tdt-0.6b-v2",
}


def main():
    import sentencepiece as sp

    args = argparse.ArgumentParser(description=__doc__)
    for arg in ["native", "portable", "cache"]:
        args.add_argument("--" + arg, type=Path, required=True)
    args.add_argument(
        "--diagnostics", type=Path, help="directory of pinned public diagnostic sources"
    )
    args.add_argument("--atlas", type=Path, help="pinned Atlas parquet")
    args.add_argument(
        "--stress",
        action="store_true",
        help="add 3,000 deterministic mixed-Unicode inputs per artifact",
    )
    opt = args.parse_args()
    d = ROOT / "tests/fixtures"
    common = [
        row["text"]
        for f in ["common_prompts", "tokenizer_edges"]
        for row in json.loads((d / (f + ".json")).read_bytes())
    ]
    common += json.loads((d / "vectors.json").read_bytes())["texts"]
    if opt.diagnostics:
        from score_hosted_probes import diagnostic_texts

        common += list(
            diagnostic_texts(
                opt.diagnostics,
                json.loads((d / "hosted_probe_sources.json").read_bytes()),
                False,
            ).values()
        )
    if opt.stress:
        rng = random.Random(1173)
        alphabet = list(
            "\x00 \tA🏇\u0378\u0379é\u2066<>\n▁\ufeff\u0301字\xa0ᄀ ⒈\x01�"
        ) + ["<ctrl0>", "🧑🏽‍💻"]
        common.extend(
            "".join(rng.choices(alphabet, k=rng.randrange(1, 50))) for _ in range(3000)
        )
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    for repo, model in MODELS.items():
        pin = pins[repo]
        raw = (opt.cache / pin["sha256"]).read_bytes()
        if pin.get("format") == "gemini4_spm_v1":
            import subprocess

            raw = subprocess.check_output(["zstd", "-dc"], input=raw)
        from sentencepiece import sentencepiece_model_pb2

        proto = sentencepiece_model_pb2.ModelProto.FromString(raw)
        markers = [p.piece for p in proto.pieces if p.type == 4]
        cases = common + ["é" + marker + "🧪" for marker in markers]
        cases += [" a\x00b ", "▁" * 200, "\r\n" * 300, "\u0378\u0379", "fooBar " * 512]
        with (
            Counter(model, cache=opt.cache, library=opt.native) as ref,
            Counter(model, cache=opt.cache, library=opt.portable) as dut,
        ):
            assert pin["sha256"] in ref.text("")["method"] and ref.text("") == dut.text(
                ""
            )
            want, got = ref.text_batch(cases), dut.text_batch(cases)
            if pin.get("format") != "gemini4_spm_v1":
                official = sp.SentencePieceProcessor(model_proto=raw)
                assert [len(official.encode(t)) for t in cases] == want
            for i, (a, b) in enumerate(zip(want, got, strict=True)):
                if a != b:
                    raise ValueError(
                        f"{model} input {i} {cases[i][:140]!r}: native {a}, portable {b}"
                    )
            print(f"{model}: {len(cases)} matched", flush=True)
    if opt.atlas:
        from score_reconstruction import atlas_cases

        rows = [
            (text, count)
            for _, model, text, count in atlas_cases(opt.atlas)
            if model == "gemini-2.5-pro"
        ]
        texts, expected = zip(*rows, strict=True)
        for library in (opt.native, opt.portable):
            with Counter("gemini-2.5-pro", cache=opt.cache, library=library) as counter:
                start = perf_counter()
                counts = counter.text_batch(texts)
                elapsed = perf_counter() - start
            failures = sum(a != b for a, b in zip(counts, expected, strict=True))
            print(
                f"{library.name}: {len(rows)} archive rows, {failures} mismatches in {elapsed:.2f}s",
                flush=True,
            )
            if failures:
                raise ValueError("Atlas replay failed")


if __name__ == "__main__":
    main()

"""Compare Muse Spark Open audio with Transformers and text with public route counts."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import transformers
from score_hosted_probes import diagnostic_texts, measured_counts, score
from score_public_usage import ROOT, Counter
from transformers.models.muse_spark.feature_extraction_muse_spark import (
    MuseSparkFeatureExtractor,
)
from transformers.models.muse_spark.processing_muse_spark import MuseSparkProcessor

MODEL = "meta-models/Muse-Spark-Open-816B-A42B"
ROUTE = {
    "route": "meta/muse-spark-open",
    "date": "2026-10-17",
    "sha256": "f54165927c81bcc1c3b3116f79e05ff85a5cb87234b3bc58dd13ea2d08ad73f1",
}


def audio_counts(counter):
    extractor = MuseSparkFeatureExtractor()
    # The upstream expander uses these three marker strings and the feature extractor.
    markers = SimpleNamespace(
        feature_extractor=extractor,
        audio_token="<|audio|>",
        audio_start_token="<|soft_audio_start|>",
        audio_end_token="<|soft_audio_end|>",
    )
    lengths = sorted(
        {0, 1, 24000, 240000, 1440000}
        | {1920 * i + delta for i in (1, 2, 5, 17, 125) for delta in (-1, 0, 1)}
    )
    results = {}
    for n in lengths:
        # Pair with a longer clip so a mistaken use of batch width is detectable.
        batch = extractor(
            [np.zeros(n, np.float32), np.zeros(n + 1921, np.float32)],
            sampling_rate=24000,
            return_tensors="np",
        )
        prompt = MuseSparkProcessor.replace_audio_token(markers, batch, 0)
        positions = prompt.count(markers.audio_token)
        if counter.audio(n, 24000, "input")["tokens"] != positions:
            raise ValueError(f"Audio mismatch at {n} samples")
        results[str(n)] = positions
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "sources", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(
        (ROOT / "tests/fixtures/hosted_probe_sources.json").read_bytes()
    )
    samples = diagnostic_texts(args.sources, manifest, args.fetch)
    with Counter("gpt-4o") as baseline, Counter(MODEL, cache=args.cache) as counter:
        generic = [baseline.text(text)["tokens"] for text in samples.values()]
        measured = measured_counts(
            MODEL, ROUTE, args.sources, samples, generic, args.fetch
        )
        method = counter.text("")
        if "missing_asset" in method["method"] or method["quality"] != "estimate":
            raise ValueError("Expected the installed Muse Spark Open text estimate")
        predicted = [counter.text(text)["tokens"] for text in samples.values()]
        report = {
            "model": MODEL,
            "transformers": transformers.__version__,
            "audio_samples_to_positions": audio_counts(counter),
            "text_source": {"provider": "YFarmX AI Fingerprinting", **ROUTE},
            "text_method": method["method"],
            "generic": score(samples, generic, measured),
            "estimate": score(samples, predicted, measured),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Compare native raw text counts with ordinary text in Thinking Machines' offline SDK."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from score_hosted_probes import FIXTURES, diagnostic_texts
from score_public_usage import ROOT, Counter
from tml_renderers import renderers

RENDERERS = {
    "deepseek-flash": renderers.DeepSeekV41,
    "glm-5.3-flash": renderers.Glm53Flash,
    "kimi-k3.1-pro": renderers.KimiK31Pro,
    "nvidia/nemotron-3-ultra-550b-a55b": renderers.Nemotron3,
    "nvidia/nemotron-3.5-super-vl-120b-a12b": renderers.Nemotron3VL,
    "qwen3.6-35b-a3b": renderers.Qwen35,
    "qwen3.8-flash": renderers.Qwen38,
    "qwen3.8-max": renderers.Qwen38,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "sources", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    sdk_version = version("tml-renderers")
    if sdk_version != "0.5.0":
        raise ValueError("Expected tml-renderers==0.5.0")
    suites = {
        s: {
            r["id"]: r["text"]
            for r in json.loads((FIXTURES / (s + ".json")).read_bytes())
        }
        for s in ("common_prompts", "tokenizer_edges")
    }
    manifest = json.loads((FIXTURES / "hosted_probe_sources.json").read_bytes())
    suites["diagnostics"] = diagnostic_texts(args.sources, manifest, args.fetch)
    catalog = {m["id"]: m for m in json.loads((ROOT / "data/models.json").read_bytes())}
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    report = {"sdk": sdk_version, "attribution": manifest["attribution"], "models": {}}
    for model, renderer in RENDERERS.items():
        repo = catalog[model]["artifact"]
        sha = pins[repo]["sha256"]
        if hashlib.sha256((args.cache / sha).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected tokenizer for {repo}")
        tokenizer = renderer().tokenizer
        result = {"sdk_renderer": renderer.__name__, "checkpoint": repo, "suites": {}}
        with Counter(model, cache=args.cache) as counter, Counter("gpt-4o") as generic:
            for suite, prompts in suites.items():
                residuals = {}
                generic_matches = 0
                for key, text in prompts.items():
                    want = len(tokenizer.encode_ordinary(text))
                    raw = counter.text(text)
                    if "missing_asset" in raw["method"]:
                        raise ValueError(f"Missing asset for {model}")
                    if raw["tokens"] != want:
                        residuals[key] = {"native": raw["tokens"], "sdk": want}
                    generic_matches += generic.text(text)["tokens"] == want
                result["suites"][suite] = {
                    "n": len(prompts),
                    "matches": len(prompts) - len(residuals),
                    "generic_matches": generic_matches,
                    "residuals": residuals,
                }
        report["models"][model] = result
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

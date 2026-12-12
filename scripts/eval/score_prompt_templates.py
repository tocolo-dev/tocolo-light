"""Replay the default one-user checkpoint templates against archived marginal counts."""

import argparse
import hashlib
import json
from pathlib import Path

from score_hosted_probes import (
    FIXTURES,
    diagnostic_texts,
    load_source,
    measured_counts,
    score,
)
from score_public_usage import ROOT, Counter
from transformers.utils.chat_template_utils import _compile_jinja_template


def render(template, text, *, bos_token="<bos>", eos_token=None):
    return template.render(
        messages=[{"role": "user", "content": text}],
        add_generation_prompt=True,
        # apply_chat_template passes both even when absent. In Jinja,
        # an undefined variable passes "is not none" (e.g. Midm tools).
        tools=None,
        documents=None,
        bos_token=bos_token,
        eos_token=eos_token,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "sources", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((FIXTURES / "hosted_probe_sources.json").read_bytes())
    samples = diagnostic_texts(args.sources, manifest, args.fetch)
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    report = {
        "attribution": manifest["attribution"],
        "control": "x",
        "prompt_ids": list(samples),
        "models": {},
    }
    with Counter("gpt-4o") as counter:
        baseline = [counter.text(t)["tokens"] for t in samples.values()]
    for row in json.loads((ROOT / "data/models.json").read_bytes()):
        model = row["id"]
        repo = row.get("artifact")
        if not row.get("single_user") or model not in manifest["routes"]:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{pins[repo]['revision']}/chat_template.jinja"
        data = load_source(
            args.sources / (repo.replace("/", "--") + ".jinja"), url, args.fetch
        )
        if hashlib.sha256(data).hexdigest() != pins[repo]["user_template"]["sha256"]:
            raise ValueError(f"Unexpected template for {repo}")
        template = _compile_jinja_template(data.decode())

        observed = measured_counts(
            model,
            manifest["routes"][model],
            args.sources,
            samples,
            baseline,
            args.fetch,
        )
        with Counter(model, cache=args.cache) as counter:
            if "missing_asset" in counter.text("")["method"]:
                raise ValueError(f"Install the tokenizer for {repo}")
            # The source describes a one-character control without naming the character.
            # Use x for every route and show the absolute local control count.
            if counter.text("x")["tokens"] != 1:
                raise ValueError(f"Expected a single-token control for {model}")
            control = counter.user_message("x")["tokens"]
            raw = [counter.text(s)["tokens"] for s in samples.values()]
            rendered = [counter.user_message(s)["tokens"] for s in samples.values()]
            full_reference = [
                counter.text(render(template, s))["tokens"] for s in samples.values()
            ]
            if (
                rendered != full_reference
                or control != counter.text(render(template, "x"))["tokens"]
            ):
                raise ValueError(
                    f"Single-user runtime differs from full checkpoint rendering for {model}"
                )
        marginal = [count - control + 1 for count in rendered]
        report["models"][model] = {
            "template": url,
            "sha256": pins[repo]["user_template"]["sha256"],
            "local_control_request_tokens": control,
            "generic": score(samples, baseline, observed),
            "raw": score(samples, raw, observed),
            "rendered_marginal": score(samples, marginal, observed),
            "marginal_tokens": marginal,
            "residuals": {
                name: count - observed[name]
                for name, count in zip(samples, marginal, strict=True)
                if name in observed and count != observed[name]
            },
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

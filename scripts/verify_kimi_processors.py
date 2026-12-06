"""Compare Kimi input counts with Moonshot's pinned text and vision processors."""

import argparse
import hashlib
import json
import random
import shutil
import subprocess
from collections import Counter as Histogram
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from score_hosted_probes import FIXTURES, diagnostic_texts, measured_counts, score
from score_public_usage import ROOT, Counter
from score_traces import REVISION as TRACE_REV
from score_traces import read_trace_receipt
from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

CF_REV = "d249ca92b72d010e182c746768489e7ac5e0edd6"
K3_RECEIPTS = {
    "kimi-k3": "d9276b9dc088b2ca2962f930fcc68e45dd8224265fa2ef5d9fe464c6df431f4d",
    "kimi-k3.1-pro": "891c0e167e4c05b3eaeefe22d98a68dfcd64bb2eaf16a6f98463db40bab560d2",
    "kimi-k3.1-pro-highspeed": "224d61e598bdbf946f9ee37e7d7841e58dec61d448d23f1bbbbf3b57c5fe9818",
}
EXAMPLES = [
    "",
    "Hello",
    "  你\u001c",
    "<think>",
    "<|im_end|>",
    "<|reserved_token_163700|>",
    "<|open|>",
    "[PAD]",
    "a[UNK]b",
    "\x00\r\n",
]
SHAPES = [
    (1, 1),
    (27, 28),
    (28, 29),
    (57, 57),
    (480, 640),
    (640, 480),
    (1792, 1792),
    (1793, 1793),
    (3584, 3584),
    (3585, 3585),
    (4096, 4096),
    (8111, 1),
    (1, 8111),
    (7167, 85),
    (7169, 85),
    (3301, 1263),
]


def sizing_dimensions():
    # Use the checkpoint sizing code on header dimensions alone so large images
    # can be tested without allocating their decoded pixel buffers.
    corners = (
        1,
        13,
        14,
        27,
        28,
        29,
        1791,
        1792,
        1793,
        3583,
        3584,
        3585,
        7167,
        7168,
        7169,
        2**32 - 1,
    )
    shapes = {(w, h) for w in corners for h in corners}
    rng = random.Random(1320)
    for width in (14, 32):
        shapes.update(
            (rng.randint(1, 2**width - 1), rng.randint(1, 2**width - 1))
            for _ in range(256)
        )
    return sorted(shapes)


def obtain(path, url, fetch):
    if not path.exists() and fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "60", url, "-o", str(path)],
            check=True,
        )
    return path.read_bytes()


def upstream(repo, pin, args):
    directory = args.sources / repo.split("/")[1]
    k2 = pin["user_template"]["style"] == "kimi_k2"
    vision = "kimi_k25_vision_processing" if k2 else "kimi_k3_vision_processing"
    renderer = "chat_template.jinja" if k2 else "encoding_k3.py"
    names = [
        "tokenization_kimi.py",
        "tokenizer_config.json",
        "config.json",
        "preprocessor_config.json",
        "media_utils.py",
        vision + ".py",
        renderer,
    ]
    if k2:
        names.append("tool_declaration_ts.py")
    digests = {}
    for name in names:
        data = obtain(
            directory / name,
            f"https://huggingface.co/{repo}/resolve/{pin['revision']}/{name}",
            args.fetch,
        )
        digests[name] = hashlib.sha256(data).hexdigest()
    expected = json.loads(
        (ROOT / "tests/fixtures/kimi_processor_sources.json").read_bytes()
    )[repo]
    if digests != expected or digests[renderer] != pin["user_template"]["sha256"]:
        raise ValueError(f"Changed published source for {repo}")
    ranks = directory / "tiktoken.model"
    if not ranks.exists():
        shutil.copyfile(args.cache / pin["sha256"], ranks)
    if hashlib.sha256(ranks.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError(f"Unexpected ranks for {repo}")
    # Only the tokenizer, renderer and processor source pinned above are loaded.
    t = AutoTokenizer.from_pretrained(
        str(directory.resolve()), trust_remote_code=True, local_files_only=True
    )
    cls = get_class_from_dynamic_module(
        vision + "." + ("KimiK25VisionProcessor" if k2 else "KimiK3VisionProcessor"),
        str(directory.resolve()),
        local_files_only=True,
    )
    config = json.loads((directory / "preprocessor_config.json").read_bytes())[
        "media_proc_cfg"
    ]
    return t, cls(config)


def gateway(model, args):
    basename = f"moonshotai-{model}.json"
    source = f"https://raw.githubusercontent.com/cloudflare/cloudflare-docs/{CF_REV}/src/content/catalog-models/{basename}"
    data = obtain(args.sources / basename, source, args.fetch)
    if hashlib.sha256(data).hexdigest() != K3_RECEIPTS[model]:
        raise ValueError(f"Unexpected gateway archive for {model}")
    d = json.loads(data)
    if d["model_id"] != f"moonshotai/{model}":
        raise ValueError("Wrong gateway model")
    rows = []
    for example in d["examples"]:
        q = example["input"]
        if set(q) - {"messages", "reasoning_effort", "stream", "stream_options"}:
            continue
        (message,) = q["messages"]
        response = example["raw_response"]
        if isinstance(response, list):
            (response,) = [
                r for r in response if isinstance(r, dict) and r.get("usage")
            ]
        if message["role"] != "user" or response["model"] not in (model, d["model_id"]):
            raise ValueError("Unexpected gateway recording")
        rows.append(
            (
                message["content"],
                q.get("reasoning_effort"),
                response["id"],
                response["usage"]["prompt_tokens"],
            )
        )
    return rows


def require(result, tokens, quality, detail):
    if result["tokens"] != tokens or result["quality"] != quality:
        raise ValueError(f"{detail}: expected {tokens} ({quality}), got {result}")


def k27_traces(cache, sources, fetch):
    manifest = json.loads((FIXTURES / "trace_sources.json").read_bytes())
    providers = {}
    with (
        Counter("moonshotai/kimi-k2.7-code", cache=cache) as mixed,
        Counter("kimi-k2.7-code", cache=cache) as direct,
    ):
        for name, digest in manifest.items():
            if name.split("/")[2] != "kimi-k2.7-code":
                continue
            _, text, observed, provider = read_trace_receipt(
                (name, digest), sources, fetch
            )
            raw = mixed.text(text)["tokens"]
            count = mixed.user_message(text)
            require(count, raw + 35, "estimate", provider)
            if provider == "Moonshot AI":
                require(direct.user_message(text), observed, "estimate", provider)
            row = providers.setdefault(
                provider, {"raw_overhead": Histogram(), "mixed_errors": Histogram()}
            )
            row["raw_overhead"][observed - raw] += 1
            row["mixed_errors"][count["tokens"] - observed] += 1
    return {"revision": TRACE_REV, "providers": providers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "diagnostics", "sources", "traces", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((FIXTURES / "hosted_probe_sources.json").read_bytes())
    samples = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    suites = {
        k: [r["text"] for r in json.loads((FIXTURES / (k + ".json")).read_bytes())]
        for k in ("common_prompts", "tokenizer_edges")
    }
    suites["diagnostics"] = list(samples.values())
    shared = [s for strings in suites.values() for s in strings]
    with Counter("gpt-4o") as control:
        baseline_by_suite = {
            name: [control.text(s)["tokens"] for s in strings]
            for name, strings in suites.items()
        }
    baseline = baseline_by_suite["diagnostics"]
    report = {
        "transformers": version("transformers"),
        "tiktoken": version("tiktoken"),
        "shared_suites": {k: len(v) for k, v in suites.items()},
        "checkpoints": {},
    }
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    for repo, pin in pins.items():
        if pin.get("chunking") != "kimi":
            continue
        t, processor = upstream(repo, pin, args)
        named = list(t.special_tokens)
        boundaries = [
            c * n + literal + "!"
            for c, n, literal in (
                ("x", 24999, "<think>"),
                ("z", 24999, "<|reserved_token_163700|>"),
                (" ", 25001, "[PAD]"),
                ("a ", 199999, "<|reserved_token_163700|>"),
                ("\x1c", 25000, "<|im_end|>"),
            )
        ]
        texts = list(
            dict.fromkeys(
                shared + named + [f"a{k}中文" for k in named] + EXAMPLES + boundaries
            )
        )
        raw = [len(t.encode(s, allow_special_tokens=False)) for s in texts]
        by_text = dict(zip(texts, raw, strict=True))
        comparison = {}
        for name, strings in suites.items():
            expected = [by_text[s] for s in strings]
            errors = [
                abs(a - b)
                for a, b in zip(baseline_by_suite[name], expected, strict=True)
            ]
            comparison[name] = {
                "kimi_tokens": expected,
                "o200k_tokens": baseline_by_suite[name],
                "o200k_exact": errors.count(0),
                "o200k_absolute_error": sum(errors),
                "o200k_wape": sum(errors) / sum(expected),
            }
        if (
            report.setdefault("common_counts_by_rank_sha256", {}).setdefault(
                pin["sha256"], comparison
            )
            != comparison
        ):
            raise ValueError(
                "Pinned checkpoints with the same ranks differ on the common prompts"
            )
        frame = [
            len(
                t.apply_chat_template(
                    [{"role": "user", "content": s}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            for s in texts
        ]
        # The native processor reads dimensions from a PIL image and returns
        # the number of visual embedding positions in the decoder context.
        vis = {
            f"{w}x{h}": processor.media_tokens_calculator(
                {"type": "image", "image": Image.new("L", (w, h))}
            )
            for w, h in SHAPES
        }
        # get_resize_config reads media["image"].size, then calls Moonshot's
        # published navit_resize_image implementation, as on the pixel path.
        sizing = {
            (w, h): processor.get_resize_config(
                {"type": "image", "image": SimpleNamespace(size=(w, h))}
            )["num_tokens"]
            for w, h in sizing_dimensions()
        }
        row = {
            "header_dimension_checks": len(sizing),
            "revision": pin["revision"],
            "raw_models": pin["vision_models"],
            "sdk_chat_models": pin["user_template"]["models"],
            "strings": len(texts),
            "control_spellings": len(named),
            "chat_examples": dict(
                zip(EXAMPLES, [frame[texts.index(s)] for s in EXAMPLES], strict=True)
            ),
            "image_positions": vis,
        }
        for model in pin["vision_models"]:
            quality = "exact" if model == repo else "estimate"
            with Counter(model, cache=args.cache) as c:
                for s, n, f in zip(texts, raw, frame, strict=True):
                    require(c.text(s), n, quality, (model, repr(s[:35])))
                    if model in row["sdk_chat_models"]:
                        require(
                            c.user_message(s), f, quality, (model, "chat", repr(s[:35]))
                        )
                for (w, h), n in zip(SHAPES, vis.values(), strict=True):
                    require(c.image(w, h), n, "formula", (model, w, h))
                for (w, h), n in sizing.items():
                    require(c.image(w, h), n, "formula", (model, w, h))
                if model in manifest["routes"]:
                    actual = measured_counts(
                        model,
                        manifest["routes"][model],
                        args.diagnostics,
                        samples,
                        baseline,
                        args.fetch,
                    )
                    val = score(
                        samples, [c.text(s)["tokens"] for s in samples.values()], actual
                    )
                    row.setdefault("public_raw_diagnostics", {})[model] = val
        report["checkpoints"][repo] = row
    report["gateway_revision"] = CF_REV
    report["gateway"] = {}
    for model in K3_RECEIPTS:
        rows = []
        gateway_id = "moonshotai/kimi-k3.1-pro" if model == "kimi-k3.1-pro" else model
        with Counter(gateway_id, cache=args.cache) as c:
            for text, effort, rid, reported in gateway(model, args):
                measured = c.user_message(text)
                require(measured, reported, "estimate", (gateway_id, rid))
                rows.append(
                    {
                        "id": rid,
                        "effort": effort,
                        "raw": c.text(text)["tokens"],
                        "reported": reported,
                        "local": measured["tokens"],
                    }
                )
        if len({r["id"] for r in rows}) != 3:
            raise ValueError(f"Expected three unique recordings for {model}")
        report["gateway"][gateway_id] = rows
    report["k27_traces"] = k27_traces(args.cache, args.traces, args.fetch)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

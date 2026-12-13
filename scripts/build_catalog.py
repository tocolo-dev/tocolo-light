"""Rebuild the shipped registry from a models.dev api.json snapshot and reviewed pins."""

import argparse
import json
import math
import re
import sys
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def _snapshot(raw):
    """Do not let ambiguous JSON silently select a different provider or price."""

    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate key in provider snapshot")
        return obj

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Non-finite number in provider snapshot")
        return number

    def check_entry(name, obj):
        if (
            not name
            or not name.isprintable()
            or not isinstance(obj, dict)
            or obj.get("id", name) != name
        ):
            raise ValueError("Invalid or inconsistent provider or model ID")

    data = json.loads(
        raw, object_pairs_hook=unique, parse_float=finite, parse_constant=finite
    )
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty models.dev snapshot")
    for provider, info in data.items():
        check_entry(provider, info)
        if "models" not in info or not isinstance(info["models"], dict):
            raise ValueError("Missing provider models")
        for name, row in info["models"].items():
            check_entry(name, row)
            if not all(
                isinstance(row.get(k, {}), dict)
                for k in ("modalities", "limit", "cost")
            ):
                raise ValueError("Invalid upstream metadata")
            if not all(
                isinstance(row.get(k, ""), str)
                for k in ("type", "release_date", "canonical_model_id")
            ):
                raise ValueError("Invalid upstream listing")
            if any(
                type(v) is not int or not 0 <= v < 2**64
                for v in row.get("limit", {}).values()
            ):
                raise ValueError("Invalid upstream limit")
            for direction in ("input", "output"):
                modes = row.get("modalities", {}).get(direction, [])
                if not isinstance(modes, list) or not all(
                    isinstance(m, str) for m in modes
                ):
                    raise ValueError("Invalid upstream modalities")
    return data


def discovery(current, snapshot):
    """Observe all direct listings and specialists, even outside generator filters."""
    providers = {m["provider"] for m in current.values()}
    observed = []
    for provider in sorted(snapshot):
        for name, record in sorted(snapshot[provider]["models"].items()):
            if name in current and provider == current[name]["provider"]:
                continue
            kind = record.get("type")
            if not kind:
                kind = "embedding" if "embed" in name.lower() else "chat"
            canonical = record.get("canonical_model_id")
            if (
                provider not in providers
                and canonical != f"{provider}/{name}"
                and kind
                not in ("embedding", "reranking", "speech", "realtime", "transcription")
            ):
                continue
            observed.append(
                {
                    "provider": provider,
                    "id": name,
                    "kind": kind,
                    "also_listed_by": current.get(name, {}).get("provider"),
                    "canonical_model_id": canonical,
                    "released": record.get("release_date", ""),
                    "modalities": record.get("modalities"),
                    "limit": record.get("limit"),
                    "cost": record.get("cost"),
                }
            )
    # Equal dates retain provider and model ID order.
    return sorted(observed, key=lambda row: row["released"], reverse=True)


def reviewed_metadata(
    current, old_prices, proposed, rates, *, protected=None, approvals=None
):
    """Keep shipped routes intact. Return metadata proposals and the review queue."""
    protected = protected or {}
    models = {key: dict(row) for key, row in current.items()}
    prices = old_prices.copy()
    review = {
        "new_candidates": [
            proposed[k] for k in sorted(proposed.keys() - current.keys())
        ],
        "missing_identifiers": sorted(current.keys() - proposed.keys()),
        "route_changes": {},
        "limits": {},
        "pricing": {},
    }
    for key in sorted(current.keys() & proposed.keys()):
        old, new = current[key], proposed[key]
        changes = {
            field: {"before": old.get(field), "candidate": new.get(field)}
            for field in sorted(old.keys() | new.keys())
            if field != "limits" and old.get(field) != new.get(field)
        }
        if changes:
            review["route_changes"][key] = changes
        for field, before, candidate in [
            ("limits", old.get("limits"), new.get("limits")),
            ("pricing", old_prices.get(key), rates.get(key)),
        ]:
            if before == candidate:
                continue
            # Never replace a partial rate sheet, change the structure of existing
            # price tiers, or displace a reviewed override via automatic discovery.
            eligible = (
                "provider" not in changes
                and "task" not in changes
                and key not in protected.get(field, {})
                and bool(candidate)
                and (not before or before.keys() <= candidate.keys())
                and (
                    not before
                    or "tiers" not in before
                    or before["tiers"] == candidate.get("tiers")
                )
            )
            review[field][key] = {
                "before": before,
                "candidate": candidate,
                "eligible": eligible,
                "provider": old.get("provider"),
                "task": old.get("task"),
            }
            if eligible and (approvals is None or key in approvals[field]):
                if field == "limits":
                    models[key]["limits"] = candidate
                else:
                    prices[key] = candidate
    if approvals:
        for field in ("limits", "pricing"):
            for name in approvals[field]:
                if not review[field].get(name, {}).get("eligible"):
                    raise ValueError(
                        f"Cannot apply unreviewed or incomplete {field} for {name!r}"
                    )
    return models, prices, review


def modality_review(models, snapshot):
    """Compare explicit provider inputs only. A frame fallback is not a video rule."""
    results = {}
    for model in models:
        name = model["id"]
        record = snapshot.get(model["provider"], {}).get("models", {}).get(name)
        if not record:
            continue
        inputs = record.get("modalities", {}).get("input", [])
        rules = {
            "image": model.get("vision"),
            "audio": (model.get("audio") or {}).get("input"),
            "video": model.get("video"),
            "pdf": model.get("pdf"),
        }
        missing = [kind for kind, rule in rules.items() if kind in inputs and not rule]
        if missing:
            results[name] = {
                "provider": model["provider"],
                "task": model["task"],
                "missing": missing,
                "frame_fallback": "video" in missing
                and bool(rules["image"])
                and rules["image"] not in ("kanana_omni", "cohere_command_a")
                and model["task"] not in ("embedding", "reranking", "image_to_text"),
            }
    return results


def _checkpoint_media(model):
    # A visual processor can be shared across a vision-only and an omni
    # checkpoint. Only enable speech for an explicit audio-capable model.
    vision = model.get("vision")
    if vision in ("nemotron_omni", "nemotron_nano_vl_v2"):
        model["video"] = vision
    if model.get("artifact") == "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16":
        model["audio"] = {"input": "nemotron_omni"}
    if model["id"] == "aisingapore/Gemma-SEA-LION-v5-E2B":
        model["audio"] = {"input": "gemma4_conformer"}
    if vision == "phi4_multimodal":
        model["audio"] = {"input": vision}
    if model["id"] in (
        "MiniMaxAI/MiniMax-M3",
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "MiniMax-M3",
        "MiniMax-M3.1-Flash",
    ):
        model.setdefault("vision", "minimax_m3")
        model.setdefault("video", "minimax_m3")
    if model["id"] == "mistralai/Mistral-Multimodal-Embed-1B":
        model.setdefault("vision", "mistral_embedding")
    if model["id"] == "kakaocorp/kanana-2-o-1.3b":
        model.update(vision="kanana_omni", audio={"input": "kanana_omni"})
    # https://docs.cohere.com/v2/docs/image-inputs
    if model["id"] == "command-a-vision-07-2025":
        model["vision"] = "cohere_command_a"


def add_pinned(current, featured, pins):
    """Add missing raw HF checkpoints without rebuilding any existing route."""
    models = {row["id"]: row for row in current}
    # Some existing Kimi routes differ by case. Preserve them but reject new collisions.
    occupied = {name.lower() for name in models}
    if len(models) != len(current):
        raise ValueError("Duplicate catalog identifiers")
    fields = {"provider", "task", "backend", "artifact", "limits", "released", "source"}
    tasks = {"generation", "reasoning", "embedding", "reranking", "decision", "image_to_text"}
    for name in sorted(featured.keys() - models.keys()):
        entry = featured[name]
        if name.lower() in occupied:
            raise ValueError(f"Catalog identifier already in use: {name}")
        if (
            entry.keys() - fields
            or entry.get("task") not in tasks
            or entry.get("backend") != "artifact"
        ):
            raise ValueError(
                f"Expected a raw checkpoint without additional operations: {name}"
            )

        repo = entry.get("artifact") or ""
        pin = pins.get(repo, {})
        revision = pin.get("revision", "")
        direct_deberta = (
            pin.get("format") == "deberta_transformers_5_23"
            and repo == name
            and re.fullmatch(r"microsoft/m?deberta-v[23]-[\w.-]+", repo)
            and entry["task"] == "decision"
            and pin.get("url") == f"https://huggingface.co/{repo}/resolve/{revision}/spm.model"
        )
        direct_tekken = (
            pin.get("format") == "tekken"
            and repo == name
            and re.fullmatch(r"mistralai/Ministral-3-(?:3|8|14)B-Reasoning-2512", repo)
            and entry["task"] == "reasoning"
            and pin.get("url") == f"https://huggingface.co/{repo}/resolve/{revision}/tekken.json"
        )
        if (
            not re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", repo)
            or entry.get("provider") != repo.split("/")[0]
            or entry.get("source") != f"https://huggingface.co/{repo}/tree/{revision}"
            or (pin.get("format") and not (direct_deberta or direct_tekken))
            or pin.get("asset_only", False) is not (repo != name)
            or not pin.get("license")
            or not re.fullmatch("[0-9a-f]{40}", revision)
            or not re.fullmatch("[0-9a-f]{64}", pin.get("sha256", ""))
            or type(pin.get("bytes")) is not int
            or pin["bytes"] <= 0
        ):
            raise ValueError(f"Missing or inconsistent origin pin for {name}")
        occupied.add(name.lower())
        models[name] = {"id": name, **{k: v for k, v in entry.items() if k != "source"}}
        if name in pin.get("vision_models", []):
            models[name]["vision"] = pin["vision"]
        _checkpoint_media(models[name])
        if name in pin.get("user_template", {}).get("models", []):
            models[name]["single_user"] = True
    return models


def _gemini_media(models):
    """Reviewed generateContent profiles. Leave live, speech and embedding routes alone."""
    # https://ai.google.dev/gemini-api/docs/media-resolution
    # Keep rolling aliases on their existing profile until the target is known.
    modern = {
        "gemini-3-pro-preview",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
        "gemini-3.1-pro-preview",
        "gemini-3.1-pro-preview-customtools",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-4-neon",
    }
    images = {"gemini-3.1-flash-image", "gemini-3.1-flash-lite-image"}
    audio32 = {"gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro", "gemini-flash-lite-latest"}
    for name, model in models.items():
        if not name.startswith("gemini-") or name.startswith("gemini-live-") or model["task"] not in ("generation", "reasoning"):
            continue
        if name in modern:
            model.update(
                vision="gemini_resolution",
                video="gemini_resolution",
                pdf="gemini_resolution",
                audio={"input": "rate25"},
            )
        elif name == "gemini-3-pro-image":
            model["vision"] = "gemini_pro_image"
        elif name in images:
            model["vision"] = "gemini_image"
        else:
            model.setdefault("vision", "gemini_tiled")
            if "-image" not in name:
                model.setdefault("pdf", "gemini25")
            if name in audio32:
                model["audio"] = {"input": "rate32"}


def _write_models(models):
    (ROOT / "data/models.json").write_text(
        json.dumps(sorted(models.values(), key=lambda m: m["id"]), indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshot", nargs="?", type=Path, help="Path to a models.dev api.json snapshot"
    )
    parser.add_argument(
        "--add-pinned",
        action="store_true",
        help="Add new raw featured checkpoints only. Leave existing routes and prices unchanged.",
    )
    parser.add_argument(
        "--cutoff",
        default=None,
        help="Optional ISO release-date upper bound (YYYY-MM-DD) to exclude newer entries",
    )
    parser.add_argument(
        "--metadata-review",
        type=Path,
        help="Write a report only. With --apply-*, verify a previous report and apply selected edits.",
    )
    for field in ("limits", "pricing"):
        parser.add_argument(
            f"--apply-{field}",
            metavar="ID",
            action="append",
            default=[],
            help=f"Approve {field} for one ID in --metadata-review. Repeat to select more.",
        )
    args = parser.parse_args()
    if args.metadata_review and args.cutoff:
        parser.error("metadata review requires an unfiltered snapshot")
    if (args.apply_limits or args.apply_pricing) and not args.metadata_review:
        parser.error(
            "select an existing --metadata-review report before applying changes"
        )
    if args.add_pinned:
        if args.snapshot or args.cutoff or args.metadata_review:
            parser.error(
                "--add-pinned does not accept snapshot, cutoff or metadata review"
            )
        current = json.loads((ROOT / "data/models.json").read_bytes())
        featured = json.loads((ROOT / "data/featured_models.json").read_bytes())
        pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
        models = add_pinned(current, featured, pins)
        if len(models) != len(current):
            _write_models(models)
        print(f"Added {len(models) - len(current)} raw checkpoints")
        return
    if not args.snapshot:
        parser.error("supply a snapshot or --add-pinned")
    _rebuild(
        args.snapshot,
        cutoff=args.cutoff,
        review_path=args.metadata_review,
        approvals={"limits": args.apply_limits, "pricing": args.apply_pricing},
    )


def _rebuild(
    snapshot_path: Path,
    *,
    cutoff: str | None = None,
    review_path: Path | None = None,
    approvals: dict | None = None,
) -> None:
    providers = [
        "openai",
        "anthropic",
        "google",
        "minimax",
        "deepseek",
        "alibaba",
        "moonshotai",
        "zai",
        "mistral",
        "xai",
        "cohere",
        "perplexity",
        "amazon-bedrock",
        "nvidia",
    ]
    with snapshot_path.open("rb") as source:
        raw_snapshot = source.read((32 << 20) + 1)
    if len(raw_snapshot) > 32 << 20:
        raise ValueError("Snapshot exceeds 32 MiB")
    snapshot = _snapshot(raw_snapshot)
    pins = json.loads((ROOT / "data/artifacts.json").read_text(encoding="utf-8"))
    text_mappings = json.loads((ROOT / "data/text_mappings.json").read_text(encoding="utf-8"))
    models = {}

    # Explicit reviewed mappings keep future snapshots on the proxy until verified.
    claude_message_models = {
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
        "claude-haiku-5-5",
        "claude-opus-4-5",
        "claude-opus-4-5-20251101",
        "claude-opus-4-6",
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-sonnet-4-5",
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-6",
        "claude-sonnet-5",
        "claude-sonnet-5-5",
    }

    claude_models = claude_message_models | {"claude-opus-4-1", "claude-sonnet-4-20250514"}

    gemma3_models = {
        "gemini-2.0-flash",
        "gemini-2.0-flash-001",
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash-lite-001",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash-lite-preview-06-17",
        "gemini-2.5-flash-preview-04-17",
        "gemini-2.5-flash-preview-05-20",
        "gemini-2.5-pro",
        "gemini-2.5-pro-exp-03-25",
        "gemini-2.5-pro-preview-05-06",
        "gemini-2.5-pro-preview-06-05",
        "gemini-3-flash-preview",
        "gemini-3-pro-preview",
        "gemini-live-2.5-flash",
    }


    def add(model, provider, task="generation", date=None, artifact=None):
        backend = "artifact" if artifact else "proxy"
        vision = None
        if provider == "openai":
            if model.startswith(("gpt-5", "gpt-4.1", "gpt-4o", "o3", "o1", "o4-mini")):
                backend = "o200k_base"
            elif model.startswith("text-embedding") or model in ("gpt-4", "gpt-3.5-turbo"):
                backend = "cl100k_base"
            vision = {
                "gpt-4o": "tile85",
                "gpt-4o-mini": "tile2833",
                "gpt-4.1": "tile85",
                "gpt-5": "tile70",
                "gpt-5.1": "tile70",
                "o1": "tile75",
                "o3": "tile75",
                "o4-mini": "patch_o4_mini",
                "gpt-5-mini": "patch5_mini",
                "gpt-5-nano": "patch5_nano",
                # Related image-enabled routes use estimates (see docs/multimodal.md).
                "gpt-5-pro": "tile70",
                "gpt-5.2-pro": "patch52",
                "gpt-5.3-codex": "patch54",
                "gpt-5.4-pro": "patch54",
                "gpt-5.5-pro": "patch55",
                "gpt-6-astra-healthcare": "patch6",
                "gpt-6-luna": "patch6",
                "gpt-6-sol": "patch6",
                "gpt-6.1-sol": "patch6",
                "gpt-6.1-sol-healthcare": "patch6",
                "gpt-6.1-terra": "patch6",
                "gpt-6.2-astra": "patch6",
                "gpt-6.2-astra-healthcare": "patch6",
                "gpt-6.2-sol": "patch6",
                "gpt-6.2-sol-healthcare": "patch6",
                "gpt-6-astra": "patch6",
                "gpt-6.3-astra": "patch6",
                "gpt-5.6-sol": "patch56",
                "gpt-5.6-terra": "patch56",
                "gpt-5.6-luna": "patch56",
                "gpt-5.5": "patch55",
                "gpt-5.4": "patch54",
                "gpt-5.4-mini": "patch54",
                "gpt-5.4-nano": "patch54",
                "gpt-5.2": "patch52",
                "gpt-4.1-mini": "patch41mini",
            }.get(model)
        if provider == "anthropic":
            if model in claude_models:
                backend = "claude"
            vision = (
                "claude_high"
                if any(s in model for s in ("-5-", "opus-4-7", "opus-4-8"))
                or model.endswith("-5")
                else "claude_standard"
            )
            # 3.5 and 4.5 models/dated snapshots also contain "-5-" or end with "-5".
            if "-3-5" in model or "-4-5" in model:
                vision = "claude_standard"
        pdf = (
            "claude"
            if provider == "anthropic"
            else "openai"
            # The legacy mini/nano additions cover unresized images only.
            if (
                provider == "openai"
                and vision is not None
                and model not in ("gpt-5-mini", "gpt-5-nano")
            )
            else "gemini25"
            if model in ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite")
            else None
        )
        if model in ("gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-3.1-pro-preview"):
            artifact = "google/gemma-4-E4B-it"
            backend = "reference"
        if model in gemma3_models:
            backend, artifact = "reference", "google/gemma_pytorch"
        if model in text_mappings:
            mapping = text_mappings[model]
            artifact = mapping.get("artifact")
            backend = {
                "published_tokenizer": "artifact",
                "usage_fit": "inferred",
                "documented_family": "inferred",
                "digit_fit": "inferred",
                "grok_unicode_fit": "inferred",
                "partial_fit": "inferred",
                "measured_o200k": "measured_o200k",
            }.get(mapping["basis"], "reference")
        models[model] = {
            k: v
            for k, v in {
                "id": model,
                "provider": provider,
                "task": task,
                "released": date,
                "backend": backend,
                "artifact": artifact,
                "vision": vision,
                "pdf": pdf,
            }.items()
            if v
        }


    for provider in providers:
        for model, record in snapshot.get(provider, {}).get("models", {}).items():
            modes = record.get("modalities", {})
            if "text" not in modes.get("input", []) or "text" not in modes.get(
                "output", []
            ):
                continue
            if provider == "amazon-bedrock" and not model.startswith(
                ("amazon.nova", "meta.llama")
            ):
                continue
            if provider == "nvidia" and not model.startswith("nvidia/nemotron"):
                continue
            if provider == "alibaba" and not model.startswith("qwen"):
                continue
            if provider == "mistral" and model.startswith(("zai-", "deepseek-")):
                continue
            if provider == "google" and not model.startswith(("gemma", "gemini")):
                continue
            if cutoff and record.get("release_date", "") > cutoff:
                continue
            task = (
                "embedding"
                if record.get("type") == "embedding" or "embed" in model
                else "reranking"
                if record.get("type") == "reranking"
                else "reasoning"
                if record.get("reasoning")
                else "generation"
            )
            namespaces = {
                "minimax": "MiniMaxAI",
                "alibaba": "Qwen",
                "deepseek": "deepseek-ai",
                "zai": "zai-org",
                "google": "google",
            }
            repo = next(
                (
                    r
                    for r in pins
                    if r.lower() == f"{namespaces.get(provider, '')}/{model}".lower()
                ),
                None,
            )
            add(model, provider, task, record.get("release_date"), repo)

    for model in ["gpt-4", "gpt-3.5-turbo", "o1", "o4-mini"]:
        add(model, "openai", "reasoning" if model.startswith("o") else "generation")
    for model in ["gpt-5.1-codex", "gpt-5.1-codex-max", "gpt-5.2-codex"]:
        add(model, "openai", "reasoning")
    for model in [
        "claude-sonnet-4-5",
        "claude-sonnet-4-5-20250929",
        "claude-opus-4-1",
        "claude-sonnet-4-20250514",
    ]:
        add(model, "anthropic", "reasoning")
    for model in sorted(gemma3_models - models.keys()):
        add(model, "google")
    for repo in pins:
        if pins[repo].get("asset_only") or pins[repo].get("format") == "sentencepiece":
            continue
        task = (
            "reranking"
            if "rerank" in repo.lower()
            else "embedding"
            if any(
                word in repo.lower()
                for word in ("embedding", "bge-", "e5-", "sentence-transformers/")
            )
            else "generation"
        )
        add(repo, repo.split("/")[0], task, artifact=repo)
    # A configured route inherits only the raw text tokenizer of its named model.
    # All inherited routes keep estimate quality, independent of the base model.
    for route, mapping in text_mappings.items():
        if mapping["basis"] != "configured_model":
            continue
        if route not in models:
            # A route can be newer than the snapshot or absent after retirement.
            # Only inherit for actual entries. Reviews report the missing route.
            continue
        base = models.get(mapping["base_model"])
        if base is None:
            # Some documented base models have no independently listed catalog ID.
            base = {"backend": mapping["base_encoding"]}
        if base["backend"] in ("reference", "inferred") and "artifact" in base:
            models[route]["artifact"] = base["artifact"]
        elif base["backend"] not in ("o200k_base", "measured_o200k"):
            raise ValueError(f"Unreviewed tokenizer inheritance for {route}")
        models[route]["backend"] = "inferred"

    # Reviewed additions may cover newer releases or speech-only model APIs
    # outside the text-to-text snapshot. Keep the provenance in the source registry.
    featured = json.loads((ROOT / "data/featured_models.json").read_bytes())
    for name, entry in featured.items():
        if entry.get("artifact") is not None and entry["artifact"] not in pins:
            raise ValueError(f"Unknown tokenizer for {name}")
        models[name] = {"id": name, **{k: v for k, v in entry.items() if k != "source"}}

    # https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/get-multimodal-embeddings
    if "gemini-embedding-2" in models:
        models["gemini-embedding-2"].update(
            audio={"input": "gemini_embedding"},
            vision="gemini_embedding",
            pdf="gemini_embedding",
            video="gemini_embedding",
        )

    # https://developers.openai.com/api/docs/guides/audio-understanding
    # Duration counts represent context. The input billing multiplier is separate.
    if "gpt-6.3-astra" in models:
        models["gpt-6.3-astra"].update(audio={"input": "rate10"}, video="astra_read")

    # https://docs.aws.amazon.com/nova/latest/userguide/modalities-video.html
    # https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.html
    for name in ("amazon.nova-lite-v1:0", "amazon.nova-pro-v1:0"):
        if name in models:
            models[name]["video"] = "nova_lite_pro"
    if "amazon.nova-2-lite-v1:0" in models:
        models["amazon.nova-2-lite-v1:0"].update(vision="nova2_flat", video="nova2_lite")

    _gemini_media(models)
    for name, model in models.items():
        if name.startswith(("gemma-4-", "google/gemma-4-")):
            model.setdefault("vision", "gemma4")
        # Only reviewed, vision-capable routes. Checkpoint and hosted defaults differ.
        elif name in (
            "qwen3.5-122b-a10b", "qwen3.5-27b", "qwen3.5-35b-a3b",
            "qwen3.5-397b-a17b", "qwen3.5-flash", "qwen3.5-plus",
            "qwen3.6-27b", "qwen3.6-35b-a3b", "qwen3.6-flash", "qwen3.6-plus",
            "qwen3.7-flash", "qwen3.7-plus", "qwen3.8-flash", "qwen3.8-max", "qwen4-max",
        ):
            model.update(vision="qwen4_max" if name == "qwen4-max" else "qwen_hosted32",
                         video="qwen_hosted")
        elif name in ("Qwen/Qwen3-VL-Embedding-2B", "Qwen/Qwen3-VL-Embedding-8B"):
            model["video"] = "qwen_vl_embedding"
        elif name in ("XiaomiMiMo/MiMo-V2.6-Flash-RL", "XiaomiMiMo/MiMo-V2.6-Pro-RL",
                      "mimo-v2.6-flash", "mimo-v2.6-pro", "mimo-v2.6-pro-ultraspeed"):
            model.update(vision="mimo_v26", audio={"input": "mimo_audio_patches"})
        elif name in ("glm-4.5v", "glm-4.6v", "glm-4.6v-flash"):
            model["vision"] = "glm4v"
        elif name in ("zai-org/GLM-5.3-Flash", "glm-5.3-flash",
                      "glm-5.3-flashx", "glm-5.3-flashx-legal"):
            model["vision"] = "glm5_flash"
        elif name in (
            "qwen-vl-ocr",
            "qwen3-omni-flash",
            "qwen3-omni-flash-realtime-2025-09-15",
            "qwen3.5-omni-flash",
            "qwen3.5-omni-flash-realtime",
            "qwen3.5-omni-plus",
            "qwen3.5-omni-plus-realtime",
            "qwen3.8-omni-flash",
            "qwen3.8-omni-flash-realtime",
        ):
            model.setdefault("vision", "qwen_vl28")
        elif name in (
            "qwen3-vl-30b-a3b",
            "qwen3-vl-plus",
        ) or (
            name.startswith(
                (
                    "Qwen/Qwen3.5-",
                    "Qwen/Qwen3.8-",
                    "Qwen/Qwen4-",
                    "qwen3.5-",
                    "qwen3.8-",
                    "qwen4-",
                )
            )
            and "omni" not in name.lower()
        ):
            model.setdefault("vision", "qwen_vl32")
        elif name == "mistralai/Devstral-Small-2-24B-Instruct-2512":
            model.setdefault("vision", "mistral_1540")
        elif name in (
            "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
            "meta-llama/Llama-4-Scout-17B-16E-Instruct",
            "meta.llama4-maverick-17b-instruct-v1:0",
            "meta.llama4-scout-17b-instruct-v1:0",
        ):
            model.setdefault("vision", "llama4_vision")

    # https://docs.qwencloud.com/developer-guides/speech/multimodal-speech
    for name in ("qwen3.5-omni-flash", "qwen3.5-omni-plus"):
        if name in models:
            models[name]["audio"] = {"input": "qwen7", "output": "qwen12_5"}
    if "qwen3-omni-flash" in models:
        models["qwen3-omni-flash"]["audio"] = {"input": "qwen12_5", "output": "qwen12_5"}
    if "qwen3.8-omni-flash" in models:
        models["qwen3.8-omni-flash"]["audio"] = {"input": "qwen7"}

    # The 2507 processor pads each clip to complete 30-second chunks.
    for name in ("voxtral-small-2507", "voxtral-small-latest"):
        if name in models:
            models[name]["audio"] = {"input": "voxtral_chunked"}

    # Keep checkpoint tokenization and the Tinker ordinary-text SDK selectable.
    # https://github.com/thinking-machines-lab/tinker-cookbook/blob/4fa3ab8949b7f172ce37256bfcd8203f85d88e37/tinker_cookbook/tokenizer_utils.py#L108-L116
    for checkpoint in ("Inkling", "Inkling-Small", "Inkling-2-Small", "Inkling-2-Mini"):
        base = models.get("thinkingmachines/" + checkpoint)
        if base is None:
            continue
        route = "tinker/" + base["id"]
        item = {**base, "id": route, "provider": "tinker"}
        if checkpoint.startswith("Inkling-2-"):
            item["artifact"] = "thinkingmachines/h200k_base_chat"
        else:
            item["backend"] = "o200k_base"
            del item["artifact"]
        models[route] = item

    # Public Messages receipts cover these Claude routes and the dated revisions they returned.
    for name in claude_message_models:
        if name in models:
            models[name]["single_user"] = True

    for name, mapping in text_mappings.items():
        if mapping.get("user_frame") and name in models:
            models[name]["single_user"] = True

    for repo, pin in pins.items():
        for name in pin.get("vision_models", []):
            if review_path and name not in models:
                continue
            if models[name].get("artifact") != repo:
                raise ValueError(f"Image processor and tokenizer differ for {name}")
            models[name]["vision"] = pin["vision"]
        if template := pin.get("user_template"):
            for name in template["models"]:
                if review_path and name not in models:
                    continue
                if models[name].get("artifact") != repo:
                    raise ValueError(f"Template and tokenizer revisions differ for {name}")
                models[name]["single_user"] = True

    for name, model in models.items():
        _checkpoint_media(model)
        if model["backend"] == "inferred" and not text_mappings.get(name, {}).get("basis"):
            raise ValueError(f"Missing inference basis for {name}")

    # Only exact provider and ID matches carry operational metadata. A tokenizer
    # alias can share vocabulary while having a different price or context window.
    prices = {}
    fields = {
        "input",
        "output",
        "cache_read",
        "cache_write",
        "input_audio",
        "output_audio",
        "reasoning",
    }
    for name, model in models.items():
        record = snapshot.get(model["provider"], {}).get("models", {}).get(name, {})
        bounds = record.get("limit", {})
        limits = {
            dest: bounds[key]
            for key, dest in (
                ("context", "context_window"),
                ("input", "max_input_tokens"),
                ("output", "max_output_tokens"),
            )
            if type(bounds.get(key)) is int
            and 0 < bounds[key] < 2**64
            and not (dest == "max_output_tokens" and model.get("task") == "embedding")
        }
        if limits:
            model["limits"] = limits
        cost = record.get("cost", {})
        if "input" in cost:
            scaled = {}
            ok = True
            long_fields = (
                ("input", "long_input"),
                ("output", "long_output"),
                ("cache_read", "long_cache_read"),
                ("cache_write", "long_cache_write"),
                ("reasoning", "long_reasoning"),
            )

            def is_number(val):
                return isinstance(val, (int, float)) and not isinstance(val, bool)

            def scale_micro(val):
                if not is_number(val) or not 0 <= val < 2**64:
                    return None
                dec = Decimal(str(val)) * 1_000_000
                if 0 <= dec < 2**64 and dec == dec.to_integral_value():
                    return int(dec)
                return None

            # Process explicit `tiers` before legacy `context_over_200k` regardless of JSON key order.
            ordered_cost = sorted(
                cost.items(),
                key=lambda kv: 0 if kv[0] == "tiers" else (2 if kv[0] == "context_over_200k" else 1),
            )
            has_exact_tier = False
            for k, v in ordered_cost:
                if k in fields and is_number(v):
                    micro = scale_micro(v)
                    if micro is None:
                        ok = False
                        break
                    scaled[k] = micro
                elif k == "tiers" and isinstance(v, list):
                    ctx_tiers = sorted(
                        [
                            t
                            for t in v
                            if isinstance(t, dict)
                            and isinstance(t.get("tier"), dict)
                            and t["tier"].get("type") == "context"
                            and type(t["tier"].get("size")) is int
                            and 0 < t["tier"]["size"] < 2**64
                        ],
                        key=lambda t: t["tier"]["size"],
                    )
                    # Unknown, ambiguous, or malformed tiers make the entire
                    # price proposal ineligible, even if its base rates fit.
                    keys = {key for key, _ in long_fields}
                    if len({t["tier"]["size"] for t in ctx_tiers}) != len(v) or any(
                        not keys.intersection(t)
                        or set(t) - keys - {"tier"}
                        or any(not is_number(t[key]) for key in keys.intersection(t))
                        for t in ctx_tiers
                    ):
                        ok = False
                        break
                    if len(ctx_tiers) == 1:
                        chosen = ctx_tiers[0]
                        scaled["long_context_threshold"] = chosen["tier"]["size"]
                        has_exact_tier = True
                        for sub_k, dest_k in long_fields:
                            if sub_k in chosen and is_number(chosen[sub_k]):
                                micro = scale_micro(chosen[sub_k])
                                if micro is None:
                                    ok = False
                                    break
                                scaled[dest_k] = micro
                        if not ok:
                            break
                    elif len(ctx_tiers) > 1:
                        parsed_tiers = []
                        for chosen in ctx_tiers:
                            entry = {"threshold": chosen["tier"]["size"]}
                            for sub_k, _ in long_fields:
                                if sub_k in chosen and is_number(chosen[sub_k]):
                                    micro = scale_micro(chosen[sub_k])
                                    if micro is None:
                                        ok = False
                                        break
                                    entry[sub_k] = micro
                            if not ok:
                                break
                            parsed_tiers.append(entry)
                        if not ok:
                            break
                        scaled["tiers"] = parsed_tiers
                        has_exact_tier = True
                elif k == "context_over_200k" and isinstance(v, dict):
                    if not has_exact_tier:
                        if not v or v.keys() - {key for key, _ in long_fields} or not all(
                            is_number(rate) for rate in v.values()
                        ):
                            ok = False
                            break
                        scaled["long_context_threshold"] = 200_000
                        for sub_k, dest_k in long_fields:
                            if sub_k in v and is_number(v[sub_k]):
                                micro = scale_micro(v[sub_k])
                                if micro is None:
                                    ok = False
                                    break
                                scaled[dest_k] = micro
                        if not ok:
                            break
                else:
                    print(f"warning: skipping pricing for {name}: unrecognized cost field {k!r}", file=sys.stderr)
                    ok = False
                    break
            if ok and scaled:
                inp_r = scaled.get("input")
                out_r = scaled.get("output")
                free_tiers = {"glm-4.5-flash", "glm-4.6v-flash", "glm-4.7-flash"}
                if inp_r == 0 and (out_r is None or out_r == 0) and name not in free_tiers:
                    print(f"warning: skipping placeholder $0/$0 pricing for {name}", file=sys.stderr)
                elif (
                    model.get("task") != "embedding"
                    and inp_r is not None
                    and out_r is not None
                    and inp_r > out_r
                ):
                    print(
                        f"warning: skipping inverted pricing for {name} (input={inp_r} > output={out_r})",
                        file=sys.stderr,
                    )
                else:
                    prices[name] = scaled
    # The model card states the 30-minute long-context cache write rate,
    # which can be absent from the upstream tier (Standard pricing).
    astra = prices.get("gpt-6.3-astra")
    if astra and astra.get("long_context_threshold") == 272_000:
        astra.setdefault("long_cache_write", 20_000_000)
        astra.setdefault("input_audio", astra["input"])
    overrides = {}
    overrides_path = ROOT / "data/pricing_overrides.json"
    if overrides_path.exists():
        overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
    # Preview the upstream candidate even when the reviewed processor budget
    # or rate sheet takes precedence in a full rebuild.
    curated_limits = overrides.get("limits", {}) | {
        name: entry["limits"] for name, entry in featured.items() if "limits" in entry
    }
    curated_prices = overrides.get("models", {})
    for name, limits in curated_limits.items():
        if name in models and (not review_path or "limits" not in models[name]):
            models[name]["limits"] = limits
    for name, rates in curated_prices.items():
        if name in models and (not review_path or name not in prices):
            prices[name] = rates
    write_models = True
    if review_path:
        rows = json.loads((ROOT / "data/models.json").read_bytes())
        previous = json.loads((ROOT / "data/pricing.json").read_bytes())["models"]
        current = {m["id"]: m for m in rows}
        if len(current) != len(rows):
            raise ValueError("Duplicate catalog identifiers")
        protected = {"limits": curated_limits, "pricing": curated_prices}
        models, prices, review = reviewed_metadata(
            current,
            previous,
            models,
            prices,
            protected=protected,
            approvals=approvals,
        )
        review["media_gaps"] = modality_review(rows, snapshot)
        review["discovery"] = discovery(current, snapshot)
        print("Catalog review", {k: len(v) for k, v in review.items()})
        review["snapshot_sha256"] = sha256(raw_snapshot).hexdigest()
        review["schema"] = 1
        review["baseline_sha256"] = {
            name: sha256((ROOT / "data" / name).read_bytes()).hexdigest()
            for name in ("models.json", "pricing.json")
        }
        report = (json.dumps(review, sort_keys=True, indent=2) + "\n").encode()
        if not approvals or not any(approvals.values()):
            resolved = review_path.resolve()
            if resolved == snapshot_path.resolve() or (
                resolved.is_relative_to(ROOT)
                and not resolved.is_relative_to(ROOT / "target")
            ):
                raise ValueError(
                    "Save the review under target/ or outside the checkout"
                )
            review_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=review_path.parent, delete=False) as tmp:
                tmp.write(report)
            Path(tmp.name).replace(review_path)
            return
        if report != review_path.read_bytes():
            raise ValueError(
                "Stale or edited report. Generate and inspect a new review"
            )
        write_models = models != current
        if prices == previous:
            if write_models:
                _write_models(models)
            return

    source = f"models.dev api.json SHA-256 {sha256(raw_snapshot).hexdigest()}"
    if review_path:
        source = f"Last selected metadata update from {source}"
    (ROOT / "data/pricing.json").write_text(
        json.dumps(
            {
                "source": source,
                "models": dict(sorted(prices.items())),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if write_models:
        _write_models(models)


if __name__ == "__main__":
    main()

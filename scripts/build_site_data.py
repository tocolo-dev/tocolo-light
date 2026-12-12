#!/usr/bin/env python3
"""Generate compact site/data.json from data/models.json, data/pricing.json, and data/artifacts.json."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def micro_to_usd_per_m(val: int | None) -> float | None:
    if val is None:
        return None
    return round(val / 1_000_000, 6)


def main() -> None:
    models = json.loads((ROOT / "data/models.json").read_text(encoding="utf-8"))
    pricing_doc = json.loads((ROOT / "data/pricing.json").read_text(encoding="utf-8"))
    pricing = pricing_doc.get("models", {})
    artifacts = json.loads((ROOT / "data/artifacts.json").read_text(encoding="utf-8"))

    study = json.loads((ROOT / "docs/evidence/korean-tokenizers.json").read_bytes())
    korean = {r["model"]: r["sha256"] for r in study["checkpoints"] + study["additional_checkpoints"]}

    names = json.loads((ROOT / "data/openrouter_aliases.json").read_text(encoding="utf-8"))
    aliases = {route: target for group in names.values() for route, target in group.items()}
    rows = []
    vision_count = 0
    audio_count = 0
    pdf_count = 0
    template_count = 0
    priced_count = 0
    tiered_count = 0

    for m in models:
        mid = m["id"]
        limits = m.get("limits") or {}
        rates = pricing.get(mid)
        has_vision = m.get("vision") is not None
        has_audio = m.get("audio") is not None
        has_pdf = m.get("pdf") is not None
        has_template = bool(m.get("single_user"))
        has_tiers = bool(
            rates
            and (
                rates.get("long_context_threshold") is not None
                or (rates.get("tiers") and len(rates["tiers"]) > 0)
            )
        )
        if has_vision:
            vision_count += 1
        if has_audio:
            audio_count += 1
        if has_pdf:
            pdf_count += 1
        if has_template:
            template_count += 1
        if rates:
            priced_count += 1
        if has_tiers:
            tiered_count += 1

        row = {
            "id": mid,
            "provider": m["provider"],
            "task": m["task"],
            "backend": m["backend"],
            "artifact": m.get("artifact"),
            "ctx": limits.get("context_window"),
            "max_in": limits.get("max_input_tokens"),
            "max_out": limits.get("max_output_tokens"),
            "vision": m.get("vision"),
            "audio": m.get("audio"),
            "pdf": m.get("pdf"),
            "in_usd": micro_to_usd_per_m(rates.get("input")) if rates else None,
            "out_usd": micro_to_usd_per_m(rates.get("output")) if rates else None,
            "cache_usd": micro_to_usd_per_m(rates.get("cache_read")) if rates else None,
            "tiered": has_tiers,
        }
        if m.get("video"):
            row["video"] = m["video"]
        if mid in korean:
            if artifacts[m["artifact"]]["sha256"] != korean.pop(mid):
                raise ValueError(f"Korean study tokenizer changed for {mid}")
            row["korean_study"] = True
        rows.append(row)

    if korean:
        raise ValueError(f"Korean study IDs missing from catalog: {sorted(korean)}")

    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    payload = {
        "version": version,
        "stats": {
            "models": len(models),
            "artifacts": len(artifacts),
            "vision": vision_count,
            "video": sum("video" in row for row in rows),
            "embeddings": sum(row["task"] == "embedding" for row in rows),
            "rerankers": sum(row["task"] == "reranking" for row in rows),
            "audio": audio_count,
            "pdf": pdf_count,
            "templates": template_count,
            "priced": priced_count,
            "tiered": tiered_count,
        },
        "openrouter": aliases,
        "models": rows,
    }
    SITE.mkdir(parents=True, exist_ok=True)
    out = SITE / "data.json"
    out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes, {len(rows)} models)")


if __name__ == "__main__":
    main()

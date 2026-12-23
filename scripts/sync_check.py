#!/usr/bin/env python3
"""Check local routing and representative IDs, then summarize upstream coverage."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_tocolo_repo(explicit: str | None) -> Path:
    # An explicit comparison must never silently use a different snapshot.
    chosen = explicit if explicit is not None else os.environ.get("TOCOLO_REPO")
    path = ROOT / "target/reference" if chosen is None else Path(chosen).expanduser()
    if not (path / "data/models.json").is_file():
        raise SystemExit(
            f"Missing {path / 'data/models.json'}. Pass --tocolo PATH or set TOCOLO_REPO."
        )
    return path.resolve()


def parse_local_catalog(path: Path) -> tuple[list[str], dict[str, int]]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"NAMES:\s*\[&str;\s*(\d+)\]\s*=\s*\[(.*?)\];", text, re.S)
    if not match:
        raise ValueError("Missing catalog names")
    names = re.findall(r'"([^"]+)"', match.group(2))
    if not names or len(names) != int(match.group(1)) or len(set(names)) != len(names):
        raise ValueError("Invalid catalog names")
    rows = re.findall(r'\("([^"]+)",\s*(\d+)\)', text)
    aliases = {name: int(index) for name, index in rows}
    if (not aliases or len(aliases) != len(rows) or list(aliases) != sorted(aliases)
            or any(name != name.lower() or i >= len(names) for name, i in aliases.items())):
        raise ValueError("Invalid alias table or order")
    return names, aliases


def parse_lab_profiles(path: Path) -> list[tuple[str, str, str]]:
    text = path.read_text(encoding="utf-8")
    block = re.search(r"PROFILES\s*=\s*\[(.*?)\]", text, re.S)
    if not block:
        return []
    return re.findall(r'\("([^"]+)",\s*"([^"]+)",\s*"([^"]+)"\)', block.group(1))


def check_local_routes(names, aliases, profiles):
    if not profiles or names != [row[0] for row in profiles]:
        raise ValueError("Profile list and catalog order disagree")
    for index, (family, model, quality) in enumerate(profiles):
        if quality not in ("exact", "estimate"):
            raise ValueError(f"Invalid reference quality for {family}")
        if aliases.get(family) != index or aliases.get(model.lower()) != index:
            raise ValueError(f"Missing or incorrect local route for {family} ({model})")


def parse_upstream_version(cargo_toml: Path) -> str:
    if not cargo_toml.is_file():
        return "unknown"
    text = cargo_toml.read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return match.group(1) if match else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tocolo",
        help="Path to upstream tocolo checkout (or set TOCOLO_REPO)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON drift report",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any of the 26 base profile representatives is missing upstream",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Max unmapped upstream models to display per section (default: 15)",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    repo = find_tocolo_repo(args.tocolo)
    upstream_ver = parse_upstream_version(repo / "Cargo.toml")
    upstream_models = json.loads((repo / "data/models.json").read_text(encoding="utf-8"))
    upstream_by_id = {m["id"].lower(): m for m in upstream_models}

    try:
        local_names, local_aliases = parse_local_catalog(ROOT / "src/catalog.rs")
        profiles = parse_lab_profiles(ROOT / "lab/profiles.py")
        check_local_routes(local_names, local_aliases, profiles)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Invalid local catalog: {error}") from error

    missing_reps: list[dict[str, str]] = []
    rep_status: list[dict[str, str]] = []
    for fam, rep_id, quality in profiles:
        hit = upstream_by_id.get(rep_id.lower())
        if hit is None:
            missing_reps.append({"family": fam, "representative": rep_id, "quality": quality})
        else:
            rep_status.append(
                {
                    "family": fam,
                    "representative": rep_id,
                    "upstream_backend": str(hit.get("backend", "")),
                    "upstream_artifact": str(hit.get("artifact", "")),
                }
            )

    covered = 0
    decision_only = 0
    unmapped_by_provider: dict[str, list[str]] = defaultdict(list)
    vision_providers: Counter[str] = Counter()
    audio_providers: Counter[str] = Counter()
    video_providers: Counter[str] = Counter()

    for m in upstream_models:
        mid = m["id"]
        low = mid.lower()
        provider = str(m.get("provider", "unknown"))
        if m.get("vision"):
            vision_providers[provider] += 1
        if m.get("audio"):
            audio_providers[provider] += 1
        if m.get("video"):
            video_providers[provider] += 1
        if low in local_aliases:
            covered += 1
        elif m.get("task") == "decision":
            decision_only += 1
        else:
            unmapped_by_provider[provider].append(mid)

    total_unmapped = sum(len(v) for v in unmapped_by_provider.values())
    report = {
        "upstream_repo": str(repo),
        "upstream_version": upstream_ver,
        "local_profiles": len(local_names),
        "local_aliases": len(local_aliases),
        "upstream_models": len(upstream_models),
        "covered_exact_ids": covered,
        "skipped_decision_models": decision_only,
        "unmapped_text_models": total_unmapped,
        "missing_representatives": missing_reps,
        "unmapped_by_provider": {
            k: v[: args.limit]
            for k, v in sorted(unmapped_by_provider.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        },
        "upstream_media_counts": {
            "vision": dict(vision_providers.most_common()),
            "audio": dict(audio_providers.most_common()),
            "video": dict(video_providers.most_common()),
        },
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Upstream tocolo: v{upstream_ver} ({repo})")
        print(
            f"Profiles: {len(local_names)} local, {len(rep_status)}/{len(profiles)} representatives verified upstream"
        )
        print(
            f"Catalog:  {len(local_aliases)} local aliases covering {covered}/{len(upstream_models)} upstream IDs "
            f"({decision_only} decision-only skipped, {total_unmapped} non-decision unmapped)"
        )
        if missing_reps:
            print("\nMISSING base representatives:")
            for item in missing_reps:
                print(f"  - {item['family']}: {item['representative']}")
        if unmapped_by_provider:
            print("\nTop unmapped non-decision upstream models by provider:")
            for provider, ids in sorted(
                unmapped_by_provider.items(), key=lambda kv: (-len(kv[1]), kv[0])
            )[:10]:
                shown = ids[: min(4, args.limit)]
                sample = ", ".join(shown)
                remaining = len(ids) - len(shown)
                more = f" (+{remaining} more)" if remaining else ""
                print(f"  - {provider:<14} ({len(ids):>3}): {sample}{more}")
        print(
            "\nUpstream multimodal entries: "
            f"vision={sum(vision_providers.values())}, "
            f"audio={sum(audio_providers.values())}, "
            f"video={sum(video_providers.values())}"
        )

    if args.strict and missing_reps:
        sys.exit(1)


if __name__ == "__main__":
    main()

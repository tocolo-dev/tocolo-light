"""Verify all local relative Markdown links across top-level READMEs and user docs."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")


def main() -> int:
    extras = [
        ROOT / name
        for name in (
            "AGENTS.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
            "CHANGELOG.md",
            "llms.txt",
            "lab/README.md",
        )
        if (ROOT / name).is_file()
    ]
    files = sorted(
        set(
            list(ROOT.glob("README*.md"))
            + list((ROOT / "docs").glob("*.md"))
            + [ROOT / "docs/research/README.md"]
            + list((ROOT / "bindings").rglob("README.md"))
            + extras
        )
    )
    broken: list[tuple[str, str]] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            href = match.group(1).strip()
            if not href or href.startswith(("http://", "https://", "mailto:")):
                continue
            target = (path.parent / href).resolve()
            if not target.exists():
                broken.append((path.relative_to(ROOT).as_posix(), href))
    if broken:
        for src, href in broken:
            print(f"BROKEN LINK: {src} -> {href}", file=sys.stderr)
        return 1
    print(f"Markdown links OK ({len(files)} files checked, 0 broken)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

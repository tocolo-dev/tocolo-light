"""Check documentation links against the checkout and each package's own files."""

import argparse
import posixpath
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")
PACKAGE = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]
SOURCE = PACKAGE["repository"] + "/blob/"
RELEASE = SOURCE + "v" + PACKAGE["version"] + "/"


def broken_links(name, text, available):
    for match in LINK_RE.finditer(text):
        href = match.group(1).strip()
        if href.startswith(SOURCE):
            # Supporting scripts and research stay in the source checkout.
            # This verifies the intended path locally, without requiring a tag.
            path = (ROOT / href.removeprefix(RELEASE)).resolve()
            if not href.startswith(RELEASE) or not path.is_relative_to(ROOT) or not path.is_file():
                yield href
        elif href and not href.startswith(("http://", "https://", "mailto:")):
            path = posixpath.normpath(posixpath.join(posixpath.dirname(name), href))
            if not available(path):
                yield href


def check_packaged_links(names, read):
    members = set(names)
    for name in sorted(members):
        if name.endswith(".md"):
            for link in broken_links(name, read(name).decode("utf-8"), members.__contains__):
                raise ValueError(f"Broken package link in {name}: {link}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-tag", action="store_true",
                        help="Update release source links after changing Cargo.toml's version")
    args = parser.parse_args()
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
        if args.update_tag:
            updated = re.sub(re.escape(SOURCE) + r"v\d+\.\d+\.\d+/", RELEASE, text)
            if updated != text:
                path.write_text(updated, encoding="utf-8")
                text = updated
        name = path.relative_to(ROOT).as_posix()
        for href in broken_links(name, text, lambda entry: (ROOT / entry).exists()):
            broken.append((name, href))
    if broken:
        for src, href in broken:
            print(f"BROKEN LINK: {src} -> {href}", file=sys.stderr)
        return 1
    print(f"Markdown links OK ({len(files)} files checked, 0 broken)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

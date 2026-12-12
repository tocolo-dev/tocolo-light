"""Check local links in the Rust source archive without extracting untrusted paths."""

import argparse
import posixpath
import re
import tarfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

PAGES = ("README.md", "docs/models.md", "docs/coverage.md")
LINK = re.compile(r"""\[[^\]\n]*\]\(([^)\s]+)|(?:src|href)=["']([^"']+)["']""")
SOURCE_SET = re.compile(r"""srcset=["']([^"']+)["']""")
# These documents use GitHub-style ATX headings and fenced examples.
HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)\s*$", re.MULTILINE)
FENCE = re.compile(r"^([~`]{3,}).*?^\1[ \t]*$", re.MULTILINE | re.DOTALL)


def targets(text):
    for link in LINK.finditer(text):
        yield link[1] or link[2]
    for group in SOURCE_SET.findall(text):
        for image in group.split(","):
            if image.strip():
                yield image.split()[0]


def headings(text):
    anchors = set()
    for title in HEADING.findall(text):
        stem = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        anchor = stem
        suffix = 0
        while anchor in anchors:
            suffix += 1
            anchor = f"{stem}-{suffix}"
        anchors.add(anchor)
    return anchors


def check(path):
    files = set()
    pages = {}
    with tarfile.open(path, "r:gz") as archive:
        root = None
        for entry in archive:
            prefix, _, name = entry.name.partition("/")
            if root is None:
                root = prefix
            if entry.isdir():
                continue
            if (
                not entry.isfile()
                or prefix != root
                or not name
                or name.startswith("/")
                or ".." in name.split("/")
                or name in files
            ):
                raise ValueError(f"unexpected archive entry {entry.name!r}")
            files.add(name)
            if name.endswith(".md") or name == "llms.txt":
                text = archive.extractfile(entry).read().decode("utf-8")
                pages[name] = FENCE.sub("", text)

    missing = set(PAGES) - pages.keys()
    if missing:
        raise ValueError(f"missing required documentation: {sorted(missing)}")
    anchors = {name: headings(text) for name, text in pages.items()}
    errors = []
    checked = 0
    for page, text in pages.items():
        strict = page in PAGES or page.startswith("docs/i18n/")
        for target in targets(text):
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            dest = page
            if url.path:
                dest = posixpath.normpath(
                    posixpath.join(posixpath.dirname(page), unquote(url.path))
                )
            # Guides link to checkout-only tools, tests, and binding sources.
            # All local links in the READMEs and catalog must work offline.
            if (
                not strict
                and dest not in files
                and dest.startswith(
                    (".github/", "bindings/", "scripts/", "tests/", "verification/")
                )
            ):
                continue
            checked += 1
            if dest not in files and not any(
                name.startswith(dest + "/") for name in files
            ):
                errors.append(f"{page} -> {target} (missing file)")
            elif (
                url.fragment
                and dest in pages
                and unquote(url.fragment) not in anchors[dest]
            ):
                errors.append(f"{page} -> {target} (missing heading)")
    if errors:
        raise ValueError("Broken crate links:\n" + "\n".join(errors))
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    try:
        print(f"Verified {check(parser.parse_args().archive)} local Rust package links")
    except ValueError as error:
        parser.error(str(error))

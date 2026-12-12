"""Stage only browser assets. All large files have independent content hashes."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from common import ROOT


def stage(site, dest, pkg=None):
    pkg = pkg or site / "pkg"
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("choose an empty site output directory")
    # Use the actual slim build's dependency notices. The repository's NOTICE
    # alone references license files that are absent from the published site.
    notices = (pkg / "THIRD_PARTY.txt").read_text(encoding="utf-8")
    if not notices.startswith((ROOT / "NOTICE").read_text(encoding="utf-8")) or any(
        (ROOT / "docs/licenses" / name).read_text(encoding="utf-8") not in notices
        for name in ("openai-tiktoken.txt", "tiktoken-rs.txt")
    ):
        raise ValueError("incomplete site notices. Rebuild with package_wasm.py --site")
    dest.mkdir(parents=True, exist_ok=True)

    def asset(name, data):
        digest = hashlib.sha256(data).hexdigest()[:24]
        output = f"{digest}-{name}"
        (dest / output).write_bytes(data)
        return f"./{output}"

    def replace(text, old, new):
        if text.count(old) != 1:
            raise ValueError(f"expected a unique site placeholder {old!r}")
        return text.replace(old, new)

    html = (site / "index.html").read_text()
    html = replace(html, 'href="./pkg/THIRD_PARTY.txt"', 'href="./NOTICE.txt"')
    for name in ("theme.js", "styles.css"):
        html = replace(html, "./" + name, asset(name, (site / name).read_bytes()))

    wasm = (pkg / "tocolo_bg.wasm").read_bytes()
    assets = {
        "glue": asset("tocolo.js", (pkg / "tocolo.js").read_bytes()),
        "wasm": asset("engine.wasm", wasm),
        # Static hosting may omit transport compression on WebAssembly.
        "gzip": asset("engine.bin", gzip.compress(wasm, compresslevel=9, mtime=0)),
        "tables": {},
    }
    for name in ("cl100k_base", "o200k_base"):
        filename = name + ".bin.zst"
        data = (ROOT / "src/backends/bpe_data" / filename).read_bytes()
        assets["tables"][name] = asset(filename, data)
    app = (site / "app.js").read_text()
    app = replace(
        app, "./data.json", asset("data.json", (site / "data.json").read_bytes())
    )
    app = replace(
        app, "const SITE_ASSETS = null;", f"const SITE_ASSETS = {json.dumps(assets)};"
    )
    html = replace(html, "./app.js", asset("app.js", app.encode()))
    (dest / "index.html").write_text(html)
    (dest / "NOTICE.txt").write_text(notices, encoding="utf-8", newline="\n")
    (dest / "LICENSE.txt").write_bytes((ROOT / "LICENSE").read_bytes())
    return assets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(ROOT / "site", args.output), indent=2))

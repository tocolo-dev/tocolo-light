"""Exercise the browser distributions in a clean Chromium profile with page networking disabled."""

import base64
import html
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from stage_site import stage
from release_identity import archive_for, version
from common import ROOT, expect, outcome, require, sha


def run():
    chrome = os.environ.get("LEXCOUNT_CHROME") or next(
        (
            p
            for p in (
                shutil.which("chromium"),
                shutil.which("google-chrome"),
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            )
            if p and Path(p).is_file()
        ),
        None,
    )
    require(chrome, "set LEXCOUNT_CHROME to a Chromium browser executable")
    results = {
        "browser": subprocess.check_output([chrome, "--version"], text=True).strip()
    }

    def render(directory, page, *flags):
        proc = subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-first-run",
                "--disable-background-networking",
                "--allow-file-access-from-files",
                "--user-data-dir=" + str(directory / "profile"),
                "--dump-dom",
                *flags,
                page.as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=75,
            check=True,
        )
        match = re.search(r'<output id="result">([^<]+)</output>', proc.stdout)
        return html.unescape(match[1]) if match else None

    release = version()

    def smoke(package_name, slim):
        archive = archive_for(package_name, release)
        with tempfile.TemporaryDirectory(prefix="lexcount-web-") as tmp:
            directory = Path(tmp)
            with tarfile.open(archive) as package:
                for name in ("lexcount.js", "lexcount_bg.wasm"):
                    data = package.extractfile("package/" + name).read()
                    (directory / name).write_bytes(data)
            wasm = base64.b64encode(
                (directory / "lexcount_bg.wasm").read_bytes()
            ).decode()
            page = directory / "index.html"
            page.write_text(
                """<!DOCTYPE html><meta charset=utf-8>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; connect-src 'none'">
<output id="result">pending</output>
<script id="wasm" type="application/octet-stream">"""
                + wasm
                + """</script>
<script type="module">
import { initSync, Counter } from './lexcount.js';
const result = document.querySelector('#result');
try {
  const encoded = document.querySelector('#wasm');
  const bytes = Uint8Array.from(atob(encoded.textContent), c => c.charCodeAt(0));
  encoded.remove();
  initSync({module: bytes});
  const claude = new Counter('claude-opus-5-5', false);
  const estimate = JSON.parse(claude.textJson('hello world'));
  claude.free();
  if (!(estimate.tokens > 0 && estimate.quality === 'estimate')) throw Error('Claude text');
  let bundled = 'available';
  try {
    const c = new Counter('gpt-4o', true);
    const count = JSON.parse(c.textJson('hello world'));
    c.free();
    if (count.tokens !== 2 || count.quality !== 'exact') throw Error('GPT text');
  } catch (e) {
    if (!String(e).toLowerCase().includes('bundled')) throw e;
    bundled = 'unavailable';
  }
  result.textContent = bundled;
} catch (e) { result.textContent = String(e); }
</script>"""
            )
            expect(render(directory, page), "unavailable" if slim else "available")
            if slim:
                # Exercise the same split assets and browser loader as GitHub Pages.
                deploy = directory / "published"
                stage(ROOT / "site", deploy, pkg=directory)
                page = deploy / "index.html"
            else:
                deploy = directory
                pkg = directory / "pkg"
                pkg.mkdir()
                for name in ("lexcount.js", "lexcount_bg.wasm"):
                    (directory / name).rename(pkg / name)
                for name in (
                    "app.js",
                    "theme.js",
                    "styles.css",
                    "data.json",
                    "index.html",
                ):
                    shutil.copy(ROOT / "site" / name, directory)
            shutil.copy(ROOT / "tests/playground.mjs", deploy)
            template = page.read_text()
            page.write_text(
                template.replace(
                    "</body>",
                    '<script type="module" src="./playground.mjs"></script></body>',
                )
            )
            expect(
                render(
                    directory,
                    page,
                    "--virtual-time-budget=10000",
                    "--window-size=375,812",
                ),
                "passed",
            )
        return {
            "archive_sha256": sha(archive),
            "claude_estimate": True,
            "bundled_exact_text": not slim,
            "playground": "passed",
        }

    for name, package in (("full", "lexcount-wasm"), ("slim", "lexcount-wasm-slim")):
        results[name] = outcome(lambda: smoke(package, name == "slim"))
    return results

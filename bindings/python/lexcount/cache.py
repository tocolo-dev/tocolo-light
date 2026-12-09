"""Opt-in offline tokenizer cache provisioning for Python users (stdlib only).

`lexcount.Counter` never touches the network at count time. Use `lexcount.cache`
(or `python -m lexcount.cache ...`) during build/setup to download, verify, prune,
or import air-gapped tokenizer bundles with strict SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from lexcount import artifacts, model_info

_BUNDLE_MAGIC = b"LXCB0001"
_HF_PREFIX = "https://huggingface.co/"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization headers when following cross-host redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlparse(req.full_url).netloc.lower()
            new_host = urllib.parse.urlparse(new_req.full_url).netloc.lower()
            if old_host != new_host:
                new_req.remove_header("Authorization")
                new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _artifact_download_url(repo: str, pin: dict[str, Any]) -> str | None:
    url = pin.get("url")
    if url:
        return url
    revision = pin.get("revision")
    if revision:
        return f"{_HF_PREFIX}{repo}/resolve/{revision}/tokenizer.json"
    return None


def _resolve_pin(model: str, *, library=None) -> tuple[str, str, dict[str, Any]]:
    info = model_info(model, library=library)
    repo = info.get("artifact")
    if not repo:
        raise ValueError(f"{info['id']} does not require an external tokenizer artifact")
    all_pins = artifacts(library=library)
    pin = all_pins.get(repo)
    if pin is None:
        raise ValueError(f"missing artifact metadata for {repo}")
    return info["id"], repo, pin


def _verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    data = path.read_bytes()
    return len(data) == expected_bytes and hashlib.sha256(data).hexdigest() == expected_sha256


def status(model: str, cache_dir: str | os.PathLike[str], *, library=None) -> dict[str, Any]:
    """Inspect whether the pinned tokenizer artifact for `model` is verified in `cache_dir`."""
    model_id, repo, pin = _resolve_pin(model, library=library)
    dest = Path(cache_dir) / pin["sha256"]
    return {
        "model": model_id,
        "artifact": repo,
        "path": str(dest),
        "verified": _verify_file(dest, pin["bytes"], pin["sha256"]),
        "bytes": pin["bytes"],
        "sha256": pin["sha256"],
        "license": pin["license"],
    }


def install(
    model: str,
    cache_dir: str | os.PathLike[str],
    *,
    file: str | os.PathLike[str] | None = None,
    token: str | None = None,
    library=None,
) -> Path:
    """Install and SHA-256-verify the pinned tokenizer for `model` into `cache_dir`.

    Reads from `file` when supplied, otherwise downloads from the pinned URL in
    `data/artifacts.json` (sending `HF_TOKEN` or `token` as a Bearer header when set).
    Existing verified files are never overwritten by corrupt downloads.
    """
    _, repo, pin = _resolve_pin(model, library=library)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    dest = cache_path / pin["sha256"]
    if _verify_file(dest, pin["bytes"], pin["sha256"]):
        return dest

    if file is not None:
        raw = Path(file).read_bytes()
    else:
        url = _artifact_download_url(repo, pin)
        if not url:
            raise ValueError(
                f"{repo} has no public download URL; supply file= to install from a local artifact"
            )
        headers = {"User-Agent": "lexcount-python-cache"}
        auth = token or os.environ.get("HF_TOKEN")
        if auth and url.startswith(_HF_PREFIX):
            headers["Authorization"] = f"Bearer {auth}"
        req = urllib.request.Request(url, headers=headers)
        opener = urllib.request.build_opener(_SafeRedirectHandler())
        with opener.open(req, timeout=60) as resp:
            raw = resp.read()

    actual_sha = hashlib.sha256(raw).hexdigest()
    if len(raw) != pin["bytes"] or actual_sha != pin["sha256"]:
        raise ValueError(
            f"checksum mismatch for {repo}: expected {pin['bytes']} bytes ({pin['sha256']}), "
            f"got {len(raw)} bytes ({actual_sha})"
        )

    fd, tmp_name = tempfile.mkstemp(dir=cache_path, prefix=".lexcount-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
        os.replace(tmp_name, dest)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dest


def verify(cache_dir: str | os.PathLike[str], *, library=None) -> dict[str, Any]:
    """Verify every file in `cache_dir` against the pinned artifact registry."""
    cache_path = Path(cache_dir)
    by_sha = {pin["sha256"]: (repo, pin) for repo, pin in artifacts(library=library).items()}
    verified, corrupt, orphaned = [], [], []
    if cache_path.is_dir():
        for entry in sorted(cache_path.iterdir()):
            if not entry.is_file():
                continue
            match = by_sha.get(entry.name)
            if match is None:
                orphaned.append(str(entry))
            else:
                repo, pin = match
                if _verify_file(entry, pin["bytes"], pin["sha256"]):
                    verified.append({"artifact": repo, "sha256": entry.name})
                else:
                    corrupt.append({"artifact": repo, "path": str(entry)})
    return {
        "verified_count": len(verified),
        "corrupt_count": len(corrupt),
        "orphaned_count": len(orphaned),
        "verified": verified,
        "corrupt": corrupt,
        "orphaned": orphaned,
    }


def prune(cache_dir: str | os.PathLike[str], *, library=None) -> dict[str, Any]:
    """Remove corrupt and orphaned files from `cache_dir`."""
    report = verify(cache_dir, library=library)
    removed = []
    for item in report["corrupt"]:
        Path(item["path"]).unlink(missing_ok=True)
        removed.append(item["path"])
    for path in report["orphaned"]:
        Path(path).unlink(missing_ok=True)
        removed.append(path)
    return {"removed_count": len(removed), "removed": removed}


def import_bundle(
    bundle_path: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str],
    *,
    library=None,
) -> dict[str, Any]:
    """Import an air-gapped `LXCB0001` bundle created by `lexcount cache bundle`."""
    raw = Path(bundle_path).read_bytes()
    if len(raw) < 12 or raw[:8] != _BUNDLE_MAGIC:
        raise ValueError("invalid Lexcount bundle header")
    count = struct.unpack_from("<I", raw, 8)[0]
    by_sha = {pin["sha256"]: (repo, pin) for repo, pin in artifacts(library=library).items()}
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    pos = 12
    staged: list[tuple[str, str, bytes]] = []
    seen: set[str] = set()
    if count > len(by_sha):
        raise ValueError(f"bundle entry count {count} exceeds known artifact registry size")
    for _ in range(count):
        if pos + 72 > len(raw):
            raise ValueError("truncated Lexcount bundle")
        sha = raw[pos : pos + 64].decode("ascii")
        length = struct.unpack_from("<Q", raw, pos + 64)[0]
        pos += 72
        if pos + length > len(raw):
            raise ValueError("truncated Lexcount bundle payload")
        payload = raw[pos : pos + length]
        pos += length
        if sha in seen:
            raise ValueError(f"bundle contains duplicate artifact digest {sha}")
        seen.add(sha)
        match = by_sha.get(sha)
        if match is None:
            raise ValueError(f"bundle contains unknown artifact digest {sha}")
        repo, pin = match
        if len(payload) != pin["bytes"] or hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError(f"checksum mismatch in bundle for {repo}")
        staged.append((repo, sha, payload))
    if pos != len(raw):
        raise ValueError("unexpected trailing bytes in Lexcount bundle")
    imported = []
    for repo, sha, payload in staged:
        dest = cache_path / sha
        fd, tmp_name = tempfile.mkstemp(dir=cache_path, prefix=".lexcount-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            os.replace(tmp_name, dest)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        imported.append({"artifact": repo, "sha256": sha})
    return {"imported_count": len(imported), "imported": imported}


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lexcount.cache")
    ap.add_argument("--cache", required=True, help="Tokenizer cache directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_st = sub.add_parser("status")
    p_st.add_argument("model")
    p_in = sub.add_parser("install")
    p_in.add_argument("model")
    p_in.add_argument("--file", default=None)
    sub.add_parser("verify")
    sub.add_parser("prune")
    p_imp = sub.add_parser("import-bundle")
    p_imp.add_argument("bundle")

    args = ap.parse_args(argv)
    if args.cmd == "status":
        out = status(args.model, args.cache)
    elif args.cmd == "install":
        dest = install(args.model, args.cache, file=args.file)
        out = {"path": str(dest), "installed": True}
    elif args.cmd == "verify":
        out = verify(args.cache)
    elif args.cmd == "prune":
        out = prune(args.cache)
    else:
        out = import_bundle(args.bundle, args.cache)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

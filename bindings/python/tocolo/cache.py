"""Opt-in offline tokenizer cache provisioning for Python users (stdlib only).

`tocolo.Counter` never touches the network at count time. Use `tocolo.cache`
(or `python -m tocolo.cache ...`) during build/setup to download, verify, prune,
or import air-gapped tokenizer bundles with strict SHA-256 verification.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import stat
import struct
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import IO, Any, Protocol, TypeAlias, TypedDict

from tocolo import artifacts, model_info

PathArg: TypeAlias = str | os.PathLike[str]


class _BinaryReader(Protocol):
    def read(self, size: int = ..., /) -> bytes: ...


class ArtifactStatus(TypedDict):
    model: str
    artifact: str
    path: str
    verified: bool
    bytes: int
    sha256: str
    license: str


class VerifiedArtifactEntry(TypedDict):
    artifact: str
    sha256: str


class CorruptArtifactEntry(TypedDict):
    artifact: str
    path: str


class VerifyReport(TypedDict):
    verified_count: int
    corrupt_count: int
    orphaned_count: int
    verified: list[VerifiedArtifactEntry]
    corrupt: list[CorruptArtifactEntry]
    orphaned: list[str]


class PruneReport(TypedDict):
    dry_run: bool
    would_remove: list[str]
    removed_count: int
    removed: list[str]


class ImportBundleReport(TypedDict):
    imported_count: int
    imported: list[VerifiedArtifactEntry]


__all__ = [
    "ArtifactStatus",
    "CorruptArtifactEntry",
    "ImportBundleReport",
    "PruneReport",
    "VerifiedArtifactEntry",
    "VerifyReport",
    "import_bundle",
    "install",
    "prune",
    "status",
    "verify",
]

_BUNDLE_MAGIC = b"LXCB0001"
_HF_PREFIX = "https://huggingface.co/"
_TEMP_PREFIX = ".tocolo-tmp-"
_CHUNK_SIZE = 65_536
_MAX_HF_TOKEN_BYTES = 8192
_TOTAL_DOWNLOAD_TIMEOUT_SECS = 120.0
_STALE_TEMP_SECS = 3600.0


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS-only redirects and strip Authorization headers on cross-host hops."""

    max_redirections = 5

    if not hasattr(urllib.request.HTTPRedirectHandler, "http_error_308"):
        http_error_308 = urllib.request.HTTPRedirectHandler.http_error_307

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_parsed = urllib.parse.urlparse(req.full_url)
            new_parsed = urllib.parse.urlparse(new_req.full_url)
            if new_parsed.scheme.lower() != "https":
                raise urllib.error.URLError(
                    f"refusing non-HTTPS redirect to {new_parsed.scheme or 'unknown'} scheme"
                )
            if old_parsed.netloc.lower() != new_parsed.netloc.lower():
                for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                    for key in [k for k in hdr_map if k.lower() == "authorization"]:
                        hdr_map.pop(key, None)
        return new_req


def _artifact_download_url(repo: str, pin: dict[str, Any]) -> str | None:
    url = pin.get("url")
    if isinstance(url, str) and url:
        return url
    revision = pin.get("revision")
    if isinstance(revision, str) and revision:
        return f"{_HF_PREFIX}{repo}/resolve/{revision}/tokenizer.json"
    return None


def _resolve_pin(
    model: str, *, library: PathArg | None = None
) -> tuple[str, str, dict[str, Any]]:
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
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        lstat = os.lstat(path)
        if not stat.S_ISREG(lstat.st_mode) or lstat.st_size != expected_bytes:
            return False
        fd = os.open(path, flags)
    except FileNotFoundError:
        return False
    fd_owned = True
    digest = hashlib.sha256()
    total = 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size != expected_bytes:
            return False
        handle = os.fdopen(fd, "rb")
        fd_owned = False
        with handle:
            while True:
                chunk = handle.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > expected_bytes:
                    return False
                digest.update(chunk)
    finally:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
    return total == expected_bytes and digest.hexdigest() == expected_sha256


def _check_destination(dest: Path) -> None:
    # A rename replaces a symlink itself, never its target.
    try:
        mode = dest.lstat().st_mode
    except FileNotFoundError:
        return
    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        raise ValueError(f"expected a file at cache destination {dest}")


def _cache_entries(root: Path) -> list[Path]:
    # Only an absent cache is empty. Report bad paths and I/O errors.
    try:
        return sorted(root.iterdir())
    except FileNotFoundError:
        return []


def _atomic_replace(tmp_name: str, dest: Path, expected_bytes: int, expected_sha256: str) -> None:
    try:
        os.replace(tmp_name, dest)
    except PermissionError:
        # On Windows, concurrent installers racing on the same verified content-addressed
        # artifact can hit PermissionError if another process holds dest open for reading.
        if _verify_file(dest, expected_bytes, expected_sha256):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            return
        raise


def status(
    model: str, cache_dir: PathArg, *, library: PathArg | None = None
) -> ArtifactStatus:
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


def _stream_into_temp(
    reader: _BinaryReader,
    cache_path: Path,
    expected_bytes: int,
    expected_sha256: str,
    repo: str,
    *,
    deadline: float | None = None,
) -> str:
    fd, tmp_name = tempfile.mkstemp(dir=cache_path, prefix=_TEMP_PREFIX)
    fd_owned = True
    try:
        digest = hashlib.sha256()
        total = 0
        out = os.fdopen(fd, "wb")
        fd_owned = False
        with out:
            while True:
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"download timed out for {repo}")
                to_read = min(_CHUNK_SIZE, expected_bytes - total + 1)
                chunk = reader.read(to_read)
                if not chunk:
                    break
                total += len(chunk)
                if total > expected_bytes:
                    raise ValueError(
                        f"download/file size exceeded pinned {expected_bytes} bytes for {repo}"
                    )
                digest.update(chunk)
                out.write(chunk)
        actual_sha = digest.hexdigest()
        if total != expected_bytes or actual_sha != expected_sha256:
            raise ValueError(
                f"checksum mismatch for {repo}: expected {expected_bytes} bytes ({expected_sha256}), "
                f"got {total} bytes ({actual_sha})"
            )
        return tmp_name
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def install(
    model: str,
    cache_dir: PathArg,
    *,
    file: PathArg | None = None,
    token: str | None = None,
    library: PathArg | None = None,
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
    _check_destination(dest)

    if file is not None:
        src = Path(file)
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        src_fd = os.open(src, flags)
        src_fd_owned = True
        try:
            st = os.fstat(src_fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"artifact source is not a regular file: {src}")
            if st.st_size != pin["bytes"]:
                raise ValueError(
                    f"length mismatch for {repo}: expected {pin['bytes']} bytes, got {st.st_size}"
                )
            reader = os.fdopen(src_fd, "rb")
            src_fd_owned = False
            with reader:
                tmp_name = _stream_into_temp(reader, cache_path, pin["bytes"], pin["sha256"], repo)
        finally:
            if src_fd_owned:
                try:
                    os.close(src_fd)
                except OSError:
                    pass
    else:
        url = _artifact_download_url(repo, pin)
        if not url:
            raise ValueError(
                f"{repo} has no public download URL; supply file= to install from a local artifact"
            )
        if not url.startswith("https://"):
            raise ValueError(f"refusing non-HTTPS artifact URL for {repo}")
        headers = {"User-Agent": "tocolo-python-cache"}
        auth = token if token is not None else os.environ.get("HF_TOKEN")
        if auth and url.startswith(_HF_PREFIX):
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in auth):
                raise ValueError("HF_TOKEN must not contain control characters")
            if len(auth.encode("utf-8")) > _MAX_HF_TOKEN_BYTES:
                raise ValueError(f"HF_TOKEN exceeds {_MAX_HF_TOKEN_BYTES} bytes")
            headers["Authorization"] = f"Bearer {auth}"
        req = urllib.request.Request(url, headers=headers)
        opener = urllib.request.build_opener(_SafeRedirectHandler())
        deadline = time.monotonic() + _TOTAL_DOWNLOAD_TIMEOUT_SECS
        with opener.open(req, timeout=60) as resp:
            tmp_name = _stream_into_temp(
                resp,
                cache_path,
                pin["bytes"],
                pin["sha256"],
                repo,
                deadline=deadline,
            )

    try:
        _atomic_replace(tmp_name, dest, pin["bytes"], pin["sha256"])
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dest


def _pins_by_digest(library: PathArg | None) -> dict[str, tuple[str, dict[str, Any]]]:
    """Use the CLI's first catalog name in lexical order for each shared file."""
    by_sha: dict[str, tuple[str, dict[str, Any]]] = {}
    for repo, pin in artifacts(library=library).items():
        sha = pin["sha256"]
        if sha not in by_sha or repo < by_sha[sha][0]:
            by_sha[sha] = (repo, pin)
    return by_sha


def verify(cache_dir: PathArg, *, library: PathArg | None = None) -> VerifyReport:
    """Verify every file in `cache_dir` against the pinned artifact registry."""
    cache_path = Path(cache_dir)
    by_sha = _pins_by_digest(library)
    verified: list[VerifiedArtifactEntry] = []
    corrupt: list[CorruptArtifactEntry] = []
    orphaned: list[str] = []
    for entry in _cache_entries(cache_path):
        if entry.name.startswith(_TEMP_PREFIX):
            continue
        try:
            st = os.lstat(entry)
        except FileNotFoundError:
            continue
        match = by_sha.get(entry.name)
        if not stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode):
            if match is not None:
                corrupt.append({"artifact": match[0], "path": str(entry)})
            continue
        if match is None:
            orphaned.append(str(entry))
        else:
            repo, pin = match
            if not stat.S_ISLNK(st.st_mode) and _verify_file(entry, pin["bytes"], pin["sha256"]):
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


def prune(
    cache_dir: PathArg, *, library: PathArg | None = None, dry_run: bool = False
) -> PruneReport:
    """Prune obsolete or corrupt SHA-256 entries and stale staging files.

    Unrelated names and nonempty directories are preserved. In dry-run mode
    would_remove lists the candidates and removed is empty.
    """
    if type(dry_run) is not bool:
        raise TypeError("dry_run must be a boolean")
    cache_path = Path(cache_dir)
    by_sha = _pins_by_digest(library)
    removed: list[str] = []
    would_remove: list[str] = []
    now = time.time()
    for entry in _cache_entries(cache_path):
        staging = entry.name.startswith(_TEMP_PREFIX)
        if not staging and not re.fullmatch(r"[0-9a-f]{64}", entry.name):
            continue
        match = by_sha.get(entry.name)
        pin = match[1] if match else None
        try:
            st = entry.lstat()
            is_dir = stat.S_ISDIR(st.st_mode)
            if is_dir:
                if pin is None or any(entry.iterdir()):
                    continue
            elif not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
                continue
            elif staging:
                if now - st.st_mtime < _STALE_TEMP_SECS:
                    continue
            elif pin and stat.S_ISREG(st.st_mode) and _verify_file(entry, pin["bytes"], pin["sha256"]):
                continue
            if dry_run:
                would_remove.append(str(entry))
                continue
            if is_dir:
                entry.rmdir()
            else:
                entry.unlink()
            removed.append(str(entry))
        except (FileNotFoundError, IsADirectoryError):
            continue
        except PermissionError:
            if pin and _verify_file(entry, pin["bytes"], pin["sha256"]):
                continue
            raise
        except OSError as exc:
            if exc.errno != errno.ENOTEMPTY:
                raise
    return {
        "dry_run": dry_run,
        "would_remove": would_remove,
        "removed_count": len(removed),
        "removed": removed,
    }


def _read_exact(handle: _BinaryReader, n: int, msg: str) -> bytes:
    buf = handle.read(n)
    if len(buf) != n:
        raise ValueError(msg)
    return buf


def import_bundle(
    bundle_path: PathArg,
    cache_dir: PathArg,
    *,
    library: PathArg | None = None,
) -> ImportBundleReport:
    """Import an air-gapped `LXCB0001` bundle created by `tocolo cache bundle`."""
    by_sha = _pins_by_digest(library)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[str, str, int, str]] = []
    seen: set[str] = set()
    try:
        in_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        in_fd = os.open(bundle_path, in_flags)
        in_fd_owned = True
        try:
            if not stat.S_ISREG(os.fstat(in_fd).st_mode):
                raise ValueError(f"bundle path is not a regular file: {bundle_path}")
            reader = os.fdopen(in_fd, "rb")
            in_fd_owned = False
        finally:
            if in_fd_owned:
                try:
                    os.close(in_fd)
                except OSError:
                    pass
        with reader:
            header = reader.read(12)
            if len(header) < 12 or header[:8] != _BUNDLE_MAGIC:
                raise ValueError("invalid Tocolo bundle header")
            count = struct.unpack_from("<I", header, 8)[0]
            if count > len(by_sha):
                raise ValueError(
                    f"bundle entry count {count} exceeds known artifact registry size"
                )
            for _ in range(count):
                meta = _read_exact(reader, 72, "truncated Tocolo bundle")
                try:
                    sha = meta[:64].decode("ascii")
                except UnicodeDecodeError as exc:
                    raise ValueError("non-ASCII digest in Tocolo bundle") from exc
                length = struct.unpack_from("<Q", meta, 64)[0]
                if sha in seen:
                    raise ValueError(f"bundle contains duplicate artifact digest {sha}")
                seen.add(sha)
                match = by_sha.get(sha)
                if match is None:
                    raise ValueError(f"bundle contains unknown artifact digest {sha}")
                repo, pin = match
                if length != pin["bytes"]:
                    raise ValueError(f"length mismatch in bundle for {repo}")
                fd, tmp_name = tempfile.mkstemp(dir=cache_path, prefix=_TEMP_PREFIX)
                fd_owned = True
                staged.append((repo, sha, length, tmp_name))
                digest = hashlib.sha256()
                remaining = length
                try:
                    out = os.fdopen(fd, "wb")
                    fd_owned = False
                    with out:
                        while remaining > 0:
                            chunk = reader.read(min(_CHUNK_SIZE, remaining))
                            if not chunk:
                                raise ValueError("truncated Tocolo bundle payload")
                            digest.update(chunk)
                            out.write(chunk)
                            remaining -= len(chunk)
                finally:
                    if fd_owned:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                if digest.hexdigest() != sha:
                    raise ValueError(f"checksum mismatch in bundle for {repo}")
            if reader.read(1):
                raise ValueError("unexpected trailing bytes in Tocolo bundle")

        # As in the CLI, check every slot before promoting even one file.
        # Each rename is atomic. Other writers can still change later slots.
        for _, sha, _, _ in staged:
            _check_destination(cache_path / sha)
        imported: list[VerifiedArtifactEntry] = []
        for repo, sha, length, tmp_name in staged:
            dest = cache_path / sha
            _atomic_replace(tmp_name, dest, length, sha)
            imported.append({"artifact": repo, "sha256": sha})
        return {"imported_count": len(imported), "imported": imported}
    except BaseException:
        for _, _, _, tmp_name in staged:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--cache",
        default=argparse.SUPPRESS,
        help="Tokenizer cache directory (or set TOCOLO_CACHE)",
    )
    ap = argparse.ArgumentParser(prog="python -m tocolo.cache")
    ap.add_argument(
        "--cache",
        default=os.environ.get("TOCOLO_CACHE") or os.environ.get("LEXCOUNT_CACHE") or None,
        help="Tokenizer cache directory (or set TOCOLO_CACHE)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_st = sub.add_parser("status", parents=[common])
    p_st.add_argument("model")
    p_in = sub.add_parser("install", parents=[common])
    p_in.add_argument("model")
    p_in.add_argument("--file", default=None)
    sub.add_parser("verify", parents=[common])
    p_prune = sub.add_parser("prune", parents=[common])
    p_prune.add_argument("--dry-run", action="store_true", help="List candidates without removing them")
    p_imp = sub.add_parser("import-bundle", parents=[common])
    p_imp.add_argument("bundle")

    args = ap.parse_args(argv)
    if not args.cache:
        ap.error("--cache is required (or set TOCOLO_CACHE)")
    out: object  # Each subcommand has its own JSON report shape.
    if args.cmd == "status":
        out = status(args.model, args.cache)
    elif args.cmd == "install":
        dest = install(args.model, args.cache, file=args.file)
        out = {"path": str(dest), "installed": True}
    elif args.cmd == "verify":
        out = verify(args.cache)
    elif args.cmd == "prune":
        out = prune(args.cache, dry_run=args.dry_run)
    else:
        out = import_bundle(args.bundle, args.cache)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

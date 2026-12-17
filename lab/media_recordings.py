"""Extract public, attributed Gemini component counts without sending any prompts."""

import argparse
import base64
import hashlib
import itertools
import json
import subprocess
import urllib.parse
import urllib.request

from energy import digest, put
from profiles import ROOT

REVISION = "14fe0e18a7ab181c586af65ede1f5e3d29626447"
BASE = f"https://raw.githubusercontent.com/pydantic/pydantic-ai/{REVISION}/tests/models/cassettes/test_multimodal_tool_returns"
CHECKSUM = "e6c0d289314a819a2425eca090c5a1445472b907a46b3668d2e0454407be2a28"
FOLDER = ROOT / "target/experiments/panels/cassettes"
RECORDINGS = FOLDER.parent / "recorded-media.json"


def sources():
    yield "google_gemini3", "test_model_sees_multiple_images[google_gemini3].yaml"
    for options in itertools.product(
        ("direct", "tool_return_content"),
        ("binary", "url_force_download"),
        ("image", "audio", "video"),
    ):
        k = "-".join(options)
        yield k, f"test_multimodal_tool_return_matrix[{k}-google_gemini3].yaml"


def inline(obj):
    if isinstance(obj, list):
        for item in obj:
            yield from inline(item)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if key in ("inlineData", "inline_data"):
                yield value
            else:
                yield from inline(value)


def inspect(mime, media):
    # Only pinned media are passed to local readers. Seeking matters for
    # MP3 encoder padding and MP4 metadata following the media payload.
    suffix = {
        "video/mp4": ".mp4",
        "audio/mpeg": ".mp3",
        "image/png": ".png",
        "image/jpeg": ".jpg",
    }[mime]
    path = FOLDER / (hashlib.sha256(media).hexdigest() + suffix)
    put(path, media)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            "stream=codec_type,width,height,duration,sample_rate",
            "-of",
            "json",
            path,
        ],
        stdout=subprocess.PIPE,
        check=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    if mime == "audio/mpeg":
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-f",
                "mp3",
                "-i",
                path,
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
        return ["audio", len(raw) // 2, int(streams[0]["sample_rate"])]
    v = next(t for t in streams if t["codec_type"] == "video")
    size = [v["width"], v["height"], "auto"]
    if mime == "video/mp4":
        audio = any(t["codec_type"] == "audio" for t in streams)
        return ["video", *size, round(1000 * float(v["duration"])), audio]
    assert mime in ("image/png", "image/jpeg")
    return ["image", *size]


def load(download):
    import yaml

    files = {}
    for key, name in sources():
        file = FOLDER / f"{key}.yaml"
        if download and not file.exists():
            with urllib.request.urlopen(
                f"{BASE}/{urllib.parse.quote(name)}", timeout=60
            ) as stream:
                put(file, stream.read(3_000_000))
        files[key] = digest(file)
    if (
        hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        != CHECKSUM
    ):
        raise ValueError("Unexpected revision or damaged Pydantic AI recordings")
    unique = {}
    records = []
    for k in files:
        raw = (FOLDER / f"{k}.yaml").read_bytes()
        data = yaml.load(raw, Loader=yaml.CSafeLoader)
        for event in data["interactions"]:
            response = event["response"].get("parsed_body", {})
            if not isinstance(response, dict):
                continue
            details = response.get("usageMetadata", {}).get("promptTokensDetails", [])
            counts = {
                x["modality"].lower(): x["tokenCount"]
                for x in details
                if x["modality"] != "TEXT"
            }
            if not counts:
                continue
            assert (
                response["modelVersion"] == "gemini-3-flash-preview"
                and len(counts) == 1
            )
            modality, truth = next(iter(counts.items()))
            parts = []
            for blob in inline(event["request"]["parsed_body"]):
                media = base64.urlsafe_b64decode(blob["data"] + "===")
                mime = blob.get("mimeType", blob.get("mime_type"))
                sha = hashlib.sha256(media).hexdigest()
                if sha not in unique:
                    unique[sha] = inspect(mime, media)
                assert unique[sha][0] == modality
                parts.append(unique[sha])
            assert parts
            records.append(
                [f"gemini_recorded_{modality}", response["modelVersion"], parts, truth]
            )
    print(len(records), "records from", len(unique), "unique assets")
    put(RECORDINGS, json.dumps(records).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing, revision-pinned public test cassettes",
    )
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    load(parser.parse_args().download)

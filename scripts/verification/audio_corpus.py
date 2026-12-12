"""Check real audio probes against independently decoded PCM. Downloads are opt-in."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

from common import ROOT, require, write
from lexcount import Counter

# https://github.com/librosa/librosa/blob/main/librosa/util/example_data/registry.txt
ORIGIN = "https://librosa.org/data/audio/"
SOURCES = {
    "198-209-0000.hq.ogg": "6a8d2c16e56dcb27b7f5fe5aa99bfd26b4722a6dabca1968eff951b456936514",
    "3436-172162-0000.hq.ogg": "8e034529f2f171c7e5e772df6eccc2d169183c39605b45b351c2bfabddf14162",
    "Kevin_MacLeod_-_Vibe_Ace.hq.ogg": "73d6443ef90a7c022f164e5aa90e56c2291585930b39b1656d0765abbc1f1779",
    "admiralbob77_-_Choice_-_Drum-bass.hq.ogg": "57b4d95473b92a8441c1d3ab20f836a3e0cbf501bf3afe1ce7a5d0d98d7d4576",
}
ENCODINGS = {
    "pcm.wav": ["-c:a", "pcm_s16le"],
    "lossless.flac": ["-c:a", "flac"],
    "opus.ogg": ["-c:a", "libopus"],
    "vbr.mp3": ["-c:a", "libmp3lame", "-q:a", "3", "-write_xing", "1"],
    "unindexed.mp3": ["-c:a", "libmp3lame", "-q:a", "3", "-write_xing", "0"],
}
HZ = 48000


def source_file(directory, name, sha, fetch):
    path = directory / name
    if fetch and not path.exists():
        data = subprocess.check_output(
            [
                "curl",
                "--disable",
                "-fsSL",
                "--proto",
                "=https",
                "--max-time",
                "60",
                "--max-filesize",
                "4000000",
                ORIGIN + name,
            ]
        )
        require(
            hashlib.sha256(data).hexdigest() == sha, f"unexpected download for {name}"
        )
        path.write_bytes(data)
    require(path.is_file(), f"missing {path}, populate the cache with --fetch")
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == sha,
        f"checksum mismatch for {name}",
    )
    return path


def check(counter, source, tmp):
    ffmpeg = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file,pipe",
    ]
    for name, codec in ENCODINGS.items():
        file = tmp / name
        subprocess.run(
            [
                *ffmpeg,
                "-y",
                "-i",
                source,
                "-map",
                "0:a:0",
                "-ar",
                str(HZ),
                "-ac",
                "1",
                *codec,
                file,
            ],
            check=True,
        )
        pcm = subprocess.check_output(
            [*ffmpeg, "-i", file, "-f", "s16le", "-ar", str(HZ), "-ac", "1", "pipe:1"]
        )
        frames = len(pcm) // 2
        require(frames > HZ, "missing decoded samples")
        expected = counter.audio(frames, HZ, "input")
        memory = counter.audio_bytes(file.read_bytes(), "input")
        disk = counter.audio_file(file, "input")
        yield dict(
            source=source.name,
            encoding=name,
            size=file.stat().st_size,
            decoded_frames=frames,
            decoded_tokens=expected["tokens"],
            memory_tokens=memory["tokens"],
            file_tokens=disk["tokens"],
            method=disk["method"],
            quality=disk["quality"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--cache", type=Path, default=ROOT / "target/verification/audio")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    model = "gpt-realtime-2.1"
    rows = []
    with Counter(model) as counter, tempfile.TemporaryDirectory() as tmp:
        for name, sha in SOURCES.items():
            source = source_file(args.cache, name, sha, args.fetch)
            rows.extend(check(counter, source, Path(tmp)))
    write(
        args.output,
        dict(
            model=model,
            sample_rate=HZ,
            sources=SOURCES,
            ffmpeg=subprocess.check_output(
                ["ffmpeg", "-version"], text=True
            ).splitlines()[0],
            rows=rows,
        ),
    )
    for row in rows:
        for key in ("file_tokens", "memory_tokens"):
            tolerance = 1 if row["encoding"].endswith(".mp3") else 0
            require(abs(row[key] - row["decoded_tokens"]) <= tolerance, str(row))
    print(f"{len(rows)} recordings checked against decoded PCM in memory and on disk")


if __name__ == "__main__":
    main()

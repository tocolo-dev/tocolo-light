"""Host-load guard for the local timing experiment. psutil is needed only here.

Run 'python quiet.py watch LOG' before timing. This read-only observer records
aggregate CPU load and counts of build/test processes. It never logs command
lines or process names and never changes a process, scheduling, or power policy.
The consumer rejects overlapping samples, missing coverage and stale data.
"""

import itertools
import json
import os
import sys
import time
from pathlib import Path

STEP = 0.25
GAP = 0.60
LEAD = 3.0
PRE = 0.15
LIMIT = 0.18  # background fraction after accounting for our own worker


def watch(path, seconds=3600):
    import psutil

    if not psutil.pids():
        raise RuntimeError("Process visibility is required")
    tools = {
        "rustc",
        "rustdoc",
        "cargo",
        "rust-lld",
        "cargo-nextest",
        "ld",
        "clang",
        "clang++",
        "cc1",
        "nextest",
        "xcodebuild",
        "swiftc",
        "swift-frontend",
        "clang-17",
        "rust-analyzer-proc-macro-srv-build",
        "zig",
        "ld64",
        "go-build",
        "go-test",
    }
    local = str(Path(__file__).resolve().parents[2] / "target/climb/").lower() + "/"
    deadline = time.monotonic() + seconds
    # Start a new file for each campaign. A consumer can request a clean stop.
    stop = path.with_suffix(".stop")
    psutil.cpu_percent(percpu=True)
    previous = {}
    before = time.monotonic()
    with path.open("x", buffering=1) as dest:
        while not stop.exists() and time.monotonic() < deadline:
            time.sleep(STEP)
            cpu = psutil.cpu_percent(percpu=True)
            now = time.monotonic()
            builders = tests = 0
            active = {}
            for proc in psutil.process_iter(["name", "exe"]):
                name = proc.info["name"] or ""
                exe = (proc.info["exe"] or "").lower()
                if name.lower() in tools:
                    builders += 1
                elif exe.startswith(local) and name in {
                    "climb",
                    "shootout",
                    "reuse",
                    "cascade",
                    "replay",
                    "sweep",
                }:
                    try:
                        c = proc.cpu_times()
                        active[proc.pid] = c.user + c.system
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                elif any(part in exe for part in ("tocolo", "lexcount")) and any(
                    part in exe for part in ("/target/", "/build/", "/.build/")
                ):
                    tests += 1
            # The full counter may legitimately use several cores on its own.
            # Charge only observed CPU deltas spanning two consecutive samples
            # to the local measurement worker. Missing observations, including
            # launch and exit, count against the background allowance.
            used = sum(
                max(0, current - previous.get(pid, current))
                for pid, current in active.items()
            )
            worker = min(1.0, used / ((now - before) * len(cpu)))
            before, previous = now, active
            print(
                json.dumps(
                    [
                        round(now, 5),
                        len(cpu),
                        round(sum(cpu) / len(cpu) / 100, 4),
                        builders,
                        tests,
                        round(worker, 4),
                    ]
                ),
                file=dest,
            )


def trace(path, *, live_only=False):
    """Join consecutive observer sessions on one boot without filling gaps."""
    files = [path]
    if not live_only:
        previous = os.environ.get("MONITOR_HISTORY", "").split(",")
        files[:0] = [path.with_name(name + ".jsonl") for name in previous if name]
    rows = []
    for source in files:
        start = len(rows)
        rows.extend(
            json.loads(line)
            for line in source.read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n")
        )
        if len(rows) == start or (start and rows[start - 1][0] >= rows[start][0]):
            raise ValueError(f"Missing or overlapping CPU trace in {source.name}")
    if not all(a[0] < b[0] for a, b in itertools.pairwise(rows)):
        raise ValueError("Non-monotonic CPU trace")
    return rows


class Gate:
    """Only accept complete trials with no concurrent compiler or Tocolo jobs."""

    def __init__(self, path):
        self.path = Path(path)
        self.file = self.path.open()
        self.rows = []
        self.busy = 0

    def read(self):
        while True:
            offset = self.file.tell()
            line = self.file.readline()
            if not line.endswith("\n"):
                self.file.seek(offset)
                break
            self.rows.append(json.loads(line))
        if not self.rows or time.monotonic() - self.rows[-1][0] > 2 * GAP:
            raise RuntimeError("Missing live CPU monitor")

    def check(self, start, end, limit, *, measuring=False):
        before = 0
        while before + 1 < len(self.rows) and self.rows[before + 1][0] <= start:
            before += 1
        chunk = self.rows[before:]
        if not chunk or chunk[0][0] > start or chunk[-1][0] < end:
            return None
        if any(row[0] - prev[0] > GAP for prev, row in itertools.pairwise(chunk)):
            return None

        def background(row):
            return max(0.0, row[2] - row[5]) if measuring and len(row) >= 6 else row[2]

        if any(row[3] or row[4] or background(row) > limit for row in chunk):
            return None
        loads = [row[2] for row in chunk]
        return {
            "samples": len(loads),
            "mean": sum(loads) / len(loads),
            "peak": max(loads),
            "background_peak": max(map(background, chunk)),
            "logical": chunk[0][1],
            "start": start,
            "end": end,
        }

    def ready(self):
        announced = False
        while True:
            self.read()
            end = self.rows[-1][0]
            self.rows = self.rows[-int(LEAD / STEP + 8) :]
            if info := self.check(end - LEAD, end, PRE):
                return info
            if not announced:
                print("Waiting for idle CPU and no builds", self.rows[-1], flush=True)
                announced = True
            time.sleep(STEP * 2)

    def complete(self, start):
        finish = time.monotonic()
        self.read()
        while self.rows[-1][0] < finish:
            time.sleep(0.08)
            self.read()
        return self.check(start, finish, LIMIT, measuring=True)

    def run(self, measure):
        while True:
            pre = self.ready()
            start = time.monotonic()
            result = measure()
            if info := self.complete(start):
                result["load"] = {"pre": pre, "during": info, "discarded": self.busy}
                self.busy = 0
                return result
            self.busy += 1
            print("Discarding trial after overlapping activity", self.busy, flush=True)
            if self.busy >= 6:
                raise RuntimeError(
                    "Six discarded trials. Inspect load before retrying."
                )


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "watch":
        watch(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) == 4 else 3600)
    else:
        raise SystemExit("quiet.py watch LOG [SECONDS]")

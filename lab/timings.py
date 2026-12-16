"""Summarize lab/speed.py and lab/tokenx.py --bench without rerunning timings."""

import csv
import json
import platform
import subprocess

from profiles import BASE, ROOT

LAB = ROOT / "target/lab"
DOCS = ROOT / "docs"
METHODS = ["bytes/4", "chars/4", "tiny", "fast", "balanced", "full", "tocolo"]


def fmt_ns(ns):
    return f"{ns:,.2f}" if ns < 100 else f"{ns:,.0f}"


def write():
    python = json.loads((LAB / "python-timings.json").read_text())
    js = json.loads((LAB / "tokenx/timing.json").read_text())
    source = (LAB / "speed.tsv").read_text()
    rust = {}
    english = {}
    for row in csv.DictReader(source.splitlines(), delimiter="\t"):
        if row["kind"] == "english":
            english[row["method"]] = float(row["median_ns"])
            continue
        rust.setdefault((row["kind"], int(row["bytes"])), {})[row["method"]] = float(
            row["median_ns"]
        )
    release = (
        platform.mac_ver()[0] if platform.system() == "Darwin" else platform.release()
    )
    system = "macOS" if platform.system() == "Darwin" else platform.system()
    compiler = subprocess.check_output(["rustc", "--version"], text=True).split()[1]
    example = rust["ascii", 16384]
    english_js = js["english"]
    if english_js["count"] != 29748 or set(english) != set(METHODS):
        raise ValueError(
            "Generate the English data and rerun both timing suites with it"
        )
    ratios = [v["tokenx"] / v["balanced"] for v in js["timings"]]
    text = f"""# CPU time per count

See the [paired processing cost comparison](tocolo.md) for regular and
sampled Tocolo, all Light modes, TokenX and the length rule on identical
inputs. The measurements below come from separate runs and include cold
startup, fixed lengths and the portable Python wheel. Use numbers within
one experiment when computing speed ratios.

On this {platform.machine()} {system} {release} host, a warm native balanced
estimate on 16 KiB of ASCII took **{example["balanced"]:.0f} ns**, versus
{example["chars/4"]:.0f} ns to count Unicode scalars and divide by four, and
{example["tocolo"] / 1000:.2f} µs for an exact local Tocolo count.
Tiny took {example["tiny"]:.1f} ns. If a length is already available, dividing it
by four remains much cheaper. The sub-nanosecond length benchmark is throughput
in a tight loop, close to the harness floor. Ratios against it are sensitive
to small changes in compiler output.

## English prompts and replies

Each pass counts the same 29,748 distinct strings from the [Dolly
evaluation](tokenx.md#english-prompts-and-responses). These are mean
nanoseconds per text, measured across the whole set. The table reports
the median of 11 passes after three warmups. Rust also takes the median
across three process runs, alternating the execution order of the two
libraries. All compared implementations reuse initialized counters.

| Operation | Rust | Node.js |
| --- | ---: | ---: |
| Known length / 4 | {fmt_ns(english["bytes/4"])} | {fmt_ns(english_js["length4"])} |
| Count Unicode scalars / 4 | {fmt_ns(english["chars/4"])} | — |
| Tiny | {fmt_ns(english["tiny"])} | {fmt_ns(english_js["tiny"])} |
| Fast | {fmt_ns(english["fast"])} | {fmt_ns(english_js["fast"])} |
| Balanced | {fmt_ns(english["balanced"])} | {fmt_ns(english_js["balanced"])} |
| Full | {fmt_ns(english["full"])} | {fmt_ns(english_js["full"])} |
| Tocolo exact | {fmt_ns(english["tocolo"])} | — |
| TokenX | — | {fmt_ns(english_js["tokenx"])} |

On these inputs balanced took {english["balanced"] / english["chars/4"]:.1f}×
the Rust Unicode-counting time and {english_js["balanced"] / english_js["length4"]:.0f}×
the time to divide a JavaScript string's known length by four. It was
{english["tocolo"] / english["balanced"]:.1f}× faster than exact Tocolo in Rust
and {english_js["tokenx"] / english_js["balanced"]:.1f}× faster than TokenX in Node.
Known length means UTF-8 bytes in Rust or UTF-16 units in Node. The fixed
length tests below separate short and long inputs. All measurements on
this machine include normal variation from the OS, memory and CPU load.

## Warm Rust calls

Median nanoseconds per call, lower is better. Both libraries use pre-resolved
`gpt-4o` counters. These are valid, resident UTF-8 strings. Construction, file
I/O, argument parsing, foreign function calls and text conversion are excluded.
`Bytes / 4` uses `str::len()`, while `chars / 4` uses `str::chars().count()`.
Both round up. They give the same answer on ASCII and can yield very different
answers on other scripts. Timings measure elapsed time, not energy or instructions.
"""
    for kind, label in [
        ("ascii", "ASCII prose, logs, JSON and source code"),
        ("mixed", "Mixed scripts and emoji"),
    ]:
        text += f"""
### {label}

| Bytes | Bytes / 4 | Chars / 4 | Tiny | Fast | Balanced | Full | Tocolo exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
        for (group, n), values in rust.items():
            if group == kind:
                text += (
                    f"| {n:,} | "
                    + " | ".join(fmt_ns(values[k]) for k in METHODS)
                    + " |\n"
                )
    text += f"""
The [Rust harness](../examples/bench_input/mod.rs) rotates through 2–64
offsets of a repeated block, caps the working set around 2 MiB and uses
`black_box` on inputs and outputs. The working set changes with length.
After warmup, each point is the median of three runs of 11 batches each.
Each run contributes its median and 90th percentile. A calibration batch
runs for at least 3 ms. The 90th percentiles in [rust-timings.tsv](rust-timings.tsv)
are over batches, not individual calls. Rust {compiler} built Light and the
[isolated reference](../lab/README.md) serially in release mode. The reference
is Tocolo `{BASE[:12]}` with `bundled-openai,portable-spm,fs,simd` and
`exact_text`. It ran single-threaded. This is one model and one hardware
environment, not a general speed claim about either library.

## Node.js

Using Node {js["version"]} on the same host, warm balanced counts were
**{min(ratios):.1f}–{max(ratios):.1f}× faster** than the default estimate from
[TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1) at the
tested sizes. In a fresh process, importing the module and counting
`hello world` once took **{js["cold"]["light"]:.2f} ms** for Light and
**{js["cold"]["tokenx"]:.2f} ms** for TokenX. This includes module initialization,
excludes starting Node itself and allows the OS file cache to stay warm.

Median nanoseconds per call on fixed-length JavaScript strings. The length
column measures UTF-16 code units, so the baseline reads `text.length`.
Light's costs include checking strings, UTF-8 encoding, the WebAssembly call,
and clearing the input buffer.

| UTF-16 units | Length / 4 | Tiny | Fast | Balanced | Full | TokenX |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for r in js["timings"]:
        text += (
            f"| {r['units']:,} | "
            + " | ".join(
                fmt_ns(r[k])
                for k in ["length4", "tiny", "fast", "balanced", "full", "tokenx"]
            )
            + " |\n"
        )
    text += """
The [Node harness](../lab/tokenx.mjs) rotates 32 fixed-size strings cut from
TokenX's benchmark chat, JSON, TypeScript and technical documentation. The
inputs were repeated, sliced and flattened before timing. Each result is the
median of 11 batches following a warmup of at least 5 ms. Cold results are the
medians of 11 separate Node processes. These microbenchmarks should not be
compared directly with the Rust table, which uses different corpora and units.

For a one-off request in a short-lived process, startup can outweigh savings.
For repeated estimates, resolve the model once and reuse it. For strict
limits, use the target tokenizer. See [accuracy](accuracy.md), [the head-to-head
comparison](tokenx.md), [Node measurements](node-timings.json) and
[reproduction commands](../lab/README.md).
"""
    fast = python["abi3"]["timings"]
    fallback = python["ctypes"]["timings"]
    total = fast["all"]
    text += f"""
## Python

The two packaged wheels used CPython {python["python"]} on the same Mac and
the English prompts and replies above. The accelerated wheel uses a small
[stable ABI](https://docs.python.org/3/c-api/stable.html) adapter. The portable
wheel calls the same library through `ctypes`. Each was checked against
{python["abi3"]["calls_verified"]:,} Rust counts before timing. These are warm
mean nanoseconds per text for `tokens`, excluding the metadata object.

| Reference tokens | Texts | Inline / 4 | Function / 4 | Tiny | Fast | Balanced | Full | ctypes balanced | tiktoken |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for key, label in [("all", "**All**"), ("short", "Under 20"), ("long", "100+")]:
        group = fast[key]
        times = [
            group[k] for k in ["inline4", "chars4", "tiny", "fast", "balanced", "full"]
        ]
        times.extend([fallback[key]["balanced"], group["tiktoken"]])
        text += (
            f"| {label} | {group['texts']:,} | "
            + " | ".join(map(fmt_ns, times))
            + " |\n"
        )
    text += f"""
On all English inputs the accelerated tiny count used
{total["tiny"] / total["inline4"]:.1f}× the inline length-rule time and balanced used
{total["balanced"] / total["inline4"]:.1f}×. The accelerated balanced call was
{fallback["all"]["balanced"] / total["balanced"]:.1f}× faster than the portable binding on this run.

The [Python harness](../lab/python_speed.py) uses a generator with `sum`.
The two baselines use `(len(text) + 3) // 4` inline and in a function.
Python already stores the Unicode length. The other calls use a pre-bound
Light method or `len(encoding.encode_ordinary(text))` with tiktoken
{python["tiktoken"]} and `o200k_base`. The latter also constructs token IDs.
We took the median of 11 full passes after three warmups. The strings already
had UTF-8 views. First use can incur linear conversion, and passing arbitrary
byte strings adds UTF-8 validation. These are different runtime and cache
conditions from the Rust and Node tables. [All Python timings](python-timings.json)
include the other portable modes.
"""
    (DOCS / "python-timings.json").write_text(json.dumps(python, indent=2) + "\n")
    (DOCS / "benchmarks.md").write_text(text)
    (DOCS / "rust-timings.tsv").write_text(source)
    (DOCS / "node-timings.json").write_text(json.dumps(js, indent=2) + "\n")


if __name__ == "__main__":
    write()

# Counting a growing request

An agent choosing which tool output fits in a long request has two distinct
jobs. An unchanged prefix can be reused after an append. A large new request
or an edit near the beginning needs its own count. Inspect both. Treat a
reset after compaction, an edited system prompt, a different chat template
or a model switch as a new prefix.

## Frozen input

Read the first raw shard of [SWE-Gym OpenHands trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories).
The [manifest](issues.json) includes the revision, source and text digests.
Keep the downloaded parquet file, transcripts, IDs, model files and all
per-request results under ignored `target/`. Treat the data as inert text.
Do not fit or calibrate on these rows.

Serialize the tool definitions once, then one compact JSON record per
message, with sorted keys, literal UTF-8 and null object fields removed.
End each request immediately before a new assistant answer. Replay the
last eight such changes with at least 65,536 bytes before those changes.
Each addition usually contains the assistant's action and a subsequent tool
result or user message. Do not count the answer after the last request.
Pick one qualifying trajectory per issue by deterministic hash order,
then choose 128 distinct issues independently by hash order. Time the
first 32. The selection and lengths are fixed in [traces.py](traces.py).

This is a replay of **raw text**. It does not simulate a particular chat
template, context compression or provider billing. It includes code and
tools. It does not measure image, audio, reasoning or hidden system tokens.

## Comparisons to run

Use GPT-5.5 (o200k), Gemma 4, Llama 4, Qwen 3.5 and Qwen 4. Check full
Tocolo from the [pinned archive](../climb/build.py) against independent
raw-text counts at all 1,152 request boundaries per profile. Include its
default sampled estimator and its own incremental `stream().push`.
Use the official [Tokenizers 1.0.0](https://huggingface.co/blog/tokenizers-v1-release)
Rust crate, the same artifacts and no padding, truncation or wrapper
tokens. For tiktoken rank files convert ordinary text only via a byte BPE
with the original regex. Validate every Rust ID sequence by a digest
of its little-endian unsigned 32-bit IDs against the independent encoder.
Report any disagreement, including a failed conversion. Time `encode_into`
with a reused buffer. It produces IDs where the counters only need a length.

* Count a fresh final request with bytes and Unicode scalars divided by
  four (ceil), both Pair128 budgets, an unthinned scan, full and sampled
  Tocolo, and Tokenizers. Include the two-alignment scan as a diagnostic.
* Count each growing request again from scratch as a control. Compare
  against exact streaming and Light v3 streaming from the beginning.
* If a trustworthy count of the exact seed text already exists, try
  adding bytes / 4, Pair128 or exact standalone delta counts. Even exact
  standalone encodings can miss merges across a join.
* Try [rolling Pair128](state.rs) at strides two and one. Compute the
  difference between unrounded whole-text scores, correcting the joins
  from three saved bytes. Use a known count once and never replace it
  with fresh truth inside the eight turns. Compare with an estimated
  prefix and with scanning everything once from an empty state. No
  sampling or run shortcuts on the rolling path.

The main test is 10× speed over full Tocolo and at most 5% weighted
absolute percentage error on the **same** profile and workload. Compare
one-shot requests against full recounts, appends against Tocolo streaming.
For appends use the actual **new tokens per turn** as the primary error
metric. Compute the sum of absolute errors of differences divided by
the sum of absolute reference differences. Show resulting whole-request
error separately, drift at the last turn, worst misses and undercounts.
An exact seed can make the latter look good even for a weak delta.
Also report whether a 5% or 10% safety margin would still underestimate.
Do not treat a margin as a guaranteed bound.

## Timing

Use separate fresh Rust processes for a single traversal of the final
requests and for the sequence of eight updates. Preassemble requests.
Set up a four-thread Rayon pool for all implementations. Keep the raw
counter on its normal calling thread and allow internal parallelism.
Measure state creation and counting the prefix separately from the
following 256 updates. Round-robin sessions, preserve order inside
each session and capture every result in the timed loop. Check every
timed output against the saved predictions. Do not include parsing,
counter construction or IPC in wall time. Report macOS estimated process
energy, CPU time and the empty-command energy floor separately.

Run 11 rotations per profile per operation. Rotate order with a 70 ms
pause between processes. Apply the same [quiet CPU rules](../cache/PROTOCOL.md)
and independently re-read the observed host trace before reporting results.
Use median ns per request or update across rotations and matched profile
ratios. No timing claims based on a saturated or overlapping host.

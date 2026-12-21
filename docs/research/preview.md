# Run the internal Rust preview

This is a separate experiment for 19 locally verifiable text tokenizer
families. There are two choices for a complete text. Both use one CPU
thread, borrow valid UTF-8, perform integer lookups and allocate nothing
per estimate. The library builds without `std` and without registry
dependencies. Standard input, parsing and printing are CLI work.

| Choose | How it works | Cost on long strings |
| --- | --- | --- |
| Fast | Estimate starts in each byte pair using the byte before it, then apply a four-byte correction. | 2 KiB of interior samples |
| Balanced | Add a correction conditional on the two bytes on each side of the pair. | 4 KiB, rising to 8 KiB at 32 KiB and 16 KiB at 128 KiB |

Both preserve the ends of the text. The payload budget excludes
lookaround and boundary checks. The two modes share a 16 MiB table of
three-byte rates and a 1 MiB correction. Balanced uses 4 MiB more.
The generated code includes repeated-run rates and model resolution.
No word list, merge ranks or tokenizer artifacts are needed.

The **revised preview** adds a [technical calibration](stencil.md),
groups eight pairs in the Balanced loop and can [reuse both sides of a
prompt](splice.md). The [original preview](transfer.md) remains available
for comparisons. The [candidate](confirm.md) adds synthetic calibration
and a [specific rule for GLM digit runs](numbers.md). All three have
the same Fast and Balanced budgets.

## Try it in the prepared checkout

The local build reads just the two pinned parameter files for the
selected family. A plain Git checkout needs to [generate those
files](../lab/README.md#six-byte-contexts) first. A private source archive
includes the parameters. Keep it separate from public packages. For the
revision use the [technical extension](../lab/README.md#training-with-titles-and-table-definitions).

```sh
python3 lab/preview.py --revised --family o200k --test
bin=target/lab/preview/revised/o200k/target/release/light-preview
printf 'Hello, world!' | "$bin"
printf 'Hello, world!' | "$bin" --fast --model gpt-5.5
printf 'first line\nsecond line\n' | "$bin" --stream
printf 'Describe this.' | "$bin" --model gpt-5.5 --image 1024 1024 high
```

Use `python3 lab/preview.py --help` to list the families. Each build
embeds one family. Unknown identifiers and mismatched families are errors.
For a different family replace `o200k` in the build command and binary path.
For the original build omit `--revised` and the `revised/` directory.
For a source archive use the `package` directory and follow its README.
The [stable CLI and adapters](../README.md) continue to work as before.

The candidate has a separate [build and test procedure](../lab/README.md#synthetic-training-and-independent-confirmation).
To try that version after generating the parameters, run

```sh
python3 lab/machine_preview.py --family o200k --test
bin=target/lab/preview/candidate/o200k/target/release/light-preview
printf 'Describe this.' | "$bin" --model gpt-5.5
```

For a quick comparison in the prepared research checkout, pass one UTF-8
prompt on standard input. This also needs the pinned Cargo lockfile and
the offline lab dependencies. The optional reference column uses regular
Tocolo and the appropriate local tokenizer. The script keeps the input
in memory. It prints counts, never the supplied text.

```sh
printf 'Hello, 世界! 🌱' | python3 lab/try_preview.py --revised --reference
printf '20394827109' | python3 lab/try_preview.py --candidate --family glm5 --reference
printf 'SELECT price FROM catalog' | python3 lab/try_preview.py --family qwen4 --json
```

The two division rules round up. Trailing newlines count, so `printf`
and `echo` can produce different results. Compilation and startup make
this a correctness check. Use the [Rust measurements](field.md) for
per-call speed.

### Two strings with the same length

Each string below contains 62 ASCII characters. The division rules
have to give them the same estimate. The o200k tokenizer counts
**12** tokens in the request and **40** in the hexadecimal string.

```sh
printf '%s' 'Please summarize this report and list three next steps for me.' | python3 lab/try_preview.py --candidate --reference
printf '%s' '3e23a8a1a494336e4f45c14170afef8a1427dc9e8341f99b9e83193a4cbca7' | python3 lab/try_preview.py --candidate --reference
```

| Text | Divide by four | Candidate Fast | Candidate Balanced | Actual |
| --- | ---: | ---: | ---: | ---: |
| Request | 16 | 12 | 13 | 12 |
| Hexadecimal | 16 | 40 | 40 | 40 |

These two examples illustrate the limitation of length. Use the
[independent test](confirm.md) to compare accuracy.

### Size on disk

The [catalog builder](../lab/README.md#catalog-of-candidate-archives)
creates one candidate source archive per verified family. In a
prepared checkout open `dist/research/CANDIDATES.md` to pick one.
It lists a model, the download size and a local checksum for each.
The source packages do not include lab data or reference tokenizers.
The scoring tables ship inside them and are linked into the binary.

The 19 private candidate source archives occupy 17.65–18.33 MiB each,
36.26 MiB uncompressed. They include the local Light dependency and
comparison tables. The candidate's own source subtree accounts for 10.59–11.27 MiB
compressed. The release CLI on macOS arm64 is 24.67 MiB. A published
wrapper could package a single family separately. These numbers
describe the prepared research build. Resident memory can differ.

### Combining text and media

For mixed input, supply a model ID for which both the selected family
and a [media rule](media-lab.md) exist. A text alias alone does not
determine an image budget. `--audio FRAMES HZ` takes a frame count per
channel. `--video WIDTH HEIGHT DETAIL MS sound|silent` needs a duration
and explicit soundtrack status. Only combinations supported by the
selected profile are accepted. Media estimates assume known metadata and
exclude decoding. The result separates text, image, audio and video
contributions. The combined total excludes framing, tools and output.

For the Gemma 4 build, try these [metadata checks](media-lab.md#the-two-mode-preview).
The second command routes Gemini 3.5 Flash text to the Gemma 4 family
as an approximation. The visual and soundtrack counts use the separate
Gemini profile. Other Gemini model IDs can require different text
families and may be unavailable in the preview.

```sh
python3 lab/preview.py --revised --family gemma4
bin=target/lab/preview/revised/gemma4/target/release/light-preview
printf 'Transcribe.' | "$bin" --model google/gemma-4-E2B-it --audio 48000 16000
printf 'Describe.' | "$bin" --model gemini-3.5-flash --video 320 176 auto 10000 sound
```

## Use the crate

Point a local dependency named `tocolo-light-preview` at the generated
directory `target/lab/preview/revised/o200k` or at the unpacked `package` directory.
Resolve the model once. Reuse that estimator for successive calls.

```rust
use tocolo_light_preview::{Estimator, Mode};

let counter = Estimator::new("gpt-5.5").unwrap();
let n = counter.tokens("Hello, world!", Mode::Fast);
let result = counter.estimate("Hello, world!", Mode::Balanced);
assert_eq!(result.family.name(), "o200k");
assert_eq!(result.quality, "estimate");
assert!(n > 0 && !result.sampled());

let mut live = counter.session();
live.push("Hel").unwrap();
let checkpoint = live;
live.push("lo, world!").unwrap();
assert_eq!(live.estimate().tokens, n);
live = checkpoint;
live.push("p!").unwrap();
assert_eq!(live.estimate().total_bytes, 5);
```

The [incremental path](stream.md) applies Fast's underlying four-byte
scoring rule to the complete prefix without sampling. Tracking the open
boundary avoids accumulating separate rounding errors. A copy of the
state is a checkpoint. Save one before an edit and replay the changed
suffix. CLI `--stream` appends one line including its terminator and
prints one cumulative JSON result per line. Each result counts supplied
attachments once. Rust callers can append at any UTF-8 scalar boundary.

## Reuse fixed instructions and context

In the revised crate, prepare the two fixed strings once. Keep the
composer alive and use it for all pieces in the same request.

```rust
use tocolo_light_preview::{Estimator, Mode};

let counter = Estimator::new("o200k").unwrap();
let model = counter.balanced_composer();
let left = model.prepare("Summarize this in ");
let right = model.prepare(" sentences.\nToday was sunny.");
let n = left.with_insert("three", &right).unwrap();
let joined = left.join(&model.prepare("three")).unwrap().join(&right).unwrap();
assert_eq!(joined.tokens(), n);
assert_eq!(n, counter.tokens(
    "Summarize this in three sentences.\nToday was sunny.",
    Mode::Balanced,
));
```

Use `fast_composer()` for the four-byte rule. The composer inspects
the full text when preparing a fragment. The result can differ from a
sampled one-shot estimate above the payload budget. Spaces and separators
are literal. A summary retains up to five original bytes at each end.
Treat it as private input. Use `join` to retain a new summary for future
joins, or `with_insert` for a fresh middle and just the final count.

Use the exact tokenizer or provider accounting when a context limit
must hold. Estimators have no guaranteed error bound. A speed comparison
with an in-process call excludes launching a CLI.

[Validation experiments](six.md) · [Revised test](field.md) ·
[Build instructions](../lab/README.md#private-rust-preview)

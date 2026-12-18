# Try Selective in Rust

Selective is an opt-in experiment in a separate set of private source
archives. It reuses the 21 MiB per-family tables from the
[candidate preview](preview.md) and the same safe, allocation-free
Rust counting path. The normal CLI still defaults to Balanced.
Fast, incremental counting, reusable prompt fragments and media
metadata keep their existing behavior.

## Try one input

In the prepared checkout on the test Mac, run this from the repository
root. It returns an estimate of 13 for o200k. The exact count is 12.

```sh
printf '%s' 'Please summarize this report and list three next steps for me.' | dist/research/selective/bin/light-o200k --selective
```

The other local Apple silicon executables and checksums are listed
in `dist/research/selective/bin/LOCAL.md`. Each executable is about
24.70 MiB. They are private builds for this computer.

## Build from the archives

In the prepared checkout, open `dist/research/selective/SELECTIVE.md`
for the family list and archive hashes. For the o200k family on macOS,
run the following from the root of Tocolo Light. Choose a fresh output
directory for each archive.

```sh
cd dist/research/selective
shasum -a 256 -c tocolo-light-selective-o200k.zip.sha256
unzip -q tocolo-light-selective-o200k.zip -d o200k
cd o200k/package
cargo test --workspace --offline --release --locked
cargo build --offline --release --locked
printf '%s' 'Please summarize this report and list three next steps for me.' | target/release/light-preview --selective
```

The output identifies the estimate, method, tokenizer family, mode,
total UTF-8 bytes and sampled payload. Omit `--selective` for Balanced
or use `--fast` for Fast. Each choice works with the optional media
metadata flags. Use `--stream` by itself for incremental text, which
retains the original full-prefix Fast policy. The CLI includes startup,
input and printing. Use the library for comparisons with the benchmark.

## Use it in a Rust service

For an extracted package next to the application, add the dependency
to the application's `Cargo.toml`.

```toml
[dependencies]
tocolo-light-preview = { path = "../package" }
```

Construct the estimator once. Pass a borrowed string to each call.
A model identifier must be known and belong to the embedded family.

```rust
use tocolo_light_preview::{Estimator, FAMILY, Mode};

fn main() {
    let counter = Estimator::new(FAMILY).unwrap();
    let text = "Please summarize this report and list three next steps for me.";
    let estimate = counter.estimate_selective(text);
    assert_eq!(estimate.tokens, counter.selective_tokens(text));
    assert_eq!(estimate.mode, "selective");
    assert_eq!(estimate.quality, "estimate");
    assert_eq!(estimate.tokens, counter.tokens(text, Mode::Balanced));
}
```

The last equality holds because this input fits the shortest branch.
Use `selective_tokens` if only the count is needed. The estimate covers
the string as supplied. A hard limit still needs an exact count with
the same framing, tools and media as the actual request.

## Where the work goes

The [Rust methods](../lab/selective.rs) choose by UTF-8 byte length.

| Input size | Calculation |
| --- | --- |
| 0–128 B | Full Balanced score |
| 129–4,096 B | Full Fast score, including the region above Fast's usual 2 KiB budget |
| 4,097–4,103 B | All interior pairs fit beside the true endpoints, so apply all corrections |
| 4,104–32,767 B | 4 KiB of sampled interiors |
| 32,768–131,071 B | 8 KiB of sampled interiors |
| 131,072 B or more | 16 KiB of sampled interiors |

Each sampled 32-byte window gets the three-byte score. One window
in each group of four gets both corrections, weighted by four.
The [sampling loop](../lab/multirate.rs) retains real neighboring
bytes, endpoints and run checks. The sampled byte count reports the
interior budget on sampled inputs and the full length on complete scans.
Sampling can miss rare formatting concentrated between windows.

## What this buys

On the [new everyday inputs](policies.md), Selective was 28.7×
as fast as regular Tocolo with 2.33% weighted error. Compared with
Balanced it used 57% of the time and 59% of CPU energy. On the 309
long Chinese contexts, those shares were 48% and 50%. Fast took
less time on both tests. Balanced had lower error on both.
On the earlier complex test Fast was both cheaper in table space
and more accurate. Consider the workload when choosing a policy.

The [archive checks](selective-archives.json) compare the Rust API
with the frozen benchmark outputs for Fast, Balanced and Selective.
The checks use the extracted files in a separate consumer application.
Each of the 19 archives matched all three methods on 67,392 strings.
That is 1,280,448 text and tokenizer pairs or 3,841,344 counts
per pass. The compressed sources are 17.65 to 18.34 MiB per family.
Each expands to about 36.27 MiB before compiling. This includes the
source and build inputs as well as the scoring tables.

The measured time and energy describe the original Rust worker on an
Apple M5 Max. We verify output equivalence for the archives separately.

[Reproduce the archive checks](../lab/POLICY.md#build-the-optional-selective-archives)

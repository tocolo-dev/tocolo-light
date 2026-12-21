# Kimi estimates from Go

The [first comparison](field.md#kimi) timed Light in Rust and
[TokenEstimate 0.1.0](https://github.com/infinigence/tokenestimate/tree/v0.1.0)
in Go. A Go application calling Rust can pay extra costs for the
language boundary, returning the result and checking UTF-8. To
separate those costs we ran both estimators on the same Go strings
in one process. We also timed the Rust implementation directly on
the same texts.

## Results from a Go caller

These [field](field.md) results are for 42,343 short texts using the
revised parameters. Error is the sum of absolute misses divided by
total reference tokens. CPU joules per million calls include the
binding and any validation performed in that call.

| Method | Weighted error | ns per call | CPU J per million |
| --- | ---: | ---: | ---: |
| Go bytes ÷ 4 | 17.05% | 1.4 | 0.011 |
| Go characters ÷ 4 | 22.43% | 64.7 | 0.416 |
| TokenEstimate | 12.90% | 649.5 | 4.139 |
| TokenEstimate sampled | 12.93% | 560.6 | 3.696 |
| Fast, Go wrapper | 2.98% | 111.9 | 0.799 |
| Fast, scalar | 2.98% | 105.4 | 0.752 |
| Fast, reuse | 2.98% | 80.5 | 0.612 |
| Balanced, Go wrapper | 2.55% | 174.7 | 1.198 |
| Balanced, scalar | 2.55% | 164.7 | 1.149 |
| Balanced, reuse | 2.55% | 140.7 | 1.009 |
| Fast, direct Rust | 2.98% | 60.3 | 0.453 |
| Balanced, direct Rust | 2.55% | 114.6 | 0.822 |

The scalar return saves one heap allocation and about 7 ns for Fast.
The remaining cost over a direct Rust call is 45 ns. On the 24,642
[mixed inputs](transfer.md), checked scalar Fast took 261 ns with
3.08% error, Balanced 424 ns with 2.04% and TokenEstimate 1,998 ns
with 13.40%.

The 40 assembled long contexts make the validation cost easier to see.
Checking an arbitrary string has to cover every byte. The estimator
alone reads a bounded sample. Each row below uses the same strings.

| Method | Weighted error | µs per call | CPU µJ per call |
| --- | ---: | ---: | ---: |
| TokenEstimate | 15.57% | 2,467 | 16,134 |
| TokenEstimate sampled | 15.82% | 901 | 5,873 |
| Fast, scalar | 2.19% | 179 | 911 |
| Fast, reuse | 2.19% | 0.94 | 6.78 |
| Balanced, scalar | 0.91% | 191 | 996 |
| Balanced, reuse | 0.91% | 12.34 | 80.4 |
| Fast, direct Rust | 2.19% | 0.82 | 5.72 |
| Balanced, direct Rust | 0.91% | 11.35 | 76.3 |

For a one-off count, use the checked entry point. Validating in Go and
then counting took 177 µs for Fast on the long contexts. That cost has
to be paid once before the first reuse. All figures are warm medians
on an Apple M5 Max using the [process energy meter](energy.md).

## What crosses the boundary

* **Go wrapper** uses our [existing adapter's](../bindings/go/light.go)
  count path with a private build for Kimi and the two revised modes.
  It borrows the string and passes a pointer to a two-field result.
  Rust checks every input for valid UTF-8.
* **Scalar** keeps that check. A [small C helper](../lab/kimi/light/scalar.go)
  keeps the two-field result on its stack and returns just the count
  or an error code to Go. This isolates the cost of passing the Go
  result pointer.
* **Validate in Go** checks the whole string in Go and then calls the
  trusted UTF-8 function in Rust. The immutable value must first pass a
  checked constructor. The time for both operations is included.
* **Reuse** starts with that same validated value. It still performs
  the estimate every time. It is useful if an upstream stage guarantees
  the encoding or if the same text is counted many times. Skipping the
  check on arbitrary Go strings would be unsound.

The experiment does not change any public binding. The
[worker](../lab/kimi/main.go) tests invalid UTF-8 at the start and
past the sample budget, empty strings, embedded NULs, non-ASCII
text, wrong families and unsupported modes. It compares the Go
variants with one another before timing. The [runner](../lab/kimi_bridge.py)
checks every output against the frozen Rust worker, the original
TokenEstimate runs where available and a separate implementation
of the reference tokenizer.

The target is the local Kimi K2.6 tokenizer. TokenEstimate uses the
Kimi K2 preset and its own sampling option with arguments 1,000 and
500. Differences between tokenizer versions can matter. All inputs
are text, without chat or tool framing.

## Heap allocations and reference counts

Go's `testing.AllocsPerRun` on 1,024 calls recorded one allocation
per call for the existing result pointer and zero for each of the
three alternatives in both modes on all three workloads. These are
Go heap allocations. They exclude building the worker, initializing
the counter and preparing the inputs.

We checked 42,343 short texts, 24,642 mixed texts and 40 assembled
long contexts against the [published Kimi tokenizer
definition](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/tokenization_kimi.py).
A plain call to ordinary BPE on each entire string agreed on both
shorter suites. It differed on 28 long contexts by one or two tokens
each, a total absolute difference of 37 across 5,869,900 reference
tokens.

Kimi divides input into windows of 400,000 Unicode scalars. Within
each window, a run longer than 25,000 consecutive whitespace or
non-whitespace scalars also triggers a split. Applying these cuts
before ordinary tokenization produced agreement on all 67,025
texts. The [boundary tests](../lab/test_kimi.py) exercise both limits.
No external tokenizer code runs in the estimator.

[Aggregate measurements](kimi.json) · [Reproduction](../lab/README.md#go-caller-on-the-kimi-family)

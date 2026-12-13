# Historical release verification, December 11, 2026

This is the archived Lexcount run for the earlier 455-ID catalog. For current Tocolo results, [run the verification suite](README.md) and read the report for the commit you intend to ship.

**Historical decision for this candidate only.** The release was held. The candidate's Ruby gem installs on its declared Ruby 4 target, then fails on import because Fiddle is missing. Supplying Fiddle 1.1.8 separately lets the identical gem pass every shared contract. The subsequent integration corrected the gem metadata and clean install. The evidence below describes the original failure. [Issue and reproduction](ISSUES.md)

The candidate includes the committed application changes through `73e01b3`. All tests below ran locally using public references. The full per-identifier results, observations, package hashes and findings are available in the [compressed release receipt](results/2026-12-11-release.json.gz). The [supplemental results](results/2026-12-11-platforms.json) cover actual Linux packages, Chromium, SwiftPM, the Windows cross-check, the minimal CI profile and upstream drift.

## How much of the catalog is exact?

The 455 identifiers are catalog routes, including aliases. With all required files installed, 229 returned exact raw-text counts and 226 returned estimates. On an empty cache, 39 retained exact raw-text counts. All 90 artifact configurations used by routes advertising exact text passed an external-reference check. Both bundled encodings also agreed with tiktoken on counts and complete token spans.

A fresh download resolved all 100 distinct SHA-256 pins. Two required public mirrors with the same bytes. An offline rerun verified all 100 cached digests. In a separate empty-cache control, the gate explicitly flagged all 101 untested configurations despite every catalog fallback working. The three configurations with only local replay evidence support estimated routes for DashScope Qwen, Gemini 4 and Grok. The inventory also exercised 155 image routes, 73 PDF routes, 120 single-user message templates, 86 audio input routes and 42 audio output routes. These calls exercised every advertised route and checked the unit on every supported audio direction. Numerical accuracy for a particular provider operation depends on its individual fixtures.

Amazon Ergo's result can be read directly from the receipt.

```sh
gzip -dc verification/results/2026-12-11-release.json.gz | jq '.evidence.inventory.results.identifiers["Amazon-FMR/Ergo"]'
```

## Candidate run

Run `20261211T060400.645111Z` tested `7354403c91b895d23a9431e1c3342e058bdf4a07` on macOS-27.2.1-arm64-arm-64bit-Mach-O.

**The release gate failed on the Ruby clean install.**

| Lane | Result | Seconds |
| --- | --- | ---: |
| prepare | passed | 18.6 |
| contracts | passed | 19.8 |
| inventory | passed | 29.1 |
| inventory-hf | passed | 49.7 |
| closed | passed | 5.9 |
| rust | passed | 365.3 |
| packages | failed | 53.4 |
| proof | passed | 4.5 |
| mutations | passed | 84.9 |
| anneal | unsupported | 18.2 |
| performance | passed | 0.4 |

Both builds passed all 455 routing checks and 185 manifest checks. On each build, 98 of 101 artifact configurations passed 23,386 raw-count comparisons against external references. The other three ran local regression fixtures. The two bundled encodings also passed 484 whole-span comparisons. Both builds replayed the same inputs.

## Operations checked against independent answers

| Contract | Observed result |
| --- | --- |
| BGE fitting words | All 256 vocabulary words counted as one token in the external tokenizer. Each survived truncation and chunking at a budget of one. |
| Hard context admission | A one-million-byte input contained 73,394 tokens according to tiktoken. Lexcount rejected the 70,000-token budget and reported the 3,394-token overflow. |
| Gemini requests | The pinned Google SDK and Lexcount agreed on all 15 complete request fixtures. Lexcount replayed those fixtures across 16 catalog routes. |
| Qwen vision | The published processor logic and checkpoint settings agreed with Lexcount on dimensions or the expected rejection for 25 size pairs on each of two routes. |

## Package consumers

| Consumer | Clean result | Shared cases passed |
| --- | --- | ---: |
| wheel | passed | 14/14 |
| lexcount-native | passed | 14/14 |
| lexcount-wasm | passed | 14/14 |
| lexcount-wasm-slim | passed | 14/14 |
| c | passed | 14/14 |
| cpp | passed | 14/14 |
| go | passed | 14/14 |
| ruby | failed | could not run |
| swift | passed | 14/14 |

The Ruby diagnostic with Fiddle installed separately passed 14/14 cases.

## Public provider evidence

59/59 dated routes ran on 50 distinct diagnostic strings. The sources supplied 2,938 usable route/input measurements. These comparisons detect regressions against the frozen baseline. Their signed errors describe this corpus.

| Largest undercounts | Exact matches | Maximum undercount |
| --- | ---: | ---: |
| amazon.nova-lite-v1:0 | 9/50 | 25 |
| amazon.nova-micro-v1:0 | 9/50 | 25 |
| amazon.nova-pro-v1:0 | 9/50 | 25 |
| grok-4.5 | 26/50 | 19 |
| grok-4.6 | 26/50 | 19 |

Twenty-five of the 59 routes matched every usable row in the frozen diagnostic corpus. The 14 previously archived Anthropic requests matched their recorded usage. In the independent Messages holdout, five of six complete requests matched.

- claude-haiku-4-5-20251001 (prefill) returned 19 locally against 16 observed input tokens.

## Proof and test sensitivity

The original code passed, each deliberate fault failed its named check, and restoring the original passed again.

| Deliberate change | Check that detected it |
| --- | --- |
| Exclude the last scalar in a BERT CJK range | Exhaustive Unicode classification |
| Round a Qwen grid midpoint away from zero | Processor rounding at a tie |
| Ignore an OpenAI previous-response identifier | Rejection of unavailable remote history |
| Reject an exactly full context window | Kani's symbolic context-admission proof |

Kani 0.68.0 verified the production context decision for symbolic 64-bit input counts and optional limits. It reported zero failed checks out of 491 and seven unreachable checks. The independent Lean specification type-checked. The production Rust predicate agreed with the BERT range policy for all 1,112,064 Unicode scalars.

The pinned Google Anneal alpha rejected the production manifest's `[profile]` table in its Cargo admission step on x86-64 Linux. The positive and negative controls behaved as expected. MIR capture could not start, so there is no production Lean proof receipt.

## Performance baseline

| Model | New handle + first count (ms) | Warm scalar (µs) | Batch of 256 (ms) | Long text (ms) | Fitting truncation (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt-4o | 0.01 | 1.70 | 0.260 | 0.60 | 2.70 |
| BAAI/bge-large-en-v1.5 | 3.73 | 1.52 | 0.248 | 0.63 | 3.84 |

Median of 7 trials with a warm filesystem cache. Process peak RSS 49.6 MiB.

## Additional platform and upstream checks

| Environment | Result |
| --- | --- |
| Ubuntu x86-64, Python 3.12 | Installed the repaired manylinux 2.28 wheel in a fresh environment. Its native Python suite and 14/14 shared cases passed with counting offline. |
| Ubuntu x86-64, Node 22 | Installed the candidate npm tarball outside the checkout. Its native Node suite and 14/14 shared cases passed with counting offline. |
| Chrome 159 on macOS ARM64 | Both web archives loaded from disk in fresh browser profiles with page networking disabled. Both counted Claude text. Full WASM returned two exact GPT-4o tokens for `hello world`. Slim returned the documented bundled-encoding error. |
| SwiftPM on macOS ARM64 | An external executable consumed the Swift package through its manifest and linked the installed wheel's native library. All 14 shared cases passed. |
| Windows x86-64 MSVC | The Rust library cross-checked successfully with FFI and parallel features. Windows package installation and execution still require a Windows runner. |
| Upstream evidence | Both Qwen processor configurations matched the tested numeric settings. Google's current tokenizer module had the same SHA-256 as the frozen reference. |

The Linux native library was cross-compiled against a glibc 2.28 sysroot. Auditwheel independently determined the compatible tag and repaired the wheel in the emulated Ubuntu guest. The packages then executed under glibc 2.39 in that guest. The timing table above measures the Apple M5 Max host with warm filesystem caches and concurrent verification work. Treat it as a first measurement for this machine.

For release review, fix the Ruby dependency, execute Windows clean-install tests and rerun the candidate gate. Keep the Claude prefill discrepancy visible when reporting provider accuracy. The six held-out complete requests and the reused diagnostic strings support claims about those specific inputs. [Issue register and follow-up work](ISSUES.md)

The run began and ended on the same clean tree. Its content SHA-256 was `8315ba0efc04a737067a82789fc34669bac0d4d47c5acc6201fdcda9a457e3c2`.

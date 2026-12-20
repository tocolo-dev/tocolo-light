# One-shot evaluation plan

The checkpoint for counts is `09341e7`. The GIT revision of the exported full Tocolo tree is `727ecc034567bf57aceb989735b300f9329d9856`. The original training reference dates from the prior calibration. We do not refit either project on comparison data.

## Decision

For an experimental **model-specific** standalone estimator the primary candidate is `five`. It uses only the 16 MiB triple array and 16 MiB conditional residual array in its scoring loop. It scans both alignments up to 128 bytes. The comparison with `single` isolates the second alignment. The other alternative of practical interest, `specialized`, uses existing v3 weights and 18.25 MiB of caller-owned scratch space per activated profile. Keep `hybrid` and `precise` as accuracy controls. Report the old lab Selective, v3 Selective, constant-time UTF-8 byte length divided by four, Unicode scalar count divided by four, regular Tocolo and default Tocolo sampling separately. The no-argument Universal estimate answers a different question.

Use weighted absolute percentage error (WAPE) per panel and family. Report ratios of totals separately from proportions of individual prompts within 5%, and include absolute errors on short inputs. The target is approximately 5% weighted error and at least 10 times the raw counting speed of the full library. Do not count a borderline cell by rounding it. Do not claim every input meets the target. Compare real absolute time, energy, startup and the full library's built-in alternatives before making a release recommendation.

## Data separation

- Calibration uses the same eight permitted splits as v3. The periodic correction uses separate synthetic probes. It only affects edit summaries.
- The ten historical panels, the four additions in the previous development review, edit examples and size curves are validation. They have been inspected during iteration.
- The four fresh sets identified in [reserve.json](reserve.json) were sampled before scoring. Score all 19 independently labeled profiles on the same rows. Compare full counts with independent local implementations. Keep the selected scoring functions and threshold rules fixed after scoring. Further optimizations must preserve the selected counts or use different final evaluation data.
- Report paired bootstrap uncertainty by resampling the same source clusters in both methods, keeping all families together. Keep translations of each command together. For other panels group by source row or Rust file. This quantifies sensitivity to the sampled text with the tokenizer set fixed.
- No new claim about seven proxy families, multimodal content, request serialization, cost prediction, or billing follows from these raw-text results.

## Timing

Only accept observed quiet intervals. Exclude all overlapping compilers and other Tocolo build-directory workers visible to the local monitor. Record whole-machine and estimated background load. A trial includes worker setup and checks for this purpose. Timing itself covers the in-memory Rust operation. Use three fresh processes, five randomized rounds per method per process, and medians of process medians. Keep the parallel-enabled reference and report the single-worker large-input control independently. Cold measurements include constructor, data loading where applicable, and first count in fresh processes. The operating system may cache files.

Record absolute workload costs and comparisons with Tocolo's exact budget check, batched counting, incremental recount, and a local approximate correction. An estimate by itself is unsuitable for enforcing a hard limit.

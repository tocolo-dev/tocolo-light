# Check the short-text rule on a second sample

This comparison follows the initial one-shot test and the signed lookup optimization. It must remain separate from those results. The repeat uses 5,139 different texts. [The manifest](replication.json) records their identities before counting. No fitting is allowed.

The new candidate is **tier**, with the following fixed behavior.

- Through 128 bytes, use the integer output of the packed six-byte method. This operation averages both possible pair alignments.
- On everything longer, use five with its original 32-byte sample blocks and length budgets. The runtime is a single monomorphization of the original counting loop.
- The two thresholds and all table coefficients are frozen. Verify equality with the corresponding component for every text. The implementation reuses the 16 MiB base, a 1 MiB correction and a 4 MiB tagged lookup for short inputs, plus the 16 MiB learned correction. It needs 37 MiB for one profile. There is no full-tokenizer fallback in this rule.

Compare with the two components, v3 Selective, Specialized, full Tocolo, and character and byte length divided by four. Use the original target of 5% weighted error and 10× warm counting speed against regular Tocolo. Share the exact same data across 19 independent profiles for error, timing four of those profiles on the same workload and count method as before. Report misses and uncertainty, including whether the extra detail is actually an improvement over five. Keep the thresholds fixed after seeing the new results.

Use new IDs for the multilingual commands and mixed text, preserving translations of the same command as one bootstrap cluster. Add 12 more languages. For the long documents draw from five other LongBench sources. For Rust use different crate archives. Retain whole texts, rejecting canonical duplicates and testing for long overlaps with the previous sets. The selected documents and code are new domains relative to the first draw. The repeated draws of command and mixed data come from the same archives as the first test.

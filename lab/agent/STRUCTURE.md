# Offline calibration for repeated delimiters

An error review of [the validation round](PACKET.md) found a large
overcount on a request containing long runs of short separators with
escaped line endings. The two renderings behave differently. Try a
general synthetic training family at zero extra runtime work. Use no
evaluation text, token counts, frequencies or sample positions for
the fit. Treat the existing development and validation cases as
exploratory for this study.

Generate tiles from every ASCII punctuation symbol, repeated 1 through
8, 12, 16, 24 or 32 times. Use no padding, one leading space, or a space
on either side. Try LF and CRLF line endings, with zero, one or two JSON
escapes. Repeat whole tiles to reach 1,024 bytes. Deduplicate and reject
identical examples from existing training and evaluation collections,
including [the transfer check](NONASCII.md). Obtain independent token
counts and verify every one against full Tocolo. Keep all texts local.

Start at [web444](WEB_FIT.md) and add the synthetic examples at weights
0, 1/256, 1/64, 1/16, 1/4 and 1, each divided by the text length in
bytes. Reuse both alignments, prior, loss, penalty and updates. Require
the zero-weight control to match every previous pack exactly. Keep a
common fit for all profiles. Check both directions of the worst error,
WAPE, p99, frequency of large errors and the average error in the worst
1% on the four earlier agent panels and validation. Include the full
scan to separate calibration and sampling effects.

A gain on one pathological request is insufficient. Examine possible
regressions on coding, ordinary search, non-ASCII search and short
inputs. Only consider a new fit for the final test if it improves
the validation maximum absolute error without increasing WAPE by more
than 0.05 percentage points on any of the three long workload groups
(earlier coding, earlier search, validation). No new runtime options
or changes to released packs.

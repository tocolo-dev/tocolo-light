# Does the coding-agent result hold on web search?

Use this new input source once to evaluate the 19 frozen dual-format
Pair128 packs. Do not train on these requests. This is an independent
source of agent text, with a different agent design and tools. Its
training split is used only for evaluation here.

## Inputs

Use [PolarSeeker/OpenSeeker-v1-Data](https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data)
at [conversion 4354b22](https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data/tree/4354b22a7f2119d668785c8a90e9eafcfaffbd7f/default/train).
Use only the last converted shard to limit transfer. Verify the digest
before reading. This is a convenience sample, with no guarantee of
coverage or representativeness. The input-only inventory found 345
distinct questions. For each question serialize the actual messages
with [the same compact JSON lines](traces.py) and end each request
just before an assistant reply. This counts all explicit text in the
data, irrespective of whether a provider would retain it. Never run
any commands or visit any URLs in these messages.

The last eight additions to histories of at least 65,536 JSON bytes
give 269 eligible questions. Remove exact duplicates of any of the
130,706 training inputs among the prefixes, additions and completed
requests, in both serializations. Take the first 128 eligible distinct
questions by SHA-256 of UTF-8 `Light-search/` followed by the question.
Keep the remaining questions unused for now. Test JSON and the same
messages [with literal content](language_cases.py). Do not select by
language, trajectory outcome, token counts or accuracy. Keep all
request contents, questions and per-example results local under target.

## What to test

Compare both the original and the fixed `all4-1` scores from
[the 19-profile study](FAMILIES.md). Use the same Rust code as in
that experiment. Measure WAPE on individual additions and separately
on final requests sampled once. Other comparisons include adding
bytes divided by four, estimating the prefix once and keeping a
running count, full Tocolo's regular, stream and default sampled
counts, and scanning every pair. For each profile verify every
boundary independently, including lengths over 128 KiB. Include any
reference disagreement. Measure raw token counts only.

Require at most 5% WAPE on growth and on the final sample for each
profile in both formats. Check whether both metrics improve over the
original fit on the 19-profile pool. Report large undercounts separately.
In particular test underestimates over 10% and those by at least 512
tokens. Evaluate [the same budget replay](risk.py) on the rolling
estimates with known and sampled seeds, and on sampled final totals.
Do not turn empirical margins into a promised bound. Compute paired
95% percentile intervals using 10,000 resamples by question, always
taking whole histories with all 19 profiles together. No timing or
energy claims are inferred from these texts.

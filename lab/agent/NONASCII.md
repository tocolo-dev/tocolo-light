# Independent transfer check for long multilingual search

The initial [search panels](SEARCH.md) and the new
[validation sample](RECHECK.md) have very different character mixes.
Test whether the gains observed on the first pair generalize to a new
set with a high proportion of multibyte UTF-8. Keep this check separate
from the unfiltered search test. Bytes outside ASCII are a selection
criterion, not a language or script detector.

Use only [OpenSeeker shard 5](https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data/blob/4354b22a7f2119d668785c8a90e9eafcfaffbd7f/default/train/0005.parquet).
Exclude questions and completed requests in shards 3 and 6. Apply
the same prefix, last eight steps, length and training exclusions as
[the search selection](RECHECK.md) with the additional training rows in
[the web fit](WEB_FIT.md) also excluded. Require at least 40% of bytes
in the complete JSON form to have the high bit set. Keep the first
eligible instance of a question, deduplicate completed requests and take
up to 512 questions in order of SHA-256 of `Light-utf8/` plus question.
Freeze the selection before any counts. In case of a small panel, keep
the cut unchanged and report the actual size. No development, tuning or
fitting on this sample. Select the new candidate before evaluating it
here. Check both renderings and all profiles as in [PACKET.md](PACKET.md).
Keep all raw material under the local ignored cache.

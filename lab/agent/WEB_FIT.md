# Can better calibration avoid the long-search overcounts?

The [development error probe](results/probe/errors.csv) shows two
effects. Sampling sometimes misses thousands of tokens. Even an
exhaustive scan still overestimates the two earlier search panels
by 2.70% in aggregate. Try to correct this latter effect *offline*.
No weights may be fitted using the agent evaluations, the protected
collections, the new validation counts or any of the locked test cases.

## Fresh training

Add only context fields from the training split of
[DuReader Robust](https://huggingface.co/datasets/PaddlePaddle/dureader_robust/tree/refs%2Fconvert%2Fparquet/plain_text/train).
Keep unique contexts between 513 and 65,536 UTF-8 bytes. Exclude
identical training or evaluation inputs, including each of the new
agent splits. Also try groups of eight such passages in deterministic
SHA-256 order, separated by blank lines. Keep groups no larger than
65,536 bytes. Check independently counted labels against full Tocolo
on every new item. Preserve the identity of each split in the
experiment metadata and keep all texts and research packs local.

Use the same two alignments, original prior, coordinate descent, rounding,
reference counts, loss and regularization as in [TAIL.md](TAIL.md).
Leave the 130,706 original rows unchanged. For the other training
rows the weights below are divided by the length in bytes. An omitted
group has weight zero. Keep every pair of tables at 128 KiB and preserve
all run handling and per-byte work. Do not specialize by profile,
length, language or input type when choosing which fit advances.

| Weight on CSAbstruct and CMRC | Weight on individual training contexts | Weight on grouped training contexts |
|---:|---:|---:|
| 0 | 0 | 0 |
| 4 | 0 | 0 |
| 1 | 1 | 0 |
| 4 | 1 | 0 |
| 4 | 4 | 0 |
| 1 | 1 | 1 |
| 4 | 1 | 4 |
| 4 | 4 | 4 |

Require the first two controls to reproduce the earlier files exactly
for all 19 profiles. Use the earlier development inputs to investigate
the remaining candidates together with sampling changes. Retain the
original one-shot and append estimates as controls. Lock a shortlist
and a decision rule before comparing with any new validation labels.
These experiments do not establish permission to redistribute weights.

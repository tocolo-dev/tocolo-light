# Can new passage training improve ordinary search estimates?

The [delimiter test](STRUCTURE.md) more than halved the worst overcount
in one layout. Even its exhaustive scan still has a positive aggregate
bias on search. Test a new training source to improve this bias and the
upper tail without pushing the lower tail further out. Do not use any
developer, validation or final examples for fitting.

Use the [SQuAD training split](https://huggingface.co/datasets/rajpurkar/squad/blob/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/train-00000-of-00001.parquet).
Use unique contexts with 513–65,536 UTF-8 bytes and the first question
and title for each. In addition to the context alone, try each source
as a question followed by its title, a Wikipedia link derived from the
title and the context. Keep one copy with literal newlines and one JSON
string representation. No tool execution or web requests based on the
data. Exclude exact matches against earlier calibration and evaluation
data, including the already reserved partitions. Verify each new label
on all profiles with full Tocolo and independent tokenizers. Retain
all input, labels and experimental packs locally.

Retain the original `web444` recipe and repeat the two promising
synthetic weights, 1/16 and 1. For each, train with new weights
(context, literal, JSON) of (0,0,0), (1,0,0), (4,0,0), (0,1,1),
(1,1,1) and (4,4,4). Use the previous length normalization,
alignments, optimizer and penalty. Require both controls to reproduce
[the previous tables](structure_fits.json) exactly. No changes to the
timed code. Use the same three long groups and earlier shorter coding
requests as development cases. Include the exhaustive score to
distinguish sampling noise from persistent bias. Track both tails,
percentage and token errors. Require improvements across groups, avoid
large undercounts and repeat the checks on prior natural-text sets
before considering a candidate. Keep the four fresh panels locked.

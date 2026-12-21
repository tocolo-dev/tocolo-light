# Does one indexed byte beat two?

Each normal two-byte lane costs a pair lookup, an integer multiplication
and a second lookup conditioned on the four-byte context. Instead try
one table indexed by the pair and a few bits of its right neighbor.
This is a first-pass speed experiment. Use only the development cases
and validation. Keep these packs separate from Pair128 and out of the
library. Do not substitute a pack silently.

## Design

Fit six tables per profile. A plain pair has 65,536 scores. Other
tables subdivide each entry by the low two bits, high two bits,
low three bits or high three bits of the next byte, or by the low two
bits of the XOR of that byte and its three-bit right shift. An index
in the low-bit versions needs only a mask. Check each lookup against
a second implementation. Keep groups of 16 input windows and allow
for one or two bytes of right context in addition to the two-byte
lane. Use the same integer normalization, ends, alignments and
stratification as [the earlier variants](PACKET.md).

Use the supervised rows and weights of the fixed
[variance control](variance_base.json) only. Use the low 64 KiB of
that pack, repeated over new contexts, as the starting point and
penalty prior. Use the same two alignments, 12 sweeps, coordinate
order, penalty and range as before, widening the permitted move from
16 to 32 of the 1/64 units to allow for the missing second lookup.
No variance penalty. Fit on training data only. No new reference
labels are needed.

Try the original budget, 24 and 32 KiB payloads at 32 bytes per
location and 16, 24 and 32 KiB at 16 bytes per location for inputs at
least 128 KiB long. Scale the budgets as before on shorter inputs.
Report full-scan and sample results on both prior coding groups,
earlier search and validation. Examine WAPE, p99, worst token errors
and the frequency of misses exceeding 5% in both directions. Time the
best plausible alternatives against two lookups under the same guard.
A speed win that gives back most of the accuracy gain is not sufficient
to advance the candidate to the locked test.

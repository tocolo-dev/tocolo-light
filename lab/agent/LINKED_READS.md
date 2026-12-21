# Check the selected read order as a linked Rust dependency

Only run if a conditional read order passes the [replication](ARRIVAL.md).
Freeze the choice before measuring the new binary. Use fresh inputs for
this head-to-head test. Link both the working Rust crate and the source
from `b5f41befe0d8e301f8a27d026a8d1f3e41d4eaa0` in a single caller.
Both are built with the experimental feature, no default features, the
same release flags and the same immutable `all4-1` coefficients.
Each measured process loads only its own estimator. Use the existing
first-pass harness without the byte-length baseline or inner parallelism.

Take 32 final coding requests (JSON positions 32–63), 32 fresh search
requests (second search panel, JSON positions 32–63) and a disjoint set
of 32 literal search requests (same panel, positions 64–95). All
positions are zero-based. These requests are previously labelled and
unused in the read-order tests. For smaller controls reuse the 256 B,
4 KiB and 64 KiB panels from the [size sweep](../cache/SCALE.md).
Require equal estimates for all 19 profiles, including the natural
requests' saved counts. Exercise both sides of each budget boundary
with synthetic UTF-8 inputs, including long runs, and verify sample size,
mode and family. All returned estimates must be unchanged.

Use the same four timed profiles, alternating order, 12 rotations
per comparison, 70 ms between processes and the same CPU guard. Record
first-pass latency and energy, second and third passes, returns after
memory pressure and sustained reuse. Require at least 15% median time
saved, six wins out of eight and no extra median energy on search.
On coding and the smaller controls separately, require no more than 5%
extra median time or energy. Use paired relative costs. Report a
sensitivity check for rotations with at most 10% background load.
Make no change to APIs, feature defaults, sample positions or bindings.

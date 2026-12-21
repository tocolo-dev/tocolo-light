# How much of the launch-order effect appears with identical code?

Use the linked test binary from [the last study](SCALED.md) without
rebuilding it. Call **before** twice in two fresh processes, with the
same input, profile, pack and worker command. Tag one A and one B, and
alternate which label goes first in 16 rotations. This isolates timing
variation from changes in code. It does not tell us the true energy
cost of the alternative scorer.

Use 256 bytes, 4 KiB, 64 KiB and the search JSON panel of that test
under all four timed profiles. Keep the identical 70 ms delay and
performance controls, for 256 rotations. Require the saved counts
every time. Report elapsed time, process energy, cycles and instructions
in each launch position. Report the decision statistic for the two
dummy labels, particularly the unsampled controls. Also check a
secondary statistic that takes the geometric mean of the two ratios
obtained by ranking A and B within each launch order separately.
Show this diagnostic on the stored [scaled comparison](results/scaled/order.csv)
too. These checks cannot change either earlier decision.

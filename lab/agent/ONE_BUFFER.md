# Can the grouped Rust loop also avoid copying its buffer twice?

The [longer sampling experiment](FILL.md) exposed a second copy in
the optimized macOS binary. The version of Pair128 at `479f0eb` also
has one 576-byte memcpy per group on this build. Fill the same storage
in place. Calculate byte offsets by multiplying by twice the unused
pair count, then clearing the low bit. This preserves integer positions.
Keep the same scoring loop, run handling, endpoints and read sizes.

Link the two versions independently with the same `all4-1` tables.
Use the [same balanced comparison](RECHECK.md) on all 14 groups and
four profiles, 16 rotations per comparison. Recheck all 27,911 counts
and metadata records. Compare the original implementation of grouped
reads to the single-buffer version. No change in accuracy is allowed.

Require at least 5% less median adjusted time on both wide inputs
and search, with 75% wins or better on each, and at most 5% extra
time on close inputs, unsampled controls and coding. Report any
energy increases over 10%. If the threshold is missed, keep the
first grouped loop. As with the earlier comparisons, all costs are
for this build on this machine.

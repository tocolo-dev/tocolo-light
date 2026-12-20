# Can a repetition warning prevent large undercounts?

Treat [the first three coding panels](../../docs/agent-counting.md) as
development data. Forty-nine of their 12,288 additions across distinct
references were underestimated by at least 512 tokens. Nine were also
under by more than 10%. Some were repeated build output from the same
issue. A single bad tool response can affect more than one tokenizer.

## Candidate rule

Check only complete additions of at least 16,384 bytes. Read a
four-byte window at each of 512 staggered positions and hash it into
a 256-bit set. Score as repetitive when at most 170 bits are set.
The selected method has the ID `spread16384_170` in the
[development screen](results/repetition.csv). The comparison rule flags
every turn of at least 16,384 bytes. Compare these with a direct check
for adjacent repeats in the development results.

The first rule flagged 10 of 3,072 input turns, including 29 of the
49 large misses and all nine severe misses across reference profiles.
The length rule flagged 90 turns, catching 48 large misses and all nine
severe misses. Some rules used the same selected turns for several
profiles. Treat these development results as a reason to test again.
Do not choose thresholds using the fourth set.

## Holdout

Select [128 more issues](warning.json) in the original deterministic
order. Exclude the first 384 issues and verify no identical final text
across panels. Keep all 1,024 turns for both accuracy and timing so a
rare flag cannot be missed by the timing subset. Use the original five
profiles. Before evaluating, require independent agreement of every
exact count and Tokenizers 1.0 ID sequence and verify the Rust warnings
and every fallback against a separate calculation.

Compare the original rolling estimate, a warning with no fallback,
two uses of an initialized exact Tocolo counter after a warning and two
controls. One control uses all new messages over the length threshold.
The other starts with an estimated history. Never assume a provider's
reported usage is an interchangeable seed.

* `replace` counts the entire flagged **addition** separately and adds
  it to the previous rounded estimate. Resume from the resulting count.
  It preserves any prior error and can miss cross-boundary merges.
* `restart` counts the entire flagged **request** and resumes from that
  exact count. This costs more. Later estimates can drift again.
* `length` uses the length threshold alone and replaces the addition.
  Compare to `replace` to isolate the value of the extra probes.
* `auto_restart` starts with a sampled history and otherwise follows
  `restart`. Compare with `auto`, also initialized from a sample.

This diagnostic concerns complete turns. Results for the fallback
policies are allowed to depend on how the caller splits the input.
Never claim that a warning marks every over-budget request.

## Criteria and timing

Report the fraction of flagged turns, bytes recounted, large and severe
undercounts caught and the largest remaining error. Require flags on
at most 1% of turns, detection of at least half of large misses and at
least 80% of severe misses across distinct profiles. Fewer than five
distinct issues with severe misses is too little evidence for a general
claim about severe misses. Check the benefit against the original
rolling estimate. Report pooled WAPE on additions and on resulting
requests, including the correction of earlier errors at restarts.

Use the [same guarded timing procedure](RESIDUAL.md), with all 128
sessions and 11 rotations on each of five profiles. Compare median time
and estimated process energy per update, including work on all flagged
turns. Report counter setup separately, including construction of a full
counter when the policy needs it. Require the same 5% WAPE and 10× speed
targets on every profile before recommending a policy and keep hard
limits exact. Check the warning overhead against the unmodified rolling
estimator. Require the median cost of the warning alone to be at most
10% extra update time. Additional exact work has its own cost.

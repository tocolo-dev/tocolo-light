# Sensitivity to which bytes the sampler happens to see

One 24 KiB layout had only four validation errors above 5%. Do small
changes of the sample locations preserve that result? A fixed sampler
can be lucky on any particular set. Keep the same raw text and target
counts and perturb only the sample coordinates offline.

Use the earlier coding, short coding, multibyte search and search
validation data. Include the original scorer and the two-lookup and
reduced-correction candidates from [the cost trial](CHALLENGE.md).
For the original coordinates and 15 additional schedules, add 8,192
times the schedule index to the input of the phase mixer, preserving
the mirrored pairs where applicable. Keep both renderings and all 19
profiles, and verify schedule zero against the compiled scorer results.
Keep the estimates comparable by using the same mixer shift across all
candidates in a repetition.

Report the median, minimum and maximum over schedules, plus every
schedule in a separate aggregate table. In particular, examine the
largest undercount, largest overcount, percentage error at the 99th
percentile, number of misses outside 5% and token-weighted error.
These are sensitivity ranges on shared data, not confidence intervals.
Do not pick a seed or change the deployed sample positions on this
basis. Any selected candidate uses schedule zero. Do not use the
held-back requests for this experiment.

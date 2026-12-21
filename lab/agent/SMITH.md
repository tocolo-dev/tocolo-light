# Check the accuracy choice on a second coding source

Only 37 [coding issues remain](recheck_cases.json) after earlier rounds.
Add a separate transfer check on tool-using [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories).
Use only the first tool shard at revision
`08e109b4a59eaeebf80e4675cd125d42e7ac99a4`. Neither success, agent
model, generated patch nor any measured result affects selection.

Exclude every repository owner already represented in the earlier
OpenHands calibration and coding tests, including the new 37 issues.
Compare owner strings case-insensitively. This limits direct overlap
without guaranteeing code or dependency independence. Restrict messages
to role, content, tool calls and tool call identifiers. As in the
[search study](SEARCH.md), serialize those fields in compact JSON and
also with the message body in plain text. Use the final request just
before the last assistant response. Include at least eight prior messages
from the assistant, and require at least 32 KiB in the complete JSON
request. Do not run commands, evaluate code or follow any links in the data.

Exclude exact training overlaps in each format on the prefix, the eight
updates and the two completed requests. Keep at most one eligible
trajectory per instance, in source order. Remove duplicate full texts.
Rank the resulting tasks by SHA-256 of `Light-smith/` plus the instance
identifier and use up to 512. Do not use them to select any candidate
or fit coefficients. Keep data local. Score all 19 profiles by raw
tokenizer counts once the choice for [the new test](RECHECK.md) is
frozen. Report this collection separately. Use the two renderings as
paired observations of a single issue.

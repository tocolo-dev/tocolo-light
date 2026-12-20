# Third evaluation, focused on short inputs

The first two samples and earlier panels are now development data. The [third manifest](short_inputs.json) was committed at `19212ee` before any counts on those texts. Select the implementation and parameters before computing the new labels. Do not fit or select another policy against these rows.

## Question

Can a small additional lookup for a known space-delimited segment improve multilingual command counts without losing the tenfold speed goal? Use the real Rust `experimental::Segmented` implementation as the primary candidate. A first segment can start without a space. Subsequent ones include the space. The name is a description of this boundary rule. It does not imply linguistic word segmentation.

Only the eight permitted calibration splits enter [the table generator](segment_fit.py). For a given tokenizer and segment learn the observed number of token starts. Require at least 90% agreement with the rounded mean among valid aligned observations. Retain one frequent segment per hash slot. The table stores a 24-bit tag and an eight-bit count. A tag collision can give a wrong estimate. The Mistral Legacy profile has no reliable span mask. It uses Five through the same fallback, verified by equality checks.

At most 128 bytes are eligible. Segments exceeding 16 bytes or without a recognized tag use the earlier Five score with both alignments and context across the segment boundary. Each overlapping prediction estimates token starts in a pair of neighboring byte positions. Preserve fractional scores until the end. Beyond 128 bytes every result must equal Five, including its large-input sampling policy. [File digests](segment_packs.json) bind each profile to its three tables. Nothing outside the experiment needs the packs.

## Checks

- Compare with Five, v3 Selective, byte and scalar counts divided by four, and regular Tocolo. The other experiments are a single alignment on misses (`stride`) and raising the lookup limit to 512 or 4,096 bytes (`long512`, `long4096`). These are secondary comparisons. The lab-only byte-by-byte scanner and independent bit-mask version must agree with the Rust implementation.
- Evaluate previously unused commands in 24 languages with a shared underlying command ID, held-out CLINC validation cases, short prompts from OpenAssistant with other conversation trees excluded, and a mixed panel from disjoint chat, forum and SQL IDs. Do not filter by length on the first two or on mixed text. OpenAssistant is limited to 128 UTF-8 bytes. Report how much changes if an input has no internal ASCII space.
- Use all 19 independent profiles for accuracy. Check the full counts against independent local references, and report per-profile weighted absolute error, the proportion of individual misses, absolute errors and worst cases. Use 4,000 paired bootstrap draws by underlying source ID, holding all translations and all profiles together. These panels are deliberately weighted toward short text.
- Time the four profiles in the earlier protocol. Report the fraction of the 16 matched workload and profile cases that are **both** at least 10× faster than exact counting and at most 5% WAPE. These targets apply to the measured workload, never a guarantee on an individual estimate. Reuse the quiet-CPU guard, with the same warm measurement procedure. Separately time fresh-process construction, weight loading and first count, ending before counter or buffer destruction.

# Follow-up after the fifth draw

The primary study in [PROTOCOL.md](PROTOCOL.md) stands on its own. Here
we test whether the same estimates can run faster and whether 128 KiB
of additional coefficients for large inputs pays off. This protocol
and the auxiliary coefficients are fixed before labeling draw six.
The [selection](transfer.py) and [input hashes](transfer.json) were
recorded at 5f4689b.

## Selection and methods

The development screen used the older short, replication and long-context
panels. The fifth draw motivated measuring additional mixtures of lengths.
No test, protected or development rows are used in a fit. The sixth draw
has 3,131 unused texts. It uses subsequent, disjoint ranges of source IDs
from the same UltraChat, forum and SQL archives, plus five different Rust
packages. The overlap check also covers all earlier draws. A short field
and a longer field of the same record cannot land in different panels.

* Chat contains 768 first turns through 128 bytes and 768 of 129–1,024
  bytes. Mixed contains 160 examples each of eight chat, forum and SQL
  fields. Code has 171 Rust files. Dialogues has 144 serialized chats
  over 4 KiB. These are raw strings. No chat template is added.
* Keep full Tocolo (regular) and the original Compact from fd0f221
  (compact). The shared-load variant (shared) derives two overlapping
  five-byte contexts from one eight-byte load and unrolls 16 scores
  per 32 bytes. It must agree with Compact on every string.
* Both alternatives below use the shared-load version through 512 bytes.
  The threshold is fixed because the smaller paths missed the 5% target
  on 129–512 byte development inputs. Above it, each uses the same
  original sampling offsets, all-run detection and integer rounding.
* The two-byte variant (pair) uses a 64 KiB raw pair table and one
  64 KiB four-byte correction for each two positions. These are its
  only lookup tables on the ordinary long path. The four-byte variant
  (quartet) adds two pair scores and one hashed correction per four
  positions, again from 128 KiB. It keeps the original estimates at
  the ends. Both have a total of 2.1875 MiB per profile plus the header.
  Fitting uses the full eligible calibration data after an initial screen.
  See [hashes](long_packs.json).

## Measurements and decision

Verify independent labels against full Tocolo for all 19 profiles. Report
WAPE by profile and panel, token tails and 4,000 paired bootstrap samples
as before. The statistical unit is a source text with its profiles kept
together. As in draw five, results are conditional on this sample mix.

Use the same setup, first, second, third, pressure, repeat and IPC controls
as in the first study with five methods, ten rotations of method order, four profiles and
four panels. Count only the first complete traversal after setup for the
primary latency. Also test isolated calls on the first 128 shuffled texts
of each panel, with 0, 8 and 32 MiB of unrelated reads before every call.
Use five method rotations, taking the median time per text before averaging
over texts. Record setup separately. Keep the same host guard and check
every timed result against the untimed counts.

Advance the shared-load change to experimental Compact only if it preserves
all outputs, saves at least 5% in the median of the 12 first-pass time
ratios (shared / compact) on mixed, code and dialogues, and has at most a
3% median slowdown on chat. Check pressure and repeated results as well.

For the two new scoring options, look for at least a 20% median saving
over Compact on those same 12 comparisons and WAPE of at most 5% on
each of the 76 profile-panel combinations. Review individual misses
and re-entry costs before recommending a policy. Keep both internal.
No binding, stable default or upstream change is part of this study.

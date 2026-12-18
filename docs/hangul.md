# Faster phrase matching with spaces in Korean

The [phrase experiment](lexicon.md) gave good estimates for Korean
commands but fell short of 10× speed on each of the six timed
families. Of 3,933 commands, 3,909 contained a space. The earlier
specialized loop assumed every character occupied three UTF-8 bytes.
One ordinary space was enough to send the whole input to the more
general character loop.

## Time and energy

**Choosing the loop by the final byte gave the best compromise.**
On the 3,933 short Korean commands it preserved **0.532% weighted
error** and cut the previous phrase scorer's time by a factor of
2.64. It used 44% of the CPU energy. Both costs fell for every
tokenizer. On 1,877 related sentences, this choice also reduced
both costs on all six timed families. Always trying two syllables
per iteration made those sentences slower.

| Korean commands | ns per call | CPU J per million | Speed vs regular | On target |
| --- | ---: | ---: | ---: | ---: |
| Selective | 28.2 | 0.213 | 20.9× | 9/19 |
| Earlier phrase scorer | 69.8 | 0.473 | 8.4× | 6/19 |
| Space or syllable | 32.0 | 0.226 | 18.4× | 17/19 |
| Variable step | 37.2 | 0.251 | 15.9× | 17/19 |
| Read following space | 34.6 | 0.239 | 16.8× | 17/19 |
| Two syllables | 24.9 | 0.200 | 23.4× | 18/19 |
| Include ASCII spans | 45.6 | 0.307 | 13.2× | 17/19 |
| **Choose by final byte** | **25.6** | **0.204** | **22.1×** | **18/19** |
| Regular Tocolo | 593.3 | 3.885 | 1× | — |

Selective had 4.47% weighted error on the same commands. Its
estimates differ from the phrase scorer's. The on-target column
counts families reaching both 10× speed and at most 5% weighted
error. The final-byte check missed only Mistral Legacy at 9.06×
speed and 0.09% error. The fastest variant also missed it at 9.31×.

| Other inputs and method | ns per call | CPU J per million | Speed vs regular | On target |
| --- | ---: | ---: | ---: | ---: |
| Sentences, earlier phrase scorer | 232.1 | 1.576 | 10.6× | 4/6 |
| Sentences, two syllables | 261.7 | 1.775 | 9.3× | 0/6 |
| Sentences, choose by final byte | 200.8 | 1.358 | 12.1× | 4/6 |
| Everyday, earlier phrase scorer | 258.2 | 1.918 | 19.1× | 6/6 |
| Everyday, two syllables | 259.9 | 1.932 | 19.0× | 6/6 |
| Everyday, choose by final byte | 259.9 | 1.930 | 19.0× | 6/6 |

The other two groups use o200k, Gemma 4, Llama 4, Qwen 4,
Mistral Legacy and MiniMax. On sentences, Gemma 4 and Mistral
Legacy still missed the speed target. On everyday inputs, where
the specialized loop never succeeded, the typical additional CPU
energy was about 0.5%. Such small differences can be timing noise.
For comparison with the [earlier six-family run](lexicon.md),
the previous phrase scorer took 71.3 ns on commands for those same
six families here. The final-byte check took 26.6 ns.

These are medians of warm, single-threaded Rust calls on an Apple
M5 Max. Ratios compare methods within a family before taking the
median. Each process ran five rounds targeting 100 ms for each
method. We used the median across rounds and then across three
processes. [CPU energy](energy.md) is the macOS estimate for the
worker process and excludes the rest of the computer. The exact
reference and original methods ran in the same executable.

## Which inputs can take the new path?

The [Rust code](../lab/hangul.rs) checks the first byte for a
possible precomposed Hangul syllable. It still checks the complete
character against the supported alphabet. We tried six ways of
processing the remaining text.

* **Space or syllable** handles a one-byte space or a three-byte
  character at each step. **Variable step** chooses the number of
  bytes and the table offset together.
* **Read following space** handles a syllable and one optional space
  before the next iteration. **Two syllables** can also read the
  next character immediately if there is no intervening space.
* **Include ASCII spans** lets the ordinary byte estimator handle
  punctuation and other ASCII fragments. A space before an uncovered
  fragment stays with that fragment. A single trailing space in
  an ASCII span gets its normal character price.
* **Choose by final byte** tries the mixed loop when the text ends
  in ASCII. On other endings it tries two syllables per iteration.

Each shortcut can reject a string. The ordinary mixed rule then
decides, including its handling of repeated runs. The first four
loops can only succeed on completely covered input with no adjacent
duplicate symbols. Six or more bytes imply at least two script
characters there. For the ASCII variant we also check the minimum
coverage, the proportion of spaces, and runs inside gaps. All six
paths keep the existing prices and longer discounts, including those
that span a space.

## What we checked

These are validation inputs from the earlier study. We used the
Korean results to choose the new code paths. On 112,467 inputs
and 19 tokenizer families, all six implementations preserved
every previous estimate, or 12,821,238 matching comparisons.
The worker also compared every successful shortcut with the old
result before applying any fallback.

| Input | Total | Read following space accepted | Choose by final byte accepted |
| --- | ---: | ---: | ---: |
| Korean commands | 3,933 | 3,776 | 3,778 |
| Related Korean sentences | 1,877 | 0 | 1,030 |
| Programming, SQL and translations | 42,343 | 1 | 1,055 |
| Earlier short commands and formatting | 24,275 | 443 | 443 |
| Everyday inputs | 13,169 | 0 | 0 |

The checks are in the [worker](../lab/hangul_bench.rs) and
[supervisor](../lab/hangul.py). This changes only an experimental
worker. It adds no new table or public mode.

[Aggregate results](hangul.json) · [Reproduction](../lab/POLICY.md#check-space-handling-in-korean)

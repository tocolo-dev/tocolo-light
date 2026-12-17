# Should a string of digits count like a row of zeros?

On [generated decimal strings](structure.md), the **two GLM families
undercounted by about 45%**. The other tokenizers got much closer.
Averaging them together hid most of the problem.

## The assumption

The existing preview recognizes certain repeated runs, including
arbitrary ASCII digits. It estimates the length of an all-digit run
from a probe of 768 zeros for that family. Many tokenizers group
digits in fixed widths. On GLM-4 and GLM-5 a varied sequence can
produce a very different number of tokens from a uniform one.

The [new rule](../lab/numbers.rs) keeps the per-byte shortcut for
a repeated digit in those two families and uses the normal scoring
loop for mixtures. A recurring nine, for example, has its own
calibration. The rule is applied to the bytes inspected by the mode.
A sampled scan can still miss a change hidden between windows.
Incremental counting and prepared fragments inspect every byte.

The change requires no new fitted coefficients. We applied it
only to the [private research build](../lab/numerals.py), leaving
each existing implementation available as a control. The next
[calibration experiment](confirm.md) tests the routing change
separately from learning new scores.

## Checks

The [input generator](../lab/number_inputs.py) covers identical
digits, random decimals, binary strings, leading zeros, repeated
cycles, consecutive integers and one separator inside a run. The
separator can be a space, punctuation or a multibyte scalar. Sizes
include 2,047, 2,048, 2,049, 4,095, 4,096 and 4,097 digits.

The [worker](../lab/number_bench.rs) checks four choices of split
for every input. It compares a streamed count, both ways to join
three prepared fragments, and insertion into a prepared template
with an unsampled scan. Fast and Balanced can diverge from these
counts once their one-shot budgets are exceeded. All comparisons
use valid UTF-8 splits. The [runner](../lab/number_benchmark.py)
also compares the new and frozen outputs for the unaffected families
and checks every regular Tocolo count with a second tokenizer.

## Results

All **21,451** regular counts agreed on 1,129 strings and 19 families.
Both modes gave unchanged estimates on all 17 unaffected families.
These are weighted absolute errors on the two affected families.
The original Balanced results were nearly identical across GLM-4
and GLM-5. Only the separator row differed at this precision.

| Generated input | Texts | Previous Balanced | New GLM-4 Fast | New GLM-4 Balanced | New GLM-5 Fast | New GLM-5 Balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random decimals | 152 | 45.14% | 0.76% | 0.71% | 0.76% | 0.73% |
| Single repeated digit | 220 | 28.54% | 0.02% | 0.02% | 0.02% | 0.02% |
| Random binary | 149 | 10.97% | 1.08% | 1.22% | 0.92% | 1.22% |
| Leading zeros | 152 | 35.41% | 0.66% | 0.75% | 0.68% | 0.78% |
| Repeated cycles | 152 | 45.13% | 3.94% | 4.13% | 3.95% | 4.15% |
| Consecutive integers | 152 | 42.49% | 3.02% | 3.03% | 3.03% | 3.04% |
| One separator | 152 | 8.36–8.37% | 0.68% | 0.69% | 0.70% | 0.71% |

The separator row is informative. In each GLM family 16 Fast estimates
and five Balanced estimates changed. All those inputs exceeded the
respective sample cap. When a window missed the separator, the old
rule could classify the entire string as a run of zeros. The new rule
can usually tell it is mixed from the digits alone. Repeated cycles
are the hardest of these probes. Treat these as controlled regression
tests, with no guarantee for arbitrary numbers.

[Aggregate data](numbers.json) · [Reproduction](../lab/README.md#decimal-digit-checks)

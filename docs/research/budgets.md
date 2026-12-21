# Would the text fit?

**Dividing by four can work when the decision is obvious.** On the
everyday inputs, using the character count put 96.9% of requests
on the right side of a 512-token limit. Among the requests within
25% of that limit, it got **one in three wrong**. Selective missed
3.18% of those close calls. Balanced missed 2.72%.

On each of four workloads, Selective made fewer wrong decisions than
either length rule within every one of the 19 tokenizer families.
This comparison uses each method on its own.

| Test and budget | Total decisions | Bytes ÷ 4 wrong | Characters ÷ 4 wrong | Fast wrong | Selective wrong | Balanced wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complex, 128 | 49,419 | 4,411 | 4,411 | 423 | 423 | 356 |
| Everyday, 512 | 250,211 | 6,693 | 7,803 | 602 | 555 | 475 |
| Documents, 8,192 | 15,808 | 1,315 | 2,744 | 304 | 215 | 216 |
| Long Chinese, 8,192 | 5,871 | 756 | 2,632 | 153 | 80 | 69 |

Lower weighted error need not mean fewer bad decisions. Balanced
had lower weighted error than Selective on the document mix.
Their wrong-decision totals differed by one case. Fast let 28
oversized inputs through on this test, fewer than either of the
other candidates, and turned away 276 that fit, many more than either.

### How much does an exact check buy?

With a 10% retry band, Selective made three wrong decisions on
the everyday set and one on the documents. On the same documents
the character heuristic still missed 2,359 times after checking
6.5% of its estimates exactly. Its largest false acceptance exceeded
the 8,192-token limit by 24,892 tokens.

| Selective at each budget | Exact checks | Share checked | Accepted too large | Rejected but fit |
| --- | ---: | ---: | ---: | ---: |
| Complex, 128 | 2,966 | 6.00% | 1 | 12 |
| Everyday, 512 | 6,948 | 2.78% | 0 | 3 |
| Documents, 8,192 | 1,531 | 9.68% | 1 | 0 |
| Long Chinese, 8,192 | 623 | 10.61% | 0 | 0 |

The document that got through was an English MultiFieldQA context
with 21,446 bytes. Its Mistral Legacy count was 8,311. Selective
returned 7,329, 44 tokens below the start of the retry band.
Fast returned 7,801 and Balanced 7,998, both triggering exact
checks. The two length heuristics each returned 5,362.

On this same document test a 5% band with Selective sent 809
cases to the exact path and left 28 mistakes. A 20% band sent
2,985 and left zero. The workload and the margin both matter.
Using 2,048 tokens as the budget instead, a 10% check still
left 15 mistakes on documents.

## How much time does the second count take?

Selective alone met the 10× throughput goal in each of the four
tests at the median of four families. Adding a 10% exact retry band
brought that down to 7.0–8.5×. The retry can cost orders of magnitude
more than the initial estimate. The tradeoff depends on the budget,
the texts that fall near it and the consequences of making a mistake.

| Test | Selective ns | With retries ns | Always exact ns | With retries vs exact | CPU J per million with retries | Always exact CPU J per million |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complex | 88.9 | 202 | 1,711 | 8.5× | 1.38 | 9.73 |
| Everyday | 192 | 761 | 5,432 | 7.0× | 4.91 | 32.73 |
| Documents | 1,793 | 50,194 | 356,638 | 7.1× | 317 | 2,589 |
| Long Chinese | 1,941 | 80,090 | 735,803 | 7.3× | 508 | 4,793 |

These timings and CPU energies come from four representative families.
The mistake counts above use all 19. Look at [single requests](latency.md)
as well. On documents a retry pushed Selective's 99th percentile from
7.73 µs to 1.08 ms. The median moved from 2.13 to 2.96 µs.

Even the cheapest first step can lose its speed advantage. On documents
with a 10% retry band, bytes divided by four took 51.5 µs on average
at the median family. Fast, Selective and Balanced each took between
50.2 and 51.3 µs. The exact calls dominate the cost in all four cases.

## What counts as a wrong decision

Suppose an application has reserved some tokens for text. A request
fits when the actual text count is at most that budget. Two mistakes
have different costs.

* An **oversized acceptance** lets a request through even though
  its input exceeds the limit.
* An **unnecessary rejection** sends a request that would fit to
  trimming, splitting or a more expensive model.

Average error alone cannot tell us how often those mistakes happen.
A large relative error can be immaterial on a tiny message. Even
a one-token miss can flip the decision at the limit. We report both
the overall error rate on decisions and a second rate restricted to
counts within 25% of the threshold using the exact answer. That
second view is for evaluation. The estimator never sees that label.

## Using a second opinion

One potential integration with regular Tocolo is to run an exact
count when the *estimate* is close to the limit. For example, with
a budget of 8,192 and a 10% band, an estimate of 7,373 through
9,011 inclusive triggers a second count. Values outside the band
keep the original estimate. A large underestimate can skip that
check entirely. This approach has no safety guarantee.

For a strict limit, count the full request with the actual tokenizer,
including message framing, tool definitions and media. The lab only
tests raw text. No production API, billing record, context size or
particular frequency of near-limit inputs is implied by this replay.

## Try different budgets

Run the [reader](../lab/budget_card.py) in the prepared checkout.
The estimates and results are saved locally as aggregates.

```sh
python3 lab/budget_card.py --test documents --band 0
python3 lab/budget_card.py --test documents --band 10
python3 lab/budget_card.py --test everyday --limit 512 --band 5
python3 lab/budget_card.py --test complex --limit 128 --band 20
```

The zero band uses the original estimate for every request. Each
other band uses an exact count within that percentage of the limit
on either side. The timing table appears for the measured cases only.

| Workload | Texts | Timed budget | Other budgets |
| --- | ---: | ---: | --- |
| [Math, API fragments and emoji](confirm.md) | 2,601 | 128 | 512 and 2,048 |
| [Everyday](policies.md) | 13,169 | 512 | 128 and 2,048 |
| [Intact documents](documents.md) | 832 | 8,192 | 2,048 and 32,768 |
| [Long Chinese contexts](policies.md) | 309 | 8,192 | 4,096 and 16,384 |

## Measurement and checks

These are validation scenarios on earlier inputs. Each input produces
one decision per tokenizer family for every rule, limit and band.
We use the same 19 families for mistake counts, with one vote per
input and family. Repeated decisions for the same text are correlated.
The band widths and limits are illustrative. No parameters were
fitted, and the two types of error receive equal weight in the total.

A [separate Rust benchmark](../lab/budget_bench.rs) directly measures
the original methods, each combined with a 10% retry rule, and regular
Tocolo. Each combined call evaluates its estimator and only then, if
necessary, tokenizes the same borrowed string. Timing that code matters.
Short and long requests can have different retry rates and very different
costs. Multiplying an overall retry rate by average exact time would
miss this effect.

The [audit](../lab/budget_report.py) independently reconstructs each
decision using the original predictions and reference counts. We check
the native worker's actual outputs against those reconstructed integers.
The [batch cost](energy.md) uses one Apple M5 Max and the median of
per-family measurements for o200k, Gemma 4, Llama 4 and Qwen 4.
Ratios are paired within a family before taking the median. CPU
joules are operating-system estimates. A second pass measures
[individual requests](latency.md) in shuffled order with a clock around
each call, including any exact retry.

[Aggregate results](budgets.json) · [Reproduction](../lab/POLICY.md#replay-raw-token-budgets)

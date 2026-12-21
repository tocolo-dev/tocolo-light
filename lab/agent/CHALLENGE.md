# Test the cost of the accuracy gains before choosing one method

Use the same three timing sets, 32 requests each, as [PACKET.md](PACKET.md).
Use the same launch guard, Williams order, 14 positions and four cost
profiles, reporting first traversal, 64 MiB pressure, steady reuse and
process counters. The 32 coding requests are all under 128 KiB. Only
four of 64 search requests are below it. This makes the split useful for
exploring costs but it cannot represent all coding or search requests.

* Keep the unchanged old and grouped loops as controls with the old
  weights, and the grouped loop with [new weights](variance_base.json).
* Compare [single lookups](ONE_LOOKUP.md) using the ordinary pair
  or the low three bits of the next byte. Use 1,536 16-byte payloads.
* Compare full corrections with 24 KiB in groups of 32, and 32 KiB
  in groups of 16 with mirrored phases. Also test [alternate corrections](ALTERNATE.md)
  on 24 KiB with ordinary phases and on 32 KiB with mirrored phases.
  Add the mirrored 32 KiB configuration with every fourth correction
  and an alternative 24 KiB variant with 32-byte windows and every
  second correction. The other configurations use 16-byte windows.
* Try the two full-correction variants and the alternating 32 KiB one
  with a small-input rule. Below 128 KiB use the grouped loop and
  original sampling budget with the same new coefficients. This is
  the existing boundary between two budgets. No classification by
  domain, model, code, language or validation errors.
* All payload sizes refer to large requests. For other sizes use the
  existing budget factors. Evaluate every scored configuration on
  prior data. Recheck all outputs against independent arithmetic.

Prefer a method meeting the [speed and error aims](PACKET.md) over a
small gain at just one point. Look at the largest shortfalls, 5% and
10% tails, coding and multibyte performance and costs after pressure.
An identical absolute token threshold has very different implications
on a small and a large request. Include both relative and absolute
figures. The final panels are not selection data.

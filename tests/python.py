"""Run against a locally installed wheel with python -I."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tocolo_light as light


def check(row):
    model, mode, hexdata, n, family, tokens, scored, total = row.split("\t")
    text = (bytes.fromhex(hexdata) if hexdata != "-" else b"") * int(n)
    counter = light.Estimator(model, mode)
    result = counter.estimate(text.decode())
    assert result == counter.estimate(text) == light.estimate(text, model, mode)
    assert result.tokens == int(tokens) == counter.tokens(text.decode())
    assert result.sampled_bytes == int(scored)
    assert result.total_bytes == int(total)
    assert result.sampled == (int(scored) < int(total))
    assert result.quality == "estimate" and result.method == "tocolo-light-v1"
    assert result.family == family and result.mode == mode


rows = (Path(__file__).parent / "contract.tsv").read_text().splitlines()
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(check, rows * 5))

for fn in [
    lambda: light.Estimator("unknown"),
    lambda: light.Estimator("o200k", "turbo"),
    lambda: light.estimate(b"abc\xff"),
    lambda: light.estimate("\ud800"),
    lambda: light.estimate(None),
    lambda: light.Estimator(None),
]:
    try:
        fn()
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("Invalid input accepted")

assert len(light.families()) == 26
assert light.estimate("hello world").tokens == 2
print(f"Python OK · {len(rows)} vectors")

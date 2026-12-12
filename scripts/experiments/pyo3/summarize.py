from collections import defaultdict
from pathlib import Path
from statistics import median

times = defaultdict(lambda: defaultdict(list))
for i in range(1, 4):
    for line in Path(f"trial-{i}.txt").read_text().splitlines():
        case, lang, n, ns = line.split()
        times[case][lang].append(float(ns))
for case, methods in times.items():
    assert all(len(v) == 36 for v in methods.values())
    values = [
        round(median(methods[lang]), 1)
        for lang in ("ctypes", "pyo3", "held")
        if lang in methods
    ]
    ratios = [a / b for a, b in zip(methods["ctypes"], methods["pyo3"])]
    print(
        case,
        values,
        "ratio",
        round(median(ratios), 3),
        "trials",
        [round(median(ratios[i : i + 12]), 3) for i in range(0, 36, 12)],
    )

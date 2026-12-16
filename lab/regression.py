"""Generate a small, redistributable accuracy guard using pinned exact counters."""

import argparse
import json
import os
import subprocess

from profiles import PROFILES, ROOT
from reference import oracle


def cases():
    yield from (ROOT / "lab/short.txt").read_text().splitlines()
    yield "Describe the steps for submitting a change and getting feedback from the team."
    yield "When I click a heading twice the list is still in descending order. Is the filter applied twice?"
    yield "Rewrite this in conversational English, using three sentences and no bullet points."
    yield "We took the train to the waterfront, rented bicycles for an hour, and walked back through the market."
    yield "We need a table comparing the expected and actual totals for each department. Put the dates in the first column."
    yield "SELECT p.name, SUM(v.units) AS volume FROM visits v JOIN places p ON p.id = v.place_id GROUP BY p.name;"
    yield "export const labels = items.filter(x => x.visible).map(({ id, name }) => [id, name.toLowerCase()]);"
    yield "fn increment(x: Option<u64>) -> u64 { x.map(|n| n.saturating_add(1)).unwrap_or_default() }"
    yield "def within_budget(text, limit=8192): return encoder.count(text) <= limit"
    yield '[{"id":591,"enabled":true,"host":"alpha"},{"id":131,"enabled":false,"host":"beta"}]'
    yield "2026-06-17T12:34:56.001Z INFO job=170244 batch=0254 duration=0.823s success=true"
    yield "https://example.org/search?q=token+counter&lang=en&page=2#examples"
    yield "今日は図書館が閉まっているので、明日の午後に行きましょう。"
    yield "从火车站到博物馆的路上，有哪些适合孩子们参观的地方？"
    yield "이 문서에서 가장 중요한 세 가지 사항을 정리해 주세요."
    yield "هل يمكنك توضيح الفرق بين المثالين في الفقرة الأخيرة؟"
    yield "عايزين نرتب الرحلة بدري عشان نلحق القطار."
    yield "กรุณาช่วยตรวจสอบเวลาเปิดทำการของห้องสมุดในวันเสาร์"
    yield "वरील परिच्छेदाचा अर्थ सोप्या शब्दांत स्पष्ट करा."
    yield "Can we localize the labels for English, español, 日本語 and 한국어 this week?"


def generate():
    routes = [r for r in PROFILES if r[2] == "exact"]
    texts = list(cases())
    payload = "".join(json.dumps(t) + "\n" for t in texts).encode()
    run = subprocess.run(
        oracle(routes),
        input=payload,
        check=True,
        capture_output=True,
        env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
    )
    header = "\t".join([r[0] for r in routes] + ["text"])
    lines = [header]
    for text, counts in zip(texts, run.stdout.decode().splitlines(), strict=True):
        if "\t" in text or "\n" in text:
            raise ValueError("Fixtures must be one line")
        lines.append(counts + "\t" + text)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT / "tests/accuracy.tsv"
    rows = generate()
    if args.check:
        if target.read_text() != rows:
            raise SystemExit("Reference counts changed")
    else:
        target.write_text(rows)

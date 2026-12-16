"""Attach exact local reference counts only to the original, unedited examples."""

import argparse
import json
import os
import subprocess

from profiles import PROFILES, ROOT
from reference import oracle

SAMPLES = {
    "Prompt": """I’m planning a weekend train trip with three friends. Compare the options below and recommend a route that gets us in before noon on Saturday.

Route A   07:45 → 10:50   $68.00 per person
Route B   08:20 → 11:35   $54.50 per person
Route C   09:10 → 12:35   $42.00 per person

Include the total fare for four people. End with a short message I can send to the group in Spanish.""",
    "Code": """from collections import Counter


def popular_routes(trips, minimum=3):
    routes = Counter(
        (trip["origin"], trip["destination"])
        for trip in trips
        if trip.get("status") == "confirmed"
    )
    return [
        {"route": f"{a} → {b}", "rides": count}
        for (a, b), count in routes.most_common()
        if count >= minimum
    ]""",
    "JSON": json.dumps(
        {
            "currency": "USD",
            "resultCount": 3,
            "trips": [
                {"id": 1021, "depart": "07:45", "arrive": "10:50", "price": 68.00},
                {"id": 1022, "depart": "08:20", "arrive": "11:35", "price": 54.50},
                {"id": 1023, "depart": "09:10", "arrive": "12:35", "price": 42.00},
            ],
            "filters": {"refundable": True, "maxTransfers": 1},
        },
        indent=2,
    ),
    "Languages": """Where is the nearest train station?
¿Dónde está la estación de tren más cercana?
Où se trouve la gare la plus proche ?
最寄りの駅はどこですか？
가장 가까운 기차역이 어디인가요?
最近的火车站在哪里？
أين تقع أقرب محطة قطار؟
Ближайшая железнодорожная станция далеко?
सबसे नज़दीकी रेलवे स्टेशन कहाँ है?
สถานีรถไฟที่ใกล้ที่สุดอยู่ที่ไหน""",
    "Long log": "\n".join(
        f"2026-05-{1 + i // 24:02}T{i % 24:02}:{i * 7 % 60:02}:12Z  GET /trips/{3502 + i}?seats={1 + i % 5}  {503 if i % 19 == 0 else 200}  {33 + i * 31 % 570}ms"
        for i in range(160)
    ),
}


def build():
    profiles = [p for p in PROFILES if p[2] == "exact"]
    payload = "".join(json.dumps(s) + "\n" for s in SAMPLES.values()).encode()
    proc = subprocess.run(
        oracle(profiles),
        input=payload,
        check=True,
        capture_output=True,
        env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
    )
    rows = []
    for (label, text), line in zip(
        SAMPLES.items(), proc.stdout.splitlines(), strict=True
    ):
        references = dict(
            zip([q[0] for q in profiles], map(int, line.split()), strict=True)
        )
        rows.append({"label": label, "text": text, "references": references})
    return json.dumps(rows, ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = ROOT / "examples/samples.json"
    content = build()
    if args.check:
        if output.read_text() != content:
            raise ValueError("Examples changed")
    else:
        output.write_text(content)

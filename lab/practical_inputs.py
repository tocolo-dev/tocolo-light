"""Independent software, SQL, abstract and structured output texts for final comparisons."""

import json

import pyarrow.parquet as pq
from app_inputs import DATA, LAB
from transfer_inputs import TEST as PREVIOUS
from transfer_inputs import previous
from v2_holdout import build, checked

SOURCE = "practical12"
FILES = {
    "swe.parquet": "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd",
    "sql.parquet": "c3e2a46303899a2d4afe3f6a3a62e59f8d589f241b3cbfb52356479b1f054888",
    "science.parquet": "243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
    "hermes.json": "7343a1ce0b3c1e894978fc15bb79c695a925f835c91a81786bf59e7379eb5da2",
}


def exclude():
    yield from previous()
    with (LAB / PREVIOUS / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def path(name):
    return checked(DATA / "practical" / name, FILES[name])


def cases():
    # The third field in groups.json identifies a source row so that
    # resampling keeps related texts together. It never enters the fit.
    for stem, size, fields in (
        ("swe", 500, ("problem_statement", "patch", "test_patch")),
        ("sql", 1034, ("question", "query")),
        ("science", 5183, ("title", "text")),
    ):
        table = pq.read_table(path(stem + ".parquet"), columns=list(fields))
        assert len(table) == size
        for j, item in enumerate(table.to_pylist()):
            for col in fields:
                yield stem + "_" + col, j, item[col]
    data = json.loads(path("hermes.json").read_bytes())
    assert len(data) == 1342
    for j, row in enumerate(data):
        system, prompt, output = row["conversations"]
        assert [system["from"], prompt["from"], output["from"]] == [
            "system",
            "human",
            "gpt",
        ]
        # Use the actual JSON text, excluding the repeated system instruction.
        json.loads(row["schema"])
        json.loads(output["value"])
        yield "hermes_schema", j, row["schema"]
        yield "hermes_prompt", j, prompt["value"]
        yield "hermes_output", j, output["value"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((SOURCE,), (cases,), exclude)

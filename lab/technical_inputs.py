"""Add public paper titles and synthetic table definitions to calibration only."""

import json
import random

from app_inputs import DATA
from query_inputs import FIELDS, LAB, TABLES, VALUES
from query_test_inputs import TEST
from query_test_inputs import exclude as prior
from v2_holdout import build, checked

TRAIN = "technical14"
PAPERS = "b0e3ef40b32cf3caaf12024650c90f7dc6677bd977a5ecb4d83da884730f9d69"


def exclude():
    yield from prior()
    with (LAB / TEST / "texts.jsonl").open() as stream:
        yield from map(json.loads, stream)


def schema(rng):
    """Artificial text only. No interpretation as SQL, no connection to a database."""
    pick = rng.choice
    case = pick((str.upper, str.upper, str.lower, str.title))
    names = pick((str.lower, str.lower, str.title, str.upper))
    quote = pick(("", "", "", '"', "\x60"))
    pad = pick((" ", " ", ""))
    line = pick((" ", "\n", "\n\n"))
    comma = pick((", ", ", ", ",", ",\n  "))
    table = quote + names(pick(TABLES)) + quote
    types = [
        ("INT", "INTEGER", "BIGINT"),
        ("TEXT", "VARCHAR(80)", "CHAR(32)", "VARCHAR(255)"),
        ("FLOAT", "DOUBLE", "DECIMAL(10,2)", "REAL"),
        ("DATE", "TIMESTAMP"),
    ]
    fields = rng.sample(FIELDS, rng.randrange(2, 9))
    layout = [0] + rng.choices(range(4), [4, 4, 2, 1], k=len(fields) - 1)
    columns = [quote + names(x) + quote for x in fields]
    declarations = []
    for i, (col, kind) in enumerate(zip(columns, layout, strict=True)):
        mod = pick(("", " PRIMARY KEY")) if not i else pick(("", "", " NOT NULL"))
        declarations.append(col + " " + case(pick(types[kind]) + mod))
    create = case("create table ") + table + pad + "(" + comma.join(declarations) + ");"

    def value(k):
        if k == 0:
            return str(rng.randrange(100_000))
        if k == 1:
            val = pick(VALUES + TABLES + FIELDS)
            return "'" + pick((val, val.title(), val.upper())) + "'"
        if k == 2:
            return f"{rng.random() * 100:.2f}"
        return f"'{rng.randrange(1970, 2050)}-{rng.randrange(1, 13):02}-{rng.randrange(1, 29):02}'"

    prefix = case("insert into ") + table
    if rng.randrange(2):
        prefix += pad + "(" + comma.join(columns) + ")"
    rows = [
        "(" + comma.join(map(value, layout)) + ")" for _ in range(rng.randint(1, 5))
    ]
    insert = prefix + case(" values") + pad + comma.join(rows) + ";"
    return pick((create, insert, create + line + insert, create + line + insert))


def cases():
    raw = json.loads(checked(DATA / "new/papers.json", PAPERS).read_bytes())
    assert len(raw) == 21491
    for item in raw:
        yield "technical", "title", item["title"]
    rng = random.Random(467138)
    for _ in range(14000):
        yield "technical", "schema", schema(rng)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((TRAIN,), (cases,), exclude)

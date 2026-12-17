"""Generate read-only, artificial SQL statements for calibration. No database access."""

import json
import random

from practical_inputs import LAB
from practical_inputs import SOURCE as LAST
from practical_inputs import exclude as previous
from v2_holdout import build

TRAIN = "queries13"
TABLES = [
    "catalog",
    "bin",
    "shelf",
    "order_line",
    "play",
    "album",
    "track",
    "ticket",
    "concert",
    "seat",
    "store",
    "site",
    "chart",
    "chart_item",
    "delivery",
    "package",
    "route",
    "event",
    "team",
    "member",
    "city",
    "collection",
    "owner",
    "product",
    "author",
    "review",
    "note",
    "chapter",
    "publisher",
    "rating",
    "genre",
    "bicycle",
    "station",
    "stop",
    "trip",
    "booking",
    "vehicle",
    "zone",
    "forecast",
    "sample",
    "meter",
    "value_log",
]
FIELDS = [
    "name",
    "id",
    "amount",
    "day",
    "title",
    "cost",
    "quantity",
    "label",
    "type",
    "rank",
    "owner",
    "number",
    "year",
    "date",
    "minute",
    "category",
    "rating",
    "status",
    "start_time",
    "code",
    "active",
    "distance",
    "capacity",
    "priority",
    "total",
    "postal_code",
    "price",
    "duration",
    "size",
    "created_at",
]
VALUES = [
    "north",
    "south",
    "east",
    "west",
    "red",
    "blue",
    "local",
    "paper",
    "adult",
    "onyx",
    "digital",
]


def protected():
    yield from previous()
    with (LAB / LAST / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def query(rng):
    """Vary layout, joins, casing and names independently of all evaluation rows."""
    pick = rng.choice
    case = pick((str.upper, str.upper, str.lower, str.upper, str.title))
    style = pick(("snake", "snake", "title", "camel", "upper"))
    quote = pick(("", "", "", "", '"', "\x60"))
    comma = pick((", ", ", ", ",", " , "))
    space = pick((" ", " ", " ", "\n", "\n  "))
    pad = pick((" ", " ", ""))
    name1, name2 = rng.sample(TABLES, 2)
    a, b = rng.sample(FIELDS, 2)

    def ident(s):
        if style == "camel":
            head, *tail = s.split("_")
            s = head + "".join(word.title() for word in tail)
        elif style == "title":
            s = s.title()
        elif style == "upper":
            s = s.upper()
        return quote + s + quote

    joined = rng.random() < 0.42
    l, r = pick((("a", "b"), ("t1", "t2"), ("T1", "T2"), ("x", "y")))
    select = ident(a)
    value = ident(b)
    source = ident(name1)
    if joined:
        join = case(pick(("join", "join", "left join", "inner join")))
        use = pick((" ", " " + case("as") + " "))
        source += use + l + space + join + " " + ident(name2) + use + r
        cond = f"{l}.{ident(name2 + '_id')}{pad}={pad}{r}.{ident('id')}"
        source += " " + case("on") + " " + cond
        select = l + "." + select
        value = r + "." + value

    grouped = rng.random() < 0.38
    aggregate = case(pick(("count", "min", "max", "sum", "avg")))
    operand = pick(("*", value)) if aggregate.lower() == "count" else value
    total = aggregate + "(" + operand + ")"
    columns = (
        select + comma + total
        if grouped
        else pick(("*", total, select, select + comma + value))
    )
    clauses = [
        case(pick(("select", "select", "select", "select distinct"))) + " " + columns,
        case("from") + " " + source,
    ]
    if rng.random() < 0.7:
        num = str(rng.choice((rng.randrange(1, 100), rng.randrange(1990, 2030))))
        rhs = pick((num, num, "'" + pick(VALUES) + "'", "?"))
        op = pick(("=", "=", ">=", ">", "<", "<>", "!="))
        clauses.append(case("where") + " " + value + pad + op + pad + rhs)
    if grouped:
        clauses.append(case("group by") + " " + select)
        if rng.random() < 0.3:
            clauses.append(case("having") + " " + total + pad + ">" + pad + "1")
    if rng.random() < 0.38:
        key = total if grouped or total == columns else select
        clauses.append(case("order by") + " " + key + case(pick((" desc", " asc", ""))))
        if rng.random() < 0.7:
            clauses.append(case("limit") + " " + pick(("1", "5", "10", "20", "100")))
    return space.join(clauses) + pick((";", "", "", ""))


def generated():
    rng = random.Random(622701)
    for _ in range(24000):
        yield "query", "synthetic", query(rng)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((TRAIN,), (generated,), protected)

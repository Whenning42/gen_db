from __future__ import annotations

import random
import re
import sqlite3
from pathlib import Path

from gen_db.query_generation.query_format import generate_query
from gen_db.query_generation.query_gen import Schema, sample_query


def parse_schema_text(schema_txt: str) -> dict[str, list[str]]:
    tables = {}
    for match in re.finditer(
        r'<table name="(\w+)">\s*(.*?)\s*</table', schema_txt, re.DOTALL
    ):
        name = match.group(1)
        cols = [c.strip() for c in match.group(2).split(",") if c.strip()]
        tables[name] = cols
    return tables


if __name__ == "__main__":
    with open("out/tmp_schema.txt") as f:
        schema_txt = f.read()

    schema = Schema(
        tables=parse_schema_text(schema_txt),
        joinable_fields=[
            [
                "cities.id",
                "companies.city",
                "people.work_city",
                "products.made_in",
                "orders.bought_in",
            ],
            [
                "companies.id",
                "people.employer",
                "products.manufacturer",
                "products.supplier",
                "orders.retailer",
            ],
            [
                "people.id",
                "people.friend",
                "orders.buyer",
                "orders.sales_person",
            ],
            [
                "products.id",
                "products.designer",
                "orders.product",
            ],
        ],
    )

    queries = []
    for i in range(10):
        random.seed(i)
        q = sample_query(5, 5, schema, 0.3, 0.3)
        queries.append(generate_query(q))

    def format_results(cursor, results):
        out = ""
        cols = [d[0] for d in cur.description]
        out += ", ".join(cols) + "\n"
        lines = ["|".join([str(v) for v in l]) for l in results]
        out += "\n".join(lines)
        return out

    db = Path("out/tmp.db")
    assert db.exists()
    con = sqlite3.connect(db)
    for i, q in enumerate(queries):
        cur = con.execute(q)
        results = cur.fetchall()
        print(
            f"Query {i} gave {len(results)} results, is length: {len(format_results(cur, results)):_}."
        )

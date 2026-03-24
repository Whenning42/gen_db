from __future__ import annotations

import random
import re

from gen_db.query_generation.query_gen import Schema, sample_query
from gen_db.query_generation.query_format import generate_query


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
                "companies.city_id",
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

    for i in range(1):
        random.seed(i)
        q = sample_query(3, 3, schema, 0.3, 0.3)
        print(generate_query(q))
        print()

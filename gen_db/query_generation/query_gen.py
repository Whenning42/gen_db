from __future__ import annotations

import itertools
import random
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class JoinSpec:
    table_a: str
    col_a: str
    table_b: str
    col_b: str


class Schema:
    def __init__(self, tables: dict[str, list[str]], joinable_fields: list[list[str]]):
        self._tables = []
        self._table_columns = {}
        for t, cols in tables.items():
            self._tables.append(t)
            self._table_columns[t] = cols

        self._joinables: dict[str, list[JoinSpec]] = defaultdict(list)
        for field in joinable_fields:
            for a, b in itertools.product(field, field):
                if a == b:
                    continue

                table_a, col_a = a.split(".")
                table_b, col_b = b.split(".")
                if table_a not in tables:
                    raise ValueError(f"Unknown table: {table_a}")
                if table_b not in tables:
                    raise ValueError(f"Unknown table: {table_b}")

                join_a = JoinSpec(table_a, col_a, table_b, col_b)
                self._joinables[table_a].append(join_a)
                join_b = JoinSpec(table_b, col_b, table_a, col_a)
                self._joinables[table_b].append(join_b)

    def tables(self) -> list[str]:
        return self._tables

    def columns(self, table: str) -> list[str]:
        return self._table_columns[table]

    def joinables(self, table_a: str, table_b: str | None = None) -> list[JoinSpec]:
        if table_b is None:
            return self._joinables[table_a]

        ret = []
        for join in self._joinables[table_a]:
            if table_b != join.table_b:
                continue
            ret.append(join)
        return ret


node_uuid = 0


def full_col_name(table: str, table_uuid: int, col: str):
    return f"{table}_{col}_{table_uuid:02d}"


class Node:
    def __init__(
        self,
        parent_a: Node | None,
        parent_b: Node | None,
        col_a: str | None,
        col_b: str | None,
        table_literal: str | None,
        children: list[Node],
        depth: int,
        schema: Schema,
    ):
        global node_uuid
        self._parent_a = parent_a
        self._parent_b = parent_b
        self._col_a = col_a
        self._col_b = col_b
        self._table_literal = table_literal
        self._uuid = node_uuid
        node_uuid += 1
        self._children = children
        self._depth = depth

        # TODO: Populate output and renamed columns.
        self._schema = schema
        self._renamed_columns = {}
        self._output_columns = set()
        if table_literal is not None:
            # Literal case
            for col in schema.columns(table_literal):
                self._renamed_columns[col] = full_col_name(
                    table_literal, self._uuid, col
                )
        else:
            # Join case
            assert parent_a is not None and parent_b is not None
            self._output_columns = parent_a._output_columns | parent_b._output_columns

    def assign(self, other: Node):
        self._parent_a = other._parent_a
        self._parent_b = other._parent_b
        self._col_a = other._col_a
        self._col_b = other._col_b
        self._table_literal = other._table_literal
        self._children = other._children
        self._depth = other._depth

    def is_literal(self) -> bool:
        return self._table_literal is not None

    def literal(self) -> str:
        assert self._table_literal is not None
        return self._table_literal

    def parent_a(self) -> Node:
        assert self._parent_a is not None
        return self._parent_a

    def parent_b(self) -> Node:
        assert self._parent_b is not None
        return self._parent_b

    def update_parent(self, old_parent: Node, new_parent: Node):
        assert self._parent_a is old_parent or self._parent_b is old_parent
        if self._parent_a is old_parent:
            self._parent_a = new_parent
        if self._parent_b is old_parent:
            self._parent_b = new_parent

    def children(self) -> list[Node]:
        return self._children

    def depth(self) -> int:
        return self._depth

    @staticmethod
    def make_literal(
        table: str, children: list[Node], depth: int, schema: Schema
    ) -> Node:
        return Node(None, None, None, None, table, children, depth, schema)

    @staticmethod
    def make_join(
        a: Node, b: Node, col_a: str, col_b: str, children: list[Node], depth: int
    ) -> Node:
        return Node(
            a,
            b,
            col_a,
            col_b,
            None,
            children,
            depth,
            schema=a._schema,
        )

    @staticmethod
    def unary_grow(n: Node, join: JoinSpec) -> tuple[Node, Node]:
        # Given a self node `s` and two tables to join (a, b) via `join`,
        # performs this graph update (parenthesis denote inputs/outputs):
        #
        #               (a)   (b)
        #                 \   /
        #  (n)    y   ->    n     y
        #    \   /           \   /
        #      z               z
        #

        assert join.table_a == n._table_literal
        assert n._table_literal is not None

        a = Node.make_literal(
            n._table_literal, children=[n], depth=n.depth() + 1, schema=n._schema
        )
        b = Node.make_literal(
            join.table_b, children=[n], depth=n.depth() + 1, schema=n._schema
        )

        n._parent_a = a
        n._parent_b = b
        n._col_a = full_col_name(join.table_a, a._uuid, join.col_a)
        n._col_b = full_col_name(join.table_b, b._uuid, join.col_b)
        n._table_literal = None

        a._uuid, n._uuid = n._uuid, a._uuid
        return a, b

    @staticmethod
    def binary_grow(a: Node, b: Node, join: JoinSpec):
        # Given two joinable nodes `a` and `b` and a join spec for the two nodes
        # replaces the two nodes in the join DAG with the CTE representing their
        # join.
        #
        # This operation looks like this (parenthesis denote inputs/outputs):
        #
        #                              a     b
        #                               \   /
        #   w   (a)  (b)    y   ->   w   (n)   y
        #    \ /       \   /          \  / \  /
        #     x          z             x     z
        #

        n = Node.make_join(
            a,
            b,
            join.col_a,
            join.col_b,
            a.children() + b.children(),
            max(a.depth(), b.depth()),
        )

        for child in a.children():
            child.update_parent(a, n)
        for child in b.children():
            child.update_parent(b, n)
        a._children = [n]
        b._children = [n]

        a._depth += 1
        b._depth += 1

        return n


def sample_binary_join(
    active: list[Node], schema: Schema
) -> tuple[Node, Node, JoinSpec] | None:
    def shuffled(l):
        return random.sample(l, len(l))

    pairs = itertools.product(active, shuffled(active))
    for a, b in pairs:
        if a is b:
            continue

        # Skip sibling nodes that can lead to degenerate queries.
        if len(set(a.children()).intersection(set(b.children()))) > 0:
            continue

        possible_joins = schema.joinables(a.literal(), b.literal())
        if len(possible_joins) > 0:
            return a, b, random.choice(possible_joins)
    return None


def update_active(case: str, active: list[Node], a: Node, b: Node, fan_out: bool):
    if case == "binary_grow":
        assert a in active
        assert b in active
        if random.random() > 0.5:
            a, b = b, a
        if not fan_out:
            active.remove(b)

    elif case == "unary_grow":
        if random.random() > 0.5:
            a, b = b, a
        active.append(a)
        if fan_out:
            active.append(b)

    else:
        raise ValueError(f"Unknown update_active case: {case}")


def sample_query(
    max_depth: int, max_count: int, schema: Schema, p_fan_out=0.3, p_fan_in=0.3
):
    root = Node.make_literal(
        random.choice(schema.tables()), children=[], depth=1, schema=schema
    )
    active = [root]
    count = 1
    depth = 1

    NUM_RETRIES = 10
    retries = NUM_RETRIES
    while retries > 0:
        fan_out = random.random() < p_fan_out
        fan_in = random.random() < p_fan_in

        # Note: We only generate CTE's with a fan-in of two, we can only
        # generate queries where CTEs are used at most two times. This is a fine
        # limitation for our needs.
        if fan_in and len(active) > 1:  # Binary grow case
            ret = sample_binary_join(active, schema)
            if ret is None:
                retries -= 1
                continue
            a, b, join_spec = ret

            _ = Node.binary_grow(a, b, join_spec)
            update_active("binary_grow", active, a, b, fan_out)
            depth = max(depth, a.depth(), b.depth())
            count += 1

        else:  # Unary grow case
            n = random.choice(active)
            possible_joins = schema.joinables(n.literal())
            if len(possible_joins) == 0:
                retries -= 1
                continue

            active.remove(n)
            a, b = Node.unary_grow(n, random.choice(possible_joins))
            update_active("unary_grow", active, a, b, fan_out)
            depth = max(a.depth(), b.depth())
            count += 1

        retries = NUM_RETRIES
        if count == max_count or depth == max_depth:
            break
    return root


def format_query(n: Node, indent: int = 0) -> str:
    prefix = "  " * indent
    if n.is_literal():
        return f"{prefix}{n.literal()}"

    lines = [
        f"{prefix}JOIN ON {n._col_a} = {n._col_b}",
        format_query(n.parent_a(), indent + 1),
        format_query(n.parent_b(), indent + 1),
    ]
    return "\n".join(lines)


def _format_renames(table: str, n: Node) -> str:
    return ",\n".join([f"{table}.{k} AS {v}" for k, v in n._renamed_columns.items()])


def render_table(n: Node, prefix: str):
    if n.is_literal():
        sel_str = f"""SELECT
{textwrap.indent(_format_renames(n.literal(), n), " ")}
FROM {n.literal()}"""

    else:
        a_name = f"table_{n.parent_a()._uuid}"
        b_name = f"table_{n.parent_b()._uuid}"
        sel_str = f"""SELECT a.*, b.*
FROM {a_name} AS a
JOIN {b_name} AS b
    ON a.{n._col_a} == b.{n._col_b}"""

    return textwrap.indent(sel_str, prefix)


def _build_ctes(n: Node) -> str:
    out = ""
    if not n.is_literal():
        out += _build_ctes(n.parent_a())
        out += _build_ctes(n.parent_b())

    table_name = f"table_{n._uuid}"

    with_str = f"""  {table_name} AS (
{render_table(n, '    ')}
  ),
"""
    return out + with_str


def generate_query(n: Node) -> str:
    cte = ""
    if not n.is_literal():
        cte += f"WITH\n{_build_ctes(n)[:-2]}"

    table_name = f"table_{n._uuid}"
    return f"""{cte}\nSELECT * FROM {table_name};"""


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

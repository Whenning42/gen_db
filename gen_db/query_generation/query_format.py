from __future__ import annotations

import textwrap

from gen_db.query_generation.query_gen import Node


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


def _build_ctes(n: Node, visited: set) -> str:
    if n in visited:
        return ""
    visited.add(n)

    out = ""
    if not n.is_literal():
        out += _build_ctes(n.parent_a(), visited)
        out += _build_ctes(n.parent_b(), visited)

    table_name = f"table_{n._uuid}"

    with_str = f"""  {table_name} AS (
{render_table(n, '    ')}
  ),
"""
    return out + with_str


def generate_query(n: Node) -> str:
    cte = ""
    if not n.is_literal():
        cte += f"WITH\n{_build_ctes(n, set())[:-2]}"

    table_name = f"table_{n._uuid}"
    return f"""{cte}\nSELECT * FROM {table_name};"""

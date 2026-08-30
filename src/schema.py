"""Turn a live database into compact, LLM-readable schema context.

The single biggest quality lever in text-to-SQL is what the model knows about
the database before it writes a token. We give it three things:

* **Structure** — tables, columns, types, primary keys.
* **Join paths** — foreign keys, rendered as arrows, so the model doesn't have
  to guess how `Track` reaches `Genre`.
* **Vocabulary** — the actual distinct values of low-cardinality text columns.
  This is what stops `WHERE Country = 'BR'` when the column really holds
  `'Brazil'`.

The context is built once per session and reused for every question, so the
introspection cost is paid at startup, never per query.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from .utils import query_db

# A column is worth listing values for only if it's a small, closed vocabulary.
MAX_DISTINCT_VALUES = 30
# Don't scan huge tables looking for low-cardinality columns during startup.
MAX_ROWS_FOR_VALUE_SAMPLING = 100_000
# A column carries vocabulary only if its values repeat across populated rows.
# At 1.0 every unique-per-row column (email, fax, address) would qualify.
REPETITION_RATIO = 0.8
# SQLite type names that can hold a closed vocabulary worth sampling.
TEXTUAL_TYPES = ("CHAR", "TEXT", "CLOB", "VARCHAR")


@dataclass
class Column:
    """One column of a table."""

    name: str
    type: str
    not_null: bool
    is_primary_key: bool
    references: str | None = None  # "Table.Column" when this column is a FK


@dataclass
class Table:
    """One table, its columns, and how many rows it holds."""

    name: str
    columns: list[Column]
    row_count: int


@dataclass
class SchemaContext:
    """Everything the agent knows about the target database."""

    tables: list[Table]
    sample_values: dict[str, list[str]] = field(default_factory=dict)

    @property
    def table_names(self) -> list[str]:
        """Names of every table, in schema order."""
        return [t.name for t in self.tables]

    def to_prompt(self, only_tables: list[str] | None = None) -> str:
        """Render the schema as the text block injected into the system prompt.

        Args:
            only_tables: When given, render only these tables and only the
                sample values that belong to them, for callers (see
                `src/router.py`) that pre-select a relevant subset of a large
                schema instead of sending every table on every call.

        Returns:
            str: A compact DDL-style description, roughly 1-2k tokens for Chinook.
        """
        tables = (
            self.tables if only_tables is None
            else [t for t in self.tables if t.name in only_tables]
        )
        header = f"-- SQLite database: {len(tables)} tables"
        if only_tables is not None:
            header += f" (of {len(self.tables)}, selected as relevant to this question)"
        lines = [
            header,
            "-- PK marks a primary key. '->' marks a foreign key (a valid join path).",
            "",
        ]
        for table in tables:
            lines.append(f"TABLE {table.name} ({table.row_count:,} rows)")
            for col in table.columns:
                parts = [f"  {col.name}", col.type or "ANY"]
                if col.is_primary_key:
                    parts.append("PK")
                if col.not_null:
                    parts.append("NOT NULL")
                if col.references:
                    parts.append(f"-> {col.references}")
                lines.append("  ".join(parts))
            lines.append("")

        values = (
            self.sample_values if only_tables is None
            else {k: v for k, v in self.sample_values.items() if k.split(".")[0] in only_tables}
        )
        if values:
            lines.append(
                "-- Exact values held by low-cardinality columns. "
                "Match these spellings literally in WHERE clauses:"
            )
            for qualified_name, sample in values.items():
                rendered = ", ".join(f"'{v}'" for v in sample)
                lines.append(f"{qualified_name}: {rendered}")
            lines.append("")

        return "\n".join(lines)


def _foreign_keys(conn: sqlite3.Connection, table: str) -> dict[str, str]:
    """Map each foreign-key column of `table` to the "Table.Column" it points at.

    Args:
        conn: Active connection.
        table: Table name to inspect.

    Returns:
        dict[str, str]: Column name -> referenced "Table.Column".
    """
    rows = query_db(conn, f'PRAGMA foreign_key_list("{table}")', return_as_df=False)
    references = {}
    for row in rows:
        # `to` is NULL when the FK targets the referenced table's primary key.
        target_column = row["to"] or "rowid"
        references[row["from"]] = f"{row['table']}.{target_column}"
    return references


def _is_lookup_table(table: Table) -> bool:
    """Whether `table` is a small reference table whose rows *are* the vocabulary.

    Genre, MediaType and Playlist each hold one distinct label per row, so the
    repetition test below would reject them even though their values are exactly
    what the model needs. Recognise them by shape instead: few rows, few columns.

    Args:
        table: Table to classify.

    Returns:
        bool: True if the table looks like a lookup/reference table.
    """
    return table.row_count <= 50 and len(table.columns) <= 3


def _collect_sample_values(
    conn: sqlite3.Connection, table: Table
) -> dict[str, list[str]]:
    """Find text columns in `table` holding a small closed vocabulary, and read it.

    Two tests decide whether a column carries vocabulary or identity:

    * **Repetition.** A categorical column repeats its values, so its distinct
      count is well below its non-null count. An identifier-like column (email,
      fax, street address) has one distinct value per populated row. Comparing
      against the *non-null* count matters — a mostly-empty fax column would
      otherwise look categorical simply because most rows are NULL.
    * **Lookup shape.** Reference tables are the deliberate exception, since one
      distinct value per row is the whole point of them.

    Args:
        conn: Active connection.
        table: Table whose columns should be probed.

    Returns:
        dict[str, list[str]]: "Table.Column" -> sorted distinct values.
    """
    if table.row_count == 0 or table.row_count > MAX_ROWS_FOR_VALUE_SAMPLING:
        return {}

    is_lookup = _is_lookup_table(table)
    samples: dict[str, list[str]] = {}

    for col in table.columns:
        if col.is_primary_key or col.references:
            continue  # Identifiers carry no semantic vocabulary.
        if not any(t in col.type.upper() for t in TEXTUAL_TYPES):
            continue

        counts = query_db(
            conn,
            f'SELECT COUNT(DISTINCT "{col.name}") AS distinct_values, '
            f'COUNT("{col.name}") AS populated FROM "{table.name}"',
            return_as_df=False,
        )[0]
        distinct, populated = counts["distinct_values"], counts["populated"]

        if not 0 < distinct <= MAX_DISTINCT_VALUES:
            continue
        repeats = distinct <= REPETITION_RATIO * populated
        if not (repeats or is_lookup):
            continue

        values = query_db(
            conn,
            f'SELECT DISTINCT "{col.name}" AS v FROM "{table.name}" '
            f'WHERE "{col.name}" IS NOT NULL ORDER BY 1',
            return_as_df=False,
        )
        samples[f"{table.name}.{col.name}"] = [str(row["v"]) for row in values]
    return samples


def build_schema_context(
    conn: sqlite3.Connection, include_sample_values: bool = True
) -> SchemaContext:
    """Introspect a database into the context the agent reasons over.

    Args:
        conn: Active SQLite connection.
        include_sample_values: If True, probe low-cardinality text columns for
            their distinct values. Disable this against databases holding
            sensitive data — the values become part of the model prompt.

    Returns:
        SchemaContext: Structure, join paths, and (optionally) vocabulary.
    """
    table_rows = query_db(
        conn,
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name",
        return_as_df=False,
    )

    tables: list[Table] = []
    for row in table_rows:
        name = row["name"]
        references = _foreign_keys(conn, name)
        columns = [
            Column(
                name=c["name"],
                type=c["type"],
                not_null=bool(c["notnull"]),
                is_primary_key=c["pk"] > 0,
                references=references.get(c["name"]),
            )
            for c in query_db(conn, f'PRAGMA table_info("{name}")', return_as_df=False)
        ]
        count = query_db(
            conn, f'SELECT COUNT(*) AS n FROM "{name}"', return_as_df=False
        )[0]["n"]
        tables.append(Table(name=name, columns=columns, row_count=count))

    sample_values: dict[str, list[str]] = {}
    if include_sample_values:
        for table in tables:
            sample_values.update(_collect_sample_values(conn, table))

    return SchemaContext(tables=tables, sample_values=sample_values)

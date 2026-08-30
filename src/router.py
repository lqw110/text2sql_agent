"""Selects the subset of tables relevant to one question, for large schemas.

One model call, run before generation on every question: given a compact
listing of every table (name and columns, no FKs or vocabulary — this call
only needs to know what each table contains), pick the tables needed to answer
the question. Generation then only sees that subset, via
`SchemaContext.to_prompt(only_tables=...)`, instead of the whole schema every
time.

This trades one extra model round-trip per question for a smaller generation
prompt. On a schema too large to fit in context at all, that trade is the
whole point. On a schema that already fits comfortably (Chinook's is ~1,050
tokens), the round-trip is pure added latency with nothing to shrink — worth
knowing when this is read next to agent.py's "why not a tool-calling agent"
note, since that note argues against exactly this kind of extra hop for a
schema this size.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .llm import OpenAIClient
from .schema import SchemaContext

TABLE_SELECTION_SCHEMA = {
    "type": "object",
    "properties": {"tables": {"type": "array", "items": {"type": "string"}}},
    "required": ["tables"],
    "additionalProperties": False,
}

TABLE_SELECTION_PROMPT = """You are selecting which database tables are needed \
to answer a question. Do not write SQL here — only name the tables.

TABLES
{tables}

QUESTION
{question}

Return every table whose columns are needed, including any table needed only \
as a join bridge between two other relevant tables. When unsure whether a \
table is needed, include it: leaving one out is worse than including one extra.

Respond with JSON: {{"tables": ["Table1", "Table2", ...]}}"""


@dataclass
class RoutingResult:
    """Which tables were selected, and what the selection call cost.

    Attributes:
        tables: Selected table names, in schema order, expanded to include
            join neighbors.
        cost_usd: Cost of the selection call.
        prompt_tokens: Input tokens for the selection call.
        completion_tokens: Output tokens for the selection call.
    """

    tables: list[str]
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int


def _table_overview(schema: SchemaContext) -> str:
    """Compact per-table listing: name and columns only, no FKs or vocabulary.

    Args:
        schema: The full schema to summarize.

    Returns:
        str: One line per table, e.g. "Track (TrackId, Name, AlbumId, GenreId)".
    """
    return "\n".join(
        f"{table.name} ({', '.join(c.name for c in table.columns)})"
        for table in schema.tables
    )


def _expand_with_neighbors(schema: SchemaContext, selected: set[str]) -> set[str]:
    """Add any table one foreign-key hop from an already-selected table.

    The router is asked about columns, not join paths, so it can plausibly
    pick "Track" and "Genre" while missing a bridge table between them. A
    dropped join path breaks the query outright, which is a worse failure than
    a schema slightly larger than strictly necessary — so this expands in both
    directions: tables a selected table points to, and tables that point to a
    selected table.

    Args:
        schema: The full schema, for looking up foreign keys.
        selected: Table names the router chose directly.

    Returns:
        set[str]: `selected`, plus every table reachable in one FK hop.
    """
    expanded = set(selected)
    for table in schema.tables:
        for column in table.columns:
            if not column.references:
                continue
            referenced_table = column.references.split(".")[0]
            if table.name in selected:
                expanded.add(referenced_table)
            if referenced_table in selected:
                expanded.add(table.name)
    return expanded


def select_relevant_tables(
    client: OpenAIClient, schema: SchemaContext, question: str
) -> RoutingResult:
    """Ask the model which tables are needed to answer `question`.

    Args:
        client: OpenAI client used for the selection call.
        schema: The full schema to choose a subset from.
        question: The natural-language question being answered.

    Returns:
        RoutingResult: Selected tables (schema order, join-expanded) plus the
            cost of the selection call. Falls back to every table if the model
            names none that actually exist, so a parsing miss degrades to
            sending the full schema rather than an empty one.
    """
    prompt = TABLE_SELECTION_PROMPT.format(
        tables=_table_overview(schema), question=question
    )
    completion = client.complete(
        [{"role": "user", "content": prompt}], json_schema=TABLE_SELECTION_SCHEMA
    )
    try:
        payload = json.loads(completion.text)
    except json.JSONDecodeError:
        payload = {}

    valid_names = set(schema.table_names)
    chosen = {name for name in payload.get("tables", []) if name in valid_names}
    tables = (
        schema.table_names
        if not chosen
        else [
            name
            for name in schema.table_names
            if name in _expand_with_neighbors(schema, chosen)
        ]
    )
    return RoutingResult(
        tables=tables,
        cost_usd=completion.cost_usd,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
    )

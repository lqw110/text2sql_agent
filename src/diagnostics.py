"""Explain empty result sets, using the vocabulary already read from the database.

Zero rows has two very different causes that look identical to a user: the answer
really is "none", or the query filtered on a value the database doesn't use.
`WHERE Country = 'BR'` returns nothing not because Brazil has no customers, but
because the column spells it 'Brazil'.

:class:`~src.schema.SchemaContext` already holds the real contents of every
low-cardinality column, read once at startup. Comparing a filter value against
that list answers the question directly — no extra query, no model call, and no
guessing at spellings to retry.

The function stays silent unless it can name a specific replacement. A tool that
speculates on every empty result teaches users to ignore it, which costs more
than saying nothing.
"""

from __future__ import annotations

import difflib
import re

from .safety import strip_comments
from .schema import SchemaContext

# Captures the column being filtered and the literal it is compared against, so
# 'Brazil' is only ever checked against countries and never against genres. The
# optional prefix swallows a table alias: both `Country` and `c.Country` match.
_COMPARISON = re.compile(
    r"(?:\w+\.)?(\w+)\s*(?:=|==|LIKE|IN)\s*\(?\s*'([^']*)'", re.IGNORECASE
)
# Below this similarity, a "did you mean" is more likely to mislead than help.
_FUZZY_CUTOFF = 0.6


def closest_value(literal: str, values: list[str]) -> str | None:
    """Find the value a user most likely meant, or None if nothing is close.

    Three tests, in order of confidence:

    1. **Case.** 'brazil' against 'Brazil'.
    2. **Prefix.** 'BR' against 'Brazil', or 'Hip Hop' against 'Hip Hop/Rap'.
       This is the one that matters most in practice — abbreviating is the
       commonest mistake, and pure string similarity scores 'BR' against
       'Brazil' at 0.5, below any usable threshold.
    3. **Similarity.** 'Brasil' against 'Brazil' — typos.

    Args:
        literal: The value the query filtered on.
        values: The real contents of that column.

    Returns:
        str | None: The closest real value, or None if none is close enough.
    """
    lowered = {value.lower(): value for value in values}
    probe = literal.lower()

    if probe in lowered:
        return lowered[probe]

    for low, original in lowered.items():
        if low.startswith(probe) or probe.startswith(low):
            return original

    matches = difflib.get_close_matches(probe, list(lowered), n=1, cutoff=_FUZZY_CUTOFF)
    return lowered[matches[0]] if matches else None


def _vocabulary_by_column(schema: SchemaContext) -> dict[str, dict[str, list[str]]]:
    """Index the known values by bare column name.

    `sample_values` is keyed "Table.Column", but a query says `c.Country` and we
    can't resolve the alias. Indexing by column name alone means a name shared by
    two tables — Country on both Customer and Employee — maps to both, and each
    is checked.

    Args:
        schema: The schema context built at startup.

    Returns:
        dict: column name (lowercased) -> {"Table.Column": [values]}.
    """
    index: dict[str, dict[str, list[str]]] = {}
    for qualified, values in schema.sample_values.items():
        column = qualified.split(".")[1].lower()
        index.setdefault(column, {})[qualified] = values
    return index


def diagnose_empty_result(sql: str, schema: SchemaContext) -> str | None:
    """Explain why a query matched nothing, when the reason is a wrong value.

    Args:
        sql: The query that returned no rows.
        schema: Schema context holding the real column values.

    Returns:
        str | None: A one-line explanation naming the column and the value that
            was probably meant, or None when the filters all look valid, the
            column has no known vocabulary, or nothing resembles the value —
            in which case zero rows is simply the answer.
    """
    vocabulary = _vocabulary_by_column(schema)

    for column, literal in _COMPARISON.findall(strip_comments(sql)):
        candidates = vocabulary.get(column.lower())
        if not candidates or not literal:
            continue  # No vocabulary for this column: nothing to compare against.

        if any(literal in values for values in candidates.values()):
            continue  # The value is real, so no rows is a true answer.

        for qualified, values in candidates.items():
            suggestion = closest_value(literal, values)
            if suggestion:
                return (
                    f"No rows matched. {qualified} contains '{suggestion}', "
                    f"not '{literal}' — try that spelling."
                )
    return None

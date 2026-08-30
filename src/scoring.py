"""Scoring: did the generated SQL produce the *right* results?

This module is the measuring instrument, kept separate from the harness that
drives it so it can be reasoned about — and tested — on its own. Every accuracy
number the project reports comes from here, so a bug in this file would silently
corrupt all of them.

Scoring is **execution result match**: run the generated SQL, run the gold SQL,
compare the result sets. String-comparing SQL would fail correct queries that
merely phrase a join differently, and would pass queries that look right but
return nothing.

Two deliberate tolerances, both tested in `tests/test_scoring.py`:

* **Column order** doesn't change an answer, so a permutation of the same
  columns counts as a match.
* **Tie order** is not determined by SQL. Two playlists with 0 tracks may come
  back in either order, so a correct query must not be failed for it.

Everything else is strict: row counts, values, and (where the gold query orders
results) the ordering itself.

:func:`content_match` is a second, deliberately laxer metric — see its docstring.
"""

from __future__ import annotations

import re
from itertools import permutations
from typing import Any

# Comparing every column permutation is only cheap for narrow result sets.
MAX_COLS_FOR_PERMUTATION = 4
# Sentinel: the gold query orders by something we can't map to an output column,
# so the row sequence must match exactly.
STRICT_ORDER = -1

Row = tuple[Any, ...]


def normalize(value: Any) -> Any:
    """Make one cell comparable across queries.

    Numeric results differ harmlessly: `COUNT(*)` yields an int, `SUM()` a float,
    and floating-point sums drift in the last decimals. Rounding to cents
    collapses both without hiding a genuinely wrong number.

    Args:
        value: Any SQLite value.

    Returns:
        Any: Rounded float for numbers, unchanged value otherwise.
    """
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    return value


def to_rows(records: list[dict[str, Any]]) -> list[Row]:
    """Drop column names and keep values, so aliases don't affect scoring.

    Args:
        records: Rows as dicts.

    Returns:
        list[Row]: Rows as normalized value tuples.
    """
    return [tuple(normalize(v) for v in record.values()) for record in records]


def _sort_key(row: Row) -> tuple:
    """Total order over mixed-type rows, for multiset comparison.

    Args:
        row: A result row.

    Returns:
        tuple: String rendering of each cell, which is always comparable.
    """
    return tuple(str(cell) for cell in row)


def _same_multiset(left: list[Row], right: list[Row]) -> bool:
    """Whether two row lists contain the same rows, ignoring order."""
    return sorted(left, key=_sort_key) == sorted(right, key=_sort_key)


def ordering_column(gold_sql: str, columns: list[str]) -> int | None:
    """Work out which output column the gold query sorts by.

    Reading the intent off the gold SQL beats guessing it from the data: a text
    column can look sorted purely by accident, and a column where every row ties
    carries no signal at all.

    Args:
        gold_sql: The reference query.
        columns: Column names of the expected result, in select order.

    Returns:
        int | None: Index of the sort column, or None if the query has no
            ORDER BY (any row order is then correct).

    Raises:
        ValueError: Never; unparseable ORDER BY clauses fall through to strict
            sequence comparison instead.
    """
    match = re.search(r"\bORDER\s+BY\s+(.+?)(?:\bLIMIT\b|$)", gold_sql, re.IGNORECASE | re.DOTALL)
    if not match:
        return None

    term = match.group(1).split(",")[0].strip()
    term = re.sub(r"\s+(ASC|DESC)\s*$", "", term, flags=re.IGNORECASE).strip()

    if term.isdigit():  # ORDER BY 2 -> the second selected column.
        index = int(term) - 1
        return index if 0 <= index < len(columns) else STRICT_ORDER

    name = term.split(".")[-1].strip('"`[]')
    for index, column in enumerate(columns):
        if column.lower() == name.lower():
            return index
    # Sorted by an expression we can't map to an output column: compare strictly.
    return STRICT_ORDER


def results_match(
    predicted: list[Row], expected: list[Row], order_index: int | None
) -> bool:
    """Whether a generated query's results answer the question correctly.

    Args:
        predicted: Rows from the generated query.
        expected: Rows from the gold query.
        order_index: Index of the column the gold query sorts by; None when row
            order is unconstrained, or :data:`STRICT_ORDER` to require the exact
            sequence.

    Returns:
        bool: True if the result sets agree under the documented tolerances.
    """
    if len(predicted) != len(expected):
        return False
    if not expected:
        return not predicted
    width = len(expected[0])
    if len(predicted[0]) != width:
        return False

    orders = (
        permutations(range(width))
        if width <= MAX_COLS_FOR_PERMUTATION
        else [tuple(range(width))]
    )
    for order in orders:
        candidate = [tuple(row[i] for i in order) for row in predicted]
        if order_index is None:
            if _same_multiset(candidate, expected):
                return True
        elif order_index == STRICT_ORDER:
            if candidate == expected:
                return True
        else:
            # The sort column must agree position by position; rows tied on it
            # may appear in any order, because SQL does not define one.
            sorted_alike = [row[order_index] for row in candidate] == [
                row[order_index] for row in expected
            ]
            if sorted_alike and _same_multiset(candidate, expected):
                return True
    return False


def _covers(predicted_row: Row, expected_row: Row) -> bool:
    """Whether one predicted row carries every value of an expected row.

    Args:
        predicted_row: A row from the generated query, possibly with extra or
            differently packaged columns.
        expected_row: The gold row whose values must all be present.

    Returns:
        bool: True if every expected value appears in the predicted row.
    """
    numbers = {cell for cell in predicted_row if isinstance(cell, float)}
    text = " ".join(str(cell) for cell in predicted_row)

    for cell in expected_row:
        if isinstance(cell, float):
            if cell not in numbers:
                return False
        elif cell is None:
            if None not in predicted_row:
                return False
        elif str(cell) not in text:
            return False
    return True


def content_match(predicted: list[Row], expected: list[Row]) -> bool:
    """Whether the results carry the right answer, ignoring column packaging.

    A secondary, deliberately laxer metric. Strict matching fails a query that
    returns `FirstName, LastName, Email` when the gold returns
    `Name, Email` — same facts, different packaging — and fails one that carries
    a helpful extra ID column. Both are correct answers to the user's question.

    Reporting strict and content accuracy side by side separates "the agent got
    the data wrong" from "the agent formatted it differently", which are very
    different problems with very different fixes.

    Args:
        predicted: Rows from the generated query.
        expected: Rows from the gold query.

    Returns:
        bool: True if every expected row is covered by a distinct predicted row.
    """
    if len(predicted) != len(expected):
        return False

    available = list(predicted)
    for expected_row in expected:
        for index, predicted_row in enumerate(available):
            if _covers(predicted_row, expected_row):
                del available[index]
                break
        else:
            return False
    return True


"""Tests for the evaluation scorer.

The scorer is the instrument every reported number depends on. If it is wrong,
the accuracy figures are wrong in a way no amount of agent tuning would reveal —
so it is tested independently of the model.

Run with: uv run pytest
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.scoring import content_match, ordering_column, results_match, to_rows
from src.llm import extract_sql
from src.safety import UnsafeSQLError, ensure_read_only, open_read_only

QUESTIONS = json.loads(
    Path("data/dev_questions_with_answers.json").read_text()
)


@pytest.fixture(scope="module")
def conn():
    """Read-only connection to the Chinook database."""
    return open_read_only("data/Chinook.db")


def run(conn, sql: str) -> list[dict]:
    """Execute `sql` and return rows as dicts."""
    cursor = conn.execute(sql)
    columns = [d[0] for d in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


@pytest.mark.parametrize("question", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_gold_sql_scores_as_correct(conn, question):
    """The gold query must score as correct against its own expected result.

    This is the scorer's calibration check: a perfect answer has to pass, or
    every accuracy number reported downstream is depressed by a scorer bug.
    """
    columns = list(question["expected_result"][0])
    predicted = to_rows(run(conn, question["gold_sql"]))
    expected = to_rows(question["expected_result"])
    order_index = ordering_column(question["gold_sql"], columns)
    assert results_match(predicted, expected, order_index)


def test_wrong_results_fail(conn):
    """A query returning the wrong rows must fail, even if it runs cleanly."""
    question = QUESTIONS[0]  # Top 5 genres by sales.
    predicted = to_rows(run(conn, "SELECT Name, GenreId FROM Genre LIMIT 5"))
    expected = to_rows(question["expected_result"])
    assert not results_match(predicted, expected, order_index=1)


def test_ordering_column_is_read_from_gold_sql():
    """The sort column comes from the gold query, not from guessing at the data."""
    sql = "SELECT g.Name, SUM(x) AS TotalSales FROM t ORDER BY TotalSales DESC LIMIT 5"
    assert ordering_column(sql, ["Name", "TotalSales"]) == 1
    assert ordering_column("SELECT Title FROM Album", ["Title"]) is None


def test_column_order_is_tolerated():
    """Selecting the same columns in a different order is still correct."""
    expected = to_rows([{"Name": "Rock", "Total": 826.65}])
    swapped = to_rows([{"Total": 826.65, "Name": "Rock"}])
    assert results_match(swapped, expected, order_index=None)


def test_tie_order_is_tolerated():
    """Rows tied on the sort column may come back in either order.

    SQL does not define the order of tied rows, so a correct query must not be
    marked wrong for returning 'Audiobooks' before 'Movies' when both hold 0.
    """
    expected = to_rows([{"Name": "Movies", "N": 0}, {"Name": "Audiobooks", "N": 0}])
    reordered = to_rows([{"Name": "Audiobooks", "N": 0}, {"Name": "Movies", "N": 0}])
    assert results_match(reordered, expected, order_index=1)


def test_genuinely_wrong_order_fails():
    """Reversing the ranking is a real error, not a tie."""
    expected = to_rows([{"Name": "Rock", "N": 10}, {"Name": "Jazz", "N": 5}])
    reversed_rows = to_rows([{"Name": "Jazz", "N": 5}, {"Name": "Rock", "N": 10}])
    assert not results_match(reversed_rows, expected, order_index=1)


def test_int_and_float_compare_equal():
    """COUNT(*) returning 3034 must match a gold value of 3034.0."""
    assert results_match(to_rows([{"n": 3034}]), to_rows([{"n": 3034.0}]), None)


def test_row_count_mismatch_fails():
    """Returning extra rows is wrong even if the expected rows are present."""
    expected = to_rows([{"Name": "Rock"}])
    predicted = to_rows([{"Name": "Rock"}, {"Name": "Jazz"}])
    assert not results_match(predicted, expected, order_index=None)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE Artist",
        "SELECT 1; DELETE FROM Artist",
        "UPDATE Customer SET Email = 'x'",
        "PRAGMA table_info(Artist)",
        "",
    ],
)
def test_unsafe_sql_is_rejected(sql):
    """Anything that isn't a single read-only SELECT must be refused."""
    with pytest.raises(UnsafeSQLError):
        ensure_read_only(sql)


def test_literal_containing_keyword_is_allowed():
    """A keyword inside a string literal must not trip the guard."""
    sql = "SELECT * FROM Track WHERE Name = 'Delete Forever'"
    assert ensure_read_only(sql) == sql


def test_trailing_comment_after_semicolon_is_not_two_statements():
    """Comments must be stripped before the trailing ';' is judged.

    Models routinely append a dialect note after the semicolon. Reading that as
    a second statement would reject a perfectly good query.
    """
    sql = "SELECT 1 FROM Album LIMIT 5;  -- use TOP 5 on other engines"
    assert ensure_read_only(sql) == "SELECT 1 FROM Album LIMIT 5"


def test_comment_marker_inside_literal_survives():
    """'--' inside a string is data, not a comment."""
    sql = "SELECT * FROM Track WHERE Composer = 'a -- b'"
    assert ensure_read_only(sql) == sql


def test_content_match_ignores_column_packaging():
    """Same facts, different columns: correct answer, non-exact shape."""
    expected = to_rows([{"Name": "Luís Gonçalves", "Email": "luisg@embraer.com.br"}])
    split = to_rows(
        [{"First": "Luís", "Last": "Gonçalves", "Email": "luisg@embraer.com.br"}]
    )
    assert content_match(split, expected)
    assert not results_match(split, expected, order_index=None)


def test_content_match_still_rejects_wrong_values():
    """The lax metric must not become a metric that passes anything."""
    expected = to_rows([{"Name": "Rock", "Total": 826.65}])
    wrong = to_rows([{"Name": "Rock", "Total": 12.34}])
    assert not content_match(wrong, expected)


def test_extract_sql_salvages_narrated_response():
    """A model that thinks out loud before answering should still be usable."""
    text = "Here's my thinking process:\n1. Join tables\n\nSELECT Name FROM Genre"
    assert extract_sql(text) == "SELECT Name FROM Genre"
    assert extract_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("I cannot answer that.") == ""


def test_read_only_connection_refuses_writes(conn):
    """Defense in depth: even if the guard were bypassed, SQLite refuses."""
    import sqlite3

    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE nope (id INTEGER)")

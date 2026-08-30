"""Tests for empty-result diagnosis.

Entirely offline: the diagnosis is string matching against values already read
from the database, so no model and no API key are involved.

The negative cases matter more than the positive ones. A diagnoser that speaks
on every empty result trains users to ignore it, and then it is worse than
silence — so most of these assert that it says nothing.

Run with: uv run pytest
"""

from __future__ import annotations

import pytest

from src.diagnostics import closest_value, diagnose_empty_result
from src.schema import SchemaContext

COUNTRIES = ["Brazil", "Canada", "Germany", "USA", "United Kingdom"]
GENRES = ["Hip Hop/Rap", "Rock", "Latin", "Jazz"]


@pytest.fixture
def schema() -> SchemaContext:
    """A schema context carrying only vocabulary — all diagnosis needs."""
    return SchemaContext(
        tables=[],
        sample_values={"Customer.Country": COUNTRIES, "Genre.Name": GENRES},
    )


def test_suggests_the_full_name_for_an_abbreviation(schema):
    """'BR' is the commonest real mistake, and pure similarity would miss it."""
    hint = diagnose_empty_result("SELECT * FROM Customer WHERE Country = 'BR'", schema)
    assert "Brazil" in hint and "Customer.Country" in hint


def test_corrects_capitalisation(schema):
    """Looking the value up handles case without retrying the query."""
    hint = diagnose_empty_result("SELECT * FROM Customer WHERE Country = 'brazil'", schema)
    assert "Brazil" in hint


def test_completes_a_partial_value(schema):
    """'Hip Hop' should point at 'Hip Hop/Rap'."""
    hint = diagnose_empty_result("SELECT * FROM Track t WHERE Name = 'Hip Hop'", schema)
    assert "Hip Hop/Rap" in hint


def test_resolves_a_table_alias(schema):
    """`c.Country` must be recognised as the Country column."""
    assert diagnose_empty_result(
        "SELECT * FROM Customer c WHERE c.Country = 'BR'", schema
    )


def test_silent_when_the_value_is_real(schema):
    """No customers in Germany is a true answer, not a spelling mistake."""
    assert diagnose_empty_result(
        "SELECT * FROM Customer WHERE Country = 'Germany'", schema
    ) is None


def test_silent_when_nothing_is_close(schema):
    """Rather than offer the nearest unrelated value, say nothing."""
    assert diagnose_empty_result(
        "SELECT * FROM Customer WHERE Country = 'Atlantis'", schema
    ) is None


def test_silent_for_columns_without_vocabulary(schema):
    """High-cardinality columns were never sampled, so there is nothing to check."""
    assert diagnose_empty_result(
        "SELECT * FROM Track WHERE Composer = 'Someone Unknown'", schema
    ) is None


def test_commented_out_filters_are_ignored(schema):
    """A filter inside a comment never ran, so it cannot explain the result."""
    sql = "SELECT * FROM Customer WHERE Country = 'Germany' -- was Country = 'BR'"
    assert diagnose_empty_result(sql, schema) is None


def test_closest_value_prefers_case_over_fuzzy():
    """The three strategies are ordered by confidence, not convenience."""
    assert closest_value("rock", GENRES) == "Rock"
    assert closest_value("Jazzz", GENRES) == "Jazz"
    assert closest_value("Polka", GENRES) is None

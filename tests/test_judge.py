"""Tests for the judge's input handling.

The judge itself calls a model, so it is measured empirically by `uv run judge`
rather than asserted here. What *can* be tested offline is everything around it:
reading question files that arrive in the wrong shape, which is the failure most
likely to happen while someone is waiting.

Run with: uv run pytest
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.judge import JUDGE_SCHEMA
from src.judge_eval import EXPECTED_KEYS, ID_KEYS, QUESTION_KEYS, load_records, pick


def test_pick_prefers_the_first_matching_key():
    """Preferred field names win when several are present."""
    assert pick({"question": "a", "q": "b"}, QUESTION_KEYS) == "a"
    assert pick({"q": "b"}, QUESTION_KEYS) == "b"


def test_pick_skips_blanks_and_falls_back():
    """An empty string is treated as absent, not as an answer."""
    assert pick({"question": "", "input": "real"}, QUESTION_KEYS) == "real"
    assert pick({}, ID_KEYS, "q_001") == "q_001"


def test_expected_answer_aliases_are_recognised():
    """The expected answer may arrive under any of several names."""
    for key in EXPECTED_KEYS:
        assert pick({key: "Rock ($826.65)"}, EXPECTED_KEYS) == "Rock ($826.65)"


def test_load_records_accepts_a_plain_list(tmp_path: Path):
    """The common case: a JSON array of question objects."""
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{"q": "how many tracks?", "expected": "3503"}]))
    assert load_records(path)[0]["q"] == "how many tracks?"


def test_load_records_unwraps_a_container_object(tmp_path: Path):
    """Some files wrap the list, e.g. {"questions": [...]}."""
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"version": 2, "questions": [{"q": "a", "expected": "b"}]}))
    assert len(load_records(path)) == 1


def test_load_records_flattens_an_object_keyed_by_id(tmp_path: Path):
    """Some files are keyed by question id; the key becomes the id field."""
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"q_001": {"q": "a", "expected": "b"}}))
    records = load_records(path)
    assert records == [{"id": "q_001", "q": "a", "expected": "b"}]


def test_load_records_rejects_an_unusable_file(tmp_path: Path):
    """Fail with a clear message rather than half-running."""
    path = tmp_path / "q.json"
    path.write_text(json.dumps("not a question set"))
    with pytest.raises(ValueError):
        load_records(path)


def test_judge_schema_puts_reasoning_before_the_verdict():
    """Field order matters: the model writes its reason, then decides.

    Reversing these would let the verdict come first and the justification be
    written to fit it.
    """
    assert list(JUDGE_SCHEMA["properties"]) == ["reason", "correct"]

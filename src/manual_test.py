"""Add one hand-written test case and immediately score the agent against it.

For quick manual testing during development: describe a question and its gold
SQL, run the gold SQL once to capture the expected result, append it to a JSON
file in the same format as `data/dev_questions_with_answers.json`, and score
the agent against it using the same path as `uv run eval`.

    uv run manualtest --question "How many tracks are in each playlist?" \\
        --sql "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p \\
        LEFT JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.Name"

Saved cases accumulate in --file, so re-running `uv run eval --questions
data/manual_questions.json` later replays every case you've added.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

from .agent import TextToSQLAgent, summarize_rows
from .evaluate import AgentRunner, run_suite
from .llm import DEFAULT_MODEL, OpenAIClient
from .safety import ensure_read_only, open_read_only
from .schema import build_schema_context


def _next_id(existing: list[dict]) -> str:
    """Continue the manual_NNN numbering from whatever's already saved."""
    n = 0
    for record in existing:
        if record["id"].startswith("manual_"):
            n = max(n, int(record["id"].split("_")[1]))
    return f"manual_{n + 1:03d}"


def build_case(conn: sqlite3.Connection, question: str, gold_sql: str, tier: int) -> dict:
    """Run the gold SQL once to capture the expected result.

    Args:
        conn: Read-only connection to the target database.
        question: Natural-language question.
        gold_sql: Reference SQL believed to answer it correctly.
        tier: Difficulty tier, for grouping in reports.

    Returns:
        dict: A test case in the same shape as dev_questions_with_answers.json.
    """
    statement = ensure_read_only(gold_sql)
    cursor = conn.execute(statement)
    columns = [d[0] for d in cursor.description]
    rows = [dict(zip(columns, r)) for r in cursor.fetchall()]
    return {
        "id": "",  # filled in once existing cases are loaded
        "question": question,
        "tier": tier,
        "gold_sql": gold_sql,
        "gold_answer": summarize_rows(columns, rows),
        "expected_result": rows,
        "evaluation": "sql_result_match",
    }


def main() -> None:
    """Entry point for `uv run manualtest`."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Add and score one manual test case.")
    parser.add_argument("--question", required=True, help="Natural-language question")
    parser.add_argument("--sql", required=True, help="Gold SQL that answers it")
    parser.add_argument("--tier", type=int, default=0)
    parser.add_argument("--db", default="data/Chinook.db")
    parser.add_argument("--file", default="data/manual_questions.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--no-run", action="store_true", help="Only save the case; skip running the agent"
    )
    args = parser.parse_args()

    conn = open_read_only(args.db)
    path = Path(args.file)
    existing = json.loads(path.read_text()) if path.exists() else []

    case = build_case(conn, args.question, args.sql, args.tier)
    case["id"] = _next_id(existing)
    existing.append(case)
    path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {case['id']} to {path}")
    print(f"  gold answer: {case['gold_answer']}")

    if args.no_run:
        return

    schema = build_schema_context(conn)
    client = OpenAIClient(args.model)
    runner = AgentRunner(TextToSQLAgent(conn, client, schema), client.spec.label)
    run_suite(runner, [case], conn, config="agent", model=client.spec.label)


if __name__ == "__main__":
    main()

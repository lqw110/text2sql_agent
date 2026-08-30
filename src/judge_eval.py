"""Evaluate against questions whose expected answers are English prose.

    uv run judge --questions data/dev_questions_with_answers.json
    uv run judge --questions their_file.json --model kimi-k2p7-code

Use this when a question set arrives without reference queries or expected rows,
which `uv run eval` needs. Field names are matched loosely, because a file handed
over in a meeting is rarely in our format:

    question : "question" | "q" | "nl_question" | "input"
    expected : "gold_answer" | "expected_answer" | "answer" | "expected"
    id       : "id" | "question_id"    (falls back to q_001, q_002, ...)

Where a record *also* carries "expected_result", the strict scorer runs alongside
the judge and the two are compared. That comparison is the point: it is the only
evidence that the judge can be trusted on the records with nothing to compare.
Agreement is reported against both the strict and the content metric, since a
judge told to ignore formatting should track the lenient one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .agent import TextToSQLAgent
from .judge import judge
from .llm import DEFAULT_MODEL, MODELS, OpenAIClient
from .safety import open_read_only
from .schema import build_schema_context
from .scoring import content_match, ordering_column, results_match, to_rows

QUESTION_KEYS = ("question", "q", "nl_question", "input")
EXPECTED_KEYS = ("gold_answer", "expected_answer", "answer", "expected")
ID_KEYS = ("id", "question_id")


def pick(record: dict, keys: tuple[str, ...], default: Any = None) -> Any:
    """Return the first of `keys` present in `record`, ignoring blanks.

    Args:
        record: One question record from the input file.
        keys: Candidate field names, most preferred first.
        default: Returned when none of the keys hold a value.

    Returns:
        Any: The first non-empty value found, else `default`.
    """
    for key in keys:
        if record.get(key) not in (None, ""):
            return record[key]
    return default


def load_records(path: Path) -> list[dict]:
    """Read a question file, tolerating the three shapes these arrive in.

    Args:
        path: JSON file holding a list of questions, a wrapper object around one,
            or an object keyed by question id.

    Returns:
        list[dict]: The question records.

    Raises:
        ValueError: If no list of questions can be found in the file.
    """
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for value in data.values():                    # {"questions": [...]}
            if isinstance(value, list):
                return value
        if all(isinstance(v, dict) for v in data.values()):   # {"q_001": {...}}
            return [{"id": key, **value} for key, value in data.items()]
    raise ValueError(f"Could not find a list of questions in {path}")


def main() -> None:
    """Entry point for `uv run judge`."""
    parser = argparse.ArgumentParser(description="Judge-based evaluation.")
    parser.add_argument("--questions", required=True, help="JSON file of questions")
    parser.add_argument("--db", default="data/Chinook.db", help="SQLite database to query")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"Model under test. One of: {', '.join(MODELS)}"
    )
    parser.add_argument(
        "--judge-model", default=DEFAULT_MODEL, help="Model doing the grading"
    )
    parser.add_argument("--limit", type=int, help="Only run the first N questions")
    parser.add_argument("--out", default="results/judge_report.json", help="Report path")
    args = parser.parse_args()

    load_dotenv()
    records = load_records(Path(args.questions))
    if args.limit:
        records = records[: args.limit]

    conn = open_read_only(args.db)
    agent = TextToSQLAgent(conn, OpenAIClient(args.model), build_schema_context(conn))
    judge_client = OpenAIClient(args.judge_model)

    report: list[dict] = []
    judged_ok = strict_ok = comparable = agree_strict = agree_content = 0

    print(f"{'id':<8} {'judge':<7} {'strict':<8} {'agrees':<8} question")
    print("-" * 96)

    for index, record in enumerate(records, 1):
        question = pick(record, QUESTION_KEYS)
        expected = pick(record, EXPECTED_KEYS)
        qid = pick(record, ID_KEYS, f"q_{index:03d}")
        if not question or not expected:
            print(f"{qid:<8} skipped - no question or expected answer in this record")
            continue

        agent.reset()          # Questions are independent; don't leak context.
        result = agent.ask(question)
        verdict = judge(judge_client, question, result.sql, result.rows, str(expected))
        judged_ok += verdict.correct

        strict: bool | None = None
        agrees = ""
        if record.get("expected_result"):
            gold = to_rows(record["expected_result"])
            order = ordering_column(
                record.get("gold_sql", ""), list(record["expected_result"][0])
            )
            predicted = to_rows(result.rows)
            strict = result.error is None and results_match(predicted, gold, order)
            lenient = result.error is None and (strict or content_match(predicted, gold))
            strict_ok += strict
            comparable += 1
            agree_strict += strict == verdict.correct
            agree_content += lenient == verdict.correct
            agrees = ",".join(
                [n for n, m in (("strict", strict), ("content", lenient))
                 if m == verdict.correct]
            ) or "neither"

        print(f"{qid:<8} {str(verdict.correct):<7} "
              f"{('-' if strict is None else str(strict)):<8} {agrees:<8} {question[:48]}")
        report.append({
            "id": qid, "question": question, "sql": result.sql,
            "judge_correct": verdict.correct, "judge_reason": verdict.reason,
            "strict_correct": strict, "latency_s": round(result.latency_s, 2),
        })

    print("-" * 96)
    print(f"Judge scored {judged_ok}/{len(report)} correct")
    if comparable:
        print(f"Strict scorer scored {strict_ok}/{comparable} on records with expected rows")
        print(f"Judge agreed with the strict metric  {agree_strict}/{comparable}")
        print(f"Judge agreed with the content metric {agree_content}/{comparable}"
              f"   <- how far the judge can be trusted where there are no rows")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

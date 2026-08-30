"""LLM-as-judge scoring, for questions whose ground truth is only English prose.

The execution-match scorer in :mod:`src.scoring` needs machine-comparable truth:
expected rows, or a reference query that produces them. When all that exists is
an answer written by a human — "Rock ($826.65), Latin ($382.14), ..." — there is
nothing to compare, so a model rules on it instead.

A judge is itself a model and can be wrong, so it is never used on trust.
:mod:`src.judge_eval` measures it against the questions that *do* have real
ground truth: if it reproduces the strict scorer on labelled questions, it can be
believed on unlabelled ones. Run that before quoting any judged number.
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import OpenAIClient

# "reason" is listed before "correct" deliberately. Models fill fields in the
# order given, so the justification is written first and the verdict follows from
# it, rather than being rationalised afterwards.
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "correct": {"type": "boolean"}},
    "required": ["reason", "correct"],
    "additionalProperties": False,
}

JUDGE_PROMPT = """You are grading a text-to-SQL system. Decide whether the query \
results answer the question and agree with the expected answer.

QUESTION
{question}

SQL THE SYSTEM WROTE
{sql}

ROWS IT RETURNED
{rows}

EXPECTED ANSWER (written by a human)
{expected}

Judge the data, not the presentation. Ignore differences in column names, column \
order, row order where the question implies none, rounding beyond two decimals, \
and whether names arrive combined or split. Mark it incorrect if a value differs, \
if rows are missing or extra, or if no rows came back. Give one short sentence of \
reasoning, then the verdict."""


@dataclass
class Verdict:
    """One grading decision.

    Attributes:
        correct: Whether the result answers the question.
        reason: One sentence of justification, kept for the report so a human can
            audit any verdict they doubt.
    """

    correct: bool
    reason: str


def judge(
    client: OpenAIClient,
    question: str,
    sql: str,
    rows: list[dict],
    expected: str,
    max_rows: int = 20,
) -> Verdict:
    """Rule on whether a result answers the question, using a model.

    Args:
        client: OpenAI client. A cheap model is usually adequate for grading —
            confirm with :mod:`src.judge_eval` rather than assuming.
        question: The natural-language question that was asked.
        sql: The query the system generated.
        rows: The rows that query returned.
        expected: The human-written expected answer.
        max_rows: Rows shown to the judge, to bound prompt size and cost. The
            full row count is stated so it can still spot missing rows.

    Returns:
        Verdict: The decision and its one-line justification.
    """
    shown = "\n".join(str(row) for row in rows[:max_rows]) or "(no rows)"
    if len(rows) > max_rows:
        shown += f"\n... {len(rows) - max_rows} more rows (total {len(rows)})"

    completion = client.complete(
        [
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    question=question,
                    sql=sql or "(none)",
                    rows=shown,
                    expected=expected,
                ),
            }
        ],
        json_schema=JUDGE_SCHEMA,
        temperature=0.0,
    )
    payload = completion.as_json()
    return Verdict(bool(payload.get("correct")), payload.get("reason", ""))

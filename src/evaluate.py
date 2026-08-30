"""Evaluation harness: does the agent produce *correct* results, not just runnable ones?

Run with:

    uv run eval                                   # agent vs. baseline, default model
    uv run eval --models gpt-5-nano,gpt-5-mini,gpt-5
    uv run eval --configs agent                   # skip the baseline arm

This module drives the comparison and reports it. The scoring rules themselves —
what counts as a correct result — live in :mod:`src.scoring`, so the measuring
instrument can be tested without running a model.

Two systems are compared under identical conditions: `agent` (this project) and
`baseline` (a naive single-shot prompt, see `BASELINE_PROMPT`). Reports carry
accuracy, execution rate, latency percentiles, and projected cost at the
assumed query volume.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

from .agent import AgentResult, TextToSQLAgent, summarize_rows
from .llm import DEFAULT_MODEL, MODELS, OpenAIClient, extract_sql
from .prompts import BASELINE_PROMPT
from .safety import UnsafeSQLError, ensure_read_only, open_read_only
from .schema import build_schema_context
from .scoring import content_match, ordering_column, results_match, to_rows

# Assumed daily volume for the cost projection: adjust to your own traffic.
QUERIES_PER_DAY = 30_000



# --------------------------------------------------------------------------- #
# Runners: the two systems under comparison
# --------------------------------------------------------------------------- #


class Runner(Protocol):
    """A system that answers questions, so configs are interchangeable."""

    label: str

    def run(self, question: str) -> AgentResult:
        """Answer one question."""

    def reset(self) -> None:
        """Clear any conversation state between questions."""


class AgentRunner:
    """Our agent: schema context, structured output, validation, repair loop."""

    def __init__(self, agent: TextToSQLAgent, label: str):
        self.agent = agent
        self.label = label

    def run(self, question: str) -> AgentResult:
        return self.agent.ask(question)

    def reset(self) -> None:
        self.agent.reset()


class BaselineRunner:
    """A naive single-shot baseline: `BASELINE_PROMPT`, no schema, no recovery.

    Kept alongside the engineered agent so the comparison is honest — same
    model, same database, same scoring. The only safety deviation is that we
    still refuse to execute non-SELECT statements; we are not running
    unguarded generated SQL against a database even in the control arm.
    """

    def __init__(self, client: OpenAIClient, conn: sqlite3.Connection, label: str):
        self.client = client
        self.conn = conn
        self.label = label

    def run(self, question: str) -> AgentResult:
        started = time.perf_counter()
        completion = self.client.complete(
            [{"role": "user", "content": BASELINE_PROMPT.format(question=question)}]
        )
        result = AgentResult(
            question=question,
            attempts=1,
            cost_usd=completion.cost_usd,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
        )
        result.sql = extract_sql(completion.text)
        try:
            statement = ensure_read_only(result.sql)
            cursor = self.conn.execute(statement)
            result.columns = [d[0] for d in cursor.description]
            result.rows = [dict(zip(result.columns, r)) for r in cursor.fetchall()]
            result.answer = summarize_rows(result.columns, result.rows)
        except (UnsafeSQLError, sqlite3.Error) as exc:
            result.error = str(exc)
        result.latency_s = time.perf_counter() - started
        return result

    def reset(self) -> None:
        """No conversation state to clear — the baseline is stateless."""


# --------------------------------------------------------------------------- #
# Running the suite
# --------------------------------------------------------------------------- #


@dataclass
class QuestionScore:
    """The outcome of one question for one config."""

    id: str
    question: str
    tier: int
    passed: bool
    content_passed: bool
    executed: bool
    sql: str
    answer: str
    error: str | None
    attempts: int
    latency_s: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int


@dataclass
class EvalReport:
    """Aggregate results for one config (one system, one model, one run)."""

    config: str
    model: str
    run: int = 1
    scores: list[QuestionScore] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        """Fraction of questions whose results matched the gold results."""
        return sum(s.passed for s in self.scores) / len(self.scores)

    @property
    def content_accuracy(self) -> float:
        """Fraction correct when column packaging is ignored (see content_match)."""
        return sum(s.content_passed for s in self.scores) / len(self.scores)

    @property
    def execution_rate(self) -> float:
        """Fraction of questions that produced SQL the database accepted."""
        return sum(s.executed for s in self.scores) / len(self.scores)

    @property
    def p50_latency(self) -> float:
        """Median end-to-end latency in seconds."""
        return statistics.median(s.latency_s for s in self.scores)

    @property
    def p95_latency(self) -> float:
        """95th-percentile end-to-end latency in seconds."""
        ordered = sorted(s.latency_s for s in self.scores)
        return ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)]

    @property
    def avg_cost(self) -> float:
        """Mean inference cost per question in USD."""
        return statistics.mean(s.cost_usd for s in self.scores)

    @property
    def daily_cost(self) -> float:
        """Projected inference spend per day at the assumed volume."""
        return self.avg_cost * QUERIES_PER_DAY


def score_run(
    conn: sqlite3.Connection, result: AgentResult, question: dict
) -> QuestionScore:
    """Compare one agent result against the gold answer.

    Args:
        conn: Read-only connection used to execute the gold query.
        result: What the system under test produced.
        question: The gold record (question, gold_sql, expected_result).

    Returns:
        QuestionScore: Pass/fail plus the operational metrics.
    """
    gold_columns = list(question["expected_result"][0]) if question["expected_result"] else []
    expected = to_rows(question["expected_result"])
    order_index = ordering_column(question["gold_sql"], gold_columns)
    predicted = to_rows(result.rows)
    executed = result.error is None and bool(result.sql)
    passed = executed and results_match(predicted, expected, order_index)
    content_passed = passed or (executed and content_match(predicted, expected))

    return QuestionScore(
        id=question["id"],
        question=question["question"],
        tier=question.get("tier", 0),
        passed=passed,
        content_passed=content_passed,
        executed=executed,
        sql=result.sql,
        answer=result.answer,
        error=result.error,
        attempts=result.attempts,
        latency_s=result.latency_s,
        cost_usd=result.cost_usd,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )


def run_suite(
    runner: Runner,
    questions: list[dict],
    conn: sqlite3.Connection,
    config: str,
    model: str,
    run: int = 1,
) -> EvalReport:
    """Run every question through one system and score the results.

    Each question starts from a clean conversation: the dev questions are
    independent, and carrying context between them would leak one answer into
    the next.

    Args:
        runner: The system under test.
        questions: Gold records.
        conn: Read-only connection for scoring.
        config: Config name for the report ("agent" or "baseline").
        model: Model label for the report.
        run: 1-based repeat index, for variance measurement.

    Returns:
        EvalReport: Per-question scores and aggregate metrics.
    """
    report = EvalReport(config=config, model=model, run=run)
    for question in questions:
        runner.reset()
        result = runner.run(question["question"])
        score = score_run(conn, result, question)
        report.scores.append(score)
        mark = "PASS" if score.passed else ("WRONG" if score.executed else "ERROR")
        print(
            f"  {score.id}  {mark:<5}  {score.latency_s:5.2f}s  "
            f"{score.attempts} call(s)  {score.question[:58]}"
        )
    print(
        f"  -> {config}/{model}: {report.accuracy:.0%} correct, "
        f"P50 {report.p50_latency:.2f}s\n"
    )
    return report


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def group_reports(
    reports: list[EvalReport],
) -> dict[tuple[str, str], list[EvalReport]]:
    """Group repeated runs of the same config and model together.

    Args:
        reports: All reports produced by this invocation.

    Returns:
        dict: (config, model) -> its runs, in the order first seen.
    """
    grouped: dict[tuple[str, str], list[EvalReport]] = {}
    for report in reports:
        grouped.setdefault((report.config, report.model), []).append(report)
    return grouped


def render_markdown(reports: list[EvalReport]) -> str:
    """Build the comparison document for the results directory.

    Args:
        reports: One report per config/model combination.

    Returns:
        str: Markdown with a summary table and a per-question breakdown.
    """
    lines = [
        "# Text-to-SQL evaluation",
        "",
        f"10 dev questions - {QUERIES_PER_DAY:,} queries/day assumed for cost projection.",
        "",
        "| Config | Model | Exact | Content | Executes | P50 | P95 | $/day @30k |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def spread(values: list[float]) -> str:
        """Format a metric as a mean, with the observed range when repeated."""
        mean = statistics.mean(values)
        if len(values) == 1 or min(values) == max(values):
            return f"{mean:.0%}"
        return f"{mean:.0%} ({min(values):.0%}-{max(values):.0%})"

    for (config, model), group in group_reports(reports).items():
        lines.append(
            f"| {config} | {model} | "
            f"{spread([r.accuracy for r in group])} | "
            f"{spread([r.content_accuracy for r in group])} | "
            f"{spread([r.execution_rate for r in group])} | "
            f"{statistics.mean(r.p50_latency for r in group):.2f}s | "
            f"{max(r.p95_latency for r in group):.2f}s | "
            f"${statistics.mean(r.daily_cost for r in group):,.2f} |"
        )

    runs = max(len(g) for g in group_reports(reports).values())
    if runs > 1:
        lines += [
            "",
            f"Each row is the mean of {runs} independent runs, with the observed "
            "range in brackets. Temperature is 0, so the spread is provider-side "
            "non-determinism — worth knowing before trusting any single number "
            "from a 10-question set, where one question is 10 percentage points.",
        ]

    lines += [
        "",
        "**Exact** = result set matches the gold exactly (column-order and "
        "tie-order tolerant). **Content** = the right values are present, "
        "ignoring how columns are packaged — e.g. `FirstName, LastName` instead "
        "of a single `Name`. The gap between them is formatting, not wrong data.",
    ]

    for group in group_reports(reports).values():
        report = group[0]  # Detail from the first run; the table above has the spread.
        suffix = f" (run 1 of {len(group)})" if len(group) > 1 else ""
        lines += ["", f"## {report.config} / {report.model}{suffix}", "",
                  "| Q | Tier | Exact | Content | Calls | Latency | Question |",
                  "|---|---|---|---|---|---|---|"]
        for score in report.scores:
            mark = "PASS" if score.passed else ("wrong" if score.executed else "error")
            content = "yes" if score.content_passed else "no"
            lines.append(
                f"| {score.id} | {score.tier} | {mark} | {content} | {score.attempts} | "
                f"{score.latency_s:.2f}s | {score.question} |"
            )
        failures = [s for s in report.scores if not s.passed]
        if failures:
            lines += ["", "Failures:", ""]
            for score in failures:
                detail = score.error or f"returned: {score.answer[:120]}"
                lines.append(f"- **{score.id}** - {detail}")
    return "\n".join(lines) + "\n"


def write_dev_answers(report: EvalReport, path: Path) -> None:
    """Write the deliverable answer file for the 10 dev questions.

    Args:
        report: The report whose SQL and answers should be submitted.
        path: Destination JSON path.
    """
    payload = {
        score.id: {
            "sql": score.sql,
            "answer": score.answer or (score.error or "No result."),
        }
        for score in report.scores
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {path}")


def main() -> None:
    """Entry point for `uv run eval`."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate the text-to-SQL agent.")
    parser.add_argument("--db", default="data/Chinook.db")
    parser.add_argument("--questions", default="data/dev_questions_with_answers.json")
    parser.add_argument(
        "--models",
        default=DEFAULT_MODEL,
        help=f"Comma-separated model keys. Available: {', '.join(MODELS)}",
    )
    parser.add_argument(
        "--configs", default="agent,baseline", help="Comma-separated: agent, baseline"
    )
    parser.add_argument("--out", default="results", help="Directory for reports")
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Run the suite this many times to measure run-to-run variance",
    )
    parser.add_argument(
        "--answers",
        default="data/dev_answers.json",
        help="Where to write the dev answers deliverable",
    )
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    conn = open_read_only(args.db)
    schema = build_schema_context(conn)

    reports: list[EvalReport] = []
    for model_key in args.models.split(","):
        client = OpenAIClient(model_key.strip())
        label = client.spec.label
        for config in args.configs.split(","):
            config = config.strip()
            for run in range(1, args.repeats + 1):
                suffix = f" (run {run}/{args.repeats})" if args.repeats > 1 else ""
                print(f"Running {config} on {label}{suffix}...")
                if config == "agent":
                    runner: Runner = AgentRunner(
                        TextToSQLAgent(conn, client, schema), label
                    )
                elif config == "baseline":
                    runner = BaselineRunner(client, conn, label)
                else:
                    raise SystemExit(f"Unknown config '{config}'")
                reports.append(run_suite(runner, questions, conn, config, label, run))

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    (out_dir / "comparison.md").write_text(render_markdown(reports))
    (out_dir / "raw_results.json").write_text(
        json.dumps(
            [
                {"config": r.config, "model": r.model, "run": r.run,
                 "scores": [vars(s) for s in r.scores]}
                for r in reports
            ],
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"Wrote {out_dir / 'comparison.md'}")

    agent_reports = [r for r in reports if r.config == "agent"]
    if agent_reports:
        best = max(agent_reports, key=lambda r: (r.accuracy, -r.p50_latency))
        write_dev_answers(best, Path(args.answers))


if __name__ == "__main__":
    main()

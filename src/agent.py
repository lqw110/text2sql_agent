"""Agent logic for text-to-SQL conversion.

Architecture: **table selection, then generation, with a guarded repair loop.**

    question -> select tables -> generate -> read-only guard -> EXPLAIN -> execute -> answer
                                      ^                                        |
                                      +-------------- repair (on error) -------+

The table-selection step (`src/router.py`) is one extra model call, run on
every question, that picks which tables are relevant before the generation
prompt is built — see that module's docstring for the latency/cost trade-off
this makes, and when it's worth it versus sending the full schema every time.

Why not a tool-calling agent that discovers the schema itself, beyond that one
selection call? Because the design target is sub-3-second end-to-end latency,
and a schema this size fits comfortably in a single prompt once filtered. Every
additional tool hop is another network round-trip buying information we
already have.

The repair loop costs nothing on the happy path: it only runs when SQLite
rejects the query, and it feeds the real database error back to the model rather
than asking it to guess again.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

from .diagnostics import diagnose_empty_result
from .llm import OpenAIClient
from .prompts import REPAIR_PROMPT, SQL_RESPONSE_SCHEMA, SYSTEM_PROMPT
from .router import select_relevant_tables
from .safety import UnsafeSQLError, ensure_read_only, explain, query_timeout
from .schema import SchemaContext

# Hard cap on rows pulled into memory from a single query.
MAX_ROWS = 5_000
# Rows shown in the one-line human-readable summary.
SUMMARY_ITEMS = 8


@dataclass
class AgentResult:
    """Everything one question produced, including the operational metrics.

    Attributes:
        question: The natural-language question asked.
        sql: Final SQL that ran (empty if the agent never produced valid SQL).
        columns: Column names of the result set.
        rows: Result rows as dicts.
        answer: Deterministic human-readable summary of `rows` when a query
            ran, or the model's direct answer to a general SQL question when
            no query was needed.
        assumptions: Any assumption the model flagged while interpreting.
        hint: Explanation of an empty result, when the cause is a filter value
            the database doesn't hold. None when there are rows, or when no
            specific cause can be identified.
        error: Error text if the agent gave up, else None.
        attempts: Generation/repair model calls made (1 = no repair needed).
            Does not include the table-selection call — its cost is folded
            into `cost_usd`/`prompt_tokens`/`completion_tokens` instead.
        latency_s: End-to-end wall-clock seconds, including SQL execution.
        cost_usd: Total inference cost for this question.
        prompt_tokens: Input tokens across all attempts.
        completion_tokens: Output tokens across all attempts.
    """

    question: str
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    assumptions: str = ""
    hint: str | None = None
    error: str | None = None
    attempts: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def ok(self) -> bool:
        """Whether the agent returned executable SQL and results, or a direct answer."""
        return self.error is None and (bool(self.sql) or bool(self.answer))


def format_value(value: Any) -> str:
    """Render one cell for the human-readable summary.

    Args:
        value: Any SQLite value.

    Returns:
        str: Floats to 2 decimals, integers with thousands separators, NULL for None.
    """
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def summarize_rows(columns: list[str], rows: list[dict[str, Any]]) -> str:
    """Summarize a result set in one line, without calling a model.

    A second LLM call would add roughly a second of latency and introduce a path
    where the prose disagrees with the table. Formatting in Python is instant and
    cannot hallucinate a number that isn't in the result set.

    Args:
        columns: Column names, in select order.
        rows: Result rows.

    Returns:
        str: e.g. "Rock (826.65), Latin (382.14), ... (5 rows)".
    """
    if not rows:
        return "No rows returned."

    shown = rows[:SUMMARY_ITEMS]
    if len(columns) == 1:
        parts = [format_value(row[columns[0]]) for row in shown]
    elif len(columns) == 2:
        label, measure = columns
        parts = [f"{row[label]} ({format_value(row[measure])})" for row in shown]
    else:
        parts = [
            "; ".join(f"{col}={format_value(row[col])}" for col in columns)
            for row in shown
        ]

    summary = ", ".join(parts)
    if len(rows) > len(shown):
        summary += f", ... ({len(rows):,} rows total)"
    elif len(rows) > 1:
        summary += f" ({len(rows):,} rows)"
    return summary


class TextToSQLAgent:
    """Converts natural-language questions to validated, executed SQL."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        client: OpenAIClient,
        schema: SchemaContext,
        max_repairs: int = 2,
        history_turns: int = 4,
        timeout_s: float = 10.0,
    ):
        """Wire the agent to a database and a model.

        Args:
            conn: Read-only connection to the target database.
            client: OpenAI client bound to one model.
            schema: Schema context injected into the system prompt.
            max_repairs: Extra model calls allowed after a failed query.
            history_turns: Prior question/SQL pairs kept for follow-ups.
            timeout_s: Wall-clock budget for a single SQL execution.
        """
        self.conn = conn
        self.client = client
        self.schema = schema
        self.max_repairs = max_repairs
        self.history_turns = history_turns
        self.timeout_s = timeout_s
        self.last_sql = ""  # Backs the CLI's /sql command.
        self._history: list[dict[str, str]] = []
        self._selected_tables: set[str] = set()

    def reset(self) -> None:
        """Forget the conversation so far. Backs the CLI's /clear command."""
        self._history = []
        self._selected_tables = set()

    def _execute(self, sql: str) -> tuple[list[str], list[dict[str, Any]]]:
        """Validate and run one statement against the database.

        Args:
            sql: Candidate SQL from the model.

        Returns:
            tuple: (column names, rows as dicts).

        Raises:
            UnsafeSQLError: If the statement is not a single read-only query.
            sqlite3.Error: If the statement fails to compile or execute.
        """
        statement = ensure_read_only(sql)
        explain(self.conn, statement)  # Compile-only: catches hallucinated schema.
        with query_timeout(self.conn, self.timeout_s):
            cursor = self.conn.execute(statement)
            columns = [d[0] for d in cursor.description]
            rows = [dict(zip(columns, row)) for row in cursor.fetchmany(MAX_ROWS)]
        return columns, rows

    def ask(self, question: str) -> AgentResult:
        """Answer one question end to end.

        Args:
            question: Natural-language question, possibly a follow-up.

        Returns:
            AgentResult: SQL, rows, summary, and the latency/token/cost metrics.
        """
        started = time.perf_counter()
        result = AgentResult(question=question)

        routing = select_relevant_tables(self.client, self.schema, question)
        result.cost_usd += routing.cost_usd
        result.prompt_tokens += routing.prompt_tokens
        result.completion_tokens += routing.completion_tokens
        # Accumulate across a conversation: a follow-up ("now show the bottom
        # 3 instead") can lean on a table this turn's router wouldn't pick on
        # its own, since the follow-up alone doesn't name it.
        self._selected_tables.update(routing.tables)
        selected = [t for t in self.schema.table_names if t in self._selected_tables]
        system_prompt = SYSTEM_PROMPT.format(schema=self.schema.to_prompt(only_tables=selected))

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self._history)
        messages.append({"role": "user", "content": question})

        for attempt in range(self.max_repairs + 1):
            completion = self.client.complete(messages, json_schema=SQL_RESPONSE_SCHEMA)
            result.attempts = attempt + 1
            result.cost_usd += completion.cost_usd
            result.prompt_tokens += completion.prompt_tokens
            result.completion_tokens += completion.completion_tokens

            payload = completion.as_json()
            sql = (payload.get("sql") or "").strip()
            result.assumptions = payload.get("assumptions", "")

            if not sql:
                conceptual_answer = (payload.get("answer") or "").strip()
                if conceptual_answer:
                    # A general SQL question, answered directly — no query needed.
                    result.answer = conceptual_answer
                    result.error = None
                    break
                # The model declined: the question isn't answerable from this schema.
                result.error = result.assumptions or "The model returned no SQL."
                break

            result.sql = sql
            self.last_sql = sql
            try:
                result.columns, result.rows = self._execute(sql)
                result.answer = summarize_rows(result.columns, result.rows)
                if not result.rows:
                    # Zero rows is often a wrong literal, not an empty answer.
                    result.hint = diagnose_empty_result(sql, self.schema)
                result.error = None
                self._remember(question, sql)
                break
            except (UnsafeSQLError, sqlite3.Error) as exc:
                result.error = str(exc)
                if attempt == self.max_repairs:
                    break
                messages.append({"role": "assistant", "content": completion.text})
                messages.append(
                    {"role": "user", "content": REPAIR_PROMPT.format(sql=sql, error=exc)}
                )

        result.latency_s = time.perf_counter() - started
        return result

    def _remember(self, question: str, sql: str) -> None:
        """Record a successful turn so follow-up questions have context.

        Only successful turns are kept — replaying a failed attempt would teach
        the model to repeat it. The history is trimmed so a long session doesn't
        grow the prompt (and the latency) without bound.

        Args:
            question: The question that succeeded.
            sql: The SQL that answered it.
        """
        self._history.append({"role": "user", "content": question})
        self._history.append(
            {"role": "assistant", "content": json.dumps({"sql": sql, "assumptions": ""})}
        )
        del self._history[: -2 * self.history_turns]

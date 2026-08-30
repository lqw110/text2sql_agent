"""Guardrails for executing model-generated SQL.

Two independent layers protect the customer's database:

1. A static check (:func:`ensure_read_only`) that rejects anything that is not a
   single read-only statement. This exists mainly for *user experience* — it
   fails fast with a message a human can act on.
2. A read-only SQLite connection (:func:`open_read_only`). This is the actual
   guarantee: even if the static check were bypassed, SQLite itself refuses the
   write.

Never rely on the regex alone. Rely on the connection.
"""

from __future__ import annotations

import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# Statements that must never reach a customer database from a BI tool.
FORBIDDEN_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE",
    "TRUNCATE", "ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX", "GRANT",
)

_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")


class UnsafeSQLError(Exception):
    """Raised when generated SQL is not a single read-only statement."""


class QueryTimeout(Exception):
    """Raised when a query exceeds the configured wall-clock budget."""


def strip_comments(sql: str) -> str:
    """Remove SQL comments, leaving string literals untouched.

    A regex can't do this safely: ``WHERE Note = 'a -- b'`` contains what looks
    like a line comment but isn't. So we scan character by character, tracking
    whether we're inside a quoted literal.

    Args:
        sql: Raw SQL text.

    Returns:
        str: The same SQL with `--` and `/* */` comments removed.
    """
    out: list[str] = []
    index, length, in_string = 0, len(sql), False

    while index < length:
        char = sql[index]
        if in_string:
            out.append(char)
            if char == "'":
                in_string = False
            index += 1
        elif char == "'":
            in_string = True
            out.append(char)
            index += 1
        elif sql.startswith("--", index):
            newline = sql.find("\n", index)
            index = length if newline == -1 else newline
        elif sql.startswith("/*", index):
            close = sql.find("*/", index + 2)
            index = length if close == -1 else close + 2
            out.append(" ")
        else:
            out.append(char)
            index += 1
    return "".join(out)


def _blank_literals(sql: str) -> str:
    """Blank out string literals so keyword scanning can't false-positive.

    Without this, a legitimate query like ``WHERE Name = 'Delete Forever'``
    would trip the DELETE check.

    Args:
        sql: SQL text, comments already removed.

    Returns:
        str: SQL with the contents of string literals emptied.
    """
    return _STRING_LITERAL.sub("''", sql)


def ensure_read_only(sql: str) -> str:
    """Validate that `sql` is exactly one read-only statement, and normalize it.

    Comments are stripped *before* the trailing semicolon is removed. Order
    matters: a query ending `LIMIT 5;  -- adjust per dialect` would otherwise
    keep an interior ';' and be misread as two statements.

    Args:
        sql: SQL text produced by the model.

    Returns:
        str: The statement with comments, surrounding whitespace, and the
            trailing ';' removed — ready to execute.

    Raises:
        UnsafeSQLError: If the text is empty, contains multiple statements, does
            not start with SELECT/WITH, or contains a forbidden keyword.
    """
    statement = strip_comments(sql).strip().rstrip(";").strip()
    if not statement:
        raise UnsafeSQLError("The model returned an empty query.")

    scannable = _blank_literals(statement)

    if ";" in scannable:
        raise UnsafeSQLError(
            "Multiple SQL statements are not allowed; expected a single SELECT."
        )

    first_word = re.match(r"\s*(\w+)", scannable)
    if not first_word or first_word.group(1).upper() not in {"SELECT", "WITH"}:
        raise UnsafeSQLError(
            f"Only SELECT/WITH queries are allowed, got: {first_word.group(1) if first_word else '?'}"
        )

    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", scannable, re.IGNORECASE):
            raise UnsafeSQLError(f"Query contains a forbidden keyword: {keyword}")

    return statement


def open_read_only(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection that physically cannot write.

    Args:
        db_path: Path to the SQLite file.

    Returns:
        sqlite3.Connection: Connection opened with URI ``mode=ro``.

    Raises:
        FileNotFoundError: If the database file does not exist.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Database file not found: {db_path}\nRun ./setup.sh to create it."
        )
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def query_timeout(conn: sqlite3.Connection, seconds: float) -> Iterator[None]:
    """Abort any query on `conn` that runs longer than `seconds`.

    SQLite has no native statement timeout, so we install a progress handler
    that SQLite invokes every N virtual-machine instructions; returning a
    non-zero value aborts the statement.

    Args:
        conn: Connection to guard.
        seconds: Wall-clock budget for statements run inside the block.

    Yields:
        None: Control returns to the caller with the handler installed.
    """
    deadline = time.monotonic() + seconds

    def _handler() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_handler, 1000)
    try:
        yield
    finally:
        conn.set_progress_handler(None, 0)


def explain(conn: sqlite3.Connection, sql: str) -> None:
    """Compile `sql` without running it, to surface schema errors cheaply.

    ``EXPLAIN`` asks SQLite to prepare the statement, which catches unknown
    tables, unknown columns, and syntax errors while scanning zero rows. This is
    how we detect hallucinated schema before paying for execution.

    Args:
        conn: Active connection.
        sql: A validated read-only statement.

    Raises:
        sqlite3.Error: If the statement does not compile.
    """
    conn.execute(f"EXPLAIN {sql}").fetchone()

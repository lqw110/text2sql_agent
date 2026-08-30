"""Interactive text-to-SQL CLI. Run with: uv run cli (or python -m src.cli)

Point it at any SQLite database and ask questions in English:

    uv run cli --db data/Chinook.db --model gpt-5-mini

Every answer shows the SQL that produced it. That is deliberate — a BI tool the
user cannot audit is a tool they cannot trust with a decision.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table as RichTable

from .agent import AgentResult, TextToSQLAgent, format_value
from .llm import DEFAULT_MODEL, MODELS, OpenAIClient
from .safety import open_read_only
from .schema import SchemaContext, build_schema_context

# Rows rendered on screen. The full result set still reaches the summary line.
MAX_DISPLAY_ROWS = 20

HELP = """[bold]Ask anything about the database in plain English.[/bold]

  [cyan]/schema[/cyan] [dim][table][/dim]   show the schema the agent sees
  [cyan]/sql[/cyan]             show the last generated query
  [cyan]/clear[/cyan]           forget the conversation so far
  [cyan]/model[/cyan]           show the active model
  [cyan]/help[/cyan]            show this help
  [cyan]exit[/cyan] | [cyan]quit[/cyan]     leave

Follow-up questions keep context: ask "top 5 genres by sales", then "now show
the bottom 3"."""


def render_schema(console: Console, schema: SchemaContext, table: str | None) -> None:
    """Print the schema, optionally narrowed to one table.

    Args:
        console: Output console.
        schema: The schema context the agent reasons over.
        table: Table name to show, or None for everything.
    """
    if table is None:
        console.print(Panel(schema.to_prompt(), title="Schema", border_style="blue"))
        return

    match = next((t for t in schema.tables if t.name.lower() == table.lower()), None)
    if match is None:
        console.print(f"[red]No table named '{table}'.[/red] "
                      f"Available: {', '.join(schema.table_names)}")
        return

    detail = RichTable(title=f"{match.name} ({match.row_count:,} rows)", box=None)
    detail.add_column("Column", style="cyan")
    detail.add_column("Type")
    detail.add_column("Key", style="dim")
    for column in match.columns:
        key = "PK" if column.is_primary_key else (f"-> {column.references}" if column.references else "")
        detail.add_row(column.name, column.type, key)
    console.print(detail)


def render_result(console: Console, result: AgentResult) -> None:
    """Print one answer: the SQL, the rows, and what it cost.

    Args:
        console: Output console.
        result: What the agent produced.
    """
    if result.sql:
        console.print(
            Panel(
                Syntax(result.sql, "sql", theme="ansi_dark", word_wrap=True),
                title="SQL",
                border_style="green" if result.ok else "red",
            )
        )

    if result.error:
        console.print(Panel(result.error, title="Could not answer", border_style="red"))
        return

    if not result.sql:
        # A general SQL question, answered directly instead of via a query.
        console.print(Panel(result.answer, title="Answer", border_style="cyan"))
        tokens = result.prompt_tokens + result.completion_tokens
        console.print(
            f"[dim]{result.latency_s:.2f}s · {result.attempts} model call(s) · "
            f"{tokens:,} tokens · ${result.cost_usd:.5f}[/dim]\n"
        )
        return

    if result.assumptions:
        console.print(f"[dim]Assumption: {result.assumptions}[/dim]")

    table = RichTable(box=None, header_style="bold cyan", pad_edge=False)
    for column in result.columns:
        table.add_column(column)
    for row in result.rows[:MAX_DISPLAY_ROWS]:
        table.add_row(*(format_value(row[c]) for c in result.columns))
    console.print(table)

    if result.hint:
        console.print(f"[yellow]{result.hint}[/yellow]")

    if len(result.rows) > MAX_DISPLAY_ROWS:
        console.print(f"[dim]... {len(result.rows) - MAX_DISPLAY_ROWS:,} more rows[/dim]")

    tokens = result.prompt_tokens + result.completion_tokens
    console.print(
        f"[dim]{len(result.rows):,} rows · {result.latency_s:.2f}s · "
        f"{result.attempts} model call(s) · {tokens:,} tokens · "
        f"${result.cost_usd:.5f}[/dim]\n"
    )


def handle_command(
    console: Console, agent: TextToSQLAgent, schema: SchemaContext, line: str
) -> bool:
    """Handle a slash command.

    Args:
        console: Output console.
        agent: The live agent, for state-changing commands.
        schema: Schema context for /schema.
        line: The raw input line, starting with '/'.

    Returns:
        bool: True if the line was a recognised command.
    """
    command, _, argument = line[1:].partition(" ")
    command = command.lower()

    if command == "help":
        console.print(Panel(HELP, border_style="blue"))
    elif command == "schema":
        render_schema(console, schema, argument.strip() or None)
    elif command == "sql":
        console.print(agent.last_sql or "[dim]Nothing generated yet.[/dim]")
    elif command == "clear":
        agent.reset()
        console.print("[dim]Conversation cleared.[/dim]")
    elif command == "model":
        console.print(f"[dim]{agent.client.spec.label} ({agent.client.spec.id})[/dim]")
    else:
        console.print(f"[red]Unknown command '/{command}'.[/red] Try /help")
    return True


def main() -> None:
    """Entry point for `uv run cli`."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Interactive text-to-SQL CLI.")
    parser.add_argument("--db", default="data/Chinook.db", help="Path to a SQLite database")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"One of: {', '.join(MODELS)}"
    )
    parser.add_argument(
        "--no-sample-values",
        action="store_true",
        help="Skip reading distinct values from low-cardinality columns "
        "(use when the database holds sensitive data)",
    )
    args = parser.parse_args()

    console = Console()
    try:
        conn = open_read_only(args.db)
        schema = build_schema_context(conn, include_sample_values=not args.no_sample_values)
        client = OpenAIClient(args.model)
    except (FileNotFoundError, RuntimeError, KeyError) as exc:
        console.print(f"[red]{exc}[/red]")
        sys.exit(1)

    agent = TextToSQLAgent(conn, client, schema)

    console.print(
        Panel(
            f"[bold]Text-to-SQL[/bold]  ·  {client.spec.label}  ·  {args.db}\n"
            f"[dim]{len(schema.tables)} tables: {', '.join(schema.table_names)}[/dim]\n\n"
            "Ask a question, or /help for commands.",
            border_style="cyan",
        )
    )

    while True:
        try:
            line = console.input("[bold cyan]sql>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/dim]")
            break

        if not line:
            continue
        if line.lower() in {"exit", "quit"}:
            console.print("[dim]Bye.[/dim]")
            break
        if line.startswith("/"):
            handle_command(console, agent, schema, line)
            continue

        try:
            with console.status("[dim]thinking...[/dim]", spinner="dots"):
                result = agent.ask(line)
        except KeyboardInterrupt:
            console.print("[dim]Cancelled.[/dim]")
            continue
        except Exception as exc:  # Network/API failures must not kill the session.
            console.print(f"[red]Request failed:[/red] {exc}")
            continue

        render_result(console, result)


if __name__ == "__main__":
    main()

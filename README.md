# Text-to-SQL Agent

An interactive terminal agent that answers natural-language questions about
any SQLite database — shows the SQL it wrote, runs it, and answers follow-up
questions with conversation context. Built on the OpenAI API.

```
sql> what are the top 5 genres by total sales?
sql> now show the bottom 3 instead
sql> what's the difference between a JOIN and ORDER BY?
```

It also answers general SQL questions directly, without writing a query, when
that's what's actually being asked.

---

## Setup

Requires Python 3.11+, [uv](https://github.com/astral-sh/uv), `curl`, and `sqlite3`.

```bash
./setup.sh                                   # downloads a sample SQLite database (Chinook)
uv sync                                      # installs dependencies
cp .env.example .env                         # then paste your key into .env
```

`.env` needs one variable:

```
OPENAI_API_KEY=sk-...
```

`OPENAI_API_KEY` is the only required environment variable. It can also be
exported into the shell instead of using `.env`.

## Run

```bash
uv run cli
```

Or without the console script:

```bash
python -m src.cli
```

Options: `--db PATH` (any SQLite database), `--model KEY`, `--no-sample-values`.

Inside the session: ask questions in plain English, use `/schema`, `/sql`,
`/clear`, `/model`, `/help`, and `exit` or `quit` to leave. Follow-ups keep
context — ask *"top 5 genres by sales"*, then *"now show the bottom 3 instead"*.

## Evaluate

```bash
uv run eval                                              # agent vs. a naive baseline
uv run eval --models gpt-5-nano,gpt-5-mini,gpt-5 --repeats 3   # bake-off + variance
uv run manualtest --question "..." --sql "..."           # add & score one hand-written case
uv run judge --questions your_file.json                  # score against prose-only answers
uv run pytest                                             # unit tests
```

Writes `results/comparison.md` and `results/raw_results.json`.

---

## How it works

Every question goes through table selection, then generation, with a guarded
repair loop:

```
question -> select tables -> generate -> read-only guard -> EXPLAIN -> execute -> answer
                                  ^                                        |
                                  +-------------- repair (on error) -------+
```

**Table selection** (`src/router.py`) is one model call, run on every
question, that reads a compact table-and-column listing and picks which
tables are relevant before the generation prompt is built. Generation then
only sees that subset (`SchemaContext.to_prompt(only_tables=...)`) instead of
the whole schema every time — the tables a chosen table joins to are pulled in
automatically, so a bridge table between two relevant tables is never silently
dropped. This trades one extra round-trip per question for a smaller
generation prompt: on a schema too large to fit in context at all, that trade
is the point; on a small schema it's a smaller win, since the schema would
have fit in one prompt anyway.

**Schema context** (`src/schema.py`) gives the model three things: structure
(tables, columns, primary keys), join paths (foreign keys rendered as
`ArtistId -> Artist.ArtistId`, so joins are never guessed), and vocabulary —
the distinct values of low-cardinality text columns, which is what prevents
`WHERE Country = 'BR'` when the column holds `'Brazil'`.

Vocabulary columns are identified by whether values *repeat*: an identifier
column (email, fax, address) has one distinct value per populated row, while a
categorical column has far fewer. Lookup tables like `Genre` are the
deliberate exception, detected by shape. The effect is that emails and phone
numbers stay out of the prompt — both token waste and a PII leak.
`--no-sample-values` disables the whole mechanism for sensitive databases.

**Safety** (`src/safety.py`) has two layers. A static check rejects anything
that isn't a single read-only `SELECT`/`WITH`; it exists for good error
messages. The actual guarantee is that the connection is opened `mode=ro`, so
SQLite itself refuses writes. Queries also run under a wall-clock timeout via
a progress handler.

**Validation before execution.** `EXPLAIN <sql>` compiles the statement
without scanning a row, which catches hallucinated tables and columns for
free. Only genuine execution errors reach the repair loop, which feeds the
real SQLite error back to the model — up to two retries.

**General SQL questions get answered directly.** If a question is about SQL
syntax or concepts rather than this database's data ("what's the difference
between a JOIN and sorting?"), the model answers it in plain language instead
of forcing a query — same call, same structured-output schema, just a
different field populated (`answer` instead of `sql`). No separate
classifier call is needed for this: the decision and the response are the
same shape of thing, decided inline.

**Stated assumptions.** When a question contains a word that can be measured
more than one way — "best customer", "top tracks", "recent sales" — the agent
picks the most common business reading and says which one it picked, shown
above the results. A silent interpretation is worse than a stated one,
because the user cannot correct an assumption they were never shown.

**Structured output.** Generation is constrained to
`{"sql": ..., "assumptions": ..., "answer": ...}`, so SQL never has to be
regexed out of prose. Models that narrate anyway fall back to text extraction.

**Empty results get explained.** A query that returns zero rows is often a
wrong filter literal, not a genuinely empty answer. Since the schema context
already holds the real values of low-cardinality columns
(`src/diagnostics.py`), a filter that matches nothing gets checked against
them and surfaced as a hint: *"no rows — `Country` holds 'Brazil', not 'BR'"*.

**Result summaries are formatted in Python, not by a second model call.**
That saves latency and makes it impossible for the summary to disagree with
the table it describes.

## How it's validated

Scoring is **execution result match**: run the generated SQL, run the gold
SQL, compare result sets. Comparing SQL strings would fail correct queries
that phrase a join differently, and pass queries that look right but return
nothing.

Two deliberate tolerances, both tested in `tests/test_scoring.py`:

- **Column order** doesn't change an answer, so a permutation of the same
  columns passes.
- **Tie order** isn't defined by SQL. Two rows tied on the sort column may
  come back in either order, so the sort column (read from the gold query's
  own `ORDER BY`, not guessed from the data) must match position by position,
  while rows tied on it may be permuted.

Everything else is strict: row counts, values, and ordering.

A second, laxer metric — **content match** — asks whether the right values
are present regardless of how columns are packaged. Reporting both separates
*"the agent got the data wrong"* from *"the agent formatted it differently."*

For questions whose ground truth is only human-written prose, with no
reference query or expected rows, `src/judge.py` scores them with a model
instead — and `uv run judge` measures that judge against the questions that
*do* have real ground truth, so it's never trusted blind.

`tests/test_scoring.py` covers the scorer itself, including a calibration
check that every gold query scores as correct against its own expected
result — a silently broken scorer would depress every number downstream with
no other symptom.

## Project layout

```
src/
  cli.py         interactive REPL, slash commands, rendering
  agent.py       select tables -> generate -> guard -> EXPLAIN -> execute -> repair
  router.py      per-question table selection, for schemas too large to send whole
  schema.py      introspection -> compact DDL, join paths, vocabulary
  llm.py         OpenAI client, model registry with pricing, SQL extraction
  prompts.py     system + repair prompts, and a naive baseline for comparison
  safety.py      read-only guard, read-only connection, timeout, EXPLAIN
  diagnostics.py explains an empty result against the schema's known values
  scoring.py     what counts as a correct result — the measuring instrument
  judge.py       LLM-as-judge scoring for prose-only ground truth
  evaluate.py    runners, bake-off, cost projection, reporting
  manual_test.py add and score one hand-written test case
  judge_eval.py  score a question set with the judge, cross-checked against the strict scorer
  utils.py       DB helpers
tests/
  test_scoring.py, test_diagnostics.py, test_judge.py
data/
  Chinook.db                        sample database (a digital music store)
  dev_questions_with_answers.json   example question set with gold SQL + expected rows
```

## Known limitations / what's next

- **Tail latency.** P95 typically runs well above P50, driven by provider-side
  cold starts. A P50 latency target is a different thing from a P95 one.
- **A held-out evaluation set.** The bundled question set is small and easy to
  overfit prompt rules against by hand. A larger, tiered, held-out set is the
  honest next step before trusting any single accuracy number.
- **Prompt caching.** The schema-and-rules prefix is close to byte-identical
  across calls within a session; OpenAI's prompt caching should cut a real
  chunk off per-query cost with no architecture change.
- **Complexity-based model routing.** The model registry is a cost ladder
  (`gpt-5-nano` / `gpt-5-mini` / `gpt-5`) but nothing yet escalates
  automatically when a query is unusually complex or fails validation —
  today the tier is a fixed `--model` flag, not a per-query decision.
- **Schema refresh.** The schema is read once at startup
  (`build_schema_context`, called from `cli.py` `main`), so a table added
  mid-session stays invisible to both generation and table selection.
- **Production hardening**: per-user read-only credentials rather than one
  shared connection, row- and column-level access control, an audit log of
  every question and generated query, and query cost limits
  (`EXPLAIN QUERY PLAN` before execution) are all still open.
- **SQLite-specific introspection.** Schema introspection uses
  `PRAGMA table_info`/`foreign_key_list`. Postgres/MySQL would need an
  `information_schema`-based implementation of the same interface.

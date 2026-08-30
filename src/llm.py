"""Thin OpenAI client, plus the model registry the bake-off runs over.

Every call returns a :class:`Completion` carrying latency and token counts
alongside the text — latency and cost are first-class concerns for an
interactive tool, so those numbers are captured at the source rather than
reconstructed later.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

from openai import OpenAI


def extract_sql(text: str) -> str:
    """Recover a SQL statement from a free-form model response.

    Needed in two places: the customer's baseline prompt returns prose with
    markdown fences, and some models narrate before answering even under
    constrained decoding.

    Args:
        text: Raw model response.

    Returns:
        str: Best-effort SQL, or an empty string if none is discernible.
    """
    body = text.strip()

    if "```" in body:
        fenced = body.split("```")
        if len(fenced) > 1:
            block = fenced[1]
            if block.lower().startswith("sql"):
                block = block[3:]
            return block.strip()

    # No fence: take everything from the first SELECT/WITH onward.
    match = re.search(r"\b(SELECT|WITH)\b", body, re.IGNORECASE)
    if match:
        return body[match.start():].strip()
    return ""


@dataclass(frozen=True)
class ModelSpec:
    """A candidate model and what it costs to serve.

    Attributes:
        id: OpenAI model identifier.
        label: Short human-readable name for tables and reports.
        input_cost_per_m: USD per million input tokens.
        output_cost_per_m: USD per million output tokens.
    """

    id: str
    label: str
    input_cost_per_m: float
    output_cost_per_m: float


# Candidates, ordered cheapest first. Deliberately a cost ladder: for a task
# this narrow (one SQL query, short output), the interesting question is not
# "which model is best" but "how far down the price curve can we go before
# accuracy breaks". Prices are USD per million tokens, verified against
# platform.openai.com/docs/pricing on 2026-08-26 — reverify before quoting
# them, since list prices change.
MODELS: dict[str, ModelSpec] = {
    "gpt-5-nano": ModelSpec(
        id="gpt-5-nano",
        label="GPT-5 Nano",
        input_cost_per_m=0.05,
        output_cost_per_m=0.40,
    ),
    "gpt-5-mini": ModelSpec(
        id="gpt-5-mini",
        label="GPT-5 Mini",
        input_cost_per_m=0.25,
        output_cost_per_m=2.00,
    ),
    "gpt-5": ModelSpec(
        id="gpt-5",
        label="GPT-5",
        input_cost_per_m=1.25,
        output_cost_per_m=10.00,
    ),
}

DEFAULT_MODEL = "gpt-5-mini"


@dataclass
class Completion:
    """One model response with the operational metrics attached.

    Attributes:
        text: Raw response content.
        prompt_tokens: Input tokens billed.
        completion_tokens: Output tokens billed.
        latency_s: Wall-clock seconds for the request.
        model: Model spec that produced it.
    """

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: ModelSpec

    @property
    def cost_usd(self) -> float:
        """Cost of this single call in USD."""
        return (
            self.prompt_tokens * self.model.input_cost_per_m
            + self.completion_tokens * self.model.output_cost_per_m
        ) / 1_000_000

    def as_json(self) -> dict:
        """Parse the response body as JSON, falling back to text extraction.

        Not every model honours constrained JSON decoding — some reasoning
        models narrate their thinking first regardless. Rather than scoring
        those models at zero for a formatting quirk, we salvage the SQL from the
        prose so the comparison measures SQL ability, not output-format
        compliance.

        Returns:
            dict: Object with "sql" and "assumptions" keys.
        """
        try:
            return json.loads(self.text)
        except json.JSONDecodeError:
            salvaged = extract_sql(self.text)
            return {
                "sql": salvaged,
                "assumptions": "" if salvaged else f"Unparseable response: {self.text[:200]}",
            }


class OpenAIClient:
    """Wraps the OpenAI SDK for a single model."""

    def __init__(self, model_key: str = DEFAULT_MODEL, api_key: str | None = None):
        """Create a client bound to one model.

        Args:
            model_key: Key into :data:`MODELS`.
            api_key: OpenAI API key. Falls back to `OPENAI_API_KEY`.

        Raises:
            KeyError: If `model_key` is not a registered model.
            RuntimeError: If no API key is available.
        """
        if model_key not in MODELS:
            raise KeyError(
                f"Unknown model '{model_key}'. Available: {', '.join(MODELS)}"
            )
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to a .env file or export it."
            )
        self.spec = MODELS[model_key]
        self._client = OpenAI(api_key=key)

    def complete(
        self,
        messages: list[dict],
        json_schema: dict | None = None,
        max_tokens: int = 700,
        temperature: float = 0.0,
    ) -> Completion:
        """Run one chat completion.

        Args:
            messages: OpenAI-style message list.
            json_schema: When given, constrains decoding to this JSON schema so
                the response is guaranteed parseable.
            max_tokens: Output cap. Kept tight — a SQL query is short, and an
                unbounded cap is a latency risk.
            temperature: 0 for reproducibility; this is a deterministic task.

        Returns:
            Completion: Response text plus latency, tokens, and model.
        """
        kwargs: dict = {
            "model": self.spec.id,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": json_schema,
                    "strict": True,
                },
            }

        started = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - started

        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
            model=self.spec,
        )

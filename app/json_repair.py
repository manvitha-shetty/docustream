"""Malformed-LLM-JSON handling strategy for Part 3.

Approach (documented in README as one of the three design decisions):
1. Strip markdown code fences if the model wrapped the JSON anyway.
2. Try json.loads + Pydantic validation.
3. On failure, retry the LLM call once with an explicit "fix this JSON" prompt.
4. If it still fails, raise — the endpoint catches this and returns a 502
   with a clear error rather than ever handing the client invalid JSON.
"""
import json
import re

from pydantic import ValidationError

from app.models import SummaryResponse


def strip_code_fences(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def parse_and_validate(raw_text: str) -> SummaryResponse | None:
    cleaned = strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
        return SummaryResponse(**data)
    except (json.JSONDecodeError, ValidationError):
        return None
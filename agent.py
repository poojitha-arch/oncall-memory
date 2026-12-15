"""Groq-powered SRE incident-response agent for OnCallMemory.

Builds prompts from plain-Python Hindsight recall results, calls Groq with
3-attempt retry + exponential backoff and model fallback
(``openai/gpt-oss-120b`` -> ``qwen/qwen3-32b``), and parses structured sections
for the Streamlit UI.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq

PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "qwen/qwen3-32b"
ENV_PATH = Path(__file__).resolve().parent / ".env"

SYSTEM_PROMPT_MEMORY_ON = (
    "You are an SRE on-call assistant. Use ONLY the provided past-incident memory "
    "plus general SRE knowledge. Always cite incident IDs from memory. Clearly separate:\n"
    "1) Likely root cause\n"
    "2) Steps to try, in order\n"
    "3) Steps to SKIP because they failed before\n"
    "4) Confidence (high/medium/low) and why.\n"
    "If memory has no close match, say so honestly and give generic first-response steps. "
    "Never invent incident IDs."
)

SYSTEM_PROMPT_MEMORY_OFF = (
    "You are an SRE on-call assistant. You have NO past-incident memory available. "
    "Provide general SRE triage guidance based only on the incoming alert. Clearly separate:\n"
    "1) Likely root cause\n"
    "2) Steps to try, in order\n"
    "3) Steps to SKIP or watch out for\n"
    "4) Confidence (high/medium/low) and why.\n"
    "Do not reference or invent any past incident IDs."
)


@dataclass
class AgentResponse:
    """Structured response returned by the incident-response agent."""

    raw_text: str
    root_cause: str
    steps_to_try: str
    steps_to_skip: str
    confidence: str
    cited_ids: list[str] = field(default_factory=list)
    model_used: str = ""
    memory_used: bool = False
    error: str | None = None


def get_groq_client(api_key: str | None = None) -> Groq:
    """Create a Groq client using the provided key or ``GROQ_API_KEY`` env var."""
    load_dotenv(dotenv_path=ENV_PATH)
    resolved_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file or environment."
        )
    return Groq(api_key=resolved_key)


def format_recalled_memories(memories: list[dict[str, Any]]) -> str:
    """Format Hindsight recall items into readable prompt context."""
    if not memories:
        return "NO MATCHING PAST INCIDENTS FOUND IN MEMORY."

    formatted_lines: list[str] = []
    for idx, mem in enumerate(memories, start=1):
        mem_type = mem.get("type") or "fact"
        text = (mem.get("text") or "").strip()
        doc_id = mem.get("document_id")
        prefix = f"[{idx}] ({mem_type}"
        if doc_id:
            prefix += f", doc={doc_id}"
        prefix += ")"
        formatted_lines.append(f"{prefix} {text}")
    return "\n".join(formatted_lines)


def build_messages(
    alert_text: str,
    memories: list[dict[str, Any]] | None,
    use_memory: bool,
) -> list[dict[str, str]]:
    """Build system and user messages for Groq chat completion."""
    cleaned_alert = alert_text.strip()
    if not use_memory:
        user_prompt = (
            "Incoming production alert:\n"
            f"```\n{cleaned_alert}\n```\n\n"
            "Respond using these exact section headings:\n"
            "### 1) Likely root cause\n"
            "### 2) Steps to try, in order\n"
            "### 3) Steps to SKIP\n"
            "### 4) Confidence\n"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_MEMORY_OFF},
            {"role": "user", "content": user_prompt},
        ]

    memory_block = format_recalled_memories(memories or [])
    user_prompt = (
        "Past-incident memory recalled from Hindsight:\n"
        f"{memory_block}\n\n"
        "Incoming production alert:\n"
        f"```\n{cleaned_alert}\n```\n\n"
        "Respond using these exact section headings and cite matching INC-xxx IDs from memory:\n"
        "### 1) Likely root cause\n"
        "### 2) Steps to try, in order\n"
        "### 3) Steps to SKIP because they failed before\n"
        "### 4) Confidence\n"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_MEMORY_ON},
        {"role": "user", "content": user_prompt},
    ]


def _call_model_with_retry(
    client: Groq,
    model: str,
    messages: list[dict[str, str]],
    max_attempts: int = 3,
    base_delay: float = 0.8,
) -> str:
    """Call Groq chat completions with retry and exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                max_tokens=1400,
            )
            content = completion.choices[0].message.content or ""
            cleaned = _strip_thinking_tags(content).strip()
            if not cleaned:
                raise RuntimeError(f"Model {model} returned an empty response.")
            return cleaned
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(base_delay * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


def _strip_thinking_tags(text: str) -> str:
    """Remove optional <think>...</think> reasoning blocks emitted by reasoning models."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)


def _extract_section(text: str, heading_pattern: str, next_pattern: str) -> str:
    """Extract a markdown section body between two heading regex patterns."""
    pattern = rf"{heading_pattern}\s*(.*?)(?={next_pattern}|\Z)"
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def _normalize_incident_hyphens(text: str) -> str:
    """Normalize Unicode hyphens/dashes inside INC-xxx IDs to ASCII '-'."""
    return re.sub(r"\bINC[\u2010-\u2015\u2212-](\d+)\b", r"INC-\1", text)


def _extract_valid_incident_ids(
    answer_text: str,
    memories: list[dict[str, Any]] | None,
) -> list[str]:
    """Return sorted unique INC-xxx IDs grounded in recalled memory."""
    memory_text = _normalize_incident_hyphens(
        " ".join(f"{m.get('text', '')} {m.get('document_id', '')}" for m in (memories or []))
    )
    normalized_answer = _normalize_incident_hyphens(answer_text)
    valid_ids = set(re.findall(r"\bINC-\d+\b", memory_text))
    cited_in_answer = re.findall(r"\bINC-\d+\b", normalized_answer)

    ordered: list[str] = []
    for inc_id in cited_in_answer:
        if inc_id in valid_ids and inc_id not in ordered:
            ordered.append(inc_id)
    for inc_id in sorted(valid_ids):
        if inc_id not in ordered and inc_id in normalized_answer:
            ordered.append(inc_id)
    return ordered


def parse_agent_response(
    raw_text: str,
    memories: list[dict[str, Any]] | None,
    model_used: str,
    use_memory: bool,
) -> AgentResponse:
    """Parse the LLM markdown answer into structured fields for UI rendering."""
    h1 = r"(?:^|\n)#{1,4}\s*1\)\s*Likely root cause[^\n]*\n?"
    h2 = r"(?:^|\n)#{1,4}\s*2\)\s*Steps to try[^\n]*\n?"
    h3 = r"(?:^|\n)#{1,4}\s*3\)\s*Steps to SKIP[^\n]*\n?"
    h4 = r"(?:^|\n)#{1,4}\s*4\)\s*Confidence[^\n]*\n?"

    root_cause = _extract_section(raw_text, h1, h2)
    steps_to_try = _extract_section(raw_text, h2, h3)
    steps_to_skip = _extract_section(raw_text, h3, h4)
    confidence = _extract_section(raw_text, h4, r"\Z")

    if not any([root_cause, steps_to_try, steps_to_skip, confidence]):
        steps_to_try = raw_text

    cited_ids = _extract_valid_incident_ids(raw_text, memories) if use_memory else []

    return AgentResponse(
        raw_text=raw_text,
        root_cause=root_cause or "See full response below.",
        steps_to_try=steps_to_try or raw_text,
        steps_to_skip=steps_to_skip or "None identified.",
        confidence=confidence or "Medium",
        cited_ids=cited_ids,
        model_used=model_used,
        memory_used=bool(use_memory and memories),
    )


def analyze_alert(
    alert_text: str,
    memories: list[dict[str, Any]] | None = None,
    use_memory: bool = True,
    groq_client: Groq | None = None,
) -> AgentResponse:
    """Analyze an alert using optional Hindsight memories and Groq LLM with fallback."""
    if not alert_text or not alert_text.strip():
        return AgentResponse(
            raw_text="",
            root_cause="",
            steps_to_try="",
            steps_to_skip="",
            confidence="",
            error="Please paste a production alert before clicking Analyze.",
        )

    try:
        client = groq_client or get_groq_client()
    except Exception as exc:
        return AgentResponse(
            raw_text="",
            root_cause="",
            steps_to_try="",
            steps_to_skip="",
            confidence="",
            error=f"Groq configuration error: {exc}",
        )

    messages = build_messages(
        alert_text=alert_text,
        memories=memories if use_memory else None,
        use_memory=use_memory,
    )

    errors: list[str] = []
    for model in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            raw_answer = _call_model_with_retry(
                client=client,
                model=model,
                messages=messages,
                max_attempts=3,
            )
            return parse_agent_response(
                raw_text=raw_answer,
                memories=memories,
                model_used=model,
                use_memory=use_memory,
            )
        except Exception as exc:
            errors.append(f"{model}: {type(exc).__name__}: {exc}")

    return AgentResponse(
        raw_text="",
        root_cause="",
        steps_to_try="",
        steps_to_skip="",
        confidence="",
        error="All LLM attempts failed. " + " | ".join(errors),
    )

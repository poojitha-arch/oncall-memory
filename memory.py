"""Hindsight memory wrapper for OnCallMemory.

Provides a clean synchronous interface around ``hindsight_client.Hindsight`` for:
- Initializing the SRE team memory bank (``oncall-team``)
- Retaining production incidents and post-resolution outcomes
- Recalling similar past incidents before calling the LLM
- Reflecting on recurring patterns and unreliable runbooks
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from hindsight_client import Hindsight

DEFAULT_BANK_ID = "oncall-team"
DEFAULT_BANK_NAME = "OnCall Team"
ENV_PATH = Path(__file__).resolve().parent / ".env"
SRE_MISSION = (
    "You are the institutional SRE incident-response memory for OnCall Team. "
    "Preserve exact incident IDs (INC-xxx), affected services, error symptoms, "
    "root causes, fixes that WORKED, fixes that FAILED, and minutes to resolve."
)


def get_client(
    base_url: str | None = None,
    api_key: str | None = None,
) -> Hindsight:
    """Create and return a configured Hindsight client from args or environment."""
    load_dotenv(dotenv_path=ENV_PATH)
    resolved_url = (base_url or os.getenv("HINDSIGHT_BASE_URL") or "").strip()
    resolved_key = (api_key or os.getenv("HINDSIGHT_API_KEY") or "").strip()

    if not resolved_url:
        raise ValueError(
            "HINDSIGHT_BASE_URL is not set. Add it to your .env file or environment."
        )

    return Hindsight(
        base_url=resolved_url,
        api_key=resolved_key if resolved_key else None,
    )


def _to_iso_timestamp(date_str: str | None) -> str:
    """Convert a YYYY-MM-DD or ISO date string into an ISO-8601 UTC timestamp."""
    if not date_str:
        return datetime.now(timezone.utc).isoformat()
    cleaned = date_str.strip()
    if "T" in cleaned:
        return cleaned
    return f"{cleaned}T12:00:00Z"


def format_incident_content(incident: dict[str, Any]) -> str:
    """Format an incident dictionary into structured text for Hindsight retention."""
    inc_id = incident.get("id", "INC-UNKNOWN")
    date = incident.get("date", "unknown-date")
    service = incident.get("service", "unknown-service")
    symptoms = incident.get("symptoms", "")
    root_cause = incident.get("root_cause", "")
    fix_worked = incident.get("fix_worked", "")
    fix_failed = incident.get("fix_failed", "")
    minutes = incident.get("minutes", "unknown")

    lines = [
        f"Incident ID: {inc_id}",
        f"Date: {date}",
        f"Service: {service}",
        f"Time to Resolve (minutes): {minutes}",
        f"Symptoms and Logs: {symptoms}",
    ]
    if root_cause:
        lines.append(f"Root Cause: {root_cause}")
    if fix_worked:
        lines.append(f"Fix that WORKED: {fix_worked}")
    if fix_failed:
        lines.append(f"Fix that FAILED (do not repeat): {fix_failed}")
    return "\n".join(lines)


def build_retain_item(incident: dict[str, Any]) -> dict[str, Any]:
    """Build a Hindsight retain item dictionary from an incident record."""
    inc_id = str(incident.get("id", "INC-UNKNOWN"))
    service = str(incident.get("service", "unknown-service"))
    return {
        "content": format_incident_content(incident),
        "context": f"Production incident {inc_id} affecting {service}",
        "document_id": inc_id,
        "timestamp": _to_iso_timestamp(incident.get("date")),
        "metadata": {
            "incident_id": inc_id,
            "service": service,
            "date": str(incident.get("date", "")),
            "minutes": str(incident.get("minutes", "")),
            "outcome": str(incident.get("outcome", "resolved")),
        },
    }


def init_bank(client: Hindsight, bank_id: str = DEFAULT_BANK_ID) -> None:
    """Create or update the Hindsight memory bank for the SRE on-call team."""
    try:
        client.create_bank(
            bank_id=bank_id,
            name=DEFAULT_BANK_NAME,
            retain_mission=SRE_MISSION,
            reflect_mission=(
                "Analyze past production incidents across services, highlight recurring "
                "failure patterns, identify fixes that consistently worked vs failed, "
                "and cite exact INC-xxx IDs."
            ),
        )
    except Exception as exc:
        msg = str(exc).lower()
        if "already exists" in msg or "409" in msg or "conflict" in msg:
            return
        raise


def retain_incident(
    client: Hindsight,
    incident: dict[str, Any],
    bank_id: str = DEFAULT_BANK_ID,
) -> Any:
    """Retain a single incident record into Hindsight memory."""
    item = build_retain_item(incident)
    return client.retain(
        bank_id=bank_id,
        content=item["content"],
        context=item["context"],
        document_id=item["document_id"],
        timestamp=item["timestamp"],
        metadata=item["metadata"],
        retain_async=False,
    )


def retain_incidents_batch(
    client: Hindsight,
    incidents: list[dict[str, Any]],
    bank_id: str = DEFAULT_BANK_ID,
) -> Any:
    """Retain multiple incident records into Hindsight memory in one batch."""
    items = [build_retain_item(inc) for inc in incidents]
    return client.retain_batch(
        bank_id=bank_id,
        items=items,
        retain_async=False,
    )


def retain_outcome(
    client: Hindsight,
    incident_id: str,
    service: str,
    symptoms: str,
    fix_tried: str,
    worked: bool,
    minutes: int,
    root_cause: str = "",
    bank_id: str = DEFAULT_BANK_ID,
) -> tuple[dict[str, Any], Any]:
    """Store a newly resolved (or attempted) incident outcome back into Hindsight."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    incident: dict[str, Any] = {
        "id": incident_id,
        "date": today,
        "service": service.strip() or "unknown-service",
        "symptoms": symptoms.strip(),
        "root_cause": root_cause.strip()
        or (
            "Resolved during on-call response."
            if worked
            else "Root cause still under investigation after failed mitigation."
        ),
        "fix_worked": fix_tried.strip() if worked else "None confirmed yet.",
        "fix_failed": "None recorded." if worked else fix_tried.strip(),
        "minutes": int(minutes),
        "outcome": "worked" if worked else "did_not_work",
    }
    response = retain_incident(client=client, incident=incident, bank_id=bank_id)
    return incident, response


def recall_similar(
    client: Hindsight,
    query: str,
    bank_id: str = DEFAULT_BANK_ID,
    budget: str = "mid",
    max_tokens: int = 2048,
) -> list[dict[str, Any]]:
    """Recall relevant past incident memories for an incoming alert query."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    res = client.recall(
        bank_id=bank_id,
        query=cleaned_query,
        budget=budget,
        max_tokens=max_tokens,
    )
    results = getattr(res, "results", None) or []
    memories: list[dict[str, Any]] = []
    for item in results:
        memories.append(
            {
                "id": getattr(item, "id", ""),
                "type": getattr(item, "type", "unknown"),
                "text": getattr(item, "text", ""),
                "context": getattr(item, "context", None),
                "document_id": getattr(item, "document_id", None),
                "metadata": getattr(item, "metadata", None),
            }
        )
    return memories


def reflect_insights(
    client: Hindsight,
    query: str = "Which incident patterns recur most and which runbooks are unreliable?",
    bank_id: str = DEFAULT_BANK_ID,
    budget: str = "low",
    context: str | None = (
        "Summarize recurring incident patterns across services, which fixes reliably "
        "work, which fixes fail and should be avoided, and cite incident IDs."
    ),
) -> str:
    """Run Hindsight reflect() to synthesize cross-incident SRE insights."""
    ans = client.reflect(
        bank_id=bank_id,
        query=query,
        budget=budget,
        context=context,
    )
    return getattr(ans, "text", "") or ""

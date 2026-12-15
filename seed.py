"""Seed loader for OnCallMemory.

Loads synthetic baseline incidents from ``data/incidents.json`` into Hindsight
memory and manages the local incident history used by the Learning Curve tab.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from hindsight_client import Hindsight

from memory import (
    DEFAULT_BANK_ID,
    get_client,
    init_bank,
    retain_incidents_batch,
)

BASE_DIR = Path(__file__).resolve().parent
SEED_PATH = BASE_DIR / "data" / "incidents.json"
LOGGED_PATH = BASE_DIR / "data" / "logged_incidents.json"


def load_seed_incidents(path: Path = SEED_PATH) -> list[dict[str, Any]]:
    """Read the synthetic seed incidents from ``data/incidents.json``."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def load_logged_incidents(path: Path = LOGGED_PATH) -> list[dict[str, Any]]:
    """Read engineer-logged post-resolution incidents from disk if present."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


def load_all_incidents() -> list[dict[str, Any]]:
    """Return seed incidents plus newly logged incidents sorted chronologically."""
    combined = load_seed_incidents() + load_logged_incidents()
    return sorted(
        combined,
        key=lambda inc: (str(inc.get("date", "")), str(inc.get("id", ""))),
    )


def append_logged_incident(incident: dict[str, Any], path: Path = LOGGED_PATH) -> None:
    """Persist a newly logged incident record for the Learning Curve view."""
    existing = load_logged_incidents(path)
    existing.append(incident)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2)


def next_incident_id() -> str:
    """Compute the next sequential incident ID (e.g. INC-013)."""
    max_num = 0
    for inc in load_all_incidents():
        match = re.match(r"^INC-(\d+)$", str(inc.get("id", "")).strip())
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"INC-{max_num + 1:03d}"


def seed_memory(
    client: Hindsight | None = None,
    bank_id: str = DEFAULT_BANK_ID,
) -> int:
    """Initialize the memory bank and retain all seed incidents into Hindsight."""
    incidents = load_seed_incidents()
    owns_client = client is None
    active_client = client or get_client()
    try:
        init_bank(active_client, bank_id=bank_id)
        retain_incidents_batch(active_client, incidents, bank_id=bank_id)
    finally:
        if owns_client:
            active_client.close()
    return len(incidents)


if __name__ == "__main__":
    try:
        count = seed_memory()
        print(f"Successfully retained {count} seed incidents into Hindsight bank '{DEFAULT_BANK_ID}'.")
    except Exception as exc:
        print(f"ERROR seeding incidents: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)

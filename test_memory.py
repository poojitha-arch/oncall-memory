"""Smoke test to verify Hindsight connectivity: init_bank, retain, and recall."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from memory import (
    DEFAULT_BANK_ID,
    ENV_PATH,
    get_client,
    init_bank,
    recall_similar,
    retain_incident,
)


def main() -> int:
    """Retain one sample incident and recall it from Hindsight."""
    load_dotenv(dotenv_path=ENV_PATH)

    base_url = os.getenv("HINDSIGHT_BASE_URL")
    api_key = os.getenv("HINDSIGHT_API_KEY")
    print(f"HINDSIGHT_BASE_URL set: {bool(base_url)} ({base_url or 'MISSING'})")
    print(f"HINDSIGHT_API_KEY set:  {bool(api_key)}")

    with get_client() as client:
        print("Initializing bank:", DEFAULT_BANK_ID)
        init_bank(client, bank_id=DEFAULT_BANK_ID)

        sample_incident = {
            "id": "INC-TEST-001",
            "date": "2026-12-15",
            "service": "orders-api",
            "symptoms": (
                "HTTP 503 Service Unavailable. Logs: FATAL: remaining connection slots "
                "are reserved for non-replication superuser connections."
            ),
            "root_cause": "Database connection pool exhaustion during traffic burst.",
            "fix_worked": "Increased pool_size from 10 to 30 and enabled PgBouncer pooling.",
            "fix_failed": "Restarting orders-api pods (re-saturated immediately).",
            "minutes": 18,
        }

        print("Retaining sample incident INC-TEST-001...")
        retain_res = retain_incident(client, sample_incident, bank_id=DEFAULT_BANK_ID)
        print("Retain response:", retain_res)

        print("Recalling similar incidents...")
        recalled = recall_similar(
            client,
            query="orders-api HTTP 503 remaining connection slots reserved for non-replication superuser connections",
            bank_id=DEFAULT_BANK_ID,
            budget="mid",
            max_tokens=2048,
        )
        print(f"Recalled {len(recalled)} memory item(s):")
        for idx, item in enumerate(recalled, start=1):
            print(f"  [{idx}] ({item['type']}) {item['text']}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR during Hindsight smoke test: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)

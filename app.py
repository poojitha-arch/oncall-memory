"""OnCallMemory — Streamlit UI for Hindsight-backed SRE incident response."""

from __future__ import annotations

import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import pandas as pd
import streamlit as st

for _secret_key in ("HINDSIGHT_BASE_URL", "HINDSIGHT_API_KEY", "GROQ_API_KEY"):
    if not os.getenv(_secret_key):
        try:
            if _secret_key in st.secrets:
                os.environ[_secret_key] = str(st.secrets[_secret_key])
        except Exception:
            pass

from agent import AgentResponse, analyze_alert
from memory import (
    DEFAULT_BANK_ID,
    get_client,
    init_bank,
    recall_similar,
    reflect_insights,
    retain_outcome,
)
from seed import (
    append_logged_incident,
    load_all_incidents,
    next_incident_id,
    seed_memory,
)

DEMO_ALERTS: dict[str, dict[str, str]] = {
    "Custom alert (paste your own)": {
        "service": "",
        "alert": "",
    },
    "(a) orders-api timeouts + Postgres connection errors": {
        "service": "orders-api",
        "alert": (
            "[CRITICAL] orders-api: HTTP 503 error rate 38% on POST /v1/orders (p99=28.4s).\n"
            "Logs:\n"
            "FATAL: remaining connection slots are reserved for non-replication superuser connections\n"
            "sqlalchemy.exc.TimeoutError: QueuePool limit of size 10 overflow 5 reached, "
            "connection timed out, timeout 30.00"
        ),
    },
    "(b) Redis cache hit-rate collapse": {
        "service": "redis-cluster-2",
        "alert": (
            "[HIGH] redis-cluster-2: Cache hit ratio collapsed from 95% to 19% in 4 minutes.\n"
            "Downstream catalog-api returning HTTP 502/504.\n"
            "Redis INFO stats: evicted_keys=1,320/sec, used_memory_peak_perc=99.95%, "
            "maxmemory_policy=allkeys-lru."
        ),
    },
    "(c) Kafka consumer lag spike after deploy": {
        "service": "kafka-consumer-billing",
        "alert": (
            "[CRITICAL] kafka-consumer-billing: Consumer lag surged from 150 to 210,000 messages "
            "10 minutes after deploy v2.21.0.\n"
            "Logs:\n"
            "org.apache.kafka.clients.consumer.CommitFailedException: Offset commit cannot be "
            "completed since the group has already rebalanced.\n"
            "HTTP 502 from downstream invoice webhook."
        ),
    },
    "(d) Brand-new unseen alert (CoreDNS SERVFAIL burst)": {
        "service": "coredns",
        "alert": (
            "[CRITICAL] kube-system/coredns: DNS lookup failure rate 27% across checkout pods.\n"
            "Logs:\n"
            "[ERROR] plugin/errors: 2 api-internal.prod.svc.cluster.local. A: "
            "read udp 10.42.0.18:54812->169.254.20.10:53: i/o timeout; SERVFAIL returned\n"
            "Upstream conntrack table nf_conntrack_count=131072 (100% full)."
        ),
    },
}

KNOWN_SERVICES = [
    "payments-api",
    "orders-api",
    "auth-service",
    "redis-cluster-2",
    "postgres-primary",
    "kafka-consumer-billing",
    "nginx-ingress",
    "search-indexer",
    "coredns",
]


@st.cache_resource
def get_cached_hindsight_client():
    """Return a cached Hindsight client for the Streamlit session."""
    return get_client()


@st.cache_resource
def _get_hindsight_executor() -> ThreadPoolExecutor:
    """Single-thread executor so cached aiohttp client stays on one event loop."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="hindsight-worker")


def _run_hindsight(fn, *args, **kwargs):
    """Execute a Hindsight call on the dedicated single-thread event loop."""
    return _get_hindsight_executor().submit(fn, *args, **kwargs).result()


def infer_service_from_alert(alert_text: str) -> str:
    """Best-effort service name extraction from an alert snippet."""
    lower = alert_text.lower()
    for svc in KNOWN_SERVICES:
        if svc in lower:
            return svc
    return "unknown-service"


def _inject_styles() -> None:
    """Apply subtle, dark-friendly CSS highlights for Hindsight memory indicators."""
    st.markdown(
        """
        <style>
        .memory-badge-on {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(16, 185, 129, 0.55);
            color: #6ee7b7;
            font-weight: 600;
            font-size: 0.88rem;
            margin-bottom: 0.5rem;
        }
        .memory-badge-off {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(245, 158, 11, 0.5);
            color: #fcd34d;
            font-weight: 600;
            font-size: 0.88rem;
            margin-bottom: 0.5rem;
        }
        .cite-pill {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            margin-right: 0.35rem;
            border-radius: 6px;
            background: rgba(99, 102, 241, 0.22);
            border: 1px solid rgba(129, 140, 248, 0.55);
            color: #c7d2fe;
            font-family: monospace;
            font-size: 0.85rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize Streamlit session state keys used across interactions."""
    defaults: dict[str, Any] = {
        "alert_input": DEMO_ALERTS["(a) orders-api timeouts + Postgres connection errors"]["alert"],
        "service_input": "orders-api",
        "last_demo_choice": "(a) orders-api timeouts + Postgres connection errors",
        "last_response": None,
        "last_memories": [],
        "last_memory_mode": True,
        "last_alert_analyzed": "",
        "reflect_text": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_sidebar() -> bool:
    """Render sidebar controls and return whether Memory mode is ON."""
    with st.sidebar:
        st.title("🧠 OnCallMemory")
        st.caption("AI incident responder powered by Hindsight long-term memory")

        st.divider()
        memory_on = st.toggle(
            "Memory ON/OFF",
            value=True,
            help="Toggle Hindsight recall on or off to compare memory-grounded triage vs generic LLM advice.",
        )
        if memory_on:
            st.success("Memory ON — recalling past incidents from Hindsight")
        else:
            st.warning("Memory OFF — skipping Hindsight recall (generic mode)")

        st.divider()
        st.subheader("Demo Controls")

        demo_choice = st.selectbox(
            "Demo alerts",
            options=list(DEMO_ALERTS.keys()),
            index=list(DEMO_ALERTS.keys()).index(st.session_state["last_demo_choice"])
            if st.session_state["last_demo_choice"] in DEMO_ALERTS
            else 0,
        )
        if demo_choice != st.session_state["last_demo_choice"]:
            st.session_state["last_demo_choice"] = demo_choice
            selected = DEMO_ALERTS[demo_choice]
            st.session_state["alert_input"] = selected["alert"]
            st.session_state["service_input"] = selected["service"]

        if st.button("Load seed incidents into memory", width="stretch"):
            try:
                client = get_cached_hindsight_client()
                with st.spinner("Retaining 12 seed incidents into Hindsight..."):
                    count = _run_hindsight(seed_memory, client=client, bank_id=DEFAULT_BANK_ID)
                st.success(f"Loaded {count} seed incidents into '{DEFAULT_BANK_ID}'.")
            except Exception as exc:
                st.error(f"Could not load seed incidents: {exc}")

        st.divider()
        st.caption(f"Bank: `{DEFAULT_BANK_ID}`")
        st.caption(f"Next incident ID: `{next_incident_id()}`")

    return memory_on


def _render_analysis_result(
    response: AgentResponse,
    memories: list[dict[str, Any]],
    memory_used_flag: bool,
) -> None:
    """Render the structured triage recommendation and Hindsight memory citations."""
    if response.error:
        st.error(response.error)
        return

    if memory_used_flag and memories:
        st.markdown(
            f'<div class="memory-badge-on">🧠 Memory used &bull; {len(memories)} Hindsight snippet(s) recalled</div>',
            unsafe_allow_html=True,
        )
    elif memory_used_flag:
        st.markdown(
            '<div class="memory-badge-off">🔍 Memory ON &bull; No close match found (novel incident)</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="memory-badge-off">⚠️ Memory OFF &bull; Generic response (no past incidents used)</div>',
            unsafe_allow_html=True,
        )

    if memory_used_flag and response.cited_ids:
        pills = "".join(f'<span class="cite-pill">{inc_id}</span>' for inc_id in response.cited_ids)
        st.markdown(f"**Based on:** {pills}", unsafe_allow_html=True)
    elif memory_used_flag:
        st.caption("**Based on:** No prior incident IDs cited.")

    col_left, col_right = st.columns([3, 2], gap="large")
    with col_left:
        st.subheader("Likely root cause")
        st.info(response.root_cause)

        st.subheader("Recommended steps (in order)")
        st.markdown(response.steps_to_try)

    with col_right:
        st.subheader("Skip these (failed before)")
        st.warning(response.steps_to_skip)

        st.subheader("Confidence")
        st.markdown(response.confidence)
        if response.model_used:
            st.caption(f"Model: `{response.model_used}`")

    with st.expander("What the agent remembered", expanded=bool(memories and memory_used_flag)):
        if not memory_used_flag:
            st.write("Memory is turned **OFF**. Hindsight `recall()` was skipped.")
        elif not memories:
            st.write("Hindsight returned no close matching memories for this alert.")
        else:
            for idx, item in enumerate(memories, start=1):
                mem_type = item.get("type", "fact")
                doc_id = item.get("document_id")
                label = f"**[{idx}] `{mem_type}`**"
                if doc_id:
                    label += f" (`{doc_id}`)"
                st.markdown(f"{label}: {item.get('text', '')}")


def _render_feedback_form() -> None:
    """Render the post-resolution feedback form that retains outcomes to Hindsight."""
    st.divider()
    st.subheader("Log Resolution Outcome (Teach OnCallMemory)")
    st.caption(
        "Record whether the mitigation worked and how long it took. "
        "This retains a new incident record into Hindsight so future alerts resolve faster."
    )

    with st.form("outcome_feedback_form", clear_on_submit=False):
        col1, col2, col3 = st.columns([1.2, 1.2, 1])
        with col1:
            outcome_choice = st.radio(
                "Outcome",
                options=["Worked", "Didn't work"],
                horizontal=True,
            )
        with col2:
            default_service = st.session_state.get("service_input") or infer_service_from_alert(
                st.session_state.get("last_alert_analyzed") or st.session_state.get("alert_input", "")
            )
            service = st.text_input("Service", value=default_service)
        with col3:
            minutes = st.number_input("Minutes to resolve", min_value=1, max_value=600, value=12, step=1)

        fix_tried = st.text_input(
            "Which fix was used?",
            placeholder="e.g., Increased pool_size to 30 + PgBouncer, or rolled back to v2.20.9",
        )
        root_cause = st.text_input(
            "Confirmed root cause (optional)",
            placeholder="e.g., conntrack table exhaustion on worker nodes",
        )

        submitted = st.form_submit_button("Save outcome to Hindsight", type="primary")
        if submitted:
            alert_text = (
                st.session_state.get("last_alert_analyzed")
                or st.session_state.get("alert_input", "")
            ).strip()
            if not alert_text:
                st.warning("Analyze or paste an alert first before logging an outcome.")
                return
            if not fix_tried.strip():
                st.warning("Please enter which fix was used.")
                return

            new_id = next_incident_id()
            worked = outcome_choice == "Worked"
            try:
                client = get_cached_hindsight_client()
                with st.spinner(f"Retaining {new_id} into Hindsight..."):
                    _run_hindsight(init_bank, client, bank_id=DEFAULT_BANK_ID)
                    saved_incident, _ = _run_hindsight(
                        retain_outcome,
                        client=client,
                        incident_id=new_id,
                        service=service,
                        symptoms=alert_text,
                        fix_tried=fix_tried,
                        worked=worked,
                        minutes=int(minutes),
                        root_cause=root_cause,
                        bank_id=DEFAULT_BANK_ID,
                    )
                append_logged_incident(saved_incident)
                status_word = "worked" if worked else "failed"
                st.success(
                    f"Stored **{new_id}** ({status_word}, {int(minutes)} min) in Hindsight memory "
                    "and added it to the Learning Curve!"
                )
            except Exception as exc:
                st.error(f"Failed to retain outcome in Hindsight: {exc}")


def _render_incident_triage_tab(memory_on: bool) -> None:
    """Render the primary incident alert triage workflow."""
    alert_text = st.text_area(
        "Paste production alert / error logs",
        key="alert_input",
        height=160,
        placeholder="Paste HTTP status codes, stack traces, DB/Redis/Kafka error logs...",
    )

    if st.button("Analyze", type="primary"):
        if not alert_text.strip():
            st.warning("Please paste a production alert before clicking Analyze.")
        else:
            recalled: list[dict[str, Any]] = []
            if memory_on:
                try:
                    client = get_cached_hindsight_client()
                    with st.spinner("Recalling similar past incidents from Hindsight..."):
                        recalled = _run_hindsight(
                            recall_similar,
                            client=client,
                            query=alert_text,
                            bank_id=DEFAULT_BANK_ID,
                            budget="mid",
                            max_tokens=2048,
                        )
                except Exception as exc:
                    st.error(f"Hindsight recall failed: {exc}")
                    return

            with st.spinner("Generating SRE action plan with Groq..."):
                response = analyze_alert(
                    alert_text=alert_text,
                    memories=recalled,
                    use_memory=memory_on,
                )

            st.session_state["last_response"] = response
            st.session_state["last_memories"] = recalled
            st.session_state["last_memory_mode"] = memory_on
            st.session_state["last_alert_analyzed"] = alert_text
            if not st.session_state.get("service_input"):
                st.session_state["service_input"] = infer_service_from_alert(alert_text)

    if st.session_state["last_response"] is not None:
        _render_analysis_result(
            response=st.session_state["last_response"],
            memories=st.session_state["last_memories"],
            memory_used_flag=st.session_state["last_memory_mode"],
        )

    _render_feedback_form()


def _render_reflect_tab() -> None:
    """Render the Hindsight reflect() cross-incident insights tab."""
    st.subheader("Cross-Incident Team Insights (`Hindsight.reflect`)")
    st.caption(
        "Synthesize recurring failure modes and unreliable runbooks directly across "
        "all retained memories in Hindsight."
    )

    question = st.text_input(
        "Reflection prompt",
        value="Which incident patterns recur most and which runbooks are unreliable?",
    )
    if st.button("Team insights", type="primary"):
        if not question.strip():
            st.warning("Please enter a reflection question.")
            return
        try:
            client = get_cached_hindsight_client()
            with st.spinner("Running Hindsight reflect()..."):
                insights = _run_hindsight(
                    reflect_insights,
                    client=client,
                    query=question.strip(),
                    bank_id=DEFAULT_BANK_ID,
                    budget="low",
                )
            st.session_state["reflect_text"] = insights or "No insights returned yet."
        except Exception as exc:
            st.error(f"Hindsight reflect failed: {exc}")

    if st.session_state.get("reflect_text"):
        st.markdown(
            '<div class="memory-badge-on">🧠 Synthesized from Hindsight bank memory</div>',
            unsafe_allow_html=True,
        )
        st.markdown(st.session_state["reflect_text"])


def _render_learning_curve_tab() -> None:
    """Render the chronological resolution-time table and line chart."""
    st.subheader("Learning Curve: Time to Resolve Over Time")
    st.caption(
        "Chronological resolution time across seed incidents (INC-001..INC-012) and "
        "newly logged incidents as OnCallMemory accumulates operational experience."
    )

    try:
        incidents = load_all_incidents()
    except Exception as exc:
        st.error(f"Could not load incident history: {exc}")
        return

    if not incidents:
        st.info("No incident history available.")
        return

    df = pd.DataFrame(incidents)
    df["order"] = df["id"].apply(
        lambda val: int(m.group(1)) if (m := re.search(r"(\d+)$", str(val))) else 0
    )
    df = df.sort_values(by=["date", "order"], ascending=[True, True]).reset_index(drop=True)
    df["label"] = df["id"] + " (" + df["date"] + ")"

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Incidents", len(df))
    col2.metric("Early Avg (first 4)", f"{df['minutes'].head(4).mean():.1f} min")
    col3.metric("Recent Avg (last 4)", f"{df['minutes'].tail(4).mean():.1f} min")

    chart_df = df.set_index("label")[["minutes"]].rename(columns={"minutes": "Minutes to Resolve"})
    st.line_chart(chart_df)

    display_cols = [
        col
        for col in ["id", "date", "service", "minutes", "root_cause", "fix_worked", "fix_failed"]
        if col in df.columns
    ]
    st.dataframe(df[display_cols], width="stretch", hide_index=True)


def main() -> None:
    """Run the OnCallMemory Streamlit application."""
    st.set_page_config(
        page_title="OnCallMemory — AI Incident Response with Hindsight",
        page_icon="🧠",
        layout="wide",
    )
    _inject_styles()
    _init_session_state()

    memory_on = _render_sidebar()

    st.title("OnCallMemory")
    st.caption(
        "Production incident triage that remembers what actually worked, what failed, "
        "and improves with every resolved outage."
    )

    tab_triage, tab_reflect, tab_curve = st.tabs(
        ["🚨 Incident Triage", "🧠 Reflect", "📈 Learning Curve"]
    )
    with tab_triage:
        _render_incident_triage_tab(memory_on=memory_on)
    with tab_reflect:
        _render_reflect_tab()
    with tab_curve:
        _render_learning_curve_tab()


if __name__ == "__main__":
    main()

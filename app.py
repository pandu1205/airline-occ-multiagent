"""
Horizon Air OCC — Departures & Arrivals Multi-Agent Command Center
Streamlit Web Application powered by LangGraph + Groq (openai/gpt-oss-120b)
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from airline_agents import GROQ_MODEL, resolve_groq_api_key, run_airline_recovery
from airline_ops_data import (
    AIRPORT_WEATHER_RUNWAYS,
    CREW_ROSTER,
    GATES_AND_STANDS,
    INBOUND_FLIGHTS,
    OUTBOUND_FLIGHTS,
    PASSENGER_MANIFEST,
    PRESET_SCENARIOS,
    SPARE_TAILS_AND_SWAPS,
)

st.set_page_config(
    page_title="Airline OCC Multi-Agent Command | Departures & Arrivals",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle aviation OCC styling
st.markdown(
    """
    <style>
    .occ-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid #334155;
        color: #f8fafc;
        margin-bottom: 1rem;
    }
    .occ-banner h1 {
        margin: 0;
        font-size: 1.65rem;
        color: #f8fafc;
    }
    .occ-banner p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.65rem;
    }
    .occ-badge {
        background: rgba(56, 189, 248, 0.15);
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #7dd3fc;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# HEADER BANNER
# ==============================================================================

st.markdown(
    f"""
    <div class="occ-banner">
        <h1>✈️ Airline OCC Multi-Agent Command Center — Departures & Arrivals</h1>
        <p>Automated Irregular Operations (IROPS) & Turnaround Recovery using LangGraph + Groq <code>{GROQ_MODEL}</code></p>
        <div class="badge-row">
            <span class="occ-badge">1. Router + Orchestrator</span>
            <span class="occ-badge">2. Parallel Fan-Out (LangGraph Send)</span>
            <span class="occ-badge">3. Tool-Isolated 2nd-Level Specialists</span>
            <span class="occ-badge">4. Maker-Checker Safety Gate</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# SIDEBAR: ENGINE STATUS, ARCHITECTURE & LIVE DATA INSPECTOR
# ==============================================================================

with st.sidebar:
    st.header("System Status")
    groq_ok = bool(resolve_groq_api_key())
    if groq_ok:
        st.success(f"Groq API Connected\nModel: `{GROQ_MODEL}`")
    else:
        st.error(
            "GROQ_API_KEY missing! Add it to `.env` locally or `.streamlit/secrets.toml` / Streamlit Cloud Secrets."
        )

    st.markdown("---")
    st.subheader("Why Multi-Agent Here?")
    st.markdown(
        """
        - **Speed via Parallelism**: Arrivals, Departures/Gates, and Crew/Pax run simultaneously via LangGraph `Send`.
        - **Strict Tool Specialization**: Each 2nd-level agent only sees tools for its subdomain—eliminating tool confusion.
        - **Aviation Safety Gate**: A dedicated Compliance Checker audits crew FDP cutoffs, MGT turnaround times, curfews, and gate fit before approval.
        - **Context Isolation**: Each worker receives only its assigned slice, keeping reasoning sharp.
        """
    )

    st.markdown("---")
    st.subheader("Hub Operational Snapshot (DEL T3)")
    with st.expander("Runway & Weather NOTAMs", expanded=False):
        for code, info in AIRPORT_WEATHER_RUNWAYS.items():
            st.markdown(f"**{code} — {info['airport']}**")
            st.caption(f"Runways: {info['active_runways']}")
            st.caption(f"Weather: {info['weather']}")
            st.caption(f"NOTAM: {info['notam']}")
    with st.expander("Gates & Stands Inventory", expanded=False):
        for gate, info in GATES_AND_STANDS.items():
            st.markdown(f"**{gate}** ({info['type']})")
            st.caption(f"{info['status']} | Fuel: {info['fuel_hydrant']}")
    with st.expander("Spare / Idle Aircraft Tails", expanded=False):
        for tail, info in SPARE_TAILS_AND_SWAPS.items():
            st.markdown(f"**{tail}** ({info['aircraft']})")
            st.caption(f"{info['location']} — {info['availability']}")
    with st.expander("Crew FDP & Pax Exposure", expanded=False):
        for flt, crew in CREW_ROSTER.items():
            pax = PASSENGER_MANIFEST.get(flt, {})
            st.markdown(f"**{flt}**: Cutoff `{crew['legal_departure_cutoff'].split('(')[0].strip()}`")
            st.caption(f"Reserve: {crew['reserve_crew_available']}")
            if pax:
                st.caption(f"Pax: {pax['total_pax']} | {pax['rebooking_options']}")

# ==============================================================================
# LIVE FLIGHT TURNAROUND BOARD
# ==============================================================================

st.subheader("Live Hub Turnaround & Disruption Board (DEL Terminal 3)")

board_rows = []
for flt, out in OUTBOUND_FLIGHTS.items():
    inb = INBOUND_FLIGHTS.get(out["paired_inbound"], {})
    crew = CREW_ROSTER.get(flt, {})
    board_rows.append(
        {
            "Tail": out["tail"],
            "Aircraft": out["aircraft"],
            "Inbound": f"{inb.get('flight', '-')} ({inb.get('route', '-')})",
            "Inbound ETA": inb.get("eta", "-"),
            "Inb Delay": f"+{inb.get('delay_min', 0)}m",
            "Outbound": f"{flt} ({out['route']})",
            "Outbound STD": out["std"],
            "Gate": out["assigned_gate"],
            "Pax": out["booked_pax"],
            "FDP Cutoff": crew.get("legal_departure_cutoff", "No constraint").split("(")[0].strip(),
        }
    )

st.dataframe(pd.DataFrame(board_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# INCIDENT COMMAND INPUT
# ==============================================================================

st.subheader("Dispatch Multi-Agent Recovery Command")

col_sel, col_mode = st.columns([3, 1])
with col_mode:
    input_mode = st.radio("Alert Source", ["Preset IROPS Scenario", "Custom Alert"], horizontal=False)

if input_mode == "Preset IROPS Scenario":
    with col_sel:
        selected_name = st.selectbox("Choose a live disruption scenario to resolve:", list(PRESET_SCENARIOS.keys()))
    incident_text = st.text_area(
        "Disruption Alert Payload (editable before dispatch):",
        value=PRESET_SCENARIOS[selected_name],
        height=115,
    )
else:
    with col_sel:
        st.info("Describe any departure/arrival disruption involving DEL flights (HZ402/HZ501, HZ118/HZ305, HZ709/HZ812, gates, weather, or crew).")
    incident_text = st.text_area(
        "Custom Disruption Alert:",
        placeholder="Example: HZ402 is now delayed 95 minutes into DEL. Check if VT-HZ6 can cover HZ501 to LHR and what gate & reserve crew we need.",
        height=115,
    )

run_clicked = st.button("🚀 Launch Multi-Agent Recovery Command", type="primary", use_container_width=True)

if run_clicked:
    if not groq_ok:
        st.error("Cannot run without `GROQ_API_KEY`. Please configure `.env` or `.streamlit/secrets.toml`.")
        st.stop()
    if not incident_text.strip():
        st.warning("Please enter an operational disruption alert first.")
        st.stop()

    with st.status("Running Multi-Agent OCC Recovery Pipeline on Groq `openai/gpt-oss-120b`...", expanded=True) as status:
        st.write("1️⃣ **Triage Router & Orchestrator** classifying severity and planning parallel investigations...")
        st.write("2️⃣ **Parallel Specialists** (Arrivals, Departures/Gates, Crew/Pax) querying isolated operational tools...")
        st.write("3️⃣ **Recovery Commander** synthesizing action plan & **Safety Auditor** verifying FDP/curfew/MGT compliance...")
        result = run_airline_recovery(incident_text.strip())
        status.update(
            label=f"Recovery Plan Complete in {result['total_duration_s']}s • Safety Verdict: "
            + ("APPROVED ✅" if result["approved"] else "NEEDS HUMAN REVIEW ⚠️"),
            state="complete",
            expanded=False,
        )
    st.session_state["last_result"] = result

# ==============================================================================
# RESULTS DASHBOARD
# ==============================================================================

if "last_result" in st.session_state:
    res = st.session_state["last_result"]

    st.markdown("---")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Severity", res["severity"])
    m2.metric("Specialists Run", len(res["specialist_reports"]))
    m3.metric("Safety Score", f"{res['safety_score']}/10")
    m4.metric("Checker Revisions", res["revisions"])
    m5.metric("Total Runtime", f"{res['total_duration_s']} s")

    tab_plan, tab_specs, tab_arch = st.tabs(
        [
            "📋 Recovery Plan & Compliance Verdict",
            "🛠️ Parallel Specialist Reports & Tool Calls",
            "🕸️ Multi-Agent Telemetry & Architecture",
        ]
    )

    with tab_plan:
        left_col, right_col = st.columns([2.2, 1])
        with left_col:
            st.markdown("### Executive OCC Turnaround & Recovery Plan")
            st.markdown(res["draft_plan"])

        with right_col:
            st.markdown("### Safety & Compliance Gate")
            if res["approved"]:
                st.success(f"**APPROVED** (Score: {res['safety_score']}/10)")
            else:
                st.warning(f"**MAX REVISIONS REACHED — HUMAN OCC SIGN-OFF NEEDED** (Score: {res['safety_score']}/10)")

            st.caption(f"**Triage Category:** `{res['incident_category']}`")
            st.caption(f"**Triage Rationale:** {res['triage_rationale']}")

            st.markdown("**Verified Checks Passed:**")
            for chk in res.get("checks_passed", []):
                st.markdown(f"- ✅ {chk}")

            if res.get("violations_or_gaps"):
                st.markdown("**Flagged Violations / Gaps:**")
                for gap in res["violations_or_gaps"]:
                    st.markdown(f"- ⚠️ {gap}")

    with tab_specs:
        st.markdown("### Context-Isolated Parallel Specialist Findings")
        st.caption("Each specialist ran concurrently via LangGraph `Send` and saw ONLY its assigned instruction and subdomain tools.")
        for rep in res["specialist_reports"]:
            with st.expander(
                f"{rep['agent_label']} — {rep['title']} ({rep['duration_s']}s • {len(rep['tools_called'])} tool calls)",
                expanded=True,
            ):
                if rep["tools_called"]:
                    st.markdown("**Tools Invoked:** " + " · ".join(f"`{t}`" for t in rep["tools_called"]))
                st.markdown(rep["findings"])

    with tab_arch:
        st.markdown("### Execution Trace & Multi-Agent Patterns Used")
        trace_df = pd.DataFrame(
            [
                {
                    "Stage": t["stage"],
                    "Agent": t["agent"],
                    "Pattern": t["pattern"],
                    "Duration (s)": t["duration_s"],
                    "Tools": ", ".join(t["tools_called"]) if t["tools_called"] else "Structured LLM / Synthesis",
                    "Summary": t["summary"],
                }
                for t in res["trace"]
            ]
        )
        st.dataframe(trace_df, use_container_width=True, hide_index=True)

        st.markdown("### Graph Topology")
        st.code(
            """
START
  │
  ▼
[1. triage_orchestrator]  ──(Router + Orchestrator: classifies severity & plans parallel subtasks)
  │
  ├──(Send)──► [2a. Arrivals & Turnaround Specialist]   (Tools: inbound, runway/wx, turnaround window)
  ├──(Send)──► [2b. Departures, Gate & Slot Specialist] (Tools: outbound, gates/stands, CTOT/curfew)
  └──(Send)──► [2c. Crew Legality & Pax Specialist]     (Tools: crew FDP, pax connections, tail swaps)
  │
  ▼ (All parallel workers join)
[3. recovery_synthesizer] ◄───────────────────────┐
  │                                               │ (If safety/FDP/curfew violation found,
  ▼                                               │  loop back up to 2 revisions)
[4. compliance_checker] ────(Maker-Checker Gate)──┘
  │
  ▼ (APPROVED)
 END
            """.strip(),
            language="text",
        )

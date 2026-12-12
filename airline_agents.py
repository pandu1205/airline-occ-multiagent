"""
Airline Departures & Arrivals Multi-Agent Recovery System (LangGraph + Groq openai/gpt-oss-120b)

Architecture combining 4 Multi-Agent Patterns:
1. Router + Orchestrator (`triage_orchestrator`): Classifies severity and generates dynamic
   domain-routed subtasks for parallel execution.
2. Parallel Fan-Out (`Send` -> `specialist_worker`): Context-isolated second-level agents
   (`arrivals`, `departures`, `crew_pax`), each restricted to its own specialized tools.
3. Synthesizer (`recovery_synthesizer`): Merges tool-verified specialist findings into an
   actionable OCC Recovery Plan.
4. Maker-Checker Reflection Gate (`compliance_checker`): Audits the plan against aviation safety,
   FDP crew legality, turnaround times, and curfews; loops back for revision if violations exist.
"""

from __future__ import annotations

import operator
import os
import time
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from airline_ops_data import (
    ARRIVALS_TOOLS,
    CREW_PAX_TOOLS,
    DEPARTURES_TOOLS,
)

GROQ_MODEL = "openai/gpt-oss-120b"
MAX_REVISIONS = 2


# ==============================================================================
# CONFIGURATION & API KEY RESOLUTION (Streamlit Cloud + Local .env compatible)
# ==============================================================================

def resolve_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from .env, environment variables, or Streamlit st.secrets."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path, override=False)

    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            import streamlit as st
            if "GROQ_API_KEY" in st.secrets:
                key = str(st.secrets["GROQ_API_KEY"]).strip()
        except Exception:
            pass

    if key:
        os.environ["GROQ_API_KEY"] = key
    return key


def build_groq_model(temperature: float = 0.0, max_tokens: int = 1600) -> ChatGroq:
    """Create a ChatGroq client pinned to openai/gpt-oss-120b.
    Adds reasoning headroom because gpt-oss-120b reasoning tokens count toward max_tokens.
    """
    api_key = resolve_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Add it to .env or .streamlit/secrets.toml (or Streamlit Cloud Secrets)."
        )
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens + 700,
        reasoning_effort="low",
        max_retries=6,
    )


# ==============================================================================
# STRUCTURED OUTPUT SCHEMAS FOR ROUTER, ORCHESTRATOR & COMPLIANCE CHECKER
# ==============================================================================

class SpecialistTask(BaseModel):
    specialist: Literal["arrivals", "departures", "crew_pax"] = Field(
        description=(
            "'arrivals' for inbound ETAs, weather/runway holding, fuel margin, turnaround ground time; "
            "'departures' for outbound STD, gates/stands, hydrant fueling, ATC CTOT slots, curfews; "
            "'crew_pax' for crew FDP legality, standby crews, tail swaps, passenger connections & EU261 cost."
        )
    )
    title: str = Field(description="Short 3-5 word investigation title")
    instruction: str = Field(
        description="Specific, concrete instruction naming the exact flight numbers or tails to investigate"
    )


class TriagePlan(BaseModel):
    incident_category: Literal[
        "inbound_delay_turnaround",
        "departure_slot_curfew",
        "crew_fdp_crisis",
        "full_irops_disruption",
    ] = Field(description="Primary operational category of the disruption")
    severity: Literal["CRITICAL", "HIGH", "MODERATE"] = Field(
        description="Operational urgency level based on curfew, fuel, FDP, or hub impact"
    )
    triage_rationale: str = Field(
        description="One concise sentence explaining why these specialists are dispatched"
    )
    subtasks: list[SpecialistTask] = Field(
        description="2 to 3 parallel investigations, ideally covering distinct specialists needed"
    )


class ComplianceAudit(BaseModel):
    approved: bool = Field(
        description=(
            "True ONLY if the recovery plan satisfies crew FDP legality, minimum turnaround time, "
            "curfew deadlines, gate/aircraft compatibility, and contains no contradicted facts."
        )
    )
    safety_score: int = Field(description="Operational safety and feasibility score from 1 to 10")
    checks_passed: list[str] = Field(description="Short bullet list of verified safety/compliance checks that passed")
    violations_or_gaps: list[str] = Field(
        description="Any safety violation, missed constraint, or factual contradiction; empty list if approved"
    )
    revision_instruction: str = Field(
        description="Specific corrective instruction for the synthesizer if not approved, or 'None' if approved"
    )


# ==============================================================================
# GRAPH STATE DEFINITIONS
# ==============================================================================

class OpsState(TypedDict):
    incident: str
    incident_category: str
    severity: str
    triage_rationale: str
    plan: list[dict]
    specialist_reports: Annotated[list[dict], operator.add]
    draft_plan: str
    revisions: int
    approved: bool
    safety_score: int
    checks_passed: list[str]
    violations_or_gaps: list[str]
    revision_instruction: str
    trace: Annotated[list[dict], operator.add]


class WorkerPacket(TypedDict):
    incident: str
    specialist: str
    title: str
    instruction: str


# ==============================================================================
# GRAPH BUILDER
# ==============================================================================

def build_airline_ops_graph():
    """Compile and return the Airline Departures & Arrivals Multi-Agent StateGraph."""
    fast_model = build_groq_model(temperature=0.0, max_tokens=800)
    synth_model = build_groq_model(temperature=0.1, max_tokens=1100)

    triage_llm = fast_model.with_structured_output(TriagePlan)
    checker_llm = fast_model.with_structured_output(ComplianceAudit)

    # Second-level specialized tool-using agents (strictly isolated toolsets)
    arrivals_agent = create_agent(
        model=fast_model,
        tools=ARRIVALS_TOOLS,
        system_prompt=(
            "You are the Airline OCC Arrivals & Turnaround Specialist. "
            "Use your tools ONLY (never invent flight times, fuel margins, or MGT). "
            "Always look up inbound flight status, airport runway/weather holding, and calculate turnaround "
            "windows for relevant tails. Output 4-6 concise bullet points (under 150 words) with exact times (IST), "
            "holding fuel margin, and turnaround deficits."
        ),
    )

    departures_agent = create_agent(
        model=fast_model,
        tools=DEPARTURES_TOOLS,
        system_prompt=(
            "You are the Airline OCC Departures, Gate & Slot Coordinator. "
            "Use your tools ONLY to inspect outbound departures, gate/stand availability (including hydrant vs "
            "bowser fueling impact and widebody/narrowbody fit), CTOT slots, and destination curfews. "
            "Output 4-6 concise bullet points (under 150 words) with exact gate numbers, slot windows, and curfew cutoffs."
        ),
    )

    crew_pax_agent = create_agent(
        model=fast_model,
        tools=CREW_PAX_TOOLS,
        system_prompt=(
            "You are the Airline OCC Crew Legality, Tail-Swap & Passenger Recovery Specialist. "
            "Use your tools ONLY to verify crew FDP cutoff limits, standby reserve crew availability, "
            "available spare/idle aircraft tails for swaps, tight passenger connections, and financial exposure. "
            "Output 4-6 concise bullet points (under 150 words) with exact times, tail registrations, and passenger/cost figures."
        ),
    )

    SPECIALIST_REGISTRY = {
        "arrivals": ("Arrivals & Turnaround Agent", arrivals_agent),
        "departures": ("Departures, Gate & Slot Agent", departures_agent),
        "crew_pax": ("Crew Legality & Pax Recovery Agent", crew_pax_agent),
    }

    # ------------------------------------------------------------------ Node 1
    def triage_orchestrator(state: OpsState) -> dict:
        t0 = time.perf_counter()
        plan: TriagePlan = triage_llm.invoke(
            "You are the Airline Operations Control Center (OCC) Duty Chief.\n"
            "Analyze the disruption alert below, classify its category and severity, and decompose it "
            "into 2 or 3 focused investigations to run IN PARALLEL across our specialists:\n"
            "- 'arrivals': inbound flight ETAs, weather/runway holding, fuel margin, ground turnaround time\n"
            "- 'departures': outbound STD, contact gates/stands, fueling status, ATC CTOT slots, destination curfews\n"
            "- 'crew_pax': crew FDP legality cutoffs, standby crews, tail swaps, connecting pax & cost exposure\n\n"
            "Alert:\n" + state["incident"]
        )
        elapsed = round(time.perf_counter() - t0, 2)
        subtasks = [s.model_dump() for s in plan.subtasks]
        return {
            "incident_category": plan.incident_category,
            "severity": plan.severity,
            "triage_rationale": plan.triage_rationale,
            "plan": subtasks,
            "trace": [{
                "stage": "1. Triage Router & Orchestrator",
                "agent": "OCC Duty Chief (Router + Planner)",
                "pattern": "Router + Orchestrator",
                "duration_s": elapsed,
                "tools_called": [],
                "summary": (
                    f"Severity={plan.severity} | Category={plan.incident_category} | "
                    f"Dispatched {len(subtasks)} parallel specialist(s): "
                    + ", ".join(s["specialist"] for s in subtasks)
                ),
            }],
        }

    # -------------------------------------------------------- Conditional Send
    def fan_out_specialists(state: OpsState) -> list[Send]:
        return [
            Send(
                "specialist_worker",
                {
                    "incident": state["incident"],
                    "specialist": item["specialist"],
                    "title": item["title"],
                    "instruction": item["instruction"],
                },
            )
            for item in state["plan"]
        ]

    # ------------------------------------------------------------------ Node 2
    def specialist_worker(state: WorkerPacket) -> dict:
        t0 = time.perf_counter()
        spec_key = state["specialist"]
        agent_label, agent_exec = SPECIALIST_REGISTRY[spec_key]

        prompt = (
            f"Investigation Title: {state['title']}\n"
            f"Specific Instruction: {state['instruction']}\n\n"
            f"Full Incident Context:\n{state['incident']}\n\n"
            "Use your tools now to gather verified operational facts, then summarize concisely."
        )
        result = agent_exec.invoke({"messages": [HumanMessage(content=prompt)]})
        elapsed = round(time.perf_counter() - t0, 2)

        tools_called = []
        for msg in result["messages"]:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    name = tc.get("name", "unknown_tool")
                    args = tc.get("args", {})
                    arg_str = ", ".join(f"{k}={v}" for k, v in args.items()) if isinstance(args, dict) else str(args)
                    tools_called.append(f"{name}({arg_str})")

        final_text = ""
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and msg.content and not isinstance(msg, ToolMessage):
                final_text = str(msg.content).strip()
                break

        report = {
            "specialist": spec_key,
            "agent_label": agent_label,
            "title": state["title"],
            "tools_called": tools_called,
            "duration_s": elapsed,
            "findings": final_text,
        }
        return {
            "specialist_reports": [report],
            "trace": [{
                "stage": "2. Parallel Specialist Execution",
                "agent": agent_label,
                "pattern": "Parallel Specialized Worker (Context-Isolated)",
                "duration_s": elapsed,
                "tools_called": tools_called,
                "summary": f"{state['title']} -> {len(tools_called)} tool call(s) completed.",
            }],
        }

    # ------------------------------------------------------------------ Node 3
    def recovery_synthesizer(state: OpsState) -> dict:
        t0 = time.perf_counter()
        reports_text = "\n\n".join(
            f"### [{r['agent_label']}] {r['title']}\n{r['findings']}"
            for r in state["specialist_reports"]
        )

        revision_block = ""
        if state.get("revisions", 0) > 0 and state.get("violations_or_gaps"):
            revision_block = (
                "\n\nMANDATORY COMPLIANCE REVISION FEEDBACK (FIX ALL ITEMS BELOW):\n"
                + "\n".join(f"- {v}" for v in state["violations_or_gaps"])
                + f"\nAuditor Instruction: {state.get('revision_instruction', '')}\n"
            )

        prompt = (
            "You are the Airline OCC Recovery Commander. Synthesize the verified specialist reports below "
            "into a crisp, decisive **Turnaround & IROPS Recovery Plan** (300-450 words max).\n\n"
            "Rules:\n"
            "1. Use ONLY verified flight numbers, tails, gates, times (IST), and figures from the specialist reports.\n"
            "2. Explicitly state the chosen strategy (e.g., tail-swap vs. hold-and-turn) and verify it meets "
            "curfews, crew FDP limits (or reserve crew callout), gate compatibility, MGT/fueling, and CTOT slots.\n"
            "3. Keep each section concise and scannable:\n"
            "   - **Executive Decision & Strategy**\n"
            "   - **Arrivals & Gate Reallocation Actions**\n"
            "   - **Departures, Slot & Tail-Swap Timeline**\n"
            "   - **Crew Legality & Passenger Protection Plan**\n"
            "   - **Estimated Risk & Financial Exposure Saved**\n\n"
            f"Original Alert:\n{state['incident']}\n\n"
            f"Verified Specialist Reports:\n{reports_text}"
            f"{revision_block}"
        )
        reply = synth_model.invoke(prompt)
        elapsed = round(time.perf_counter() - t0, 2)
        rev_num = state.get("revisions", 0)
        stage_label = "3. Recovery Plan Synthesis" if rev_num == 0 else f"3b. Recovery Plan Revision #{rev_num}"
        return {
            "draft_plan": str(reply.content).strip(),
            "trace": [{
                "stage": stage_label,
                "agent": "OCC Recovery Commander (Maker)",
                "pattern": "Synthesizer / Maker",
                "duration_s": elapsed,
                "tools_called": [],
                "summary": f"Generated recovery plan (revision #{rev_num}).",
            }],
        }

    # ------------------------------------------------------------------ Node 4
    def compliance_checker(state: OpsState) -> dict:
        t0 = time.perf_counter()
        reports_text = "\n\n".join(
            f"### {r['agent_label']} ({r['title']})\n{r['findings']}"
            for r in state["specialist_reports"]
        )
        audit: ComplianceAudit = checker_llm.invoke(
            "You are the Airline Aviation Safety & Regulatory Compliance Auditor (Checker).\n"
            "Audit the proposed Recovery Plan against the verified specialist reports.\n"
            "Verify ALL of the following:\n"
            "1. Crew FDP legality: No crew scheduled to depart past their legal cutoff unless swapped with a "
            "type-rated reserve crew.\n"
            "2. Minimum Ground Time (MGT) & Fueling: Turnaround times account for MGT and any gate hydrant outage "
            "(e.g., +20 min bowser penalty on Gate 15).\n"
            "3. Curfew & CTOT compliance: Departures meet LHR/FRA curfews and ATC slots.\n"
            "4. Gate & Aircraft Compatibility: Widebody aircraft assigned only to Widebody gates/stands.\n"
            "5. Factual Consistency: No hallucinated tail registrations, gates, or flight numbers.\n"
            "Approve (`approved=True`) if all 5 rules hold without real safety or factual violations; "
            "do not reject over minor wording preferences.\n\n"
            f"Verified Specialist Facts:\n{reports_text}\n\n"
            f"Proposed Recovery Plan:\n{state['draft_plan']}"
        )
        elapsed = round(time.perf_counter() - t0, 2)
        next_revisions = state.get("revisions", 0) + (0 if audit.approved else 1)
        verdict = "APPROVED" if audit.approved else "REVISION REQUIRED"
        return {
            "approved": audit.approved,
            "safety_score": audit.safety_score,
            "checks_passed": audit.checks_passed,
            "violations_or_gaps": audit.violations_or_gaps,
            "revision_instruction": audit.revision_instruction,
            "revisions": next_revisions,
            "trace": [{
                "stage": "4. Safety & Compliance Gate",
                "agent": "Safety & Regulatory Auditor (Checker)",
                "pattern": "Maker-Checker / Reflection",
                "duration_s": elapsed,
                "tools_called": [],
                "summary": f"{verdict} | Safety Score: {audit.safety_score}/10 | Gaps: {len(audit.violations_or_gaps)}",
            }],
        }

    def route_after_compliance(state: OpsState) -> str:
        if state["approved"]:
            return "done"
        if state["revisions"] > MAX_REVISIONS:
            return "done"
        return "revise"

    builder = StateGraph(OpsState)
    builder.add_node("triage_orchestrator", triage_orchestrator)
    builder.add_node("specialist_worker", specialist_worker)
    builder.add_node("recovery_synthesizer", recovery_synthesizer)
    builder.add_node("compliance_checker", compliance_checker)

    builder.add_edge(START, "triage_orchestrator")
    builder.add_conditional_edges("triage_orchestrator", fan_out_specialists, ["specialist_worker"])
    builder.add_edge("specialist_worker", "recovery_synthesizer")
    builder.add_edge("recovery_synthesizer", "compliance_checker")
    builder.add_conditional_edges(
        "compliance_checker",
        route_after_compliance,
        {"revise": "recovery_synthesizer", "done": END},
    )

    return builder.compile()


def run_airline_recovery(incident_text: str) -> dict:
    """Execute the full multi-agent recovery graph and return the final state plus total runtime."""
    t0 = time.perf_counter()
    graph = build_airline_ops_graph()
    initial_state: OpsState = {
        "incident": incident_text,
        "incident_category": "",
        "severity": "",
        "triage_rationale": "",
        "plan": [],
        "specialist_reports": [],
        "draft_plan": "",
        "revisions": 0,
        "approved": False,
        "safety_score": 0,
        "checks_passed": [],
        "violations_or_gaps": [],
        "revision_instruction": "",
        "trace": [],
    }
    result = graph.invoke(initial_state)
    result["total_duration_s"] = round(time.perf_counter() - t0, 2)
    return result

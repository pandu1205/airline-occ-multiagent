"""
06 - The Orchestrator: Plan Once, Fan Out, Combine

The router picked one specialist. The orchestrator is different: it reads the
objective, writes a plan of several subtasks, and hands EVERY subtask to a
worker at the same time. When all the workers return, a combiner merges
their work.

    START -> planner -> [worker, worker, worker ...] -> combiner -> END

Who is what in this graph:
    planner    a decision step: one structured call that produces the plan
    worker     a real agent: it has a lookup tool over the project file and
               decides for itself what to look up and when it has enough
    combiner   an LLM step: one call that merges the sections

The number of workers is not fixed in the code. The planner decides it at
run time. LangGraph does this with Send: for each subtask in the plan, the
graph starts one copy of the worker node with its own small piece of state.

This is the first real handoff in the mission. Until now every node read
the shared state. A worker started by Send does not see the shared state at
all. It receives only the packet the Send carried: its title, its
instruction, the objective. Nothing else exists for it.

Use this shape when the steps can be known up front. The planner decides
once and never re-decides. The next lab shows the shape for when it cannot.

RUN:
    uv run 06_orchestrator_and_workers.py
"""

import operator
import os
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from graph_view import show
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 6 - THE ORCHESTRATOR AND ITS WORKERS")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=400)


# ------------------------------------------------------- the project file
# What the company actually knows. Workers must look things up here rather
# than invent them.
PROJECT_FILE = {
    "status": "Core banking migration for Meridian Bank. Data mapping signed off. 14 of 18 "
              "interface builds complete. Parallel run of deposits and lending in week 6 of 8. "
              "Cutover date not yet fixed.",
    "delay": "Go-live has slipped 11 weeks from the original 31 March date. Cause: data quality "
             "issues in about 2.4 lakh legacy accounts, and a pending sign-off from Meridian on "
             "the reporting change request.",
    "budget": "Total budget 9 crore rupees. Spent so far 6.2 crore. Each month of slippage adds "
              "about 40 lakh in parallel-run costs.",
    "risk": "Contract service credit clause of 60 lakh triggers if go-live passes 30 June. "
            "RBI reporting deadline 30 June leaves no buffer. Rollback cost estimated at 1.2 crore.",
    "asks": "Open asks to Meridian: confirm the revised go-live date, release 1.1 crore of "
            "withheld phase 2 payment, provide two subject matter experts for data sign-off.",
    "people": "Our delivery lead is Kavitha Rao. Meridian's programme head is Arjun Mehta. "
              "Steering committee meets every second Monday.",
}


@tool
def lookup(topic: str) -> str:
    """Look up what the company knows about a topic in the project file.
    Topics on file: status, delay, budget, risk, asks, people."""
    print("     (lookup) " + topic)
    found = []
    for key in PROJECT_FILE:
        if key in topic.lower():
            found.append(PROJECT_FILE[key])
    if len(found) == 0:
        return "Nothing on file for '" + topic + "'. Topics on file: " + ", ".join(PROJECT_FILE.keys())
    return "\n".join(found)


# ------------------------------------------------------------- the worker
# A real agent. It decides which topics to look up and when it has enough.
worker_agent = create_agent(
    model=model,
    tools=[lookup],
    system_prompt="You write one section of an internal brief. First use lookup to get "
                  "the facts you need, then write three short bullet points using only "
                  "what you found. If a fact is not on file, say so. Amounts in rupees.",
)


class Subtask(BaseModel):
    title: str = Field(description="two or three words naming the section")
    instruction: str = Field(description="one sentence telling a worker what to write")


class Plan(BaseModel):
    subtasks: list[Subtask] = Field(description="between two and four subtasks")


planner_model = model.with_structured_output(Plan)


# The whole team's state.
class BriefState(TypedDict):
    objective: str
    plan: list
    sections: Annotated[list, operator.add]   # every worker adds one section
    brief: str


# What ONE worker receives. Only its own slice, not the whole state.
class WorkerState(TypedDict):
    objective: str
    title: str
    instruction: str


def planner(state):
    """A decision step. Decides the subtasks once. Writes the plan into the state."""
    plan = planner_model.invoke(
        "Plan a short internal brief for this objective. Split it into two to "
        "four sections that different people could write independently.\n\n"
        + state["objective"]
    )
    print("  [planner] " + str(len(plan.subtasks)) + " subtasks:")
    for item in plan.subtasks:
        print("     - " + item.title + ": " + item.instruction)
    return {"plan": [item.model_dump() for item in plan.subtasks]}


def fan_out(state):
    """Return one Send per subtask. Each Send starts one worker with its own slice."""
    sends = []
    for item in state["plan"]:
        sends.append(Send("worker", {
            "objective": state["objective"],
            "title": item["title"],
            "instruction": item["instruction"],
        }))
    return sends


def worker(state):
    """One worker agent. It sees only its title, instruction and objective, and its tool."""
    # Proof of the handoff: this node received the Send packet, not the shared
    # state. No plan, no sections, no brief in here. Only the three keys sent.
    print("  [worker] writing: " + state["title"] + "  (received keys: " + ", ".join(sorted(state.keys())) + ")")
    result = worker_agent.invoke({"messages": [HumanMessage(content=
        "Section: " + state["title"] + "\n"
        "Instruction: " + state["instruction"] + "\n"
        "Objective: " + state["objective"]
    )]})
    text = result["messages"][-1].content.strip()
    return {"sections": ["## " + state["title"] + "\n" + text]}


def combiner(state):
    """An LLM step. Merges every section into one brief. Adds nothing new."""
    print("  [combiner] merging " + str(len(state["sections"])) + " sections")
    reply = model.invoke(
        "Combine these sections into one brief of about 150 words. Keep the "
        "section order. Do not add facts that are not in the sections.\n\n"
        + "\n\n".join(state["sections"])
    )
    return {"brief": reply.content.strip()}


builder = StateGraph(BriefState)
builder.add_node("planner", planner)
builder.add_node("worker", worker)
builder.add_node("combiner", combiner)
builder.add_edge(START, "planner")
# The conditional edge returns a LIST of Send objects, one per worker.
builder.add_conditional_edges("planner", fan_out, ["worker"])
builder.add_edge("worker", "combiner")
builder.add_edge("combiner", END)
graph = builder.compile()

show(graph, "The orchestrator, its worker agents and the combiner", image_name="06_orchestrator_and_workers.png")


def run(objective):
    print("--------------------------------------------------------------------")
    print("Objective:", objective)
    result = graph.invoke({"objective": objective, "plan": [], "sections": [], "brief": ""})
    print("")
    print(result["brief"])
    print("")


run("Prepare for Monday's review meeting with Meridian Bank about the delayed "
    "core banking migration. Cover status, risks and what we will ask them for.")

print("====================================================================")
print("The planner decided how many workers to start. Each worker was a real")
print("agent: it chose what to look up in the project file, and how many times,")
print("before writing. The graph waited for all of them, then combined.")
print("")
print("Type your own objective. Type 'exit' to quit.")
print("====================================================================")

while True:
    typed = input("\nObjective: ").strip()
    if typed == "":
        continue
    if typed.lower() == "exit" or typed.lower() == "quit":
        print("Bye.")
        break
    run(typed)

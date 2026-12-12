"""
07 - The Supervisor: Decide, Delegate, Look Again

The orchestrator planned once. The supervisor never plans. After every worker
reports back, the supervisor reads the whole conversation and decides who
goes next, or whether the job is done.

    START -> supervisor -> (researcher | writer) -> supervisor -> ... -> END

That backwards edge is the whole difference. Use a supervisor when the next
step depends on what the last worker produced, so the path cannot be known
up front.

Who is what in this graph:
    supervisor   a decision step: one structured call, who goes next
    researcher   a real agent: it has a lookup tool over the office file and
                 decides for itself what to look up and when it has enough
    writer       an LLM step: one call that turns the facts into text

Two safety rails, both essential:
    the supervisor's decision is structured output, so it can only name a
    real worker or FINISH
    a round counter stops the loop even if the supervisor never says FINISH

RUN:
    uv run 07_supervisor_loop.py
"""

import operator
import os
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 7 - THE SUPERVISOR LOOP")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=350)

MAX_ROUNDS = 5


# --------------------------------------------------------- the office file
OFFICE_FILE = {
    "address": "New office: 4th floor, Cyber Pearl Tower, HITEC City, Hyderabad 500081. "
               "Reception desk on the 4th floor issues access cards.",
    "date": "Move date is 1 October. The old Begumpet office closes on 30 September at 6 pm.",
    "parking": "Basement 2 has 40 car slots on first come basis and unlimited two-wheeler "
               "parking. Visitor parking must be booked a day ahead through reception.",
    "transport": "Nearest metro is HITEC City station, 8 minutes on foot. The office shuttle "
                 "from Ameerpet runs at 8:30 and 9:15 am.",
    "it": "Laptops will be moved by the IT team on 30 September. Staff carry only personal items.",
}


@tool
def lookup(topic: str) -> str:
    """Look up what the office file says about a topic.
    Topics on file: address, date, parking, transport, it."""
    print("     (lookup) " + topic)
    found = []
    for key in OFFICE_FILE:
        if key in topic.lower():
            found.append(OFFICE_FILE[key])
    if len(found) == 0:
        return "Nothing on file for '" + topic + "'. Topics on file: " + ", ".join(OFFICE_FILE.keys())
    return "\n".join(found)


# A real agent. It decides which topics to look up and when it has enough.
researcher_agent = create_agent(
    model=model,
    tools=[lookup],
    system_prompt="You are a researcher. Use lookup to collect the facts a writer "
                  "would need for the task. Then list the facts as short points. "
                  "Only facts you looked up. Nothing invented.",
)


class Decision(BaseModel):
    # reason comes first on purpose: the model writes its reasoning before it commits.
    reason: str = Field(description="one short sentence applying the rules to the status line")
    next_worker: Literal["researcher", "writer", "FINISH"] = Field(
        description="who works next, or FINISH only when the status says draft written = yes"
    )


supervisor_model = model.with_structured_output(Decision)


class TeamState(TypedDict):
    task: str
    log: Annotated[list, operator.add]   # every worker appends what it produced
    next_worker: str
    rounds: Annotated[int, operator.add]


def supervisor(state):
    """A decision step. Read everything so far. Decide who goes next. Do no work."""
    history = "\n\n".join(state["log"]) if len(state["log"]) > 0 else "(nothing yet)"
    # A plain status line, counted in code, so the supervisor cannot misread the log.
    have_facts = "yes" if any(entry.startswith("RESEARCHER FACTS") for entry in state["log"]) else "no"
    have_draft = "yes" if any(entry.startswith("WRITER DRAFT") for entry in state["log"]) else "no"
    decision = supervisor_model.invoke(
        "You supervise two workers.\n"
        "researcher: collects the facts needed for the task.\n"
        "writer: turns the facts into the final text.\n\n"
        "Rules: if facts collected is no, send the researcher. "
        "If facts collected is yes and draft written is no, send the writer. "
        "If draft written is yes, FINISH.\n\n"
        "Task: " + state["task"] + "\n\nWork so far:\n" + history + "\n\n"
        "Status now: facts collected = " + have_facts + ", draft written = " + have_draft
    )
    print("  [supervisor] round " + str(state["rounds"] + 1) + ": " + decision.next_worker + " (" + decision.reason + ")")
    return {"next_worker": decision.next_worker, "rounds": 1}


def researcher(state):
    """The researcher agent. It runs its own loop inside this node."""
    result = researcher_agent.invoke({"messages": [HumanMessage(content=state["task"])]})
    print("  [researcher] facts collected")
    return {"log": ["RESEARCHER FACTS:\n" + result["messages"][-1].content.strip()]}


def writer(state):
    """An LLM step. One call. Facts in, text out."""
    reply = model.invoke(
        "You are a writer. Using only the facts below, write the final text "
        "for the task in under 80 words.\n\nTask: " + state["task"] +
        "\n\n" + "\n\n".join(state["log"])
    )
    print("  [writer] draft written")
    return {"log": ["WRITER DRAFT:\n" + reply.content.strip()]}


def route(state):
    """The rail: FINISH, or too many rounds, both end the graph."""
    if state["rounds"] >= MAX_ROUNDS:
        print("  [route] round limit reached, stopping")
        return "done"
    if state["next_worker"] == "FINISH":
        return "done"
    return state["next_worker"]


builder = StateGraph(TeamState)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher)
builder.add_node("writer", writer)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route,
                              {"researcher": "researcher", "writer": "writer", "done": END})
# Both workers report back to the supervisor. That is the loop.
builder.add_edge("researcher", "supervisor")
builder.add_edge("writer", "supervisor")
graph = builder.compile()

show(graph, "The supervisor and its two workers", image_name="07_supervisor_loop.png")


def run(task):
    print("--------------------------------------------------------------------")
    print("Task:", task)
    result = graph.invoke({"task": task, "log": [], "next_worker": "", "rounds": 0})
    print("")
    print("Rounds used:", result["rounds"])
    print("")
    print(result["log"][-1])
    print("")


run("Write a short internal announcement about the Hyderabad office move: the "
    "new address, the date, and parking.")

print("====================================================================")
print("Three rounds: supervisor sent the researcher, then the writer, then")
print("said FINISH. Nobody wrote that order in code. The supervisor read the")
print("log each time and decided.")
print("")
print("Type your own task. Type 'exit' to quit.")
print("====================================================================")

while True:
    typed = input("\nTask: ").strip()
    if typed == "":
        continue
    if typed.lower() == "exit" or typed.lower() == "quit":
        print("Bye.")
        break
    run(typed)

"""
10 - Bonus: Teams of Teams: A Whole Graph as One Node

The teams so far had three or four nodes. Real systems have dozens. You do
not draw dozens of nodes in one graph. You build small teams, compile each
as its own graph, and plug a whole team into a parent graph as one node.

    PARENT:       START -> head_office -> (engineering_team | marketing_team) -> END
    ENGINEERING:  START -> diagnose -> plan_fix -> END
    MARKETING:    START -> draft -> polish -> END

The parent never sees inside a team. It hands over a request and gets a
result back. Everything the team scribbles in between, the diagnosis, the
rough draft, stays inside the team.

That is context isolation, and it is the main reason a team of agents beats
one agent on hard work: each agent sees only the slice it needs, so its
prompt stays short and it stays focused.

RUN:
    uv run 10_bonus_teams_of_teams.py
"""

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("BONUS - TEAMS OF TEAMS")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=300)


# ============================================================ ENGINEERING TEAM
# Its own state. The parent has no idea these fields exist.
class EngineeringState(TypedDict):
    problem: str
    diagnosis: str
    fix_plan: str


def diagnose(state):
    reply = model.invoke("In two sentences, diagnose the likely root cause.\n\n" + state["problem"])
    print("     [engineering: diagnose] done")
    return {"diagnosis": reply.content.strip()}


def plan_fix(state):
    reply = model.invoke(
        "Given this diagnosis, write a three step fix plan, one line per step.\n\n"
        "Problem: " + state["problem"] + "\nDiagnosis: " + state["diagnosis"]
    )
    print("     [engineering: plan_fix] done")
    return {"fix_plan": reply.content.strip()}


eng_builder = StateGraph(EngineeringState)
eng_builder.add_node("diagnose", diagnose)
eng_builder.add_node("plan_fix", plan_fix)
eng_builder.add_edge(START, "diagnose")
eng_builder.add_edge("diagnose", "plan_fix")
eng_builder.add_edge("plan_fix", END)
engineering_team = eng_builder.compile()


# ============================================================== MARKETING TEAM
class MarketingState(TypedDict):
    brief: str
    rough_draft: str
    final_copy: str


def draft(state):
    reply = model.invoke("Write a rough 40 word announcement for this brief.\n\n" + state["brief"])
    print("     [marketing: draft] done")
    return {"rough_draft": reply.content.strip()}


def polish(state):
    reply = model.invoke("Polish this into a crisp 30 word announcement. Plain English.\n\n" + state["rough_draft"])
    print("     [marketing: polish] done")
    return {"final_copy": reply.content.strip()}


mkt_builder = StateGraph(MarketingState)
mkt_builder.add_node("draft", draft)
mkt_builder.add_node("polish", polish)
mkt_builder.add_edge(START, "draft")
mkt_builder.add_edge("draft", "polish")
mkt_builder.add_edge("polish", END)
marketing_team = mkt_builder.compile()


# ================================================================= HEAD OFFICE
class OfficeState(TypedDict):
    request: str
    team: str
    result: str


class TeamChoice(BaseModel):
    team: Literal["engineering", "marketing"] = Field(
        description="engineering for outages, bugs and systems; marketing for announcements and campaigns"
    )


head_model = model.with_structured_output(TeamChoice)


def head_office(state):
    choice = head_model.invoke("Which team should take this request?\n\n" + state["request"])
    print("  [head office] sending to the " + choice.team + " team")
    return {"team": choice.team}


# THE BOUNDARY. This node translates parent state into the team's state,
# runs the whole team, and brings back only the result. Nothing else leaks.
def run_engineering(state):
    inner = engineering_team.invoke({"problem": state["request"], "diagnosis": "", "fix_plan": ""})
    return {"result": inner["fix_plan"]}


def run_marketing(state):
    inner = marketing_team.invoke({"brief": state["request"], "rough_draft": "", "final_copy": ""})
    return {"result": inner["final_copy"]}


def choose_team(state):
    return state["team"]


builder = StateGraph(OfficeState)
builder.add_node("head_office", head_office)
builder.add_node("engineering_team", run_engineering)
builder.add_node("marketing_team", run_marketing)
builder.add_edge(START, "head_office")
builder.add_conditional_edges("head_office", choose_team,
                              {"engineering": "engineering_team", "marketing": "marketing_team"})
builder.add_edge("engineering_team", END)
builder.add_edge("marketing_team", END)
graph = builder.compile()

show(graph, "The parent graph: head office and two teams", image_name="10_bonus_teams_of_teams.png")
show(engineering_team, "Inside the engineering team", image_name="10_bonus_teams_of_teams_engineering.png")


def run(request):
    print("--------------------------------------------------------------------")
    print("Request:", request)
    result = graph.invoke({"request": request, "team": "", "result": ""})
    print("")
    print("Result from the " + result["team"] + " team:")
    print(result["result"])
    print("")
    print("Keys in the parent state:", sorted(result.keys()))
    print("(no diagnosis, no rough draft: the team kept its scratch work to itself)")
    print("")


run("The payments API is timing out for about 5 percent of requests since the 2 pm deploy.")
run("Announce that the Bengaluru office canteen now takes UPI from Monday.")

print("====================================================================")
print("Two teams, each a full graph with its own steps and its own state.")
print("To the parent, each was one node. This is how a system grows past a")
print("handful of agents without one giant graph.")
print("")
print("Type your own request. Type 'exit' to quit.")
print("====================================================================")

while True:
    typed = input("\nRequest: ").strip()
    if typed == "":
        continue
    if typed.lower() == "exit" or typed.lower() == "quit":
        print("Bye.")
        break
    run(typed)

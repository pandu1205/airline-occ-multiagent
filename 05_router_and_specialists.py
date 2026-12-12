"""
05 - The Router: One Reads, One Answers

The simplest team shape. A router reads the request and sends it to exactly
one specialist. The specialist does the whole job and the graph ends.

    START -> router -> (it_desk | finance_desk) -> END

You have both pieces already. Lab 03 put a real agent inside a node. Lab 04
made a decision step. The router is the two together: a decision step picks
the desk, and the graph sends the work to the agent that was chosen.

This is the first multi-agent system in the mission: two real agents, each
with its own tools and its own loop, coordinated by a graph.

Two things to notice:
    the router calls no tools and does no work, it only picks the desk
    each desk sees only its own tools, so it cannot wander into the other's job

RUN:
    uv run 05_router_and_specialists.py
"""

import os
from typing import Literal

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
print("STEP 5 - THE ROUTER AND TWO SPECIALIST AGENTS")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=300)


# ------------------------------------------------------------ the IT desk
@tool
def reset_password(employee_id: str) -> str:
    """Reset the network password for an employee id and return the temporary one."""
    return "Password for " + employee_id + " reset. Temporary password: Welcome@2026. Valid for 24 hours."


@tool
def check_vpn(employee_id: str) -> str:
    """Check whether an employee's VPN account is active."""
    return "VPN for " + employee_id + " is active. Last login failed because the client is out of date."


it_desk_agent = create_agent(
    model=model,
    tools=[reset_password, check_vpn],
    system_prompt="You are the IT helpdesk. Use your tools to fix the problem. "
                  "Reply in two sentences with what you did and what the employee should do next.",
)


# ------------------------------------------------------- the finance desk
@tool
def claim_status(claim_id: str) -> str:
    """Look up the status of an expense claim by its id."""
    return "Claim " + claim_id + " is approved and will be paid on the 25th."


@tool
def reimbursement_limit(category: str) -> str:
    """Return the reimbursement limit in rupees for a spending category."""
    limits = {"meal": "800 per day", "food": "800 per day", "travel": "actuals with receipts", "phone": "1500 per month"}
    for word in limits:
        if word in category.lower():
            return "Limit for " + category + ": " + limits[word]
    return "Limit for " + category + ": no separate limit, needs manager approval"


finance_desk_agent = create_agent(
    model=model,
    tools=[claim_status, reimbursement_limit],
    system_prompt="You are the finance helpdesk. Use your tools to answer. "
                  "Reply in two sentences. Amounts are in rupees.",
)


# ------------------------------------------------------------- the graph
class DeskState(TypedDict):
    request: str
    desk: str
    answer: str


class Choice(BaseModel):
    desk: Literal["it", "finance"] = Field(
        description="'it' for laptops, passwords, VPN, software. 'finance' for pay, expenses, claims, limits."
    )


router_model = model.with_structured_output(Choice)


def router(state):
    """A decision step. Reads the request, writes the chosen desk. Nothing more."""
    choice = router_model.invoke("Which desk should handle this employee request?\n\n" + state["request"])
    print("  [router] sending to:", choice.desk)
    return {"desk": choice.desk}


def it_desk(state):
    print("  [it desk] working with its tools")
    result = it_desk_agent.invoke({"messages": [HumanMessage(content=state["request"])]})
    return {"answer": result["messages"][-1].content.strip()}


def finance_desk(state):
    print("  [finance desk] working with its tools")
    result = finance_desk_agent.invoke({"messages": [HumanMessage(content=state["request"])]})
    return {"answer": result["messages"][-1].content.strip()}


def choose_desk(state):
    return state["desk"]


builder = StateGraph(DeskState)
builder.add_node("router", router)
builder.add_node("it_desk", it_desk)
builder.add_node("finance_desk", finance_desk)
builder.add_edge(START, "router")
builder.add_conditional_edges("router", choose_desk, {"it": "it_desk", "finance": "finance_desk"})
builder.add_edge("it_desk", END)
builder.add_edge("finance_desk", END)
graph = builder.compile()

show(graph, "The router and its two desks", image_name="05_router_and_specialists.png")


def run(request):
    print("--------------------------------------------------------------------")
    print("Request:", request)
    result = graph.invoke({"request": request, "desk": "", "answer": ""})
    print("  Answer:", result["answer"])
    print("")


run("I am employee E1042 and I cannot log in since this morning. VPN keeps failing too.")
run("What is the status of my expense claim C-778, and what is the daily meal limit?")

print("====================================================================")
print("The router chose, the specialist worked. Each desk had only its own")
print("tools, so the IT desk could not look up a claim even if asked.")
print("")
print("Type your own requests. Type 'exit' to quit.")
print("====================================================================")

while True:
    typed = input("\nRequest: ").strip()
    if typed == "":
        continue
    if typed.lower() == "exit" or typed.lower() == "quit":
        print("Bye.")
        break
    run(typed)

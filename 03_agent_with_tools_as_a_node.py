"""
03 - The First Real Agent, as One Node

So far every node was an LLM step: one call, text in, text out. This lab
puts a real AGENT in a node. The difference is the loop. The agent looks at
the request, chooses a tool, reads the result, chooses again, and stops when
it decides it is done. Nobody wrote that order down. The model chose it.

You built such agents with create_agent in earlier missions. This lab puts
one INSIDE a graph, as a single node.

    START -> helpdesk -> END

Two things to see:
    the node calls the agent, the agent runs its own loop (think, call a
    tool, read the result, answer), and returns one reply
    the graph does not know or care what happened inside. To the graph,
    the whole agent is one step.

That is the building block for the patterns: a specialist is a node that
happens to be a whole agent, with its own loop inside.

RUN:
    uv run 03_agent_with_tools_as_a_node.py
"""

import os

from dotenv import load_dotenv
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
print("STEP 3 - THE FIRST REAL AGENT, AS ONE NODE")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=300)


# ------------------------------------------------------------- the tools
@tool
def reset_password(employee_id: str) -> str:
    """Reset the network password for an employee id and return the temporary one."""
    print("     (tool) reset_password(" + employee_id + ")")
    return "Password for " + employee_id + " reset. Temporary password: Welcome@2026. Valid for 24 hours."


@tool
def check_vpn(employee_id: str) -> str:
    """Check whether an employee's VPN account is active."""
    print("     (tool) check_vpn(" + employee_id + ")")
    return "VPN for " + employee_id + " is active. Last login failed because the client is out of date."


# ------------------------------------------------------------- the agent
# A full ReAct agent. It decides on its own which tools to call and when.
helpdesk_agent = create_agent(
    model=model,
    tools=[reset_password, check_vpn],
    system_prompt="You are the IT helpdesk. Use your tools to fix the problem. "
                  "Reply in two sentences with what you did and what the employee should do next.",
)


# ------------------------------------------------------------- the graph
class DeskState(TypedDict):
    request: str
    answer: str


def helpdesk(state):
    """One node. Inside it, the whole agent runs. The graph only sees the answer."""
    print("  [helpdesk] agent is working")
    result = helpdesk_agent.invoke({"messages": [HumanMessage(content=state["request"])]})
    return {"answer": result["messages"][-1].content.strip()}


builder = StateGraph(DeskState)
builder.add_node("helpdesk", helpdesk)
builder.add_edge(START, "helpdesk")
builder.add_edge("helpdesk", END)
graph = builder.compile()

show(graph, "One node, one whole agent inside it", image_name="03_agent_with_tools_as_a_node.png")


def run(request):
    print("--------------------------------------------------------------------")
    print("Request:", request)
    result = graph.invoke({"request": request, "answer": ""})
    print("  Answer:", result["answer"])
    print("")


run("I am employee E1042 and I cannot log in since this morning. VPN keeps failing too.")
run("Employee E2210 here. Is my VPN account still active?")

print("====================================================================")
print("Two requests, two different tool paths, and the graph saw one node")
print("each time. The agent chose its own tools and its own number of steps.")
print("That loop is what makes it an agent. The LLM steps in lab 01 had none.")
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

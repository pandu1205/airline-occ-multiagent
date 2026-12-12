"""
01 - The First Split: Two LLM Steps in a Line

You know how to build one prompt that does the whole job. Give it a customer
complaint and the six rules, and it replies. But the rules only ever grow,
and nobody checks the reply except the call that wrote it.

So split the job. The call that writes the reply is no longer the call that
checks it.

    START -> resolver -> checker -> END

Before we go further, three words that this mission uses precisely:

    LLM STEP    a node that makes one model call: text in, text out.
                It has a role and a prompt. It decides nothing.
    AGENT       a node whose model runs its own loop: chooses a tool or a
                next action, sees the result, chooses again, stops when it
                decides it is done. A ReAct agent, or a whole graph of its own.
    DECISION    an LLM step whose answer is a choice the code acts on:
    STEP        which desk, who next, pass or fail.

The resolver and the checker here are LLM STEPS. Neither is an agent yet.
Giving a step a role name does not make it an agent. The first real agent
appears in lab 03. The patterns from lab 05 onwards coordinate real agents.

What this lab teaches is the shared state: the resolver writes one field
into it, the checker reads that field from it, and neither knows the other
exists. Nothing is passed between them. Both read and write the same state.
That shape never changes, whatever kind of node sits in it.

RUN:
    uv run 01_two_llm_steps_in_a_line.py
"""

import os

from dotenv import load_dotenv
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from graph_view import show
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 1 - THE FIRST SPLIT: TWO LLM STEPS IN A LINE")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=400)

RULES = (
    "1. Delivery: if the parcel was late, apologise for the delay and say the courier partner will be informed.\n"
    "2. Product: a cracked jar or a faulty motor is a replacement case, not a repair. Do not offer a repair.\n"
    "3. Refunds: a refund is allowed only within 30 days of delivery. Ask for the delivery date if it is not given.\n"
    "4. Goodwill: credit may be offered, but never more than 500 rupees. State the amount.\n"
    "5. Replacement: a replacement needs the order number. Ask for it if it is missing.\n"
    "6. Tone: warm, plain Indian English, under 120 words, no jargon.\n"
)


# The shared state. This is the only thing the two steps have in common.
class ReplyState(TypedDict):
    complaint: str
    draft: str
    final: str
    checker_note: str


# LLM STEP 1. One call. Writes the reply. Decides nothing.
def resolver(state):
    reply = model.invoke([
        ("system", "You are the customer support agent. Follow every rule below.\n\n" + RULES),
        ("human", state["complaint"]),
    ])
    print("  [resolver] drafted")
    return {"draft": reply.content.strip()}


# LLM STEP 2. One call. Never sees the complaint. Only the rules and the draft.
def checker(state):
    reply = model.invoke([
        ("system", "You check customer replies against the rules below. Fix anything "
                   "that breaks a rule, change nothing else. Reply with the corrected "
                   "text, then a new line starting with CHANGED: and one short "
                   "sentence listing what you fixed, or 'nothing'.\n\n" + RULES),
        ("human", state["draft"]),
    ])
    text = reply.content.strip()
    final = text
    note = ""
    if "CHANGED:" in text:
        parts = text.split("CHANGED:")
        final = parts[0].strip()
        note = parts[1].strip()
    print("  [checker] checked")
    return {"final": final, "checker_note": note}


builder = StateGraph(ReplyState)
builder.add_node("resolver", resolver)
builder.add_node("checker", checker)
builder.add_edge(START, "resolver")
builder.add_edge("resolver", "checker")
builder.add_edge("checker", END)
graph = builder.compile()

show(graph, "Two LLM steps in a line", image_name="01_two_llm_steps_in_a_line.png")


def run(complaint):
    print("--------------------------------------------------------------------")
    print("Complaint:", complaint)
    result = graph.invoke({"complaint": complaint, "draft": "", "final": "", "checker_note": ""})
    print("")
    print("RESOLVER'S DRAFT")
    print("  " + result["draft"].replace("\n", "\n  "))
    print("")
    print("CHECKER'S FINAL")
    print("  " + result["final"].replace("\n", "\n  "))
    print("  (checker changed: " + result["checker_note"] + ")")
    print("")


run("I ordered a mixer grinder for my mother's birthday. It arrived four days "
    "late and the box was crushed. The jar is cracked and the motor only runs "
    "on one speed. I want a refund or a replacement by courier, and some "
    "goodwill credit, because the gift was ruined.")

print("====================================================================")
print("Two LLM steps, two prompts, one state. The resolver never saw the")
print("checker. The checker read the draft from the same state the resolver wrote.")
print("")
print("Neither step is an agent. Each made one call and decided nothing. The")
print("graph decided everything. Keep that distinction; it matters from lab 03.")
print("")
print("Type your own complaint. Type 'exit' to quit.")
print("====================================================================")

while True:
    typed = input("\nComplaint: ").strip()
    if typed == "":
        continue
    if typed.lower() == "exit" or typed.lower() == "quit":
        print("Bye.")
        break
    run(typed)

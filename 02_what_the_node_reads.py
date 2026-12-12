"""
02 - What the Node Reads From the State

Be precise about what happened in lab 01. Nothing was handed from the
resolver to the checker. In a StateGraph every node receives the WHOLE
state. The resolver wrote one field. The checker's function then chose
which fields to read and put into its prompt.

That choice is where most of the design of a team happens, and the
question is always the same:

    what does this node need to see, and what must it not see?

The state carries everything: the complaint, the customer's history, the
rules, the draft. The easy mistake is to put the whole state into every
prompt. Then every prompt is long, every call is slow, and the model has
to find its job inside a pile of things that are not its job.

This lab runs the same checker twice on the same draft:

    VERSION A   the checker's prompt is built from everything in the state
    VERSION B   the checker's prompt is built from only the rules and the draft

Compare the size of what the model received, and what it did with it.

RUN:
    uv run 02_what_the_node_reads.py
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
print("STEP 2 - WHAT THE NODE READS FROM THE STATE")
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

COMPLAINT = (
    "I ordered a mixer grinder for my mother's birthday. It arrived four days "
    "late and the box was crushed. The jar is cracked and the motor only runs "
    "on one speed. I want a refund or a replacement by courier, and some "
    "goodwill credit, because the gift was ruined."
)

# Everything the company knows about this customer. Real, and mostly
# irrelevant to checking one reply.
HISTORY = (
    "Customer since March 2021. 14 orders, total value 68,400 rupees. "
    "Ticket T-2201 (Jan 2024): late delivery of a kettle, resolved with 200 rupees credit. "
    "Ticket T-3390 (Aug 2024): asked about EMI options on a refrigerator, no purchase made. "
    "Ticket T-4102 (Feb 2025): returned a pressure cooker within 7 days, full refund given. "
    "Ticket T-4877 (Jun 2025): complained the app logged her out repeatedly, fixed in app update 4.2. "
    "Preferred language Telugu. Prefers WhatsApp over email. Address verified. "
    "Marketing consent given. Loyalty tier Silver. Last login 3 days ago. "
    "Notes from sales: interested in a water purifier during Diwali sale. "
    "Payment method on file: UPI. Two failed payment attempts in 2023, both retried successfully. "
    "Has left three product reviews, all four stars. Referred two friends in 2024. "
    "Birthday reminder set for her mother on 12 September. Do not call before 10 am."
)

# One switch, read by the checker node. It decides which fields go into the prompt.
SCOPED = False


class ReplyState(TypedDict):
    complaint: str
    history: str
    draft: str
    final: str
    checker_note: str
    packet_words: int


def resolver(state):
    reply = model.invoke([
        ("system", "You are the customer support agent. Follow every rule below.\n\n" + RULES),
        ("human", state["complaint"]),
    ])
    print("  [resolver] drafted")
    return {"draft": reply.content.strip()}


def packet_for_checker(state):
    """This function decides which fields of the state the model gets to see."""
    if SCOPED:
        return "RULES:\n" + RULES + "\nDRAFT REPLY:\n" + state["draft"]
    return ("CUSTOMER HISTORY:\n" + state["history"] + "\n\nCOMPLAINT:\n" + state["complaint"] +
            "\n\nRULES:\n" + RULES + "\nDRAFT REPLY:\n" + state["draft"])


def checker(state):
    packet = packet_for_checker(state)
    reply = model.invoke([
        ("system", "You check customer replies against the rules. Fix anything that "
                   "breaks a rule, change nothing else. Reply with the corrected text, "
                   "then a new line starting with CHANGED: and one short sentence "
                   "listing what you fixed, or 'nothing'."),
        ("human", packet),
    ])
    text = reply.content.strip()
    final = text
    note = ""
    if "CHANGED:" in text:
        parts = text.split("CHANGED:")
        final = parts[0].strip()
        note = parts[1].strip()
    print("  [checker] received " + str(len(packet.split())) + " words")
    return {"final": final, "checker_note": note, "packet_words": len(packet.split())}


builder = StateGraph(ReplyState)
builder.add_node("resolver", resolver)
builder.add_node("checker", checker)
builder.add_edge(START, "resolver")
builder.add_edge("resolver", "checker")
builder.add_edge("checker", END)
graph = builder.compile()

show(graph, "The same two steps, only what the checker reads changes", image_name="02_what_the_node_reads.png")

start = {"complaint": COMPLAINT, "history": HISTORY, "draft": "", "final": "",
         "checker_note": "", "packet_words": 0}

print("--------------------------------------------------------------------")
print("VERSION A - the checker reads everything in the state")
SCOPED = False
result_a = graph.invoke(start)
print("  Checker's note: " + result_a["checker_note"])
print("")

print("--------------------------------------------------------------------")
print("VERSION B - the checker reads only the rules and the draft")
SCOPED = True
result_b = graph.invoke(start)
print("  Checker's note: " + result_b["checker_note"])
print("")

print("--------------------------------------------------------------------")
print("Words in the checker's prompt:  A = " + str(result_a["packet_words"]) +
      "   B = " + str(result_b["packet_words"]))
print("")
print("FINAL REPLY (version B)")
print("  " + result_b["final"].replace("\n", "\n  "))
print("")

print("====================================================================")
print("Same checker, same draft, same rules. In A it also had to carry the")
print("customer's history and the complaint, none of which is its job.")
print("")
print("The rule for every node in this mission: read the slice of the state")
print("it needs for its one job, and nothing else. Short prompt, focused")
print("model, cheaper call, and nothing to get distracted by.")
print("")
print("Look at packet_for_checker(). That small function is the design.")
print("When a graph must truly pass a private slice, it uses Send (lab 06).")
print("====================================================================")

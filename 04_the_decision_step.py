"""
04 - The Decision Step

Every pattern from here on needs the model to make a DECISION that the code
can act on: which desk, who goes next, pass or fail. This is the third kind
of node: a DECISION STEP. One call, like an LLM step, but its answer is a
choice rather than text. It is not an agent. It judges; the code acts.

Ask a model for a decision in plain text and you get a paragraph. Code
cannot branch on a paragraph. So we ask for a structured answer: a small
form with fixed fields, and the model must fill it in.

    class Choice(BaseModel):
        reason: str
        desk: Literal["it", "finance"]

    decider = model.with_structured_output(Choice)
    choice = decider.invoke(request)
    if choice.desk == "it": ...

Two things to notice:
    Literal[...] means the model can only pick from the list. It cannot
    invent a third desk.
    reason comes before desk on purpose. The model writes its thinking
    first, then commits.

No graph in this lab. Just the decision, so you can see it clearly.

RUN:
    uv run 04_the_decision_step.py
"""

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

print("====================================================================")
print("STEP 4 - THE DECISION STEP")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=200)


class Choice(BaseModel):
    reason: str = Field(description="one short sentence")
    desk: Literal["it", "finance"] = Field(
        description="'it' for laptops, passwords, VPN, software. 'finance' for pay, expenses, claims, limits."
    )


decider = model.with_structured_output(Choice)

QUESTION = "Which desk should handle this employee request?\n\n"


def run(request):
    print("--------------------------------------------------------------------")
    print("Request:", request)

    # THE OLD WAY. Plain text. Read it, then ask: how would code branch on this?
    plain = model.invoke(QUESTION + request)
    print("  Plain text answer: " + plain.content.strip().replace("\n", " ")[:160])

    # THE NEW WAY. A form with fixed fields. Code can read desk directly.
    choice = decider.invoke(QUESTION + request)
    print("  Structured answer: desk=" + choice.desk + "  reason=" + choice.reason)

    if choice.desk == "it":
        print("  -> code would now send this to the IT desk")
    else:
        print("  -> code would now send this to the finance desk")
    print("")


run("My laptop will not connect to the office Wi-Fi since the update.")
run("When will my March expense claim be paid?")

print("====================================================================")
print("The plain answer was for a person to read. The structured answer was")
print("for code to act on. Every router, planner, supervisor and reviewer in")
print("the next labs is a decision step like this one. The code acts on it.")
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

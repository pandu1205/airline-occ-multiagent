"""
12 - Bonus: Three Reviewers and a Vote

A model is sometimes confidently wrong. The fix that scales is not a better
prompt. It is a second step whose only job is to check the first one.

This lab goes one step further and uses three checkers, because a single
reviewer has its own bad days. Each reviewer compares the draft with the
fact sheet and votes. Majority decides.

    START -> draft -> [reviewer_1, reviewer_2, reviewer_3] -> tally
                ^                                               |
                |________________ FAIL: rewrite _________________|
                                                        PASS -> END

The first draft is written by us, with two mistakes planted in it, so you
can watch the reviewers catch them. The rewrite is done by the model with
the reviewers' notes.

RUN:
    uv run 12_bonus_reviewers_and_votes.py
"""

import operator
import os
from typing import Annotated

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
print("BONUS - THREE REVIEWERS AND A VOTE")
print("Running on:", which_provider())
print("====================================================================")

model = get_model(temperature=0.0, max_tokens=300)

MAX_REWRITES = 2

FACT_SHEET = (
    "KhataPay Pro costs 299 rupees per month. The free trial is 14 days. "
    "No card is needed for the trial. It works offline and syncs when the "
    "phone is back online. It supports Hindi, Telugu and Tamil."
)

# The intern's draft. Two facts are wrong on purpose.
FIRST_DRAFT = (
    "Try KhataPay Pro free for 30 days, no card needed. Just 199 rupees a "
    "month after that. Works offline and speaks your language: Hindi, "
    "Telugu and Tamil."
)


class Vote(BaseModel):
    passed: bool = Field(description="true only if every fact in the draft matches the fact sheet")
    problems: str = Field(description="the wrong facts, or 'none'")


reviewer_model = model.with_structured_output(Vote)


class ReviewState(TypedDict):
    draft: str
    votes: Annotated[list, operator.add]   # three reviewers add in parallel
    notes: Annotated[list, operator.add]   # a reducer only adds, so we read the last round
    rewrites: int
    verdict: str


def draft(state):
    """First time: use the planted draft. After that: rewrite using the notes."""
    if state["rewrites"] == 0:
        print("  [draft] using the intern's draft")
        return {"draft": FIRST_DRAFT}
    print("  [draft] rewriting with the reviewers' notes")
    reply = model.invoke(
        "Rewrite this marketing text so every fact matches the fact sheet. "
        "Keep it under 50 words.\n\nFact sheet: " + FACT_SHEET +
        "\n\nReviewers found: " + "; ".join(state["notes"][-3:]) +
        "\n\nText: " + state["draft"]
    )
    return {"draft": reply.content.strip()}


def make_reviewer(name):
    def reviewer(state):
        vote = reviewer_model.invoke(
            "Compare the draft with the fact sheet. Any number, duration or "
            "claim that contradicts the fact sheet is a problem. A fact the "
            "draft leaves out is NOT a problem.\n\nFact sheet: " +
            FACT_SHEET + "\n\nDraft: " + state["draft"]
        )
        mark = "PASS" if vote.passed else "FAIL"
        print("  [" + name + "] " + mark + " - " + vote.problems)
        notes = []
        if not vote.passed:
            notes = [vote.problems]
        return {"votes": [vote.passed], "notes": notes}
    return reviewer


def tally(state):
    # The reducer keeps every vote ever cast. This round is the last three.
    passes = state["votes"][-3:].count(True)
    print("  [tally] " + str(passes) + " of 3 reviewers passed it")
    if passes >= 2:
        return {"verdict": "PASS"}
    return {"verdict": "FAIL", "rewrites": state["rewrites"] + 1}


def after_tally(state):
    if state["verdict"] == "PASS":
        return "done"
    if state["rewrites"] > MAX_REWRITES:
        print("  [route] rewrite limit reached, sending to a human")
        return "done"
    return "rewrite"


builder = StateGraph(ReviewState)
builder.add_node("draft", draft)
builder.add_node("reviewer_1", make_reviewer("reviewer 1"))
builder.add_node("reviewer_2", make_reviewer("reviewer 2"))
builder.add_node("reviewer_3", make_reviewer("reviewer 3"))
builder.add_node("tally", tally)
builder.add_edge(START, "draft")
builder.add_edge("draft", "reviewer_1")
builder.add_edge("draft", "reviewer_2")
builder.add_edge("draft", "reviewer_3")
builder.add_edge("reviewer_1", "tally")
builder.add_edge("reviewer_2", "tally")
builder.add_edge("reviewer_3", "tally")
builder.add_conditional_edges("tally", after_tally, {"rewrite": "draft", "done": END})
graph = builder.compile()

show(graph, "Draft, three reviewers, tally, and the loop back", image_name="12_bonus_reviewers_and_votes.png")

print("--------------------------------------------------------------------")
print("Fact sheet:", FACT_SHEET)
print("")
result = graph.invoke({"draft": "", "votes": [], "notes": [], "rewrites": 0, "verdict": ""})
print("")
print("Final verdict:", result["verdict"], "after", result["rewrites"], "rewrite(s)")
print("Final text:", result["draft"])
print("")
print("====================================================================")
print("The intern's draft said 30 days and 199 rupees. Three reviewers, each")
print("with only the fact sheet and the draft, caught it. The rewrite passed.")
print("")
print("One reviewer is good. Three that vote is better, because any one of")
print("them can be wrong on a given day. That is why it is a majority.")
print("====================================================================")

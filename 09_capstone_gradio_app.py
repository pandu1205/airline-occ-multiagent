"""
09 - Capstone With a Screen: The Proposal Desk

The whole team behind a screen a colleague could use.

A request goes in. The team plans, writes in parallel, assembles, reviews,
and revises if needed. The screen shows the team picture, the trace of who
did what, and the finished proposal.

RUN:
    uv run 09_capstone_gradio_app.py

Then open the http://127.0.0.1:7873 link it prints.
"""

import operator
import os
import socket
from typing import Annotated

import gradio as gr
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from graph_view import IMAGE_FOLDER
from models import get_model, which_provider

load_dotenv()
if which_provider() == "none":
    print("No API key found. Please run 00_setup_check.py first.")
    exit()

model = get_model(temperature=0.0, max_tokens=500)
# The assembler writes the whole proposal, so it needs more room.
assembler_model = get_model(temperature=0.0, max_tokens=1800)


# ---------------------------------------------------------- the company file
# What our firm actually offers. Writers look things up here instead of
# inventing prices, names and timelines.
COMPANY_FILE = {
    "pricing": "Rate card: fixed-price projects are quoted at 18,000 rupees per person-day. "
               "A 12 week, 6 person engagement is 1.3 crore rupees fixed. Payment terms: 30 "
               "percent on signing, 40 percent at pilot sign-off, 30 percent at go-live. "
               "Monthly support after go-live: 4 lakh rupees per month. GST extra.",
    "team": "Standard delivery team: one delivery lead, one solution architect, three "
            "engineers, one data privacy officer. Delivery lead for banking work: Kavitha Rao.",
    "timeline": "Standard rollout: 2 weeks discovery, 4 weeks build and integration, 3 weeks "
                "pilot at a small number of sites, then waves of sites every 2 weeks with a "
                "4 week hypercare period after the last wave.",
    "privacy": "All customer data stays in Indian data centres (Mumbai and Hyderabad regions). "
               "AES-256 at rest, TLS 1.3 in transit, role-based access with MFA, full audit "
               "logs retained 8 years. Compliant with RBI data localisation and the DPDP Act 2023. "
               "ISO 27001 certified, audited yearly.",
    "experience": "Past work: KYC platform for Sarovar Bank (55 branches, 2025), WhatsApp "
                  "booking assistant for Lakshmi Hospitals (4 sites, Hindi and Telugu, 2024), "
                  "onboarding portal for Meridian Bank's wealth arm (2023).",
    "integration": "We integrate with Finacle, Flexcube and TCS BaNCS through their standard "
                   "APIs. WhatsApp through the Meta Business API. Languages supported: Hindi, "
                   "Telugu, Tamil, Kannada, English.",
}


@tool
def company_facts(topic: str) -> str:
    """Look up what our firm offers on a topic. Topics on file: pricing, team,
    timeline, privacy, experience, integration."""
    found = []
    for key in COMPANY_FILE:
        if key in topic.lower():
            found.append(COMPANY_FILE[key])
    if len(found) == 0:
        return "Nothing on file for '" + topic + "'. Topics on file: " + ", ".join(COMPANY_FILE.keys())
    return "\n".join(found)


# The writer is a real agent. It looks up what it needs, then writes.
writer_agent = create_agent(
    model=model,
    tools=[company_facts],
    system_prompt="You write one section of a client proposal. First use company_facts "
                  "to get the real figures, names and timelines for your section. Then "
                  "write four to six lines using only what you found and the client's "
                  "request. Amounts in rupees, durations in weeks. Cover only your section "
                  "and do not repeat its title. Short paragraphs or bullets, no tables.",
)

MAX_REWRITES = 2


class Section(BaseModel):
    title: str = Field(description="two or three words")
    instruction: str = Field(description="one sentence telling the writer what this section must cover")


class Plan(BaseModel):
    sections: list[Section] = Field(description="three or four sections a proposal needs")


class Review(BaseModel):
    passed: bool = Field(description="true if the proposal answers the request fully and specifically")
    note: str = Field(description="what is missing or weak, one sentence, or 'fine'")


planner_model = model.with_structured_output(Plan)
reviewer_model = model.with_structured_output(Review)


class ProposalState(TypedDict):
    request: str
    plan: list
    sections: Annotated[list, operator.add]
    proposal: str
    passed: bool
    note: str
    rewrites: int
    trace: Annotated[list, operator.add]


# ------------------------------------------------------------------- nodes
# Identical to the terminal capstone.

def planner(state):
    plan = planner_model.invoke(
        "A client sent this request for a proposal. Decide the three or four "
        "sections the proposal needs. Each section will be written by a "
        "different specialist who sees only your instruction.\n\n" + state["request"]
    )
    titles = ", ".join([item.title for item in plan.sections])
    return {"plan": [item.model_dump() for item in plan.sections],
            "trace": ["planner chose " + str(len(plan.sections)) + " sections: " + titles]}


def fan_out(state):
    sends = []
    for item in state["plan"]:
        sends.append(Send("writer", {"request": state["request"],
                                     "title": item["title"],
                                     "instruction": item["instruction"]}))
    return sends


def writer(state):
    result = writer_agent.invoke({"messages": [HumanMessage(content=
        "Section: " + state["title"] + "\n"
        "It must cover: " + state["instruction"] + "\n"
        "Client request: " + state["request"]
    )]})
    text = result["messages"][-1].content.strip()
    return {"sections": ["## " + state["title"] + "\n" + text],
            "trace": ["writer finished: " + state["title"]]}


def assemble(state):
    if state["rewrites"] == 0:
        instruction = "Merge these sections into one proposal. Keep every heading. Add a two line opening."
        material = "\n\n".join(state["sections"])
    else:
        instruction = ("Revise this proposal. The reviewer said: " + state["note"] +
                       ". Fix exactly that, keep everything else.")
        material = state["proposal"]
    reply = assembler_model.invoke(instruction + "\n\nClient request: " + state["request"] + "\n\n" + material)
    return {"proposal": reply.content.strip(), "trace": ["assembled (version " + str(state["rewrites"] + 1) + ")"]}


def reviewer(state):
    review = reviewer_model.invoke(
        "Check this proposal against the client request. Every requirement "
        "in the request must be addressed with specifics.\n\n"
        "Request: " + state["request"] + "\n\nProposal:\n" + state["proposal"]
    )
    mark = "PASS" if review.passed else "FAIL"
    update = {"passed": review.passed, "note": review.note,
              "trace": ["reviewer: " + mark + " (" + review.note + ")"]}
    if not review.passed:
        update["rewrites"] = state["rewrites"] + 1
    return update


def after_review(state):
    if state["passed"]:
        return "done"
    if state["rewrites"] > MAX_REWRITES:
        return "done"
    return "rewrite"


builder = StateGraph(ProposalState)
builder.add_node("planner", planner)
builder.add_node("writer", writer)
builder.add_node("assemble", assemble)
builder.add_node("reviewer", reviewer)
builder.add_edge(START, "planner")
builder.add_conditional_edges("planner", fan_out, ["writer"])
builder.add_edge("writer", "assemble")
builder.add_edge("assemble", "reviewer")
builder.add_conditional_edges("reviewer", after_review, {"rewrite": "assemble", "done": END})
graph = builder.compile()

# Draw the team once, at startup, so the screen can show it.
PICTURE = os.path.join(IMAGE_FOLDER, "09_capstone_app.png")
try:
    handle = open(PICTURE, "wb")
    handle.write(graph.get_graph().draw_mermaid_png())
    handle.close()
except Exception:
    PICTURE = None


def format_trace(steps):
    text = ""
    for step in steps:
        text = text + "- " + step + "\n"
    return text


def submit(request):
    """Run the whole team on one request. Returns: status, trace, proposal."""
    if request.strip() == "":
        return "Type a client request first.", "", ""

    result = graph.invoke({"request": request, "plan": [], "sections": [], "proposal": "",
                           "passed": False, "note": "", "rewrites": 0, "trace": []})

    if result["passed"]:
        status = "**Passed review** after " + str(result["rewrites"]) + " revision(s)."
    else:
        status = ("**Sent with a note attached.** The reviewer still had a concern after "
                  + str(MAX_REWRITES) + " revisions: " + result["note"])
    return status, format_trace(result["trace"]), result["proposal"]


with gr.Blocks(title="The Proposal Desk") as demo:
    gr.Markdown(
        "# The Proposal Desk\n"
        "One team behind a screen. A planner, parallel writers, an "
        "assembler and a reviewer, with a fix loop.\n\n"
        "Running on: **" + which_provider() + "**"
    )

    with gr.Accordion("How to use this", open=True):
        gr.Markdown(
            "1. Send the example request, or write your own. Say what the "
            "client wants and any conditions (budget, timeline, rules).\n"
            "2. Wait for the team. The planner decides the sections, the "
            "writers work at the same time, the reviewer checks the result.\n"
            "3. Read the trace. It lists what each node did, in order. A "
            "FAIL followed by a second assembled version means the loop ran.\n"
            "4. The picture on the left is the team. Every request travels "
            "through it."
        )

    with gr.Row():
        with gr.Column(scale=1):
            if PICTURE is not None:
                gr.Image(value=PICTURE, label="The team", show_label=True,
                         interactive=False, height=430)
            else:
                gr.Markdown("(The team picture needs internet to draw.)")
            trace = gr.Markdown(label="What the team did")

        with gr.Column(scale=2):
            request = gr.Textbox(
                label="Client request",
                placeholder="What does the client want, by when, under what conditions?",
                lines=4,
            )
            gr.Examples(
                examples=[
                    "Meridian Bank wants a proposal to move customer onboarding at 40 "
                    "branches to a cloud based KYC platform within 12 weeks. They need "
                    "a rollout plan, a fixed price, and how data privacy will be handled.",
                    "A hospital chain with 6 sites wants an AI assistant for appointment "
                    "booking over WhatsApp in Hindi and Telugu, live in 8 weeks, with a "
                    "monthly cost and a plan for patient data protection.",
                ],
                inputs=request,
            )
            send = gr.Button("Send to the desk", variant="primary")
            status = gr.Markdown("Nothing running yet.")
            proposal = gr.Markdown(label="The proposal")

    send.click(submit, [request], [status, trace, proposal])


def pick_port(preferred):
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    busy = probe.connect_ex(("127.0.0.1", preferred))
    probe.close()
    if busy != 0:
        return preferred
    return 0


port = pick_port(7873)
print("Opening http://127.0.0.1:" + str(port))
print("Press Ctrl+C in this terminal to stop.")
demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=True)

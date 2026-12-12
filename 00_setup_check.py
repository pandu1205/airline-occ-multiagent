"""
00 - Setup Check

Run this FIRST. It proves your machine is ready before you start the labs:
Python, the packages, your API keys, one real chat call, and two steps
sharing one state in a graph.

RUN:
    uv run 00_setup_check.py
"""

import os
import sys

print("====================================================================")
print("MISSION 7 - SETUP CHECK")
print("====================================================================")

problems = []

if sys.version_info < (3, 11):
    problems.append("Python 3.11 or newer is needed. You have " + sys.version.split()[0] + ".")
    print("[!!] Python", sys.version.split()[0], "is too old.")
else:
    print("[OK] Python version is fine.")

try:
    from dotenv import load_dotenv
    from typing_extensions import TypedDict
    from langgraph.graph import StateGraph, START, END
    from langgraph.types import Send
    from langchain.agents import create_agent
    import gradio
    import fastapi
    import requests
    print("[OK] Packages are installed (uv sync worked).")
except Exception as error:
    problems.append("Packages are missing. Run: uv sync   (details: " + str(error) + ")")
    print("[!!] Packages are missing.")
    print("====================================================================")
    print("Run  uv sync  in this folder, then run this file again.")
    raise SystemExit()

load_dotenv()

env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(env_path):
    print("[OK] Found the .env file in this folder.")
else:
    problems.append("No .env file in this folder. Create one next to these lab files.")
    print("[!!] No .env file in this folder.")

import models   # reads the .env file in this folder

if models.which_provider() == "Groq":
    print("[OK] GROQ_API_KEY found. Groq will answer.")
elif models.which_provider() == "DeepSeek":
    print("[OK] DEEPSEEK_API_KEY found. DeepSeek will answer (GROQ_API_KEY is empty).")
else:
    problems.append("No key. Put GROQ_API_KEY in the .env file.")
    print("[!!] No key found.")

# Build a tiny two-step graph. No model yet. This checks the plumbing.
if len(problems) == 0:
    print("[..] Building a two-step graph and running it...")
    try:
        class CheckState(TypedDict):
            notes: str

        def step_one(state):
            return {"notes": state["notes"] + " -> step one did its part"}

        def step_two(state):
            return {"notes": state["notes"] + " -> step two finished it"}

        builder = StateGraph(CheckState)
        builder.add_node("step_one", step_one)
        builder.add_node("step_two", step_two)
        builder.add_edge(START, "step_one")
        builder.add_edge("step_one", "step_two")
        builder.add_edge("step_two", END)
        graph = builder.compile()
        result = graph.invoke({"notes": "start"})
        print("[OK] Graph ran:", result["notes"])
    except Exception as error:
        problems.append("Building the graph failed: " + str(error))
        print("[!!] Building the graph failed.")

if len(problems) == 0:
    try:
        graph.get_graph().draw_ascii()
        print("[OK] Graph drawing works. Every lab saves a picture of its team.")
    except Exception:
        print("[--] Graph drawing is unavailable. The labs still work without it.")

if len(problems) == 0:
    print("[..] Sending one small message to", models.which_provider(), "...")
    try:
        reply = models.get_model(max_tokens=20).invoke("Reply with exactly: ready")
        print("[OK]", models.which_provider(), "replied:", reply.content.strip())
    except Exception as error:
        message = str(error)
        problems.append("The chat call failed: " + message)
        print("[!!] The chat call failed.")
        if "missing_scope" in message:
            print("     Your API key is restricted. Create a new one with All permissions.")
        if "insufficient_quota" in message or "credit" in message:
            print("     That account has no credit left. Top it up or use another key.")

print("====================================================================")
if len(problems) == 0:
    print("ALL GOOD - you are ready.")
    print("Open 01_two_llm_steps_in_a_line.py next.")
else:
    print("PLEASE FIX THESE:")
    number = 1
    for problem in problems:
        print("  " + str(number) + ". " + problem)
        number = number + 1
print("====================================================================")

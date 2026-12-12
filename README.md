# Mission 7 - Multi-Agent Systems (LangGraph)

One prompt that does the whole job grows until nobody can maintain it. In this mission you
split the work between several model steps and agents, and learn the shapes that join them.

## Setup (do once)

```bash
uv sync
```

Open `.env` and paste your Groq key (free at https://console.groq.com/keys):

```text
GROQ_API_KEY=your_groq_key
```

To use DeepSeek instead, leave `GROQ_API_KEY` empty and set `DEEPSEEK_API_KEY`.

```bash
uv run 00_setup_check.py
```

## The labs (run in order)

| File | The one idea it teaches |
|---|---|
| `01_two_llm_steps_in_a_line.py` | Split one job: one model call writes, another checks. |
| `02_what_the_node_reads.py` | Give each step only what it needs. (Optional) |
| `03_agent_with_tools_as_a_node.py` | A whole agent, with its own tools, as one step. |
| `04_the_decision_step.py` | A model decision that code can act on. (Optional) |
| `05_router_and_specialists.py` | Router: AI sends each request to one specialist. |
| `06_orchestrator_and_workers.py` | Orchestrator: plan, work in parallel, combine. |
| `07_supervisor_loop.py` | Supervisor: decide again after every worker. |
| `09_capstone_gradio_app.py` | Capstone: the Proposal Desk, on a web page. |
| `10_bonus_teams_of_teams.py` | Teams of teams: a whole graph as one step. |
| `12_bonus_reviewers_and_votes.py` | Three reviewers check in parallel and vote. |

There is no lab 08 or 11.

**Error 429 from Groq** means you have reached the free limit. Wait a minute and run it again.

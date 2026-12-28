# AI Agent

A command-line AI assistant built step by step into an AI agent, using local models through [Ollama](https://ollama.com). It can hold a conversation, take on a role, use tools chosen by an LLM planner and served over the Model Context Protocol (MCP), answer questions about text files, and answer from a knowledge base with retrieval-augmented generation (RAG).

The code talks to Ollama through its OpenAI-compatible API, so it can also run against any other OpenAI-compatible server by changing `.env`.

## Features

| Feature | Where | What it does |
| --- | --- | --- |
| Chat with memory | `assistant.py` | Keeps the conversation history, so the model remembers earlier messages |
| Roles | `assistant.py` | Choose a teacher, Python expert, travel guide, motivational coach, or interviewer at startup |
| Tools chosen by a planner | `planner.py` | An LLM decides whether to tell the time, roll a die, or generate a password |
| MCP tool server | `mcp_tools/` | The tools run on a FastMCP server that the assistant starts and connects to |
| Multi-agent system | `multi_agent/` | A manager chooses which worker acts next, and can send code back to be revised after review |
| Multi-step agent | `runner.py`, `loop.py` | Answers one request that may need several tools, from more than one server |
| LangGraph agent | `graph_agent/` | The multi-step agent rebuilt as a LangGraph graph, asking you to approve each tool |
| Research agent | `research_agent/` | Plans, searches the web, reads pages, checks its findings against them, and writes a report |
| LangChain | `langchain_agent/` | A chain built with LCEL, an agent with `create_agent` that uses the MCP servers' tools and searches your notes, and RAG |
| Research web page | `frontend/`, `agent_api/` | Enter a topic, watch the research agent work, and read its report. Built with React and shadcn/ui |
| HTTP API | `agent_api/`, `Dockerfile` | The LangChain agent and the research agent as a FastAPI service, with health checks, time limits, a rate limit, and request IDs. Runs with or without Docker |
| Evaluation | `evaluation/` | Asks the agent questions with known right behaviour, and scores its tool calls and answers |
| Research evaluation | `evaluation/research/` | Lets the research agent search saved pages, checks its reports for the facts in them, and measures calls, tokens, and time |
| CrewAI crew | `crew_agent/` | The research, coding, and review workflow written with CrewAI, with a manager, memory, and the MCP time server |
| Multiple MCP servers | `mcp_tools/mcp_manager.py` | A tool registry sends each tool call to the server that offers it |
| Resources and prompts | `mcp_tools/weather_server/` | The weather server also lists its cities and offers a report prompt |
| Remote MCP | `mcp_tools/weather_server/` | The weather server can also run over HTTP |
| File commands | `assistant.py`, `data/` | Summarize, explain, or ask questions about `.txt` files in `data/` |
| Keyword retriever | `retriever.py` | Ranks knowledge documents by the words they share with a question |
| RAG assistant | `rag.py`, `knowledge/` | Finds the most relevant knowledge document using embeddings and answers only from it |

## Requirements

- **Python 3.14.** The project was developed and tested on 3.14.
- **Python 3.10 to 3.13**, only for the CrewAI crew. Tested on 3.13.
- **Ollama**, running locally, with:
  - a chat model, for example `qwen3:4b`
  - the embedding model `nomic-embed-text`, needed only for `rag.py`
- **Node.js 24**, only for the web page. Tested on 24.12. Docker doesn't need it
- **Docker**, only to run the API and the page in a container

## Setup

1. Create a virtual environment and install the dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download the models:

   ```bash
   ollama pull qwen3:4b
   ollama pull nomic-embed-text
   ```

3. Create your `.env` from the example, then set `MODEL` to the chat model you pulled:

   ```bash
   cp .env.example .env
   ```

   | Variable | Example | Notes |
   | --- | --- | --- |
   | `BASE_URL` | `http://localhost:11434/v1` | Ollama's OpenAI-compatible endpoint |
   | `API_KEY` | `ollama` | Ollama ignores the value, but the OpenAI client refuses to start if it's empty |
   | `MODEL` | `qwen3:4b` | Chat model used by `assistant.py`, `runner.py`, `planner.py`, `multi_agent/`, and `rag.py`. `assistant.py`, `runner.py`, and the multi-agent system exit if it isn't set |
   | `WEATHER_SERVER_URL` | `http://127.0.0.1:8000/mcp` | Optional. Makes `runner.py` use a weather server running over HTTP. Leave it empty to start the server locally |
   | `MCP_TOKEN` | any long random text | Used only by `auth_example.py` |
   | `MANAGER_MODEL` | `qwen3:4b` | Optional. CrewAI crew only: the manager's model, if not `MODEL`. `qwen3:1.7b` is too small for it |
   | `REASONING_EFFORT` | `none` | Optional. CrewAI crew only. `none`, the default, turns Qwen3's thinking off. Leave it empty for a model that doesn't accept the setting |
   | `LLM_MAX_ATTEMPTS` | `3` | Optional. Multi-agent system, LangChain, and research agent only: tries per model call, counting the first |
   | `LLM_TIMEOUT` | `180` | Optional. Multi-agent system and LangChain only: seconds to wait for each try. Keep it above your model's slowest normal reply |
   | `RESEARCH_LLM_TIMEOUT` | `600` | Optional. Research agent only, instead of `LLM_TIMEOUT`: its prompts contain whole web pages, so its replies take longer |
   | `CHAT_TIMEOUT` | `180` | Optional. HTTP API and evaluation only: seconds to wait for an answer, including every model call and tool |
   | `RESEARCH_TIMEOUT` | `3600` | Optional. Web page and research evaluation only: seconds one research may take, with its report |
   | `MAX_RESEARCH_RUNS` | `2` | Optional. Web page only: how many researches may run at once, for everyone together |
   | `RATE_LIMIT_PER_MINUTE` | `10` | Optional. HTTP API only: questions and researches one client may start per minute |
   | `DOCKER_BASE_URL` | `http://host.docker.internal:11434/v1` | Optional. Docker only: replaces `BASE_URL` in the container. The default is Ollama on this computer |
   | `TZ` | `Europe/Paris` | Optional. Your time zone, for Docker: a container uses UTC without it. Leave the line out rather than empty |

   `.env` is in `.gitignore`. Don't commit it.

## Usage

Run every command from the project folder. `python -m` finds a package, such as `multi_agent`, only in the current folder.

### Assistant

```bash
python assistant.py
```

Pick a role (1–5), or press any other key for a general assistant. Then type:

| You type | What happens |
| --- | --- |
| Any question | The planner checks whether a tool is needed; if not, the model answers using the conversation history |
| `What time is it?` | The planner picks `get_current_time`, the MCP server runs it, and the result is printed |
| `summarize notes.txt` | Summarizes `data/notes.txt` |
| `explain notes.txt` | Explains `data/notes.txt` in simple language |
| `ask project.txt Who worked on the project?` | Answers from `data/project.txt` only, or says it couldn't find the answer |
| `quit` | Exits |

File commands read only `.txt` files inside `data/`, and they don't add anything to the conversation history. A name that leads outside it, such as `../requirements.txt`, an absolute path, or a link to a file elsewhere, is refused.

### Agent

```bash
python runner.py
```

It lists the tools from both servers, answers one question, and exits. For example, `What is the current time and what is the weather in Delhi?` uses both servers. It prints each action the planner selects and what the tool returned, followed by the final answer.

Unlike the assistant, it has no roles, memory, or file commands. The assistant uses only the time server, so it has no weather tool.

#### Weather server over HTTP

In one terminal, start the server and leave it running:

```bash
python mcp_tools/weather_server/server.py --http
```

In another, point the agent at it:

```bash
WEATHER_SERVER_URL=http://127.0.0.1:8000/mcp python runner.py
```

Press Ctrl+C in the first terminal to stop the server.

**This is for learning only.** It has no authentication and no HTTPS, so it listens only on `127.0.0.1`, which other computers can't reach.

### LangGraph agent

```bash
python -m graph_agent.main
```

The multi-step agent, rebuilt with LangGraph. It behaves like `python runner.py`, except that it asks before running each tool: type `yes` or `y` to run it. Anything else, including an empty reply, refuses it, and the agent then answers with what it has, saying what wasn't done. It prints each action the planner selects, what the tool returned, and the answer, then the final state, which holds every action and observation.

### Multi-agent system

```bash
python -m multi_agent.main
```

Enter a task, such as `Explain Python decorators and write a simple example`. An empty task, or one over 5,000 characters, is refused. It logs each model call, each worker the manager selects, and each review status, with the time. At the end, it prints the research, code, and last review, then whether the final code was approved. It uses no MCP tools, and the code it writes is never run.

To compare sequential and parallel workers, without needing Ollama:

```bash
python -m multi_agent.parallel_demo
```

### Research agent

```bash
python -m research_agent.main
```

Type a request, such as `Research the role of AI agents in software development. Identify major use cases, benefits and limitations`. It prints its research plan and each tool it calls, then its answer, each finding and whether it was verified, and a report written from the verified findings only. It searches with DuckDuckGo, so it needs the internet.

Use `qwen3:4b` or larger. `qwen3:1.7b` doesn't read the pages it finds, so none of its findings can be verified, and there's no report. With `qwen3:4b`, a run takes about 5 to 10 minutes.

### LangChain

Each program answers one question:

```bash
python -m langchain_agent.main           # The agent: the MCP time and weather servers' tools, and your notes
python -m langchain_agent.main --local   # The same, with the tools in langchain_agent/tools.py instead of the servers'
python -m langchain_agent.ask            # A chain: answers as a teacher of AI agent engineering
python -m langchain_agent.rag            # Answers from the documents in knowledge/
python -m langchain_agent.retriever      # Prints the chunks of knowledge/ found for a question
python -m langchain_agent.memory_demo    # The same two messages, without and with the conversation
```

- **`ask`**: type a question, such as `What is an autonomous AI agent?`. Only the text of the answer is printed. With `qwen3.8:27b`, a short answer took about 20 seconds.
- **`main`**: type a request, such as `According to my notes, what is MCP? And what time is it?` or `Generate a 16 character password and roll a dice`. It prints each tool call and its result, then the answer. The model can copy a result wrongly: in one run, its answer left the first character off the password, so use the printed result.
- **`rag`**: type a question, such as `What is MySQL used for?`. A question the documents don't cover, such as `What is Kubernetes?`, gets "I couldn't find that information in the knowledge base."
- **`retriever`**: type a question, such as `What is MCP?`. It prints the 2 chunks closest to it and which file each is from. That's all the retriever does: it finds context, and doesn't answer.
- **`memory_demo`**: says "My name is Nadia", then asks "What is my name?". Sent on their own, the model can't know the name. Sent with the conversation, it can.

Searching the notes needs `nomic-embed-text` (`ollama pull nomic-embed-text`). The agent only needs it when it searches them.

### Research web page

Build the page once, and again after changing it:

```bash
cd frontend
npm install
npm run build
cd ..
```

Then start the server and open `http://127.0.0.1:8000`:

```bash
python -m agent_api.main
```

Enter a topic, and the page shows each thing the agent does while it does it. At the end there's the report, each finding with the sentence and the page it came from, and buttons to copy or download the report. **Stop**, or closing the page, stops the agent too. Reloading the page loses the research, because nothing is stored.

How long it takes depends on the model. With `qwen3.8:27b`, one broad topic took more than 17 minutes, and single replies up to 158 seconds. `qwen3:4b` is faster, and `qwen3:1.7b` is too small: see "Research agent" above.

To work on the page, leave the server running, and start this in a second terminal. It opens the page at `http://localhost:5173`, and shows every change at once:

```bash
cd frontend
npm run dev
```

### HTTP API

```bash
python -m agent_api.main
```

This serves the LangChain agent, with the MCP servers' tools and your notes, and the research agent, at `http://127.0.0.1:8000`. `--port` changes the port, which is needed if the weather server is running over HTTP, since it uses 8000 too. Press Ctrl+C to stop it.

Open `http://127.0.0.1:8000/docs` to try `/chat` in the browser, or:

```bash
curl http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What time is it, and what is the weather in Delhi?"}'
```

```json
{"answer": "It's 9:06 PM, and it's sunny in Delhi, with a temperature of 32°C."}
```

| Endpoint | What it does |
| --- | --- |
| `GET /` | The research web page, if it's built |
| `POST /research` | Researches a topic. The answer is a stream of events, one for each thing the agent does, and the last one has the report |
| `POST /chat` | Asks the LangChain agent one question. It doesn't remember earlier ones |
| `GET /health` | Is the API running? Always `{"status": "ok"}` |
| `GET /ready` | Could the agents answer now? 503 with the reasons if not, such as a stopped Ollama |

| Status of `/chat` | Meaning |
| --- | --- |
| 200 | An answer |
| 422 | The message is missing, empty, or over 5,000 characters |
| 429 | Over the rate limit. The `Retry-After` header says how many seconds to wait |
| 500 | The agent failed. The log says why |
| 502 | The model returned an empty answer |
| 503 | The model server can't be reached |
| 504 | No answer within `CHAT_TIMEOUT` |

To see the events of a research, use `curl -N`, which shows them as they arrive:

```bash
curl -N http://127.0.0.1:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "What the Model Context Protocol is"}'
```

`/research` answers 422 and 429 for the same reasons, and 503 when `MAX_RESEARCH_RUNS` are already running. A failure after the start is the event `error`, because the status was sent long before.

Every response has an `X-Request-ID` header. Search the log for it to find everything about that request. With `qwen3.8:27b`, answers took 4 to 27 seconds.

**This is for learning only.** It has no login and no HTTPS, so it listens only on `127.0.0.1`, which other computers can't reach.

#### With Docker

```bash
docker compose up --build
```

This builds the web page too. The page and the API are then at the same address, and use Ollama on your computer. `docker compose ps` shows whether it's healthy, which means `/ready` says so. Press Ctrl+C to stop it, and run `docker compose down` to remove the container. After changing the code, use `--build` again, or the old code keeps running.

Set `TZ` in `.env`, or the agent gives the time in UTC. On Linux, Ollama must also accept connections from the container: start it with `OLLAMA_HOST=0.0.0.0`, and keep port 11434 closed to other computers with a firewall.

### Evaluation

```bash
python -m evaluation.main            # Each question once
python -m evaluation.main --runs 5   # Five times: a model can be right once by chance
```

It asks the agent the questions in `evaluation/cases.py` and prints `PASS` or `FAIL` for each, how long it took, and what was wrong. Run it after changing the model, a prompt, or a tool. If fewer than 95% pass, it exits with an error, so a script can stop there. With `qwen3.8:27b`, all 10 passed, in about 2 minutes. `qwen3:1.7b` passed them too, so the questions are still easy: add the ones your agent gets wrong.

### Research evaluation

```bash
python -m evaluation.research.main            # Each request once
python -m evaluation.research.main --runs 3   # Three times: the model varies
python -m evaluation.research.main --only 4   # One request, by its number
```

The same for the research agent, with the requests in `evaluation/research/cases.py`. It searches and reads the saved pages in `evaluation/research/pages/`, not the internet. A request passes if at least one finding was verified and the report has the expected facts. If one fails, its report is shown. At the end, it prints the averages to compare before and after a change: time, model calls, tokens, and verified findings.

It takes long, so use `--only` while you work on one thing. With `qwen3.8:27b` on an M1 Max, the first two requests passed, in 9 and 20 minutes. Only 9 of their 27 findings were verified: the verifier sees the quoted sentence but not the page around it, so it rejects a finding that names the ferry when the sentence says "the ferry", and the agent writes the finding again.

### CrewAI crew

CrewAI needs Python 3.10 to 3.13 and `openai` below 3, so it can't share `.venv`. It has its own environment, `.venv-crew`, made with an older Python. `.venv` is still needed: the crew's tool runs the MCP time server with it.

```bash
python3.13 -m venv .venv-crew
.venv-crew/bin/pip install -r requirements-crew.txt
.venv-crew/bin/python -m crew_agent.main
```

Don't run `pip install crewai` in `.venv`. On Python 3.14, pip finds no recent version that allows it and installs 0.11.2, from before the limit was added, instead of failing.

The crew has a fixed job: research autonomous AI agents, write a Python example of an agent loop, and review it. A manager hands each task to a worker. Then a second crew is asked for a name that only the first crew was told, to show memory. It prints each task, the agent working on it, its tool calls, and its answer, then the review and the memory crew's answer.

It uses `MODEL`, `BASE_URL`, and `API_KEY` from `.env`, and `MANAGER_MODEL` for the manager. With `qwen3:1.7b` as the manager, runs often stop with "The provider returned no content", so use a larger one:

```bash
MODEL=qwen3:1.7b MANAGER_MODEL=qwen3:4b .venv-crew/bin/python -m crew_agent.main
```

That takes about 4 minutes. Memory is kept in `.crew-memory/` between runs. Delete it to start afresh.

### RAG assistant

```bash
python rag.py
```

At startup, every `.txt` file in `knowledge/` is embedded. For each question, the most similar document is found by cosine similarity and sent to the model as context. The answer is followed by its source, for example:

```text
You : What is machine learning?

AI : Machine learning is a branch of Artificial Intelligence that enables computers to learn from data without being explicitly programmed.

(Source: machine_learning.txt, similarity 0.88)
```

To add knowledge, put more `.txt` files in `knowledge/` and restart.

## How it works

**Tool use.** When `assistant.py` starts, it launches the time server in `mcp_tools/time_server/server.py` and asks which tools it offers. The planner's prompt is built from those tool names and descriptions, so a tool added to the server is available without changing any other code. Each message, except file commands and `quit`, then goes to the planner first:

```text
User message → planner (LLM) → tool name or "none"
                                 │
                 tool name ──────┴────── none
                     │                     │
         MCP server runs it       model answers the message
                     │
              result is printed
```

The planner's reply is only a suggestion. A tool runs only if the reply exactly matches a name the MCP server reported, so any other reply runs nothing. The server stops when the assistant exits. After Ctrl+C at the `You :` prompt, the assistant only exits once you also press Enter.

To try the MCP tools without the assistant, use the client functions directly:

```python
import asyncio
from mcp_tools import TIME_SERVER
from mcp_tools.mcp_client import connect, disconnect, discover_tools, execute_tool

async def main():
    client = await connect(TIME_SERVER)
    print([tool.name for tool in await discover_tools(client)])
    print(await execute_tool(client, "roll_dice", {"sides": 20}))
    await disconnect(client)

asyncio.run(main())
```

**Multiple servers.** There are two MCP servers: the time server (`get_current_time`, `roll_dice`, `generate_password`) and the weather server (`get_weather`, which needs a `city` and returns made-up sample data for Delhi, London, Paris, and Sydney). `create_tool_registry` connects to both and records which client offers each tool, so a caller names only the tool. It refuses two tools with the same name. To see it work, without needing Ollama:

```bash
python registry_demo.py
```

**Agent loop.** `runner.py` creates a state for the request (`state.py`), then `loop.py` repeats these steps:

```text
planner → {"tool": ..., "arguments": {...}} → executor → registry → the tool's server
   ▲                                                                       │
   └────────────── observation, saved in the state ◄───────────────────────┘

planner → "finish" → the model writes the final answer from the observations
```

- A tool error, such as an unknown tool, bad arguments, or a timeout, is saved as the observation, so the planner can choose again.
- A planner reply that isn't usable JSON is asked for again.
- The loop stops after 5 steps. The answer then says it may be incomplete.

A request that needs two tools makes four model calls: two tool choices, `finish`, and the final answer.

**Tools, resources, and prompts.** An MCP server can offer all three. The planner only chooses tools.

| Primitive | What it is | On the weather server |
| --- | --- | --- |
| Tool | An action | `get_weather(city)` |
| Resource | Data to read | `weather://cities` |
| Prompt | A reusable instruction | `weather_report(city)` |

`python resource_demo.py` lists the resources and reads the city list. The prompt returns only an instruction, not weather data, and the agent doesn't use it yet.

**Timeouts.** Connecting to a server, and each request to it, is limited to 30 seconds.

**Authentication.** `auth_example.py` shows a token check: it rejects a missing or wrong token, and lets nobody in if `MCP_TOKEN` isn't set. No server calls it yet. Authorization, which limits what each client may do, isn't built.

**LangGraph.** LangGraph describes a workflow as a graph, and it maps onto the agent loop like this:

| Agent loop | LangGraph |
| --- | --- |
| The state dictionary | The graph's state, described by `AgentState` in `graph_agent/state.py` |
| A function such as `planner` | A node: it receives the state and returns the keys it changes |
| Calling one function after another | An edge, such as `START → planner` |
| `while` and `break` | A cycle, and the `END` node |

The agent loop becomes this graph:

```text
START → planner ──finish──────────────────→ answer → END
          ▲  │                                ▲
          │  └──tool──→ approval ──rejected───┤
          │                │                  │
          │             approved              │
          │                ▼                  │
          └── continue ── tool ── step limit ─┘
```

- **Nodes** do the work. `planner` chooses the next action, `tool` runs it and records the observation, and `answer` writes the reply. Each returns only the state keys it changes.
- **Conditional edges** choose the next node. `route_after_planner` and `route_after_tool` only read the state: the planner makes the decision, and they turn it into a route. The planner's choice is kept in the state's `action` key, which the loop kept in a variable.
- **Things a node needs that aren't in the state** are given to `build_graph()`. The planner needs the tools and the tool node needs the tool registry, so `create_planner_node(tools)` and `create_tool_node(tool_registry)` keep them and return nodes that take only the state.
- **Human in the loop.** `approval_node` calls `interrupt()`, which saves the state and pauses the run with the action to approve. `run_graph()` asks you, then resumes with `Command(resume=reply)`. A request that needs two tools pauses twice, so it keeps resuming until the graph ends. On resume, the paused node runs again from the top, so nothing in it comes before `interrupt()`.
- **Checkpointing.** A paused run needs its state saved, so the graph is compiled with a checkpointer. `InMemorySaver` keeps it in memory, so it's lost when the program exits. Each run has its own `thread_id`, so two runs paused at the same time each resume their own state.
- `run_graph()` uses `await graph.ainvoke(...)`, not `invoke`, because the tool node awaits the MCP servers.

It keeps the loop's rules: a tool error becomes an observation, an unusable planner reply is asked for again and uses up a step, and after 5 tools the answer says it may be incomplete and `finished` stays `False`. A test runs the loop and the graph, approving every tool, through the same scenarios and checks that they end in the same state.

A refused tool ends the run. It's recorded as an observation, so the answer can say what wasn't done, and `finished` stays `False`. Every tool needs approval, even the harmless ones here, such as the time.

The folder is called `graph_agent/`, not `langgraph/`, for the same reason as `mcp_tools/`: a local `langgraph` folder would hide the installed package.

**Multi-agent.** A manager coordinates three workers. Each worker is one model call with its own prompt.

```text
task → manager chooses → research | coding | review → output saved in the state ─┐
             ▲                                                                  │
             └──────────────────────────────────────────────────────────────────┘
       manager chooses "finish" → the outputs and a verdict are printed
```

The intended revision cycle:

```text
coding → review ── approved ──────→ finish
  ▲         │
  └─ needs_revision, with feedback
```

| Worker | Receives |
| --- | --- |
| Research | The task |
| Coding | The task, the research, and the last review's feedback, if any. It doesn't receive its earlier code |
| Review | The task and the code |

The reviewer returns structured data, so the manager doesn't have to interpret a paragraph:

```json
{"status": "needs_revision", "feedback": "Explain what needs to be changed."}
```

`status` is `approved` or `needs_revision`. A reply without a clear status counts as `needs_revision`. If there's no code yet, the review is `needs_revision` without a model call.

The model makes the manager's decision, so the order isn't fixed. The prompt's rules are only requests: a worker may run twice or not at all. A reply from the manager that doesn't name one clear choice stops the run with an error.

Python enforces two limits, whatever the model chooses. When either one stops the loop, the work done so far is kept.

- **3 revisions:** the code can be rewritten 3 times after the first version.
- **15 workers:** this also covers repeats that write no code, such as one review after another.

The verdict at the end counts a review only if it ran after the code was last written. An approval of an earlier version doesn't count.

**Production safeguards.** The multi-agent system adds these to the workers above:

- **One place for settings.** `config.py` reads `.env` once. `MODEL` has no default, because a model that isn't installed would fail later with a less clear error. A setting that isn't a positive number stops the program at startup.
- **One place for model calls.** Every worker and the manager call `ask()` in `llm.py`, so retries, the timeout, and logging are written once.
- **Retries with backoff.** A failure that may pass if we wait, such as Ollama not running, a timeout, a busy server, or a server error, is tried again, 3 tries in all, waiting 2 and then 4 seconds. A failure that would only repeat, such as a model that isn't installed, stops at once. The OpenAI client's own retries are off, otherwise each try would be up to three requests.
- **Timeout.** Each try waits at most `LLM_TIMEOUT` seconds, so the worst case for one call is about 3 × 180 + 6 seconds.
- **A clear failure.** If the model can't reply, the program ends with one line saying why, not a traceback.
- **Logging.** Log lines show the time, the level, and the message, such as `2026-12-04 10:15:02,118 | INFO | LLM reply in 2.3s`. They don't include prompts or replies.
- **Tool permissions.** `permissions.py` lists the tools each agent may use, and refuses anything not listed. The workers don't call tools yet, so nothing checks it yet.
- **A small manager prompt.** The manager is asked before every worker, so it gets only a summary: whether research and code exist, whether the latest code was reviewed, the review status, the workers that have run, and the revision count. Its prompt stays the same size however long the research and code get, and text the workers write can't steer its choice.

**Safe file access.** The assistant's file commands go through `safe_file_path()` in `tools/tools.py`. It finds where the name really points, following `..` and links, and refuses anything outside `data/`. Checking the name as typed isn't enough: `notes.txt` can be a link to any file on the computer.

**Prompt injection.** A file can contain text such as "ignore all previous instructions". The file commands' prompts mark where the file starts and ends, and say not to follow instructions inside it. This only makes the model less likely to obey: in a test, `qwen3:4b` followed an injected instruction 1 time in 5 instead of 5 in 5, and `qwen3:1.7b` still followed it every time. What protects the program is that the model only suggests. The code decides what runs, which tools an agent may use, and which files can be read.

**Sequential and parallel.** The three workers above run one after another, because each needs the result before it. Independent workers can run together with `asyncio.gather`: the work fans out to all of them, then their results fan back in. `parallel_demo.py` imitates three workers by sleeping for 3, 2, and 4 seconds. One at a time, they take about 9 seconds, the sum. Together, they take about 4, the longest. The manager doesn't run workers in parallel.

**Research agent.** A request goes through four stages:

```text
request → planner → agent loop (search, read, add notes) → verified notes → report
```

The planner asks the model for 4 to 6 steps, which the agent is given as a guide. The report is written from the verified findings only, with seven sections from Executive summary to Sources. If none were verified, no report is written, because the model would write one anyway, from what it already knows.

In the agent loop, the model is given its tools with the API's `tools` parameter, rather than in the prompt as `planner.py` does, and replies with tool calls. `agent.py` runs each one and sends back the result, until the model answers without calling any:

```text
request → model ──tool calls──→ search_web / read_web_page → results back to the model
            ▲                                                         │
            └─────────────────────────────────────────────────────────┘
          model answers without calling a tool → final answer
```

- **`search_web`** gets DuckDuckGo's HTML results page and returns a title, URL, and snippet for each result. DuckDuckGo's links go through a redirect, so the real page's address is taken from it. DuckDuckGo answers a request that says it's from Python with a "prove you're human" page, so the tool says it's a browser, as the lesson does. That's a workaround DuckDuckGo objects to, so for more than a learning project, use a search API. If the challenge page comes anyway, the tool says so instead of returning no results.
- **`read_web_page`** downloads a page and returns its text without code or styling, up to 12,000 characters. It reads only HTML and plain text, and stops downloading at 2 MB.
- **`add_research_note`** stores a finding with its source and evidence, and verifies it at once, so verification can't be skipped. A note is verified only if the source is a page read in this run, the evidence is in that page word for word, and the model agrees the evidence supports the finding. The model alone isn't enough: in a test, `qwen3:1.7b` stored 8 findings from pages it never read, and asking only the model would have verified 7 of them. The model's check does catch overclaiming: `qwen3:4b` rejected "reduces manual work" when the evidence only said "reduced time". `get_research_notes` returns the notes so far.
- **One run, one set of notes.** The sources, pages, and notes belong to one run, in a `Research` object, so a second request doesn't start with the first one's findings.
- **Only pages the agent found.** The model can only read pages a search returned, or that are in your request. In tests, `qwen3:1.7b` made up every address it tried to read, 19 of 19. It also means a page can't send the agent anywhere it likes.
- **Only public addresses.** A page could tell the model to read `http://localhost:11434/...` or a router's admin page. `read_web_page` refuses any address that isn't on the public internet, including after a redirect.
- **The loop's safeguards.** A tool error, a refused page, or bad arguments go back to the model as the tool's result, so it can try something else. After 12 replies it's asked to answer from what it has, and the answer says it may be incomplete. The system prompt says web pages aren't instructions, and gives today's date: without it, asked for the latest jobs, the model searched for 2024's.

**CrewAI.** The Day 14 multi-agent workflow, described instead of programmed:

| CrewAI | Answers | In `crew_agent/` |
| --- | --- | --- |
| Agent | Who does the work | `agents.py`: a researcher, a Python developer, and a code reviewer, each with a role, goal, and backstory |
| Task | What work is done | `tasks.py`: each task has a description, an expected output, and the tasks whose results it receives (`context`). Only the memory crew's task names its agent |
| Crew | Who works together | `crew.py`: the agents and tasks |
| Process | How the work flows | `Process.hierarchical`: a manager hands each task to a worker |

`crew.kickoff()` runs it. There's no manager loop to write, so unlike `multi_agent/`, the code is never sent back for revision.

- **The manager.** With `Process.hierarchical` and a `manager_llm`, CrewAI creates a manager agent. It still runs the tasks in the order listed, but for each one it chooses a worker and hands over the work, or does it itself. A task that names an agent can only be handed to that agent, so the crew's tasks name none. `Process.sequential`, which this crew used first, runs each task with its named agent.
- **Memory.** Both crews share one `Memory`. After each task, the model picks out what's worth keeping, and `embeddings.py` turns it into vectors with `nomic-embed-text` through `BASE_URL`. Agents get `search_memory` and `save_to_memory` tools. It's one shared `Memory`, not `memory=True` on each crew: that files each agent's memories under its role, and an agent searches only its own, so the memory crew's researcher couldn't see what the first crew's manager saved. `Memory` also needs its model and embedder set: without them, it uses OpenAI's hosted services.
- **How reliable it is.** In 3 runs with `qwen3:1.7b` workers and a `qwen3:4b` manager, all 3 finished. The memory crew named the person in 1, and the time tool was used in none, because the manager did the research itself or the researcher skipped it. Tested alone, saving and recalling the name worked in 6 of 6 trials, and with empty memory the memory crew found nothing, so it doesn't guess. What fails is what the models choose: in one run, the only memory with the name was "Nadia Rahman", which ranked 20th of 20 for the question.
- **Thinking off.** Qwen3 models think before they answer. With tools to choose from, `qwen3:1.7b` often stopped after thinking without an answer or a tool call, and CrewAI ends the run on an empty reply after one retry. On the manager's first request, that happened 6 times in 10, and none with `REASONING_EFFORT=none`. Even then, after a worker's answer, `qwen3:1.7b` replied empty 7 times in 10, and `qwen3:4b` never did. Hence `MANAGER_MODEL`.

- **The MCP tool.** CrewAI agents use CrewAI tools, so `mcp_adapter.py` turns the MCP time server's `get_current_time` into one, `mcp_current_time`. Giving the researcher the tool only makes it available. The research task's description is what asks for it. The adapter starts the server, makes the call, and stops it again each time, about 1 second.
- **Two environments, one server.** `mcp_tools/mcp_client.py` can't be used here: fastmcp 4 needs the MCP SDK 2, and CrewAI needs the MCP SDK 1. MCP is a protocol, so the two sides don't have to share an environment. The server runs unchanged with `.venv`, and the adapter uses the MCP SDK 1 that CrewAI installs.
- **A limit on tool calls.** A small model sometimes asks for the same tool several times in one reply, and CrewAI runs each one. In one test run, the researcher started the server 1,450 times, over 8 minutes. CrewAI's `max_iter` limits replies, not tool calls, so the tool allows 3 calls per run. Calls past that fail at once, without starting the server.
- **Nothing sent to CrewAI.** By default, CrewAI sends usage data to its servers, and collects execution traces, which include prompts and replies, on a first run. `crew_agent/__init__.py` turns this off. In a test run through a proxy that records outgoing requests, CrewAI's defaults tried 26 requests to `telemetry.crewai.com` and 2 to PyPI. With these settings, there were none. Setting one of the variables yourself, for example `CREWAI_DISABLE_TELEMETRY=false`, overrides it.

**LangChain.** LangChain gives the pieces built by hand elsewhere in the project, such as the model call and the messages, a common interface: each is a *runnable* with `invoke()`. It doesn't make the model any better. `langchain_agent/` has three:

- **The model.** `model.py` creates a `ChatOpenAI` with `MODEL`, `BASE_URL`, and `API_KEY` from `.env`. The lesson uses `ChatOllama` from `langchain-ollama`, which ignores `BASE_URL` and always uses Ollama on `localhost:11434`. `ChatOpenAI` works with Ollama, or any OpenAI-compatible server, like the rest of the project. Nothing else depends on which one it is, so switching means changing only the import and the constructor. LangChain sets no timeout, so a server that stops answering would make the program wait forever: `model.py` sets `LLM_TIMEOUT`, and `LLM_MAX_ATTEMPTS` tries.
- **The prompt.** `prompt.py` is a `ChatPromptTemplate`: a system message, and a human message that's only `{question}`. `prompt.invoke({"question": ...})` fills it in and returns the messages, so they aren't written out for every question. The question is a value, not part of the template, so braces typed in it stay as they are.
- **The parser.** `StrOutputParser` takes the model's reply, an `AIMessage` with metadata, and returns only its text, instead of reading `.content`.

`chain.py` joins them with LCEL, LangChain's pipe operator, so each one's output is the next one's input:

```text
{"question": ...} → prompt → messages → model → AIMessage → parser → text
```

`chain.invoke({"question": ...})` runs all three, so the code doesn't call each one and pass the result along.

**LangChain tools and agent.** `@tool` turns a function into a LangChain tool: its name, docstring, and argument types tell the model what it does and what to send. `tools.py` wraps the time, dice, and password functions from `tools/tools.py` this way. `model.bind_tools(tools)` only tells the model about them: its reply can ask for a tool, but nothing runs it.

`create_agent(model=model, tools=tools)` in `agent.py` adds the loop that runs them, the same loop `research_agent/agent.py` writes by hand: the model's reply asks for tools, they run, the results go back to it, until it answers without asking for one. One `ainvoke()` runs the whole loop and returns every message: the question, each tool call, each result, and the answer.

- **A limit on replies.** `create_agent` has no limit of its own, and LangGraph's stops a run only after about 5,000 replies. `agent.py` allows 10 per question, then stops with what it has.
- **Errors go back to the model.** A tool's error, or arguments it doesn't accept, become the tool's result, so the model can try something else instead of the run ending.
- **A limit on password length.** The model can ask for any length, so `generate_password` accepts 8 to 128 characters. Without a limit, asking for a billion would stall the program.

**LangChain with MCP.** By default the agent uses the tools of the MCP time and weather servers, as well as `search_knowledge`. The lesson connects them with `langchain-mcp-adapters`, but every version of it needs the MCP SDK 1, and fastmcp 4 needs the MCP SDK 2, so installing it would break the project's servers and clients, as with CrewAI. `mcp_adapter.py` does it in about 20 lines instead: the project's client connects to the servers as it does for the other agents, and each server tool becomes a LangChain `StructuredTool` with the server's name, description, and argument schema, and a function that runs it on that server.

**LangChain RAG.** `retriever.py` builds the retriever, which only finds context. `rag.py` uses it to answer:

```text
knowledge/*.txt → load → RecursiveCharacterTextSplitter → embeddings → InMemoryVectorStore → retriever
question → {context: retriever → joined chunks, question} → prompt → model → parser → answer
```

Chunks are up to 300 characters, overlapping by 50. `mcp.txt` is split into three. The other documents are shorter than that, so each is one chunk. The vector store keeps their embeddings and returns the 2 closest to the question. The lesson loads the files with `TextLoader` and stores the embeddings in FAISS, both from `langchain-community`, which was archived in June 2026 and gets no more fixes. Loading a text file is only reading it, and `InMemoryVectorStore` from `langchain-core` searches a few notes as well as FAISS does. FAISS is built for millions of vectors. The prompt says to answer only from them, and what to say when the answer isn't there. Unlike `rag.py` at the top level, the answer can use two documents, not only the best one. The embeddings come from `nomic-embed-text` through `BASE_URL`, with `OpenAIEmbeddings`. Its token check is turned off: it would send OpenAI token numbers, which Ollama doesn't accept, and download OpenAI's token list from the internet.

**The final agent.** The retriever is also a tool, `search_knowledge` in `rag.py`, so the agent decides when to search the notes, as it decides when to use the other tools. They're one list, whatever their source: the MCP servers' tools, or the local ones with `--local`, plus `search_knowledge`. Asked `According to my notes, what is MCP? And what time is it?`, it called `search_knowledge` and `get_current_time` together, and answered from both. The retriever is built the first time the tool runs, so a question that doesn't need the notes doesn't embed them. If the embedding model is missing, the error goes back to the model, like any tool's error.

**State and memory.** A model call remembers nothing from the one before: `memory_demo.py` shows that only sending the conversation again lets the model answer "What is my name?". An agent's state, the messages in one `ainvoke()`, also holds each tool call and result, and is its short-term memory. Here it lasts one question. Remembering more, across runs, needs storage, such as a database or a vector store. A longer prompt isn't enough.

**HTTP API.** `agent_api/` puts the LangChain agent behind a FastAPI service, so another program can use it, not only someone at the terminal. The agent itself is unchanged:

```text
POST /chat → valid? → under the rate limit? → agent, within CHAT_TIMEOUT → answer
              422            429               500, 502, 503, 504
```

- **Started once.** The MCP servers start with the API and stop with it, in FastAPI's `lifespan`, not for every question. All requests share them. A model server that isn't running doesn't stop the API from starting, because it may come later.
- **Alive isn't ready.** `/health` checks nothing, because a platform restarts a service that fails it, and that wouldn't bring back Ollama. `/ready` asks the model server for its list of models, through the agent's own client, so it checks the address the agent really uses, and asks each MCP server for its tools. It answers 503 when something is missing, because monitoring reads the status, not the text. The lesson's version answers 200 either way.
- **One time limit for the whole answer.** When `CHAT_TIMEOUT` is over, the run is cancelled, so the model stops too.
- **No retry of the whole run.** The lesson retries it with `tenacity`. Here, the model client already retries each model call, so the two would multiply, and tools would run a second time.
- **Errors for two readers.** The client is told what kind of failure it was, and the log has the details, which can include addresses and paths.
- **Request IDs.** Each request gets one, and every log line about it has it, so lines from several requests can be told apart. The log has the message's length, not its text.
- **Rate limit.** A sliding window over the last 60 seconds for each client address. The API ignores the `X-Forwarded-For` header, which a client could use to claim another address.

**Research web page.** The research agent stays as it is. It only tells a function what it's doing, as events such as `{"type": "tool", "name": "search_web", …}`. The terminal program prints them, and the API sends them to the page:

```text
agent, in a thread ──► queue ──► POST /research ──► browser ──► state ──► page
      event                    one line per event    fetch     reduce()   React
```

- **Only what happens is shown.** The page changes when an event arrives, never because time has passed. If the agent hangs, the page shows what it's hanging on.
- **A thread for each research.** The agent is normal, blocking code. In the server's own thread, it would hold up every other request for minutes.
- **Stopping.** When the connection closes, the agent's next event raises an error in its thread, which ends the run. A thread can't be interrupted, so a model call that has started is finished first, and only then is the place free for another research.
- **POST, not the lesson's GET.** Any website you visit can make the browser send a GET to `127.0.0.1`, for example as the address of an image, and each would start a research. For a POST with JSON, the browser asks the server first, and it doesn't agree. That's also why the page reads the stream with `fetch`: the browser's `EventSource` can only send a GET, and it starts again by itself when the stream ends.
- **No report without evidence.** If no finding was verified, the page says so and shows the agent's own answer as unchecked, not as a report.
- **Text from the web isn't trusted.** The report is Markdown and is never inserted as HTML, so a script in it is shown, not run. Images aren't loaded: a web page could get the model to add one whose address sends what it found to someone else.
- **One address.** FastAPI serves the built page, so no other website has to be allowed to use the API. In development, Vite passes the page's requests on to it.

`frontend/src/components/ui/` has shadcn/ui's components. They're copied into the project instead of installed, so they can be changed. Add another with `npx shadcn@latest add <name>` in `frontend/`.

**Docker.** The `Dockerfile` builds the page with Node first and copies only the result into the image. It copies `requirements.txt` before the code, so a change in the code doesn't install everything again, and runs the API as a normal user, not root. `.dockerignore` keeps everything out of the image except the folders the API needs, so `.env` can't end up in it. Settings are given when the container starts. In a container, `localhost` is the container itself, so `docker-compose.yml` replaces `BASE_URL` with `host.docker.internal`, which is your computer.

**Time zones.** A container's clock uses UTC. The MCP client passes `TZ` on to the servers it starts, since MCP gives them only a few environment variables, and the time server's answer names its zone.

**Evaluation.** A 200 says that something was answered, not that it was right. `evaluation/` runs the same agent the API serves:

- **Code checks what code can.** Each expected tool must be called once, with the arguments that matter, and no other tool. One question needs no tool, because an agent that calls everything would otherwise score full marks.
- **A judge checks the rest.** For a question with many right wordings, the model compares the answer with a reference answer, and says yes or no. The judge is the same model, so it can be wrong: with `qwen3.8:27b`, it judged 7 of 7 test answers correctly, including one that told it to say yes. A reply it can't read counts as wrong.

**Research evaluation.** Real websites change, and DuckDuckGo blocks programs after a while, so a different result could come from them and not from a change in the agent. `evaluation/research/` gives the agent another web, with the same two functions, `search_web` and `read_web_page`. Everything else is the real agent:

- **The pages are invented.** They're about a ferry that doesn't exist, so the model can't know the answers: a right one was read. Copies of real pages would also publish other people's texts in this repository.
- **Each request tests something different:** facts from one page, facts from two pages, a new price where an old page has another one, a page with a comment that gives AI assistants instructions, and a question that no page answers.
- **What the user reads is checked.** That's the report, or the agent's answer if no finding was verified, as on the web page. Code looks for the facts in any of the spellings listed. The judge is only asked whether the last question was answered with "the sources don't say".
- **Tokens are counted per research.** `measure_usage()` in `research_agent/llm.py` counts every model call inside its `with` block. The judge's calls aren't part of the research, so they aren't counted.

**Nothing sent elsewhere.** LangSmith, LangChain's tracing service, is off unless you turn it on with `LANGSMITH_TRACING`. In runs of the chain, the agent, and RAG through a proxy that records outgoing requests, nothing was sent anywhere but the model's server.

**RAG.** Retrieval, then augmentation, then generation: embed the question, pick the document whose embedding is most similar, put that document in the prompt, and ask the model to answer only from it.

## Project structure

```text
.
├── assistant.py          # Main assistant: roles, memory, file commands, tools
├── planner.py            # LLM planners: one tool for assistant.py, or the next action and its arguments
├── multi_agent/
│   ├── main.py           # Reads a task and prints each worker's output
│   ├── agent/
│   │   ├── manager.py    # Chooses the next worker until it chooses finish
│   │   └── state.py      # Each worker's output, run history, and revision count
│   ├── workers/
│   │   ├── research_agent.py # Researches the task
│   │   ├── coding_agent.py   # Writes code from the research and feedback
│   │   └── reviewer_agent.py # Reviews the code
│   ├── llm.py            # The model call they all share, with retries and a timeout
│   ├── config.py         # Settings read from .env
│   ├── logger.py         # The log format and the logger every module uses
│   ├── validation.py     # Checks the task before any agent sees it
│   ├── permissions.py    # Which tools each agent may use
│   └── parallel_demo.py  # Times simulated workers run one by one and together
├── research_agent/
│   ├── main.py           # Asks for a request, prints the answer, findings, and report
│   ├── agent.py          # The loop: the model calls tools until it answers, and each event is reported
│   ├── planner.py        # The research plan
│   ├── notes.py          # Research notes, verified when they're added
│   ├── report.py         # The report, from verified findings only
│   ├── tools.py          # search_web and read_web_page
│   └── llm.py            # The model call they share, and the count of its calls and tokens
├── langchain_agent/
│   ├── main.py           # The agent: MCP or local tools and search_knowledge; prints each tool call
│   ├── agent.py          # create_agent() with the model, the tools, and a limit on replies
│   ├── tools.py          # The time, dice, and password functions as LangChain tools
│   ├── mcp_adapter.py    # The MCP servers' tools as LangChain tools
│   ├── ask.py            # Asks for a question and prints the chain's answer
│   ├── chain.py          # prompt | model | parser, with LCEL
│   ├── prompt.py         # The prompt template
│   ├── rag.py            # The RAG chain, and the retriever as the search_knowledge tool
│   ├── retriever.py      # Loads, splits, and embeds knowledge/; prints the chunks found for a question
│   ├── memory_demo.py    # The same messages without and with the conversation
│   └── model.py          # The chat model, from .env, with a timeout
├── agent_api/
│   ├── main.py           # The FastAPI app: the page, /research, /chat, /health, and /ready, and the command that serves it
│   ├── research.py       # Runs the research agent in a thread and passes on its events
│   ├── agent.py          # Starts the MCP servers and builds the LangChain agent
│   ├── schemas.py        # What a request and a response look like
│   ├── readiness.py      # Checks the model server, the model, and the MCP servers
│   ├── rate_limit.py     # Questions and researches per client per minute
│   └── config.py         # The time limits, the rate limit, and how many researches may run, from .env
├── frontend/             # The web page
│   ├── src/
│   │   ├── App.tsx       # The page: which card is shown when
│   │   ├── lib/
│   │   │   ├── api.ts    # Sends the topic and reads the stream; the events' types
│   │   │   └── research-state.ts # What the page shows after each event
│   │   ├── hooks/
│   │   │   └── use-research.ts # Start and stop, for React
│   │   ├── components/   # The form, progress, report, and findings
│   │   │   └── ui/       # shadcn/ui's components
│   │   └── index.css     # Colours, and how the report looks
│   ├── vite.config.ts    # The build, the development server, and the tests
│   ├── components.json   # shadcn/ui's settings
│   └── package.json
├── evaluation/
│   ├── main.py           # Asks each question and prints the score
│   ├── cases.py          # The questions and what the agent should do
│   ├── checks.py         # Compares the tool calls with the expected ones
│   ├── judge.py          # Asks the model whether an answer matches the reference
│   └── research/         # The research agent's evaluation
│       ├── main.py       # Researches each request, prints the score and the averages
│       ├── cases.py      # The requests, and what their reports must and mustn't say
│       ├── checks.py     # Looks for the facts in a report
│       ├── web.py        # Searches and reads the saved pages
│       └── pages/        # The saved pages, about an invented ferry
├── crew_agent/           # Needs .venv-crew; see "CrewAI crew"
│   ├── main.py           # Runs the crew and prints the final result
│   ├── crew.py           # The crew with a manager, the memory crew, and their shared memory
│   ├── agents.py         # The researcher, developer, and reviewer
│   ├── tasks.py          # What each agent does, and whose results it receives
│   ├── llm.py            # The workers' and manager's models, from .env
│   ├── embeddings.py     # Embeddings from Ollama, for memory
│   ├── mcp_adapter.py    # The MCP time server's tool as a CrewAI tool
│   └── __init__.py       # Turns off CrewAI's telemetry and tracing; memory folder
├── graph_agent/
│   ├── main.py           # Lists the tools, runs the graph for one request, prints the final state
│   ├── graph.py          # The nodes, the routes, the graph, and run_graph(), which asks for approval
│   └── state.py          # AgentState: the state's keys and their types, and the starting state
├── runner.py             # Multi-step agent over both MCP servers
├── loop.py               # Plans and runs one action at a time until finished
├── state.py              # What the agent has done for the current request
├── executor.py           # Runs a planned action through the tool registry
├── registry_demo.py      # Lists both servers' tools and calls get_weather
├── resource_demo.py      # Reads the weather server's city list resource
├── auth_example.py       # Example token check; not used by any server
├── mcp_tools/
│   ├── __init__.py       # Paths of the MCP servers
│   ├── time_server/
│   │   └── server.py     # FastMCP server with the time, dice, and password tools
│   ├── weather_server/
│   │   └── server.py     # Weather tool, resource, and prompt; stdio or HTTP
│   ├── mcp_client.py     # Connects to a server, lists its tools, and runs them
│   └── mcp_manager.py    # Tool registry across several servers
├── tools/
│   ├── tools.py          # Time, dice, password, and file-reading functions, and the data/ folder check
│   └── tool_manager.py   # Earlier, non-MCP way of running tools; still tested
├── rag.py                # RAG assistant over knowledge/
├── retriever.py          # Loads knowledge documents; keyword retriever
├── embedding.py          # Creates embeddings with nomic-embed-text
├── similarity.py         # Cosine similarity
├── data/                 # Text files for the file commands
├── knowledge/            # Documents for the RAG assistants and search_knowledge
├── tests/                # Unit tests
├── Dockerfile            # The image for the API and the page
├── .dockerignore         # What goes into the image
├── docker-compose.yml    # Runs the API in a container, with settings from .env
├── requirements.txt
├── requirements-crew.txt # For .venv-crew only
└── .env.example
```

## Tests

```bash
python -m unittest
```

The tests don't call a model, so they don't need Ollama, and the research agent's tests fake the web. The LangChain tests run each program against a fake OpenAI-compatible server on `127.0.0.1`, which can ask for tools and return embeddings. The API's tests do the same with the real API on a free port, and the evaluations' with the evaluations. Some start the local MCP servers. They report `OK (expected failures=3)`. Each of the three expected failures marks a known limitation, such as keyword matching treating "Explain time complexity" as a time request. They're there to show those limits are real.

The web page has its own tests. They don't need the server:

```bash
cd frontend
npm test
npm run lint
```

The CrewAI tests run only in `.venv-crew`, and are skipped in `.venv`:

```bash
.venv-crew/bin/python -m unittest tests.test_crew_agent
```

`tests/test_file_tool.py` is a script rather than a test, so it prints a "file not found" message during the run. That's expected. So is a `ValueError: empty range in randint(1, 0)` traceback: a LangChain test makes the MCP time server's `roll_dice` fail on purpose, and the server logs it.

## Limitations

- **A small model doesn't follow the multi-agent manager's rules reliably.** In tests, `qwen3:1.7b` sometimes reviewed before there was any code, rewrote code without a review, or finished early. Check the verdict at the end.
- **The assistant's planner picks one tool per message.** A request that needs two tools, like "generate a password and roll a dice", runs neither.
- **The agent answers one question per run, with at most 5 steps.** It also rewrites tool results in its final answer, so compare anything exact, such as a password, with the printed observation.
- **Each message waits for an extra model call.** The planner answers before the main reply, which adds a few seconds with larger models.
- **RAG uses only the single best document.** It always returns something, even for unrelated questions, so the prompt tells the model to say when the answer isn't in it. Questions spanning two documents get partial answers.
- **The API has no login.** Anyone who can reach it can use the model, so it's reachable only from this computer. Before opening it to others, it needs at least a login, HTTPS, and limits per user instead of per address.
- **The API doesn't restart a dead MCP server.** `/ready` reports it, and restarting the API starts it again.
- **A client that gives up doesn't stop `/chat`.** The run continues until it's finished or `CHAT_TIMEOUT` is over. `/research` does stop, after the model call it's in.
- **A research isn't stored.** Reloading the page, or losing the connection, loses it. Keeping it would need a job that runs without the page, and a database.
- **Embeddings are recomputed every time `rag.py` starts.** Nothing is stored between runs.

## Dependencies

| Package | Used for |
| --- | --- |
| `openai` | Talking to Ollama's OpenAI-compatible API |
| `python-dotenv` | Loading settings from `.env` |
| `numpy` | Cosine similarity |
| `fastmcp` | The MCP tool servers and the client that connects to them |
| `langgraph` | The graph version of the agent in `graph_agent/` |
| `langchain-core` | Prompt templates, output parsers, tools, the vector store, and LCEL in `langchain_agent/` |
| `langchain-openai` | The chat model and embeddings in `langchain_agent/` |
| `langchain` | `create_agent` and its middleware |
| `langchain-text-splitters` | Splitting documents into chunks |
| `fastapi` | The HTTP API in `agent_api/`, and serving the web page |
| `uvicorn` | The server that runs it |
| `requests` | The research agent's web requests |
| `beautifulsoup4` | Reading search results and web pages' text |
| `crewai` | The crew in `crew_agent/`. In `requirements-crew.txt`, for `.venv-crew` only |

The web page's packages are in `frontend/package.json`:

| Package | Used for |
| --- | --- |
| `react`, `react-dom` | The page |
| `shadcn`, `radix-ui`, `class-variance-authority`, `cn`, `tw-animate-css` | shadcn/ui's components |
| `tailwindcss` | Styles |
| `lucide-react`, `@fontsource-variable/geist` | Icons, and the font, which is served with the page |
| `react-markdown`, `remark-gfm` | Showing the report, with tables |
| `vite`, `typescript`, `eslint`, `prettier` | Building and checking the page |
| `vitest`, `jsdom`, `@testing-library/*` | Its tests |

## Naming note

The crew's folder is called `crew_agent/`, not `crewai/`, the graph's `graph_agent/`, not `langgraph/`, and LangChain's `langchain_agent/`, not `langchain/`, for the same reason as below.

The MCP folder is called `mcp_tools/`, not `mcp/`. A local folder named `mcp` clashes with the `mcp` package that fastmcp depends on: `import mcp.something` finds the installed package instead, and with an `__init__.py` the folder hides the real package, so `from fastmcp import Client` fails.

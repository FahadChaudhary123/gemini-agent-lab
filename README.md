# AI Agent — built from scratch with Gemini

[![tests](https://github.com/FahadChaudhary123/gemini-agent-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/FahadChaudhary123/gemini-agent-lab/actions/workflows/tests.yml)

## Run it
1. Put your key in `.env`: `GEMINI_API_KEY=...` (get one at https://aistudio.google.com/apikey)
2. Start:
   ```
   .venv\Scripts\activate
   python agent.py
   ```

### Stage 2 (async, parallel tools)
```
.venv\Scripts\python async_agent.py     # the async agent
.venv\Scripts\python speed_test.py      # proof: sync vs async, no API cost
```

### Stage 3 (plan-and-execute, structured output)
```
.venv\Scripts\python planner_agent.py
```
Try: `Compare the weather in Lahore, Karachi and London, and tell me the temperature difference between the warmest and coldest city.`
The last plan is saved to `data/last_plan.json`.

### Stage 4 (research agent: web search + reading pages)
```
.venv\Scripts\python research_agent.py
```
Try: `What are the main new features in Python 3.15?` — reports are saved to `data/reports/`.

It can also read **PDFs** (online or local) and **your own files**: put them in the `documents/` folder, then ask e.g.
`Using my document attention-is-all-you-need.pdf and the web: what is the Transformer architecture?`

### Stage 5 (memory at scale: RAG + conversation compaction)
```
.venv\Scripts\python rag.py            # build the index, then test retrieval + scores (no LLM)
.venv\Scripts\python memory_agent.py   # chat agent: searches your documents, compacts its memory
```
Put files in `documents/`; they are indexed automatically (only new/changed files are re-embedded).
In the chat, type `memory` to see what the agent remembers.

### Stage 6 (multi-agent team)
```
.venv\Scripts\python multi_agent.py    # manager delegates to researcher / librarian / analyst / writer; a critic checks
```
Type `team` to see each specialist's tools. After every answer you get a trace of who did what and how long it took.

### Stage 7 (production: traces, limits, human approval, evals)
```
.venv\Scripts\python production_agent.py           # asks before save_note; prints tokens/time per request
.venv\Scripts\python production_agent.py --traces  # view saved traces (data/traces/*.jsonl)
.venv\Scripts\python evals.py                      # score the agent on a fixed test set
.venv\Scripts\python evals.py rag                  # only cases whose name contains "rag"
```
Optional in `.env`: `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M` (USD per 1M tokens) to see cost per request.
`HEDGE_AFTER_SECONDS` (default 12): if a model hasn't answered by then, the next healthy model is asked too and the
first answer wins (🏁 in the logs); models that lose the race are skipped for a while (🐢).
What each program learns about model health is shared through `data/model_health.json`, so a restarted
server doesn't wait on sick models again (delete the file to forget it all).

### Web app (the production agent in your browser)
```
.venv\Scripts\python server.py    # then open http://127.0.0.1:8000
```
Live steps while it works, ✋ Allow/Deny buttons for risky tools, token stats per answer.
Listens on this computer only; add login + rate limits before exposing it to the internet.

### Putting the chat app online (login required)
On your computer nothing changes: no login. On a server (`HOST=0.0.0.0`) login is required automatically:
```
.venv\Scripts\python auth.py add yourname     # invite-only accounts; passwords stored as scrypt hashes
.venv\Scripts\python auth.py export           # one line → the APP_USERS secret on the server
```
Set on the hosting platform: `GEMINI_API_KEY`, `APP_USERS`. The `Dockerfile` builds the app; `.dockerignore`
keeps `.env`, `data/` and `documents/` out of the image. Online, each user has their own notes and limits
(`REQUESTS_PER_MINUTE`, default 10; `DAILY_TOKENS_PER_USER`, default 200000), 5 wrong passwords lock the login for
15 minutes, and your documents are **not** searchable (set `SHARE_DOCUMENTS=1` only if you want that).
The server refuses to start online without login or without accounts.
Never put `dev_server.py` online: it edits files and runs code on the machine.

**On Vercel** (live: https://gemini-agent-lab.vercel.app). Serverless: every request may run in a different,
short-lived instance, so the server keeps nothing in memory between requests. Logins (stored as token hashes),
lockouts, limits, each chat's history, its busy-lock, pending approvals and notes live in Upstash Redis
(`store.py`; locally the same code uses memory). Setup: project → Storage → **Upstash for Redis** (sets
`KV_REST_API_URL`/`KV_REST_API_TOKEN`), plus `GEMINI_API_KEY` and `APP_USERS` as environment variables. Then
`vercel deploy --prod`. `api/index.py` is the entry point, `api/requirements.txt` the slim package list,
`.vercelignore` keeps secrets and private folders out of the upload. On Vercel login is always on, and every
`/api/` request answers 503 until the shared store and accounts are set.

### MCP (share your tools with any AI app, and use anyone's tools)
```
.venv\Scripts\python mcp_agent.py   # your agent, with tools loaded from the servers in mcp_servers.json
```
`mcp_server.py` is normally started BY an app. To use your tools in Claude Code:
```
claude mcp add learning-tools -- C:\Users\DELL\AI_Agent\.venv\Scripts\python.exe C:\Users\DELL\AI_Agent\mcp_server.py
```
Claude Desktop: add the same command under `mcpServers` in `%APPDATA%\Claude\claude_desktop_config.json`.

### Project: coding agent (works on a real repository)
```
.venv\Scripts\python dev_agent.py --demo              # Python backend practice repo (4 planted bugs)
.venv\Scripts\python dev_agent.py --demo js           # JavaScript frontend practice repo (incl. an XSS bug)
.venv\Scripts\python dev_agent.py C:\path\to\repo     # your own project (on a clean git branch!)
.venv\Scripts\python dev_agent.py --eval              # automatic check on both demos (or: --eval js)
```
Stacks: Python (pytest, ruff, mypy) and JS/TS (`node --test`, your `npm run` scripts, locally installed
`tsc`/`eslint`/`vitest`/`jest`), also together in one repo (`backend/` + `frontend/`).
It never runs `npm install` or downloads tools with `npx` — you install, it tests.
Long tasks stay cheaper: older test logs are cut to their summary, and above 30k characters the oldest file
reads are dropped (the 📊 line shows how much was trimmed).
Try: `The tests fail. Find and fix the bugs.` You approve every edit (coloured diff).
In the chat: `diff` = changes so far, `undo` = revert them all, `reset` = new conversation.
Options: `--yes` (no edit prompts), `--allow-test-edits`, `--task "..."` (one task, then quit).

In the browser:
```
.venv\Scripts\python dev_server.py    # then open http://127.0.0.1:8001
```
Pick a demo or a folder. Watch each step live, review every diff (Approve change / Reject), follow the test
runs going from red to green, see the changed files, show the full diff, or undo everything.
**Review my changes** runs the code reviewer (below) on the repo; each finding has an
**Ask the agent to fix this** button: reviewer finds → coding agent fixes → you approve → review again.
**Fix all** repeats review → fix → review by itself (you still approve every edit) and stops when the review is
clean, only test-file findings remain, nothing was changed, the findings didn't go down, or after 3 rounds.
**Reject…** asks why: your reason goes to the agent ("use Intl.NumberFormat instead") and it tries again that way.
In the terminal, type the reason instead of `n` at the "Apply this change?" prompt.
The demos start as a git repo with one commit, so `git diff` shows exactly what the agent changed.

### Project: code reviewer (before you commit)
```
.venv\Scripts\python review_agent.py                  # review uncommitted changes in this git repo
.venv\Scripts\python review_agent.py C:\path\to\repo --base main   # everything that differs from main
.venv\Scripts\python review_agent.py --eval           # demo PR with 6 planted problems: are they caught?
```
Three specialist reviewers (security, correctness, tests) work in parallel with read-only tools. Every finding is
checked against the lines you changed, and any critical/major finding means "changes requested" (exit code 1).
Reports go to `data/reviews/`. As a git pre-commit hook, put this in `.git/hooks/pre-commit`:
```
#!/bin/sh
C:/Users/DELL/AI_Agent/.venv/Scripts/python.exe C:/Users/DELL/AI_Agent/review_agent.py --base HEAD .
```

**On every pull request (GitHub Action).** `.github/workflows/review.yml` reviews each PR and posts the
report as one comment, updated on every new push; the check turns red when changes are requested.
Setup, once: repo **Settings → Secrets and variables → Actions → New repository secret**, name
`GEMINI_API_KEY`. Without the secret the workflow skips the review with a warning.
Safety: it uses `pull_request` (PRs from forks get no secrets), the job may only write PR comments, `@mentions`
in the model's text are defused, and GitHub's token is not left in `.git/config` for the PR's own tests to read.

### Project: ship agent (task in, reviewed commit out)
```
.venv\Scripts\python ship_agent.py --demo python "The tests fail. Find and fix the bugs."
.venv\Scripts\python ship_agent.py --dry-run "Add a --version flag to review_agent.py"  # dry-run mode
.venv\Scripts\python ship_agent.py "Add a --version flag to review_agent.py"     # your own repo
```
Needs a clean git repo. It makes a branch `agent/<task>`, lets the coding agent work **without asking per edit**,
runs the review ⇄ fix loop (same stop rules as **Fix all**), then checks for itself: tests pass, test files
untouched, no critical/major findings. Only then it commits on the branch, and writes a PR description to
`data/ship/`. Use `--dry-run` to perform all steps without committing, printing which files would be committed.
It never pushes: you look at the commit, push, and open the PR, where CI and the AI review run again.

**Memory.** Every blocking review finding in a ship run is written to `data/lessons/<repo>-<hash>.md`, and every
new coding agent on that repo (terminal, web UI, ship) gets those lines in its prompt, as data to learn from,
not as orders. Only the program writes the file; the agent's tools refuse to touch it. It's plain Markdown:
read it, edit it, delete lines you disagree with.

### Scoreboard: evals over time
```
.venv\Scripts\python scoreboard.py                 # coding agent (python + js) and reviewer evals, recorded
.venv\Scripts\python scoreboard.py review --repeat 3
.venv\Scripts\python scoreboard.py --show          # the history, no model calls
```
Each run goes to `data/scoreboard.jsonl` with the commit, the models that **actually** answered (fallbacks
included), score, tokens and time. A regression is flagged when a score drops below the worst of the last 3
runs (one LLM run is noise) or tokens rise 50% over the recent median. Quota errors are recorded as errors,
not as scores. Exit code 1 when something is flagged.

### Stage 8 preview (LangChain)
```
.venv\Scripts\python langchain_agent.py   # same tools + memory, built with LangChain's create_agent + middleware
```
Type `new` to start a fresh conversation (each one is a separate `thread_id`).

### Stage 8 (LangGraph: your own workflow as a graph)
```
.venv\Scripts\python langgraph_agent.py   # plan → ⏸ your approval → parallel research → write ⇄ review
```
At the pause: `y` runs the plan, `n` cancels, any other text is feedback and the plan is redone.
The graph draws itself into `data/research_graph.md` (open it in VS Code's Markdown preview).

## Tests
```
.venv\Scripts\python -m pytest -q    # tests/ (examples/ is skipped: those repos are broken on purpose)
```
120 tests, about a minute, no API calls (model behaviour is tested with a fake client): the sandbox and command
allowlist, model fallback and hedging, history trimming, review checks, login and limits, per-user notes.
Run them before every commit; `review_agent.py` then reviews the change itself.

## How to make a change
1. Branch: `git switch -c my-change`
2. Change the code, then check locally: `.venv\Scripts\python -m pytest -q` and `.venv\Scripts\python review_agent.py .`
3. Commit and push the branch: `git push -u origin my-change`
4. Open a pull request on GitHub. Two checks run on it:
   - **tests** — the test suite on Windows and Linux
   - **ai-review** — the AI reviewer posts its findings as a comment (needs the `GEMINI_API_KEY` repo secret)
5. Fix what's real, push again (the comment updates), and merge when both checks are green.

## Try these prompts (watch the 🔧 lines — that's the agent thinking in steps)
- `What time is it in Karachi?`
- `What's the weather in Lahore and Istanbul? Which is warmer, and by how much?`  ← multi-tool, multi-step
- `Remember that my exam is on 5 December.` then type `exit`, restart, and ask `What do you remember about me?`
- `What did I just ask you?` then `reset` and ask again  ← short-term memory

## Files
| File | Role |
|------|------|
| `tools.py` | The agent's hands: Python functions + the JSON schemas the model sees |
| `agent.py` | The agent's brain loop: think → act → observe → repeat |
| `async_tools.py` | Stage 2: async tools + runner that handles sync & async tools with timeouts |
| `async_agent.py` | Stage 2: async loop — tools run in parallel with `asyncio.gather` |
| `speed_test.py` | Measures sync vs async speed on 5 cities |
| `planner_agent.py` | Stage 3: planner → parallel worker agents → structured final report |
| `web_tools.py` | Stage 4: `web_search` (DuckDuckGo) + `read_webpage`, with SSRF and prompt-injection protection |
| `file_tools.py` | Stage 4: `list_documents` + `read_file` (sandboxed to `documents/`), PDF/HTML text extraction, pagination |
| `rag.py` | Stage 5: chunking, Gemini embeddings, numpy vector store, `search_documents` tool |
| `memory_agent.py` | Stage 5: trims old tool results, summarises old turns when history gets too big |
| `multi_agent.py` | Stage 6: manager whose tools are specialist agents, least-privilege toolsets, critic review loop, delegation budget |
| `observability.py` | Stage 7: request traces (ContextVar), token budget, secret redaction, cost |
| `production_agent.py` | Stage 7: memory agent + tracing, token/time limits, human approval for risky tools |
| `evals.py` | Stage 7: fixed test set with code checks (answers, tool use, safety), saved scores |
| `auth.py` | Accounts (scrypt), login sessions, brute-force lockout, per-user rate + daily token limits; CLI to add users |
| `Dockerfile`, `.dockerignore` | Container for the chat app; secrets, data and documents stay out of the image |
| `server.py` | FastAPI web service: sessions, streaming (SSE), approvals over HTTP, cancellation |
| `static/index.html` | Chat page: reads the event stream, escapes agent output (XSS-safe), Allow/Deny buttons |
| `mcp_server.py` | Your tools as an MCP server (stdio): annotations, ToolError messages, sandbox still enforced |
| `mcp_agent.py` | MCP client agent: loads tools from `mcp_servers.json`, namespaces them, asks before non-read-only tools |
| `mcp_servers.json` | Which MCP servers the client connects to (add more here) |
| `dev_tools.py` | Coding agent's tools, locked to one repo: list/grep/read, exact-string edits with diff + undo, allowlisted commands (no shell), secrets stripped |
| `dev_agent.py` | Coding agent: understand → reproduce → edit (you approve) → re-run tests → report; `--eval` verifies the fix itself |
| `dev_server.py` | Coding agent as a web app: structured events (tool steps, diffs, test counts), approvals over HTTP, one repo + lock |
| `static/dev.html` | Code-review workbench page: timeline, diff viewer with line numbers, test-run bars, changed files, undo |
| `review_agent.py` | Code reviewer: diff → 3 parallel read-only specialists → structured findings → verified against changed lines, policy in code |
| `scoreboard.py` | Runs the coding-agent and reviewer evals, records them over time, flags score and cost regressions |
| `lessons.py` | Coding agent memory: blocking review findings per repo → next agents' prompt; written by code, never by the agent |
| `ship_agent.py` | Task → branch → coding agent (no per-edit approval) → review ⇄ fix loop → gates in code → commit; never pushes |
| `examples/review_demo/` | A base version + a "PR" with planted problems, incl. a prompt-injection comment and a weakened test |
| `examples/buggy_shop/` | Python backend practice repo with planted bugs (the agent works on a copy in `data/playground/`) |
| `examples/buggy_cart_js/` | JavaScript frontend practice repo: price formatting, pluralising, HTML escaping / XSS |
| `langchain_agent.py` | Stage 8 preview: the same agent in LangChain 1.x — your tools wrapped as `StructuredTool`, middleware for retry/fallback/limits/summarisation |
| `langgraph_agent.py` | Stage 8: StateGraph with reducer, `Send` fan-out, conditional review loop, `interrupt()` plan approval, checkpointer |
| `http_client.py` | One shared async HTTP client for all tools |
| `research_agent.py` | Stage 4: planner subclass → cited Markdown reports, with a citation check |
| `data/notes.md` | Long-term memory (created by `save_note`) |

## Learning roadmap
- [x] **Stage 1** — Hand-written agent loop, tool calling, short-term + long-term memory
- [x] **Stage 1.5** — Reliability: retries with exponential backoff + fallback models
- [x] **Stage 2** — Async agent: run several tools in parallel with `asyncio.gather` (`client.aio`)
- [x] **Stage 3** — Structured output (Pydantic) + a planning step (agent writes a plan, then executes it)
- [x] **Stage 4** — Real-world tools: web search, read web pages, files/PDFs → a research agent
- [x] **Stage 5** — Memory at scale: summarize long history, embeddings + vector search (RAG)
- [x] **Stage 6** — Multi-agent: a manager agent delegating to specialist agents
- [x] **Stage 7** — Production: logging/tracing, retries, cost limits, evals, human-in-the-loop approval
- [x] **Stage 8** — Frameworks (Google ADK / LangGraph) — and you'll know what they do under the hood
- [x] **Project 1** — Coding agent for your own repositories (tests as the agent's eyes)
- [x] **Project 2** — Code reviewer: specialists in parallel, findings verified by code, injection-resistant

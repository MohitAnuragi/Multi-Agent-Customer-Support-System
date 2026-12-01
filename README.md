# ShopAssist: Multi-Agent Customer Support System

**[Live demo](https://shopassist-support.vercel.app)** · [API docs](https://shopassist-support.vercel.app/docs)

ShopAssist is an AI customer-support system for an electronics e-commerce store. A **supervisor agent** reads each customer message, splits it into sub-tasks and sends each one to a **specialist agent**: products, orders and shipping, billing and refunds, or store policies (RAG). It then merges their results into a single reply. Customers can **type or talk**. Refunds are **paused for a human support agent** to approve before any money moves.

**Stack:** Python, LangGraph, LangChain, Groq (GPT-OSS 120B/20B, Whisper, TTS), FastAPI, SQLite, scikit-learn, Docker, GitHub Actions and Vercel.

| Guest product search (light theme) | Refund waiting for human approval (dark theme) |
|---|---|
| ![Chat UI](docs/screenshot-chat-light.png) | ![Refund approval](docs/screenshot-refund-approval-dark.png) |

---

## How it works

```mermaid
graph TD
    U([Customer: text or voice]) -->|Whisper STT| V[Verify identity<br/><i>regex + DB, no LLM</i>]
    V --> S{Supervisor<br/><i>GPT-OSS 120B, JSON-schema router</i>}
    S -->|sub-task| P[Product agent]
    S -->|sub-task| O[Orders & Shipping agent]
    S -->|sub-task| B[Billing & Refunds agent]
    S -->|sub-task| K[Policy agent<br/><i>TF-IDF RAG</i>]
    P & O & B & K -->|results| S
    B -. request_refund .-> H[[Human approval<br/>LangGraph interrupt]]
    H -. approve / reject .-> B
    S -->|final reply| R([Reply: text + TTS voice])
```

1. **Verify:** identity is checked in code against the database (email, phone or customer ID). Guests can still ask about products and policies.
2. **Route:** the supervisor returns a structured decision (`next`, `task`, `response`) and calls one specialist at a time. A message such as *"Show my latest order and your return policy"* is handled by two agents.
3. **Act:** each specialist is a ReAct agent with its own narrow toolset (`create_agent`), running on the smaller GPT-OSS 20B model.
4. **Approve:** `request_refund` checks the return policy, then pauses the whole graph with `interrupt()`. A support agent approves or rejects in the UI, and the graph resumes where it stopped.
5. **Answer:** the supervisor writes the final reply using only facts the specialists reported. Results of actions such as refunds are passed to it word for word, so the reply can't misstate them.

## Features

| Area | Details |
|---|---|
| **Multi-agent orchestration** | Custom LangGraph supervisor with Pydantic structured output, a hop budget of 4 specialist calls per turn, and a fallback reply if routing fails |
| **Secure tools** | All SQL is parameterized. Account tools read `customer_id` from verified graph state (`ToolRuntime`), never from LLM arguments, so the model can't access another customer's data |
| **Human-in-the-loop** | Refunds pause until staff approve or reject them through `POST /threads/{id}/approval` or the in-app support console |
| **RAG** | Policy questions are answered from a store policy document using TF-IDF retrieval. It needs no embedding API, and the retriever can be swapped for a vector store |
| **Voice** | Microphone input is transcribed with Groq Whisper, using a domain prompt and spoken-email normalisation. Replies are read aloud with Groq TTS, falling back to the browser's speech synthesis |
| **Memory** | A SQLite checkpointer keeps each conversation thread, including paused approvals |
| **Web UI** | Single-file chat app showing a live agent network, per-agent tags, sample accounts, the support console, a light/dark theme toggle (remembered per visitor), and reduced-motion support |
| **Production setup** | FastAPI service, Docker image, per-IP rate limiting, GitHub Actions CI (lint, tests, Docker build), and deployment on Vercel |

## Performance tuning

Groq's free tier allows 8,000 tokens per minute **per model**. Profiling showed the original version needed about 28k tokens for a single product question, because the product search required every word to match and the agent kept retrying. The fixes:

- Product search ranks results by keyword matches and reads budgets from text (*"under 10k"* becomes a ₹10,000 price filter).
- `ModelCallLimitMiddleware` caps each specialist run at 5 model calls.
- Specialists see only recent context, and they run on a separate model so the two share no quota.

| Metric | Before | After |
|---|---|---|
| Tokens for a product question | ~28,000 | ~6,000 |
| Response time | 148 s | ~5 s |

## Quick start

```bash
git clone https://github.com/MohitAnuragi/Multi-Agent-Customer-Support-System.git
cd Multi-Agent-Customer-Support-System
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                 # Linux/macOS: cp; add your free Groq key from console.groq.com
python -m app.db.seed                  # deterministic synthetic store data

uvicorn app.api:app --reload           # web UI at http://localhost:8000
python -m app.cli                      # or chat in the terminal
```

With Docker: `docker compose up --build`

### Try it
| Say or type | What happens |
|---|---|
| `Suggest wireless headphones under 10000` | Guest question handled by the Product agent |
| `What is your return policy and is shipping free?` | Policy agent (RAG) |
| `My customer ID is 3. Show my latest order and your return policy.` | Verification, then the Orders and Policy agents |
| `I want a refund for order <id>, it stopped working.` | Billing agent, then the refund pauses and you approve it in the Support agent console |

Use the *refundable order* shown for each sample account in the sidebar. It is always still inside the 30-day return window.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/chat` | `{message, thread_id?}` returns `{thread_id, reply, status, agents_used, pending_approval}` |
| `POST` | `/threads/{thread_id}/approval` | Staff decision `{approved, note}` that resumes the paused graph |
| `GET` | `/threads/{thread_id}/history` | Customer-visible conversation |
| `POST` | `/voice/transcribe` | Raw audio (`webm`, `ogg`, `mp4`, `wav`) returns `{text}` |
| `POST` | `/voice/speak` | `{text}` returns `audio/wav` (`503` when TTS is unavailable) |
| `GET` | `/demo/accounts` | Sample customers for the demo |
| `GET` | `/health` | Liveness check |

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)). Blank values fall back to the defaults.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Supervisor model |
| `WORKER_MODEL` | `openai/gpt-oss-20b` | Specialist model |
| `RATE_LIMIT_PER_HOUR` | `0` (off) | Requests per IP per hour for public demos |
| `SHOP_DB_PATH`, `CHECKPOINT_DB_PATH` | `data/*.db` | SQLite locations (`/tmp/...` on serverless) |

## Deployment

- **Vercel (live demo):** serverless FastAPI through [`index.py`](index.py). The demo database reseeds automatically on a cold start.
- **Docker:** one image that reads `$PORT`, so it runs on Render ([`render.yaml`](render.yaml)) or any container host.

## Testing

```bash
pytest -q                     # 19 tests, no API key or network needed
ruff check app tests
python -m scripts.live_smoke  # optional end-to-end run against the real Groq model
```

A scripted fake LLM drives the **real graph** in the tests, covering routing, verification, the hop budget, and the refund interrupt and resume. The other tests cover the repository (customer data isolation, injection safety, refund rules), the API, the rate limiter and the voice endpoints.

## Project structure

```
app/
  agents/specialists.py   # specialist prompts, toolsets, model-call limits
  graph.py                # verify -> supervisor -> specialists LangGraph
  tools/shop_tools.py     # tools: state-injected customer id, refund interrupt
  db/                     # schema, seed data, parameterized repository, product search
  knowledge/              # store policies + TF-IDF retriever
  voice.py                # Whisper STT, TTS, spoken-email normalisation
  service.py              # chat / approval / history service, checkpointer
  api.py, ratelimit.py    # FastAPI app and per-IP rate limiting
  static/index.html       # web UI
  cli.py                  # terminal client
tests/                    # graph, repository, API and voice tests
index.py                  # serverless entry point
```

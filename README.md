# ShopAssist: Multi-Agent Customer Support System

**Live demo: [shopassist-support.vercel.app](https://shopassist-support.vercel.app)**. Chat or talk to the agents, verify with a sample account, and approve refunds as the support agent.

A customer-support assistant for an electronics e-commerce store. A **supervisor agent** reads the customer's request, splits it into sub-tasks and routes each one to a **specialist agent**: products, orders and shipping, billing and refunds, or policies (RAG). It then merges their answers into one reply. Refunds pause for **human approval** before any money moves.

Built with **LangGraph, LangChain, Groq (GPT-OSS 120B + Whisper + TTS), FastAPI, SQLite, Docker and GitHub Actions**.

```mermaid
graph TD
    U([Customer]) --> V[verify<br/><i>regex + DB, no LLM</i>]
    V --> S{Supervisor<br/><i>structured-output router</i>}
    S -->|task| P[Product agent]
    S -->|task| O[Orders & Shipping agent]
    S -->|task| B[Billing & Refunds agent]
    S -->|task| K[Policy / FAQ agent<br/><i>TF-IDF RAG</i>]
    P & O & B & K --> S
    B -. request_refund .-> H[[Human approval<br/>interrupt]]
    S -->|FINISH: final reply| E([Reply])
```

## Features

| Feature | How it works |
|---|---|
| **Supervisor routing** | Custom LangGraph supervisor with Pydantic structured output (`next`, `task`, `response`). It calls specialists one at a time, so a single message like *"Track order 1042 and what's your return policy?"* is handled by two agents. |
| **4 specialist ReAct agents** | Each agent has a narrow prompt and toolset (`create_agent`): product search, order tracking and cancellation, payments and refunds, policy RAG. |
| **Secure tool design** | All SQL is parameterized. Account tools read `customer_id` from verified graph state through `ToolRuntime`, never from LLM arguments, so the model cannot query another customer's data. |
| **Guest mode + verification** | Product and policy questions work without login. Account questions need the customer's email, phone or customer ID. Verification is done in code with no LLM call, so it can't be prompt-injected. |
| **Human-in-the-loop refunds** | `request_refund` checks the policy (delivered, within 30 days, not already refunded) and then calls LangGraph `interrupt()`. Staff approve or reject through `POST /threads/{id}/approval`. |
| **Exact action outcomes** | Results of state-changing tools (refunds, cancellations) are passed to the supervisor word for word as a "system record", so the final reply can't misreport an approved refund as pending. |
| **Robust routing** | The router uses JSON-schema output with retries. If routing fails, the customer gets a fallback reply instead of an error. |
| **Voice in, voice out** | Customers can speak instead of typing. Audio is transcribed with Groq Whisper, using a domain prompt and spoken-email normalisation ("name at example dot com" becomes an address), and replies are read aloud with Groq TTS. If server TTS is unavailable, the browser's own speech synthesis takes over. |
| **Persistent memory** | A SQLite checkpointer keeps each conversation thread, including pending approvals, across restarts. |
| **Guardrails** | A hop budget of at most 4 specialist calls per turn prevents routing loops. Internal agent messages are hidden from the customer. |
| **Tested without an API key** | A scripted fake LLM drives the real graph in tests: routing, verification, refund interrupt and resume, and the hop budget. |

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env                                 # then add your free Groq key from console.groq.com
python -m app.db.seed                                  # creates data/shop.db (deterministic synthetic data)

python -m app.cli                                      # chat in the terminal
uvicorn app.api:app --reload                           # or run the API -> http://localhost:8000/docs
pytest -q                                              # tests, no API key needed
python -m scripts.live_smoke                           # end-to-end scenarios against the real Groq model
```

With Docker: `docker compose up --build`

Open http://localhost:8000 for the chat UI. It includes a live agent-network view, sample accounts and a support-agent console for approving refunds.

## Deployment
- **Vercel (live demo):** serverless FastAPI through [`index.py`](index.py). SQLite files live in `/tmp` (`SHOP_DB_PATH`, `CHECKPOINT_DB_PATH`), and the demo data reseeds on a cold start.
- **Docker:** one image that reads `$PORT`, so it runs on Render ([`render.yaml`](render.yaml)), Back4App or any container host.
- **Cost and rate-limit tuning:** the supervisor runs on `gpt-oss-120b` and the specialists on `gpt-oss-20b`. Groq limits each model separately, so this doubles throughput. Each specialist run is capped at 5 model calls with `ModelCallLimitMiddleware`, and specialists only see recent context. A product question went from about 28k tokens and 148 s to about 6k tokens and 5 s.
- The public demo is rate-limited per IP (`RATE_LIMIT_PER_HOUR`) to protect the API quota.

### Try these
- `What laptops do you have under 70000?` (guest, product agent)
- `How many days do I have to return something?` (guest, policy agent)
- `My email is aarav.sharma1@example.com. Where is my latest order and when will it arrive?` (verification, then orders agent)
- `I want a refund for order <id>, the screen is defective.` (billing agent, then human approval)

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/chat` | `{message, thread_id?}` returns `{thread_id, reply, status, agents_used, pending_approval}` |
| `POST` | `/threads/{thread_id}/approval` | Staff decision `{approved, note}` that resumes the paused graph |
| `POST` | `/voice/transcribe` | Raw audio body (`audio/webm`, `ogg`, `mp4`, `wav`) returns `{text}` (Whisper speech-to-text) |
| `POST` | `/voice/speak` | `{text}` returns `audio/wav`, or `503` when TTS is unavailable so the UI falls back to browser voice |
| `GET` | `/threads/{thread_id}/history` | Customer-visible conversation |
| `GET` | `/health` | Liveness check |

## Project structure

```
app/
  agents/specialists.py   # specialist prompts, toolsets and create_agent factory
  graph.py                # verify -> supervisor -> specialists graph, hop budget
  tools/shop_tools.py     # LangChain tools (ToolRuntime-injected customer id, refund interrupt)
  db/                     # schema, deterministic seed script, parameterized repository
  knowledge/              # store policies + TF-IDF retriever
  service.py              # chat / approval / history service, SQLite checkpointer
  api.py, cli.py          # FastAPI app and terminal client
tests/                    # repository, graph (scripted LLM) and API tests
```

## Acknowledgements
Inspired by the LangChain supervisor tutorial and [FareedKhan-dev/Multi-Agent-AI-System](https://github.com/FareedKhan-dev/Multi-Agent-AI-System) (music-store notebook). This project redesigns it for a new domain and adds a custom router, a 4th RAG agent, secure state-injected tools, refund approval, persistence, an API, Docker, tests and CI.

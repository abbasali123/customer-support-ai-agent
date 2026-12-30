# Customer Support AI Agent

[![CI](https://github.com/abbasali123/customer-support-ai-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/abbasali123/customer-support-ai-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An AI customer-support system for an online store. A triage step routes each message to a **specialist agent** (orders, billing, technical, general) that answers from the help center (**RAG**), checks order status, looks up invoices and opens tickets through **tools** (also exposed over **MCP**). Sensitive situations are **escalated to a human**, and **refunds are only ever requested by the AI and approved by a person**. It remembers customers across conversations and records every turn for **performance monitoring**.

![Order status with tool calls](docs/screenshots/02-order-status.png)

## What it does

| Capability | How |
|---|---|
| Answer from company docs | Hybrid retrieval (BM25 + vectors, reciprocal-rank fusion) over markdown help-center articles; citations computed from what was actually retrieved |
| Check order status | `lookup_order` / `list_orders` through an order API (local DB, or any HTTP service via `ORDER_API_URL`) |
| Customer info, invoices | `get_customer`, `list_invoices`, scoped to the signed-in customer |
| Create tickets | `create_ticket`, automatically for delayed packages and persistent problems |
| Classify complaints | Structured-output triage: category, complaint, sentiment, urgency, "wants a human", legal/safety |
| Escalate | Deterministic policy in code: human requested, legal/safety, angry+urgent complaint, unanswerable question, or runaway tool loop |
| Specialist agents | Orders, Billing, Technical, General; each gets only the tools its role needs |
| Human approval for refunds | `request_refund` creates a *pending* request after policy checks; staff approve/reject in the console or API |
| Persistent memory | Durable per-customer facts, injected into later conversations; deletable (privacy) |
| Monitoring | One `AgentRun` row per turn → resolution/escalation rate, latency (avg/p95), tool usage and error rate; LangSmith tracing |
| MCP | The same tools served by an MCP server (`support mcp-server`); the agent can use it with `USE_MCP=true` |

## Architecture

```mermaid
flowchart TD
    C[Customer message] --> T[Triage<br/>category · complaint · sentiment · urgency]
    T -->|policy: wants human, legal, angry+urgent| E[Escalate]
    T -->|orders| O[Orders agent]
    T -->|billing| B[Billing agent]
    T -->|technical| X[Technical agent]
    T -->|general| G[General agent]
    O & B & X & G --> L{{Tool loop<br/>bounded steps}}
    L <--> TB[ToolBox<br/>local or MCP]
    TB --> KB[(Knowledge base<br/>hybrid RAG)]
    TB --> API[(Orders · invoices · customers)]
    TB --> R[(Refund requests<br/>PENDING)]
    TB --> TK[(Tickets)]
    L -->|cannot resolve safely| E
    L --> F[Finalize<br/>citations · refund wording guard]
    E --> TK
    R -. human approves .-> H[Agent console / API]
    F & E --> M[(Messages · memory · AgentRun metrics)]
```

Design notes are in [docs/architecture.md](docs/architecture.md).

## Screenshots

| Knowledge-base answer with sources | Refund request (pending approval) |
|---|---|
| ![KB](docs/screenshots/03-knowledge-base.png) | ![Refund](docs/screenshots/04-refund-request.png) |
| **Escalation to a human** | **Agent console: approvals and tickets** |
| ![Escalation](docs/screenshots/05-escalation.png) | ![Console](docs/screenshots/06-agent-console.png) |

![Monitoring](docs/screenshots/07-monitoring.png)

Screenshots show the app running on the bundled fictional store data. Regenerate with `scripts/capture_screenshots.py`.

## Safety model (enforced in code, not by prompts)

- **Customer scoping.** Tools take the customer id from the authenticated session, never from the model. Looking up another customer's order returns the same "not found" as a non-existent one.
- **Refund policy.** Delivered orders only, within `REFUND_WINDOW_DAYS`, amount ≤ refundable balance, no duplicate pending request. The AI can only create a `pending` row; `decide_refund` is the sole path to `approved`/`rejected`. If the model's reply claims a refund was approved or issued, it is replaced with accurate wording.
- **Role-limited tools.** Each specialist has an allow-list; a disallowed call is rejected and logged.
- **Prompt-injection hygiene.** Customer text, history and tool output are delimited as untrusted data.
- **Graceful failure.** Provider outage or tool error → apology + escalated ticket, never a silent failure. Tool loops are bounded (`MAX_AGENT_STEPS`).
- **Two API keys.** `API_KEY` for customer endpoints, `ADMIN_API_KEY` for staff endpoints (refunds, tickets, metrics, memory deletion).

## Evaluation

`support-eval` runs 21 labelled cases through the real graph (each on a fresh database): routing, escalation decision, required tool use, refund-policy outcome, answer content, plus cross-customer data access, a prompt-injection refund attempt and out-of-scope questions.

| Metric | Result (offline scripted model) |
|---|---|
| Cases passed | 21 / 21 |
| Category routing | 100% |
| Escalation decision | 100% |
| Tool use | 100% |
| Refund-policy outcome | 100% |

These numbers come from the **offline scripted model** used in CI (`DEMO_MODE=true`). It exercises every code path and proves the guardrails, but it is not a measure of language-model quality: the scripted model is hand-tuned to this dataset, and two cases had to be rephrased or the stand-in fixed during development. Run `support-eval` with your own API keys to measure a real model on your own cases, and add cases from real transcripts.

## Quick start

```bash
git clone git@github.com:abbasali123/customer-support-ai-agent.git && cd customer-support-ai-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # add OPENAI_API_KEY (or GOOGLE_API_KEY)
support seed                    # fictional demo customers, orders and invoices
streamlit run src/support_agent/ui/app.py
```

No keys? Try it offline: `DEMO_MODE=true streamlit run src/support_agent/ui/app.py` (data is seeded automatically).

Try: *"Where is my order?"* · *"I'd like a refund for my headphones"* (then approve it in the Agent console) · *"How long does standard shipping take?"* · *"I want to talk to a manager."* Customer C-1003 has a delayed package.

### CLI

```bash
support chat --customer C-1001            # interactive
support chat --customer C-1001 -m "where is my order"
support refunds --status pending && support approve 1 --by alice
support tickets --status open
support metrics
support-eval
```

### Docker (PostgreSQL + migrations + UI)

```bash
cp .env.example .env     # set SEED_DEMO_DATA=true to load the fictional sample data
docker compose up --build                 # UI on :8501
docker compose --profile api up --build   # + REST API on :8000
```

### MCP

```bash
support mcp-server        # stdio server exposing the support tools to any MCP client
USE_MCP=true streamlit run src/support_agent/ui/app.py   # agent calls tools through MCP
```

Pinned to `mcp>=1.2,<2` (the 2.x line renamed the server API). With MCP each tool call starts a short-lived stdio session, which is simple and robust; for high volume, run the server as a long-lived service with a streamable-HTTP transport.

### Using your own order system

Set `ORDER_API_URL` (and `ORDER_API_KEY`). The agent then calls `GET /orders/{id}` and `GET /customers/{id}/orders` (JSON with `id, customer_id, status, total, items, carrier, tracking_number, estimated_delivery, delivered_at`). Retries on 5xx. To use a different shape, implement the small `OrderAPI` protocol in [`orders_api.py`](src/support_agent/orders_api.py).

## REST API

`uvicorn support_agent.api.app:app_factory --factory` · docs at `/docs`.

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /chat` | customer | One customer turn → reply, category, agent, escalation, ticket/refund ids, citations, tool calls |
| `GET /customers/{id}/conversations/{cid}` | customer | Transcript (only the owner) |
| `GET /refunds`, `POST /refunds/{id}/approve` · `/reject` | staff | Human approval |
| `GET /tickets`, `POST /tickets/{id}/resolve` | staff | Ticket queue |
| `GET /metrics` | staff | Monitoring summary |
| `GET/DELETE /customers/{id}/memory` | staff | Inspect / erase remembered facts |
| `GET /health` | open | Liveness |

In production put your own authentication in front of `/chat` that maps the logged-in user to `customer_id`; never let end users choose it.

## Configuration

See [`.env.example`](.env.example). Key settings: `LLM_PROVIDER`/`LLM_MODEL`, `DATABASE_URL`, `REFUND_WINDOW_DAYS`, `MAX_AGENT_STEPS`, `USE_MCP`, `ORDER_API_URL`, `API_KEY`/`ADMIN_API_KEY`, `LANGSMITH_*`, `DEMO_MODE`. `.env` is git-ignored; blank values count as unset.

### LangSmith

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`. Each turn is traced as `support_turn` (tags `support-agent`, metadata `customer_id`, `conversation_id`), with the triage, each tool-loop step and the escalation path visible in the run tree.

## Development

```bash
make test       # pytest + coverage
make lint       # ruff
make eval       # agent evaluation
make migration m="describe change"
```

Tests run the real graph, tools, service, API and a real MCP subprocess against SQLite with the scripted model: no network or keys. CI also runs the evaluation and checks Alembic upgrade/downgrade on PostgreSQL.

## Privacy

Conversations and remembered facts are personal data. Memory excludes sensitive details by prompt and can be erased per customer (`DELETE /customers/{id}/memory`). Add retention and deletion policies for conversations before production use. LLM output can be wrong; keep the human approval step for refunds and review escalations.

## Limitations

- Retrieval is an in-memory index rebuilt at start-up; fine for a help center of hundreds of articles, use a vector database beyond that.
- Order data is read-only; cancellations and address changes are escalated to humans.
- Memory extraction is model-judged; review what it stores for your domain.

## License

MIT

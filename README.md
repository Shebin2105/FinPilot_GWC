<div align="center">

<img src="assets/banner.svg" alt="FinPilot v2 — Multi-Agent Financial Research Architecture" width="100%" />

# FinPilot v2

**A deterministic, evidence-grounded, multi-agent financial research engine built with LangGraph, LangChain, FastAPI, and Pydantic.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-Typed_Contracts-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Groq](https://img.shields.io/badge/Groq-Tool_Calling-F55036?style=for-the-badge)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

*For research and educational decision support — not automated trading or financial advice.*

[Architecture](#system-architecture) · [Workflow](#orchestration-workflow) · [Agent Roster](#multi-agent-architecture) · [Trust & Evidence](#trust-evidence--guardrails) · [Quick Start](#quick-start)

</div>

---

## Why FinPilot v2?

Most LLM financial assistants rely on **unrestricted agent chat loops** that hallucinate numbers, mix incompatible fiscal periods, and lose track of where a claim came from.

**FinPilot v2** replaces free-form conversation with a **typed, bounded, tool-using state graph**:
- **Deterministic Python computes; LLMs interpret.** Every financial ratio, growth rate, technical indicator, and DCF scenario is calculated in Python with exact `Decimal` precision and validated against source observations.
- **Evidence-first contracts.** Every claim must cite a validated `evidence_id` tied to a source URL, retrieval timestamp, unit, and financial period.
- **Role-specialized models.** DeepSeek uses high reasoning for planning and the first supervisor review, low for follow-up reviews, reconciliation, fundamental and valuation analysis, and none for supervisor recovery. Technical, news, risk, report generation, tool selection and generic repairs run with reasoning disabled. Groq handles clarification and briefing separately from Sarvam research.
- **Graceful degradation.** Bounded budgets, rate-limit cooldown isolation, partial failure isolation, and deterministic report fallbacks keep the pipeline reliable even when external APIs or LLM providers throttle.

---

## System Architecture

FinPilot v2 separates **orchestration**, **agent reasoning**, **deterministic financial tooling**, and **typed state persistence** so every layer can be audited, tested offline, and extended without restructuring the graph.

<div align="center">
  <img src="assets/architecture.svg" alt="FinPilot v2 System Architecture" width="100%" />
</div>

### Core Architectural Layers

| Layer | Responsibility | Key Modules |
| :--- | :--- | :--- |
| **API & Entry** | FastAPI server, health checks, and upcoming analysis endpoints for React frontend integration | `app/main.py`, `app/api/v1/` |
| **Orchestration** | LangGraph `StateGraph` managing routing, parallel execution, safe reducers, checkpoints, and bounded review loops | `app/workflow/graph.py`, `app/workflow/state.py` |
| **Multi-Agent Swarm** | 9 specialized agents operating over small, structured Pydantic payloads with bounded tool-calling loops | `app/agents/*.py` |
| **Tool & Evidence Layer** | 7 core LangChain financial tools plus company resolution, shared `SessionToolCache`, and exact decimal calculators | `app/tools/*.py`, `app/models/evidence.py` |
| **Aggregation & Reporting** | Deduplicates evidence, preserves conflicts/gaps, validates citations, and renders structured Markdown + JSON reports | `app/workflow/aggregation.py`, `app/agents/report_generator.py`, `app/agents/report_summary.py` |
| **Core & Guardrails** | Role-based LLM factory, token-budget accounting, prompt-injection fencing, and secret redaction | `app/core/config.py`, `app/core/llm.py`, `app/core/execution.py`, `app/agents/guardrails.py` |

> **Replaceable Aggregation Boundary:** The graph outputs a validated `ReviewedResearch` contract before entering `aggregation.py`. This keeps aggregation cleanly decoupled so future modules (such as **GWC** integration) can plug in without modifying specialist agents or graph routing.

---

## Orchestration Workflow

Every research query moves through a **deterministic, bounded LangGraph pipeline** with human-in-the-loop pause/resume for ambiguous questions and targeted supervisor re-research when gaps or conflicts appear.

<div align="center">
  <img src="assets/workflow.svg" alt="FinPilot v2 Orchestration Workflow" width="100%" />
</div>

### How Execution Flows

1. **Clarify (`clarifier`)** — Evaluates the user query for essential vs. optional gaps, detects conflicting constraints, and pauses for human input if the request is ambiguous. Clear requests pass straight through.
2. **Brief (`briefing`)** — Resolves the target company/ticker via `resolve_company` (Yahoo Finance search with Finnhub fallback), verifies exchange and currency against live evidence, blocks hallucinated tickers, and constructs a shared `ResearchBrief` with tasks for all relevant specialists.
3. **Plan & Schedule (`supervisor`)** — Uses deterministic planning for clear requests or a structured LLM plan for complex scopes. Dispatches dependency-ready specialist waves concurrently (default: up to 3 concurrent specialists, 2 concurrent LLM calls).
4. **Parallel Specialist Research** — Specialists independently execute bounded LangChain tool loops, reuse a thread-safe `SessionToolCache` to avoid duplicate API calls, and publish typed `SpecialistOutput` records through safe LangGraph reducers (`merge_evidence`).
5. **Supervisor Review & Targeted Follow-Up** — Reviews typed figures, currency/period compatibility, and source conflicts. Can trigger **up to 2 review rounds** and **3 targeted follow-ups** (max 1 retry per specialist), carrying peer evidence references into follow-up tasks.
6. **Structured Aggregation & Report Generation** — Deduplicates exact evidence, keeps unresolved disagreements and missing data visible, validates numerical citations, and synthesizes an executive brief alongside detailed specialist sections, financial tables, and source links.

---

## Multi-Agent Architecture

FinPilot v2 uses **9 specialized agents** — 4 coordination/synthesis agents and 5 parallel domain specialists. Agents **never** engage in unrestricted chat; they communicate strictly through typed Pydantic contracts in shared graph state.

<div align="center">
  <img src="assets/agents.svg" alt="FinPilot v2 Multi-Agent Roster" width="100%" />
</div>

### Coordination & Synthesis Agents

| Agent | Module | Role & Responsibilities |
| :--- | :--- | :--- |
| **Clarifier** | `app/agents/clarifier.py` | Detects essential vs. optional gaps, preserves multi-turn answers, prevents duplicate questions, enforces round limits, and fences prompt injections. |
| **Briefing** | `app/agents/briefing.py` | Resolves ticker/exchange/currency from tool evidence, overrides ambiguous multi-matches (e.g., `"Delta"`) back to clarification, and builds the shared `ResearchBrief`. |
| **Supervisor** | `app/agents/supervisor.py` | Plans specialist execution waves, reviews completeness and cross-source conflicts, records deterministic decision summaries, and issues bounded targeted retries. |
| **Report Generator** | `app/agents/report_generator.py` & `report_summary.py` | Produces cited analytical paragraphs, executive brief, verified tables, period comparisons, and DCF sensitivity checks. Falls back to deterministic rendering if LLM output fails validation. |

### Five Parallel Domain Specialists

All specialists inherit shared execution, caching, prompt compaction, and grounding logic from `app/agents/specialist_base.py`.

| Specialist | Module | Authorized Tools | Focus Area |
| :--- | :--- | :--- | :--- |
| **Fundamental** | `app/agents/fundamental.py` | `market_data`, `financial_data`, `financial_metric` | Annual & quarterly statements, revenue/earnings growth, margins, cash flows, and derived ratios. |
| **Technical** | `app/agents/technical.py` | `market_data`, `historical_prices`, `technical_indicators`, `financial_metric` | Price action, trends, volume windows, RSI, MACD, and session-validated OHLCV history (up to 1 year). |
| **News** | `app/agents/news.py` | `market_data`, `news_search` | Recent company developments, deduplicated headlines, date-filtered catalysts, and sentiment context. |
| **Valuation** | `app/agents/valuation.py` | `market_data`, `financial_data`, `financial_metric`, `dcf` | Valuation multiples, Enterprise Value vs. Equity Value DCF scenarios, WACC/cost-of-equity basis checks, and explicit assumptions. |
| **Risk** | `app/agents/risk.py` | `market_data`, `financial_data`, `historical_prices`, `news_search`, `financial_metric` | Financial, business, market, operational, and regulatory risks — keeping verified risk inputs available even if synthesis fails. |

---

## Trust, Evidence & Guardrails

In financial research, a single fabricated figure or misaligned fiscal period invalidates the entire report. FinPilot v2 enforces **deterministic verification** at every boundary.

<div align="center">
  <img src="assets/trust.svg" alt="FinPilot v2 Trust, Evidence and Guardrails" width="100%" />
</div>

### Key Safeguards

- **Evidence Provenance & Deduplication:** Every tool result is assigned a unique `evidence_id` with source URL/locator, retrieval timestamp, publication timestamp (when available), unit, and fiscal period. Concurrent updates use the `merge_evidence` reducer to guarantee uniqueness.
- **Deterministic Calculations:** Specialists request calculations by `evidence_id` and field name. Python resolves exact `Decimal` operands, verifies period/currency compatibility, and runs the formula—never trusting LLM mental math.
- **Valuation Basis Enforcement:** DCF scenarios explicitly distinguish **Enterprise Value** (unlevered cash flow discounted at WACC) from **Equity Value** (equity cash flow discounted at cost of equity) before comparing against any market price.
- **Market Data Hygiene:** Flags stale quotes, detects same-session/same-currency close disagreements ($\ge 1\%$), and excludes unconfirmed current-session closes or conflicting duplicate bars.
- **Security & Prompt-Injection Defense:** Untrusted user and provider text (including news headlines) is deterministically scanned and wrapped inside `<untrusted_*>` fences. Secrets are redacted from all structured logs.
- **Operational Bounds (Defaults):**
  - Max **3** concurrent specialists & **2** concurrent LLM calls
  - Max **6** model attempts per agent & **32** workflow LLM admissions
  - Max **48** tool admissions and **61,000** research tokens per job, excluding Groq intake
  - The supervisor gets 19,000 tokens, fundamental 9,500, valuation 8,000, risk 7,500, report generator 6,500, news 5,500 and technical 5,000. Each role pays for retries and follow-ups from its own balance. Unused tokens stay with that role. The managed supervisor defaults to its full allowance. An explicit lower AGENT_TOKEN_BUDGET limits each supervisor invocation.
  - **75s** per model request after admission, **120s** per agent attempt including queue time, **480s** per active workflow excluding human clarification pauses

---

## Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language & Runtime** | Python 3.11+ |
| **Backend & Validation** | FastAPI, Pydantic v2 |
| **Agent Orchestration** | LangGraph (`1.3.x`), LangChain (`langchain-core`, `langchain-groq`) |
| **LLM Providers** | Groq for clarification and briefing, Sarvam V2 by default for research and reports |
| **Financial Data** | `yfinance` (primary quotes, statements, OHLCV, news), Finnhub (optional fallback) |
| **Data & Math** | `pandas`, Python `Decimal` |
| **Persistence (Planned Integration)** | SQLite (job & report persistence), In-memory JSON checkpoints for active sessions |
| **Frontend (Planned Integration)** | React, TypeScript, Vite |
| **Testing** | `pytest` (105+ offline/mocked regression & integration tests) |

### Configurable Role-Based Model Routing

Groq handles clarification and briefing. Set GROQ_API_KEY in backend/.env. The default intake model is openai/gpt-oss-120b with openai/gpt-oss-20b as the Groq fallback. Configure GROQ_INTAKE_MODEL and GROQ_INTAKE_FALLBACK when using Sarvam or direct DeepSeek for research. Set GROQ_INTAKE_FALLBACK to an empty value to disable fallback. The two roles have no FinPilot token ceiling. [Groq quotas](https://console.groq.com/docs/rate-limits), deadlines, call limits and bounded retries still apply.

Sarvam is the default for supervisor, specialist and report calls. Use one LLM_PROVIDER entry in backend/.env. Sarvam ignores legacy role IDs and AGENT_FALLBACK_MODEL. Configure reasoning effort and total completion tokens by overriding just the required stages.

```env
LLM_PROVIDER=sarvam
SARVAM_BASE_URL=https://api.sarvam.ai/v2
SARVAM_MODEL=deepseekv4.1-flash-1214
SARVAM_STAGES={}
SARVAM_ESCALATE_CONFLICTS=false
LLM_TIMEOUT_SECONDS=75
AGENT_TIMEOUT_SECONDS=120
WORKFLOW_TIMEOUT_SECONDS=480
```

Keep the key server-side. See backend/app/core/config.py for all stage defaults. Use a provider timeout that fits the configured agent deadline. Calls run on bounded worker threads with a shared HTTP pool. A single application retry loop handles transient Sarvam failures. POST /api/v1/analysis/jobs/{job_id}/cancel stops further admissions. A dispatched request can still finish and be billed.

Job usage includes invocations, totals and by_agent. Tool calls on model records count requested functions. Workflow tool_calls counts admitted tool executions. Sum input and output for provider tokens. Cached input and reasoning output are subsets. A missing cost or visible token count means the provider data was insufficient or the configured rates expired. See [Sarvam model pricing](https://docs.sarvam.ai/api/token-factory/models/deepseek-v4.1-flash-1214) before changing SARVAM_PRICE_UNTIL and the three INR rates. Measured tokens include Groq intake. Charged tokens track research reservations and usage. A mixed job can exceed 61,000 measured tokens. Use totals.known_cost_inr for the portion with available pricing.

For a separately authorized paid check, set SARVAM_LIVE_BUDGET_INR in the process environment and run `python scripts/verify_sarvam.py STAGE DIRECTORY` from backend. Use the same private directory for clarify, brief, specialist, parallel and full in that order. The local verification cap is an estimate and applies only to this script. Preserve spend.json across stages. Routine tests never require credits.

To use Groq for the entire workflow, select LLM_PROVIDER=groq. Only this profile uses LLM_MODEL and the legacy role overrides.

```env
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-20b

# Optional per-role overrides
SUPERVISOR_MODEL=openai/gpt-oss-120b
FUNDAMENTAL_MODEL=qwen/qwen3.8-27b
TECHNICAL_MODEL=qwen/qwen3.8-27b
NEWS_MODEL=qwen/qwen3.8-27b
VALUATION_MODEL=openai/gpt-oss-20b
RISK_MODEL=openai/gpt-oss-20b
REPORT_MODEL=                    # Inherits supervisor model by default
```

---

## Repository Structure

```text
FinPilot_GWC/
├── assets/                          # Architecture & workflow SVG diagrams
│   ├── banner.svg
│   ├── architecture.svg
│   ├── workflow.svg
│   ├── agents.svg
│   └── trust.svg
├── backend/
│   ├── app/
│   │   ├── api/v1/                  # FastAPI v1 analysis routes
│   │   ├── agents/                  # 9 agents + specialist_base, guardrails, report_summary
│   │   ├── core/                    # config.py, llm.py, execution.py
│   │   ├── models/                  # schemas.py, evidence.py
│   │   ├── persistence/             # database.py, jobs.py
│   │   ├── tools/                   # market_data, financial_data, technical_indicators, news_search, calculator, contracts
│   │   ├── workflow/                # graph.py, state.py, aggregation.py
│   │   └── main.py                  # FastAPI application entrypoint
│   ├── tests/                       # Unit, regression & LangGraph integration suites
│   ├── .env.example                 # Environment template (never commit .env)
│   └── requirements.txt
├── frontend/                        # Existing React + TypeScript + Vite UI (integrated next)
├── docs/vault/                      # Vault setup, testing and release checks
├── AGENTS.md
├── PROGRESS.md
└── README.md
```

---

Live research runs, phase outputs, private exports, local handoff notes and rollback archives stay on the developer's machine. The offline suites use curated examples in `backend/tests/fixtures/` and `frontend/tests/fixtures/`. The Apple handoff is the research portion of an earlier run with a fixture ID. The reader fixtures preserve a sample report and a partial Apple report. The Vault tests use the fictional documents in `FinPilot-Research-Vault-Prototype-Tests.zip`. Keep new private replay exports in `backend/tests/fixtures/exports/`.

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/Shebin2105/FinPilot_GWC.git
cd FinPilot_GWC
```

### 2. Set Up Python Environment

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r backend/requirements.txt
```

### 3. Configure Environment Variables

For a new checkout only, copy the example if backend/.env does not exist. Preserve existing local credentials.

```bash
cp -n backend/.env.example backend/.env
```

Key variables in `backend/.env`:
```env
LLM_PROVIDER=sarvam
SARVAM_MODEL=deepseekv4.1-flash-1214
SARVAM_API_KEY=your_sarvam_api_key_here
GROQ_API_KEY=your_groq_api_key_here
FINNHUB_API_KEY=your_finnhub_api_key_here   # Optional fallback
```

> **Security Note:** Never commit `backend/.env`. All API keys remain strictly server-side.

#### Optional filing sources and model configuration

Existing installations need a Groq key for model-backed intake. Other roles keep their selected provider. See [backend/.env.example](backend/.env.example)
for role mappings and stage settings. Check provider access before any paid verification.

- Yahoo supplies current statements, quotes and history. Finnhub provides optional US quote fallback and news.
- For US filings, set SEC_USER_AGENT to the application name and a real monitored contact email.
  Review the [SEC access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data).
  The adapter reads public issuer metadata, selected facts and limited current-report headings.
- For approved Indian consolidated results, follow [the local archive guide](backend/INDIA_RESULTS.md)
  and set INDIA_RESULTS_DIR to the private archive directory. Exchange downloading is manual.
- An empty setting disables the corresponding adapter. Dated filings are required for historical statement queries.
  Restart the backend after configuration changes. No migration of saved reports is required.

WORKFLOW_DATA_LIMIT bounds provider attempts. Research requests use each role's remaining tokens less estimated input and any space needed for that role's own final answer. The input estimate includes message framing and a safety margin for managed providers. Explicit lower stage limits still apply. Tool selection is capped at 1,200 tokens by default. The legacy SARVAM_TARGET_TOKENS setting no longer gates reviews or follow-ups.

WORKFLOW_TOKEN_BUDGET remains an emergency admission limit after intake. A lower operator limit or an input underestimate can cause a request to be refused. Provider-reported usage replaces each reservation, so an actual overrun is visible. Review role_tokens_before, estimated_input_tokens and granted_output_tokens on managed research invocations when diagnosing truncation.
See [verification and limitations](RESEARCH_QUALITY_REVIEW.md) for supported cases and outstanding checks.

### 4. Run the Test Suite

FinPilot v2 uses mocked LLM and financial API responses for fast, deterministic offline verification:

```bash
cd backend
python -m pytest -q
```

### 5. Start the FastAPI Server

```bash
cd backend
uvicorn app.main:app --reload
```

Verify the server is running by visiting:
- Health Check: `http://127.0.0.1:8000/health`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

---

## Sample Output Highlights

Every completed workflow produces two synchronized artifacts:
1. **Human-Readable PDF** — Executive brief covering business performance, trading, news, valuation, risks, and overall assessment, followed by deduplicated financial tables, dated observations, limitations, and clickable source citations.
2. **Structured JSON Companion** — Retains exact `Decimal` precision, full evidence registry, execution vs. research coverage metrics, token usage metadata, and supervisor decision logs for downstream API/UI rendering.

---

## Disclaimer

**FinPilot v2** is designed strictly for **financial research, analysis workflows, and educational decision support**. It does **not** execute automated trades, manage capital, or provide personalized investment advice. Market data depends on the coverage, freshness, and accuracy of upstream providers (`yfinance`, Finnhub).

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<div align="center">
  <sub>Built by <a href="https://github.com/Shebin2105">Shebin2105</a> · FinPilot v2</sub>
</div>

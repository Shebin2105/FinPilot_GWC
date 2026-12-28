FinPilot v2 — Project Instructions

Objective

Build a clean, tool-using multi-agent financial research backend from scratch. Keep the old FinPilot project untouched as a working reference. Reuse its React frontend only after the new backend is verified. FinPilot is for research and educational decision support, not automated trading.

Stack

Backend: Python, FastAPI, Pydantic.

Workflow: LangGraph (routing, parallel execution, typed state).

Specialists: LangChain (bounded tool-calling loops).

LLM provider: OpenAI preferred; Groq alternative. Configure provider and model via environment variables. GPT-6 Luna is the intended model subject to verified availability and compatibility; do not hardcode an unverified model ID.

Financial data: yfinance initially; additional sources and Finnhub fallback where justified.

Persistence: SQLite initially.

Frontend: Existing React, TypeScript and Vite application, integrated later.

Workflow

User Query → Clarification → Briefing → Supervisor → Five Parallel Specialists → Supervisor Review → Structured Aggregation → Report Generator → Final Report.

The supervisor may request targeted additional research within bounded limits. Specialists independently select tools and publish structured findings through shared state. Do not use unrestricted agent conversations.

Agent Responsibilities

Clarifier: Resolve ambiguous questions and requirements.

Briefing: Resolve company/ticker, objectives and shared research context.

Supervisor: Coordinate specialists, review completeness, manage bounded retries and targeted re-research.

Fundamental: Statements, earnings, growth and financial ratios.

Technical: Price movements, trends, volume and indicators.

News: Recent developments, sentiment and catalysts.

Valuation: Valuation models, multiples and assumptions.

Risk: Financial, operational, market and regulatory risks.

Report generator: Synthesize source-grounded research into a structured report.

Target Repository Structure

Create modules when their phase requires them; do not create empty placeholders for future phases.

FinPilot-v2/
├── backend/
│   ├── app/
│   │   ├── api/v1/
│   │   │   └── analysis.py
│   │   ├── agents/
│   │   │   ├── clarifier.py
│   │   │   ├── briefing.py
│   │   │   ├── supervisor.py
│   │   │   ├── fundamental.py
│   │   │   ├── technical.py
│   │   │   ├── news.py
│   │   │   ├── valuation.py
│   │   │   ├── risk.py
│   │   │   └── report_generator.py
│   │   ├── workflow/
│   │   │   ├── graph.py
│   │   │   ├── state.py
│   │   │   └── aggregation.py
│   │   ├── tools/
│   │   │   ├── market_data.py
│   │   │   ├── financial_data.py
│   │   │   ├── technical_indicators.py
│   │   │   ├── news_search.py
│   │   │   └── calculator.py
│   │   ├── models/
│   │   │   ├── schemas.py
│   │   │   └── evidence.py
│   │   ├── persistence/
│   │   │   ├── database.py
│   │   │   └── jobs.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── llm.py
│   │   └── main.py
│   ├── tests/
│   ├── .env
│   ├── .env.example
│   └── requirements.txt
├── frontend/           # Reuse later
├── .gitignore
├── AGENTS.md
├── PROGRESS.md
└── README.md

Add package initialization files where needed. Keep layout simple and avoid duplicating responsibilities.

Architecture Rules

Use deterministic Python for calculations and validation; never invent financial values.

Use Pydantic contracts for requests, briefs, specialist findings, claims, evidence and reports.

Preserve evidence IDs, source URLs, retrieval timestamps, units, financial periods, assumptions, conflicting evidence and unavailable-data flags.

Use typed LangGraph shared state with safe reducers for concurrent updates.

Bound tool calls, retries, timeouts, token budgets and supervisor review loops; handle partial failures.

Keep provider integration modular and API keys server-side. Never commit .env.

Prefer small structured messages over passing full conversations.

Keep aggregation replaceable so GWC can be integrated later without restructuring the graph.

Do not claim factual accuracy, speed, novelty or cost improvements without evidence.

Development Phases

Foundation: inspect the new workspace, verify dependencies, establish configuration and minimal backend, define Pydantic schemas and typed shared state. Test imports, schemas and health endpoint. No agent or financial tool implementation.

Financial tools and configurable LLM provider integration.

Clarification and briefing agents.

Five independent tool-using specialist agents.

Supervisor, LangGraph orchestration, concurrent execution and bounded review.

Structured aggregation and report generation.

FastAPI analysis endpoints and existing frontend integration.

SQLite persistence, testing and reliability improvements.

Deferred Features

Do not implement GWC/GWS, the Personal Vault or RAG, production authentication/deployment, or research benchmarking until explicitly approved.

Development Rules

Read PROGRESS.md before starting or resuming work.

Work only in the new FinPilot v2 repository; never delete or alter the old project.

Implement one phase at a time, with sequential substeps.

Inspect relevant files and check library compatibility before changing dependencies.

Prefer simple, maintainable code. Add only necessary files and dependencies.

Run relevant tests after each substep; use mocked LLM and API responses for routine tests.

Fix failures before moving on; report unresolved blockers honestly.

Keep requests, configuration and existing functionality stable across phases.

Update PROGRESS.md after meaningful changes with actual results, not assumed completion.

After each phase, report changed files, tests, remaining issues and next steps concisely. Wait for approval before starting the next phase.

## Persistent Project Context

- Read FINPILOT_CONTEXT.md for project architecture,
  objectives, requirements and development decisions.
- Read PROGRESS.md for current implementation status.
- Prioritize current source code and verified test
  results over historical project context.
- Inspect only files relevant to the current task.
- Update PROGRESS.md after significant implementations.
- Update FINPILOT_CONTEXT.md when long-term architectural
  decisions or project requirements change.
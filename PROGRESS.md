# FinPilot v2 Development Progress

Last updated: 2026-12-20

## Phase 1 — Project Foundation complete

- Inspected the new workspace. It is not currently a Git repository.
- Created a local Python 3.11 virtual environment and installed the Phase 1 dependencies.
- Added configuration, a FastAPI health endpoint, structured research and evidence schemas, and typed LangGraph state with list reducers for parallel updates.
- Added environment examples and ignored local secrets and virtual environments.
- Existing empty scaffolding remains from the initial structure request. Agent, tool, provider, persistence and analysis implementation is deferred.
- The model ID remains unset until a supported provider model is selected and verified.

## Verification

- Python 3.11.9.
- pip check: no broken requirements.
- Health endpoint and configuration smoke test: passed.
- Backend pytest: 3 passed, covering health, settings, evidence validation, serialization, and concurrent LangGraph updates.
- No live model or external financial-data calls were made.

## Phase 2 - Financial tools and Groq integration complete

- 2.1 — Groq initialization, binding and mocked function output passed.
- 2.2 — Quote fallback, invalid ticker and OHLCV tests passed.
- 2.3 — Annual and quarterly statement isolation and derived ratios passed.
- 2.4 — Indicator examples, short windows and missing observations passed.
- 2.5 — News normalization, date filtering and duplicate removal passed.
- 2.6 — Returns, ratios, multiples and explicit DCF assumptions passed.
- 2.7 — Seven LangChain tool schemas, evidence and error contracts passed.

- 2.8 - Full Phase 1 and 2 suite passed (37 tests). Ruff passed on changed Python files. pip check found no conflicts.

Tested with Python 3.11.9, langchain-groq 1.2.1, langchain-core 1.9.5, yfinance 1.9.0 and pandas 3.1.2.
Run ../.venv/Scripts/python.exe -m pytest -q from backend on Windows.
The seven LangChain tools are registered in app/tools/contracts.py. Tool data links to evidence by ID.
Groq uses function calling for typed responses. The example model is openai/gpt-oss-20b, available to the configured Groq account and verified with a live structured response.
2026-12-19 live checks: Yahoo AAPL quote succeeded. Groq configured llama-3.3-70b-versatile returned HTTP 404 model_not_found. The account model list included openai/gpt-oss-20b, and a live structured-output/tool-call request with that model succeeded. Finnhub profile and news both returned HTTP 401. Keys were not printed or modified. LLM_MODEL was updated to openai/gpt-oss-20b in the local .env and example file. Verify the Finnhub key/account before relying on fallback.
A live quote requires a regular session, zero reported delay and a timestamp within 60 seconds.
Yahoo news is limited to the returned recent feed. Finnhub coverage depends on endpoint access.
The caller timeout bounds waiting for Yahoo requests. An already running library call can finish in the background.

## Phase 3 — Clarification and briefing agents complete

- 3.1 — Verified Groq account models (2026-12-19): `openai/gpt-oss-20b` (131k ctx, 65k out), `openai/gpt-oss-120b` (131k ctx, 65k out), `qwen/qwen3.8-27b` (131k ctx, 16k out), plus safeguard/prompt-guard/whisper models. Added `get_role_llm` and `extract_token_usage` in `app/core/llm.py` while keeping `get_llm` and `role_models` backward-compatible. Updated `AGENT_OUTPUT_TOKENS` default from 1000 to 2000 because `openai/gpt-oss-20b` counts reasoning tokens toward output limits and truncated `BriefingDraft` JSON at 1000 tokens.
- 3.2 & 3.3 — Built `app/agents/clarifier.py` (`clarify_request`, `run_clarifier`) with structured output (`ClarifierDecision`), essential vs optional gaps, clear-request pass-through, multi-turn answer preservation, conflict detection, duplicate-question filtering, round limit enforcement, and deterministic prompt-injection blocking/fencing.
- 3.4 — Added `resolve_company` in `app/tools/market_data.py` reusing `fetch`/`Result`/Yahoo Finance (`yf.Search`) with Finnhub `search` fallback (`finnhub` updated to omit empty `symbol`). Registered `RESOLVE_COMPANY_TOOL` and `BRIEFING_TOOLS` in `app/tools/contracts.py` while keeping Phase 2 `TOOLS` at length 7.
- 3.5 — Built `app/agents/briefing.py` (`create_research_brief`, `run_briefing`) with a bounded LangChain tool-calling loop (`resolve_company`, `market_data`), session `tool_cache` reuse, deterministic anti-fabrication checks (blocks unverified/hallucinated tickers, overrides ambiguous multi-matches to `needs_clarification`, grounds company/exchange/currency in tool evidence), and guaranteed task coverage across all five specialists.
- 3.6 — Added reusable guardrails in `app/agents/guardrails.py` (secret redaction, prompt-injection detection & `<untrusted_*>` fencing, `AgentBudget` timeout/token/tool/repeat tracking, `tool_use_failed` classified as retryable `malformed_output`, allowlisted tool execution, structured logging without secrets). Extended `app/models/schemas.py` (`TokenUsage`, `AgentUsageRecord`, `CompanyCandidate`, `SpecialistTask`, defaulted fields on `Clarification` and `ResearchBrief`) and `app/workflow/state.py` (`usage`, `evidence` reduced lists).
- 3.7 — Added `backend/tests/test_phase3.py` (11 tests covering role config, clear/ambiguous/multi-turn/conflict/round-limit clarification, prompt injection in user and tool payloads, `resolve_company` + Finnhub fallback, ambiguous/invalid/fabricated tickers, allowlist/repeat/limit/cache/token-budget guardrails, malformed outputs, rate-limit fallback, and end-to-end clarification-to-briefing harness).

## Verification (Phase 3)

- Full integration audit fixes:
  - Replaced `operator.add` with `merge_evidence` reducer in `app/workflow/state.py` so concurrent/retried nodes cannot produce duplicate `evidence_id`s in `state["evidence"]` (which previously broke `FinalReport` uniqueness validation).
  - Tightened `ambiguous_candidates` check in `app/agents/briefing.py` so an LLM calling `market_data` on one candidate from a multi-match search without an explicit user ticker still triggers `needs_clarification`.
- Full mocked suite: 49 passed in sandbox (excluding loopback `TestClient` test) + `GET /health` verified outside sandbox = 50/50 passing.
- Live `StateGraph(ResearchState)` integration check (2026-12-19, `openai/gpt-oss-20b` + Yahoo Finance):
  - `clarifier` -> `briefing` -> parallel nodes (`fundamental`, `risk`): `AAPL` / `Apple Inc.` / `NasdaqGS` / `USD`, all 5 specialists, 0 errors, `evidence count: 2 | unique: 2`, `FinalReport` validation passed directly on raw `state["evidence"]` and round-tripped JSON cleanly.
  - `clarifier` usage: 979 tokens; `briefing` usage: 5101 tokens, 1 tool call.
  - `resolve_company("Delta")` returned 5 distinct matches (`DAL`, `2308.TW`, `SDE.TO`, `DELTA.BK`, `DLTA.JK`), 0 errors.
  - `GET /health` returned `{'status': 'ok'}`.
- Note: `finnhub_key_set: True` in local `.env` (verify key access before relying on fallback, as Phase 2 recorded HTTP 401). `ruff` is not installed in `.venv`.

## Phase 4 — Five independent tool-using specialist agents complete

- 4.1 — Extended `app/core/config.py`, `app/core/llm.py`, and `.env.example` with role-specific specialist model settings (`FUNDAMENTAL_MODEL`, `TECHNICAL_MODEL`, `NEWS_MODEL`, `VALUATION_MODEL`, `RISK_MODEL`, all blank-inheriting `LLM_MODEL`) and specialist budget defaults (`SPECIALIST_TOKEN_BUDGET=6000`, `SPECIALIST_OUTPUT_TOKENS=2000`, `SPECIALIST_TOOL_LIMIT=5`). Added shared runner `app/agents/specialist_base.py` with thread-safe `SessionToolCache`, deterministic core-tool prefetching, bounded follow-up LangChain tool loop, valid JSON compaction with `evidence_id` placed first, prompt-injection filtering across provider text (including `headline`), deterministic claim/evidence-ID grounding, and evidence retention pruning for large feeds.
- 4.2–4.6 — Implemented all five independent specialists returning validated `SpecialistOutput` and LangGraph-compatible state updates:
  - `app/agents/fundamental.py` (`market_data`, `financial_data`, `financial_metric`)
  - `app/agents/technical.py` (`market_data`, `historical_prices`, `technical_indicators`, `financial_metric`)
  - `app/agents/news.py` (`market_data`, `news_search`; single LLM call with both tools prefetched)
  - `app/agents/valuation.py` (`market_data`, `financial_data`, `financial_metric`, `dcf`)
  - `app/agents/risk.py` (`market_data`, `financial_data`, `historical_prices`, `news_search`, `financial_metric`)
- 4.7 — Added `backend/tests/test_phase4.py` covering role routing, window sizing, all 5 specialists + follow-up tool calls, invalid/missing brief gating, allowlist blocking, prompt-injection filtering, fabricated `evidence_id` dropping, rate-limit failures, and concurrent 5-specialist `StateGraph(ResearchState)` execution with shared `SessionToolCache` and `merge_evidence` deduplication.

## Verification (Phase 4)

- Full mocked suite: 54 passed in sandbox (4.69s, excluding loopback `TestClient` test unchanged since Phase 3 pass).
- Minimal live smoke check (2026-12-19, `openai/gpt-oss-20b`, Yahoo Finance + Finnhub, shared `SessionToolCache`):
  - Initial run caught 2 root causes: (a) `financial_data` dict statements (6.7k chars/yr) got sliced mid-JSON dropping `evidence_id`, and (b) Finnhub returned 349 news items using `headline` field + `specialist_output_tokens=1400` truncated JSON. Fixed by structured per-row compaction with `evidence_id` first, key financial line filtering, `headline` support, retaining only referenced/brief evidence on large feeds, and raising `specialist_output_tokens` to 2000.
  - Re-run: `news` -> `partial`, 2 grounded claims, 2 evidence items (down from 350), 0 errors, 2497 tokens, 1 LLM call, 4.17s. `fundamental` -> `partial`, 2 grounded claims, 6 evidence items, 0 errors, 5038 tokens, 2 LLM calls, 1 tool call (reused cached `market_data`), 4.06s.

## Phase 4 review fixes

- Briefing and specialists enforce the requested ticker and date. Historical runs retain eligible quotes and news, and omit financial statements whose publication date cannot be verified by the cutoff.
- Specialists validate calculator operands against eligible observations shown to the model. Calculated claims use the returned value and unit, carry source evidence IDs, and identify DCF inputs as scenario assumptions.
- Prompt packing retains complete JSON records, and specialist claims can cite only evidence shown in the packed prompt. Briefing and specialists share a session cache that coalesces concurrent fetches for the same key.
- The full suite passed with 60 tests, including the health endpoint, a seven-agent mocked graph, and cutoff, calculator, and cache regression checks. `pip check` found no broken requirements. This follow-up used mocked providers.
- The pre-change source files are preserved in `.phase4-rollback-20261220-000305.zip`. The two modules added after that snapshot are `backend/app/agents/research_tools.py` and `backend/app/agents/calculation_sources.py`.

## Phase 5 — Supervisor and LangGraph orchestration

- Implemented `ResearchWorkflow().session().start(request)` and `session.resume(answers)` in `backend/app/workflow/graph.py`. The graph runs clarification, briefing, planning, dependency-ready specialist waves, supervisor review and targeted follow-up. It returns typed reviewed findings, evidence, unresolved issues, decision summaries, task and attempt history, usage and events. The in-memory checkpoint stores Pydantic records in JSON mode to preserve typed source URLs on resume.
- Clear requirements use deterministic planning and an explicitly requested, verified ticker can be briefed without another model call. The supervisor uses a structured Groq plan for more involved scope and a compact contextual review when the findings warrant it. A deterministic think tool records a decision summary without an additional model request.
- Specialists reuse the Phase 4 tool loops and share eligible tool results. Dependency and follow-up assignments carry selected peer findings with evidence references. The graph preserves failed and superseded attempts, holds unresolved source conflicts open, and reassigns only eligible specialists.
- Default bounds are three concurrent specialists, two concurrent Groq calls, six model attempts per agent, 32 workflow LLM admissions, 48 tool admissions, a 120,000-token workflow budget and 180 seconds of active research time. Two supervisor review rounds and up to three targeted follow-ups are allowed, with at most one retry per specialist. Human response time is excluded. The shared gate uses conservative token reservations and reconciles them against provider usage. Local prompt token counts are estimated. Timed-out library calls may unwind in the background.
- Verified LangGraph 1.3.5 and added 11 mocked integration tests for concurrency, selective routing, clarification, dependencies, conflicting evidence, targeted retries, partial failures, provider errors, deadlines and budget termination. The backend suite passed 71 tests and `pip check` reported no broken requirements.
- Live limited AAPL news research on Groq `openai/gpt-oss-20b` returned partial results with four claims, three evidence records and explicit gaps. The verified-ticker briefing used zero model calls. Structured supervisor review recovered from one malformed response. A separate live planning probe hit the Groq rate limit and used the deterministic plan. Live coverage was limited to the News path.

### Phase 5 final verification — 2026-12-20

- The backend suite passed **73 tests**, including **12 Phase 5 integration tests**, and `pip check` found no broken requirements. Coverage includes clear and ambiguous requests, clarification resume, all five specialists and narrow routing, concurrent merges, task dependencies, conflicts and targeted reruns, isolated failures, rate limits and timeouts, invalid citations, budget exhaustion, and blocking a repeat call after a specialist observes new tool evidence.
- The graph runs Clarify → Brief → Plan → Schedule → Research → Review → Reviewed Research. Clarification can pause and resume. Research waves and targeted follow-ups return to the scheduler and review.
- Groq listed `openai/gpt-oss-20b` as available. All eight roles inherited that model during verification. Role overrides and fallback selection passed mocked checks. The workspace's dedicated stronger-model and fallback settings remain blank. Current defaults retain the limits documented above.
- The comprehensive live AAPL run dispatched all five specialists and issued three targeted retries across two reviews. It finished with a partial handoff containing four News claims and two evidence records. The handoff passed JSON round-trip validation. Groq rate limits and timeouts blocked the other specialists. The narrow Technical run also hit Groq rate limits and returned zero claims.
- A final narrow News run tried the catalog-verified `openai/gpt-oss-120b` fallback without changing local settings. It returned four claims with three evidence records and passed handoff validation. The targeted retry hit rate limits and malformed model responses, so the result remained partial. Live execution and handoff are verified with usable findings. A live run classified as complete remains outstanding.
- The aggregation boundary is `ReviewedResearch`. The contract validates claim, gap and conflict references. Evidence includes source locators and retrieval times, with publication times, units and financial periods when available. Numeric tools use deterministic calculations. Model-written conclusions still depend on the quality and interpretation of available sources. Conflicts remain visible for downstream treatment, and token admission is estimated before provider usage is available.
- The verification checked secret redaction in agent logs. Git ignores local environment files, the virtual environment, caches and the Phase 4 rollback archive. This workspace was initialized as a local Git repository for the first project commit.

### Phase 5 live-run fixes

- Reproduced the missing statement values with the installed `yfinance` API. The financial adapter now requests the formatted statement labels that its metric lookups and evidence compaction expect. A regression test runs the installed provider methods over realistic raw labels without contacting Yahoo.
- Specialists request calculations by evidence ID and field. FinPilot resolves the exact numeric inputs and checks period and currency compatibility before invoking the calculator. The technical lookback now honors numeric horizons such as 12 months within the existing one-year limit.
- The specialist runner reserves tokens for the structured findings response, shrinks the evidence prompt if needed, and distinguishes agent budget failures from workflow admission failures. Malformed specialist responses can retry in JSON mode. If synthesis still fails because of malformed output or budget limits, the runner can return verified observations as a partial result. A fallback-only retry preserves an earlier usable synthesis.
- Offline verification passed **82 tests**. `pip check` found no broken requirements.

- The subsequent live AAPL run exercised the fixes and returned **18 claims and 8 evidence records** across four specialists. Technical completed. Risk returned a provider error, and the overall result remained partial. The output is saved under `live-research-output/aapl-phase5-20261219-194615Z.md` and its JSON counterpart.
- On December 20, the Groq account catalog confirmed Qwen 3.8 27B and both GPT-OSS models. Local role settings now use Qwen for Fundamental and Risk, GPT-OSS 120B for Valuation and Supervisor, and GPT-OSS 20B for Clarifier, Briefing, Technical, and News. The account catalog returned no Llama chat model. The new model profile was checked against the catalog and local settings.
- The latest local model profile uses GPT-OSS 120B for Supervisor, GPT-OSS 20B for Clarifier, Briefing, Valuation, and Risk, and Qwen 3.8 27B for Fundamental, Technical, and News. Local settings resolved to these assignments. All three support application tool calls. Groq's native browser search is available on both GPT-OSS models, and Qwen can call an application-provided search tool. FinPilot's News tool currently retrieves Yahoo Finance and optional Finnhub company news.

## Phase 6 — Structured aggregation and report generation

- `app/workflow/aggregation.py` now converts reviewed research into a validated evidence registry and specialist groups with their research objectives. It deduplicates exact evidence, tracks aliases, and preserves gaps, assumptions, failed specialists and conflicts.
- `app/agents/report_generator.py` now builds a report from structured facts and attributed specialist interpretations. The model selects highlights and supported relationships from bounded references. Application code renders the executive summary, company and objectives, relevant specialist sections, cross-specialist findings, qualified outlook, limitations and sources. Reports include verified financial tables and dated chart data where available.
- `app/models/evidence.py`, `app/models/schemas.py` and the financial, price and indicator tools now carry typed numerical observations. The report checks values, units, periods and evidence IDs, recalculates calculator results and DCF scenarios, and flags upstream numerical prose that lacks structured support. Distinct observations and unresolved disagreements stay visible.
- `app/workflow/graph.py` and `app/workflow/state.py` now route reviewed research through aggregation, report generation and validation. One correction round is allowed. A deterministic report remains available when model output cannot be validated or the model budget is exhausted. `app/core/config.py`, `app/core/llm.py`, `app/agents/guardrails.py` and `backend/.env.example` add the report role, model and budget settings. The report role inherits the supervisor model by default.
- **93 tests passed**, including 11 Phase 6 tests in `backend/tests/test_phase6.py`. The full mocked workflow produced a validated five-specialist report. `pip check` found no broken requirements.
- The final live Groq synthesis used `openai/gpt-oss-120b` on a synthetic handoff and produced a validated report with three insights in **one call**, using **1,528 measured tokens** and **1.89 seconds** of report-agent latency. Earlier report-only probes exercised the deterministic fallback, including a replay of the saved partial AAPL handoff. The live check did not rerun the five specialists.
- Samples are in `phase6-output/finpilot-sample.md` and `phase6-output/finpilot-live-synthesis.md`, with JSON counterparts. Older handoffs without serialized numerical observations can have sparse financial tables. Citation validation confirms provenance and structured values, and qualitative source support still requires judgment.

## Phase 6 follow-up — Research quality and reliability

- The report selector previously chose references and generic relationship labels. Numerical prose was dropped as a whole, shared data appeared in multiple sections, and qualitative review sometimes treated an opinion or a difference in time horizons as a conflict. The first comprehensive run also showed that model rate refusals consumed conservative token reservations and left insufficient room for report synthesis.
- `app/models/evidence.py`, `app/models/schemas.py`, `app/agents/specialist_base.py` and `app/workflow/aggregation.py` preserve dated observations, specialist implications, uncertainties, risk severity, assumptions and provenance. Exact duplicate claims are collapsed. Validated arithmetic compares compatible periods and units, flags inconsistent observations, and omits relative growth where a zero or negative baseline would make it misleading. Tool updates in `financial_data.py`, `market_data.py`, `technical_indicators.py` and `research_tools.py` retain more statement, quote and technical fields and remove out-of-scope quote metrics.
- `app/agents/report_generator.py` writes cited analytical paragraphs in a bounded call and uses verified figures for tables, period comparisons and hypothetical DCF discount-rate sensitivity. Tables have a single display section for shared metrics. The report retains valid paragraphs when a separate paragraph fails validation and can explain supported technical, news and cross-specialist findings in Python. Coverage records requested objectives, covered and incomplete areas, missing metrics, rejected claims, conflicts and report validation.
- `app/agents/supervisor.py` reviews typed figures, requested metrics, currency and reporting periods. It distinguishes time horizons and forecasts from observed conflicts, keeps missing source coverage visible, and targets affected specialists. `app/workflow/graph.py` and `state.py` track execution completion separately from research coverage and attach the gap that triggered each follow-up.
- `app/core/execution.py`, `core/llm.py` and `agents/guardrails.py` isolate rate-limit cooldowns by model, release conservative reservations after explicit provider refusal, and reserve part of the existing workflow allowance for the report. The report can shrink context to fit remaining workflow tokens. Groq JSON validation failures reach the existing bounded repair path. The GPT-OSS writer uses low reasoning effort within the existing output budget.
- **101 backend tests passed**, and `pip check` reported no broken requirements. `tests/test_phase6.py`, `test_phase4.py` and `test_llm.py` exercise realistic synthetic statements, price history, momentum, company news, valuation and risk, including evidence rejection, incompatible periods, targeted review, report budget isolation and SDK configuration. The synthetic report has five specialist sections, seven analytical paragraphs, 20 metrics and seven comparisons.
- One fresh comprehensive AAPL run dispatched all five specialists and finished with **partial research in 53.10 seconds**. It recorded **13 workflow-admitted LLM attempts, five tool executions and 15,417 provider-reported tokens**. Measured tokens by role were Clarifier 1,421, Supervisor 6,662, Fundamental 4,200 and News 3,134. Other roles returned no usage metadata. Internal accounting before the follow-up fixes charged 113,661 tokens, which includes reservations and is not provider-reported usage. The original fallback report retained 57 metrics and 35 comparisons. The JSON audit retains the attempts, timings, supervisor decisions and evidence.
- A targeted Groq replay of the saved live handoff validated in **one model attempt using 3,279 provider-reported tokens in 1.97 seconds**. Four analytical paragraphs passed model validation. The renderer supplied three evidence-linked explanations after rejecting the remaining drafts. Research remains partial because source coverage and some specialist synthesis were limited. The final full workflow after the replay fixes was verified with mocks. Qualitative source support still requires judgment, and the report depends on the available Yahoo Finance and Finnhub coverage.
- The revised live report is `phase6-output/aapl-phase6-quality-reviewed.md` and the full run trace is `phase6-output/aapl-phase6-quality-20261220-184414Z.json`. The synthetic sample is `phase6-output/finpilot-sample.md`.

## Phase 6 final refinement — Executive summary and financial checks

- `app/agents/report_summary.py`, `report_generator.py`, and `models/schemas.py` now provide a structured executive brief for business performance, trading, news, valuation, risks and the overall assessment. Comparable values, fiscal dates and changes are formatted for readers while JSON retains the original Decimal precision. The report presents execution completion and research completeness separately.
- `tools/market_data.py`, `tools/financial_data.py`, `tools/technical_indicators.py` and `models/evidence.py` distinguish quote snapshots, session closes, source observations and derived values. The report flags a same-session, same-currency close disagreement of at least 1% and identifies stale quotes. History excludes out-of-range bars, conflicting duplicate sessions, weekday mismatches for recognized exchanges, and unconfirmed current-session closes. Holidays depend on the exchange data returned by the provider. Financial citations link to statement tabs and carry fiscal periods. Derived ratios retain and validate their operands, and calculator results cite their source fields and records.
- `agents/valuation.py`, `agents/calculation_sources.py`, `agents/specialist_base.py` and `tools/contracts.py` distinguish enterprise value from unlevered cash flow discounted at WACC, and equity value from equity cash flow discounted at cost of equity. The report displays a scenario's assumptions once and requires a compatible basis before any quoted price or equity comparison. Legacy scenarios with an unspecified cash-flow basis display as unclassified.
- The report explains RSI, MACD and volume windows separately from longer price history, tracks financial, business, market, operational and regulatory risk coverage, and keeps verified risk inputs available when the specialist fails. Cross-specialist synthesis connects dated cash flow and debt changes while preserving uncertainty about the cause and future obligations.
- **105 regression tests passed** and `pip check` found no broken requirements. Regression cases include unfinished sessions, close mismatches, preservation of exact decimals, valuation basis, cited operands and recovery of risk evidence across sections. The local rollback archive `.phase6-rollback-20261220-190113Z.zip` passed its integrity check.
- The single comprehensive live run on AAPL finished in **49.44 seconds**, using **24,831 provider-reported tokens**, **15 workflow-admitted LLM attempts** and **five tool executions**. The workflow completed with **partial research**. Yahoo/Finnhub data and Groq rate limits affected News and Risk, and Groq limited the report model. The deterministic report passed schema and citation-reference validation with **71 metrics** and six executive findings. The final presentation was rendered from the saved handoff without a second live run. The raw audit retains the original execution and usage.
- The reviewed deliverables are `phase6-output/aapl-phase6-final-20261220-190902Z.md`, its structured `-report.json` companion and the full execution trace `phase6-output/aapl-phase6-final-20261220-190902Z.json`. `phase6-output/finpilot-sample.md` uses labeled synthetic data, including an enterprise-value DCF scenario.

## Phase 6 report patch — Claude summary integration

- Applied the supplied report patch and added its seven summary tests. Updated integration assertions for the takeaway-first layout and consolidated comparisons. Added a regression test after live feed results included unrelated headlines in the executive summary. The summary now requires a company or ticker mention before highlighting a feed headline.
- **113 backend tests passed**, and `pip check` found no dependency conflicts.
- The live AAPL run completed in **37.36 seconds**, using **21,310 provider-reported tokens**, 13 model attempts and five tool calls. Groq limits left research partial and the deterministic fallback produced **71 validated metrics**. Regenerated the final summary from that run's evidence after tightening headline selection.
- The live report and structured output are `phase6-output/aapl-claude-20261221-165325Z.md` and its JSON companion. The pre-patch report-source backup is `.phase6-rollback-claude-20261221-164927Z.zip`.

## Phase 7 — Frontend and API integration

- FastAPI exposes health plus job creation, status, clarification, events and report retrieval under `/api/v1`. Research runs off the HTTP request thread with bounded in-memory admission, idempotent submissions and live graph events. The report response includes backend-calculated DCF sensitivity when available. Jobs are process-local and expire from the retained history or disappear on restart.
- The React and Vite workspace includes Home, New Analysis, Research Reports, Report Details, Research Vault and Profile & Settings. It uses the existing browser report storage key to preserve legacy entries. Analysis supports clarification and reconnection to a running job, and the report includes evidence links, charts sourced from saved observations, financial tables, browser PDF export and JSON download. The Vault presents the planned scope. Currency preferences are local and the report displays the source currency.
- Local development uses `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` from `backend` and `npm run dev` from `frontend` after dependency installation. Vite proxies `/api` to FastAPI. The API contract is available at `http://127.0.0.1:8000/docs`.
- Chrome checked the home page at 1440, 1024 and 390 pixels and the report at desktop and mobile widths. It exercised navigation, the live job and report retrieval, browser-local history and PDF printing. The explicit-ticker AAPL browser run produced a **partial**, validated fallback report in **50.77 seconds** with 49 progress events and 71 metrics. Rate limits and malformed model output reduced coverage. Earlier free-text attempts stopped at provider connection errors during briefing.
- **116 backend tests passed**, including the Phase 7 API tests for idempotency, clarification, progress, report retrieval and scenario sensitivity. Frontend lint, TypeScript checks and the production build passed. `pip check` found no dependency conflicts.
- Live report artifacts are `phase7-output/aapl-live-report.json` and `phase7-output/aapl-live-report.pdf`. Chart coverage depends on the dated observations available in the research report. Browser Save as PDF uses the operating system print dialog.

## Phase 7 follow-up — Clarification and report readability

- Requests with an obvious missing company pause for a ticker before a provider call. A missing essential company cannot pass through simply because the model omitted a clarification question. Named, focused requests still route to the relevant specialists.
- The activity panel shows reviewed findings separately from failed attempts. A provider rate limit no longer schedules an immediate supervisor follow-up for that specialist. Provider diagnostics remain available behind a short, readable status message.
- Reports label trading prices as observed market quotes and explicitly indicate when fair value is unavailable. A sourced annual P/E can be calculated from compatible dated market and financial evidence. Risk now includes net debt and net debt relative to positive EBITDA where the same statement provides the inputs.
- Calculation inputs use compact amounts with exact values preserved and group behind a single section control. Empty assumptions are hidden, duplicate limitation reasons are grouped, and original source references remain available.
- **118 backend tests passed**, along with frontend lint and the production build. Chrome verified the updated valuation and risk display on the saved Apple report. This follow-up did not make a new live provider request.

## Phase 7 follow-up — Provider-limited research

- Rate-limited specialists can retain verified statement, price, indicator and company-news observations when interpretation is unavailable. Source support and analysis completeness remain distinct.
- Supervisor review sees available tool evidence even when the specialist did not cite it. Expected exclusions of unfinished daily closes stay out of the gap list when completed history was returned. The report drops out-of-scope historical field gaps and avoids rejection notices for deterministic observations that already appear as sourced data.
- The frontend groups research gaps by specialist and keeps data and validation notes in a separate disclosure. **119 backend tests passed**, and frontend lint and build passed. Verification used mocked provider failures and did not consume live provider quota.

## Phase 7 follow-up — Financial research workspace redesign

- The report has a compact company and market snapshot, cited executive findings, financial performance charts, comparative statements, trading indicators, dated developments, valuation, risk, synthesis and an evidence drawer. A saved-report comparison uses compatible measures. The redesigned activity timeline groups actual tool use and separates research coverage from workflow completion.
- The home dashboard uses cached quotes, completed-session sparklines, ticker search, a browser-local watchlist and dated news. Historical market data and scenario sensitivity use bounded FastAPI endpoints and deterministic calculations. No dependencies or model calls were added for this redesign.
- New reports can display completed sessions from their saved OHLCV evidence. Earlier reports continue to use their available dated observations. Segment and peer data, historical multiples and intrinsic value depend on the evidence available in each report. The Apple export retains the coverage limitations from its saved research run.
- **122 backend tests passed**. Frontend lint, TypeScript and the production build passed. `pip check` reported no dependency conflicts. A live Yahoo smoke check returned an Apple quote, a 22-point sparkline and 250 completed sessions. It used no Groq calls.
- Chrome verified a saved Apple report at 1440, 1024 and 390 pixels, including financial statements, the evidence drawer and PDF export. A synthetic fixture verified market search, switching price charts and the 25-cell sensitivity grid. The nine-page export is `phase7-output/aapl-redesigned-report.pdf`.

## Next step

Phase 8 covers durable SQLite job and report persistence and further reliability work. It awaits approval.

# FinPilot research quality review | 23 December 2026

## Release decision

The offline build passed. Real source coverage, live model quality, cost and production latency remain unverified. The existing local credentials and jobs were untouched. No paid runs, private report uploads, commits or deployments.

| Gate | Verdict | What it covers |
| --- | --- | --- |
| P0 A collection | Verified offline | Real provider tool wrappers, SEC HTTP fixtures and approved-directory Indian XML through FastAPI. Live SEC contact and Indian archive still needed. |
| P0 B eligibility | Partial | Filing date, fiscal period, compatible units, listing, original labels and inputs, amended records and exchange sessions tested. No comprehensive global calendar or point-in-time archive for all providers. |
| P0 C calculations | Partial | Verified margins, annual returns, liquidity, cash flow, technical and market risk measures, annual EPS multiple and DCF safeguards. No automatic unsupported enterprise-to-equity bridge or peer estimates. |
| P0 D orchestration | Verified for tested scenarios | Evidence checklist, bounded retries, concurrency, conflict handling, repair and publication checks. Free-text intent and qualitative entailment still need review. |
| P1 A providers | Verified offline | Sarvam default preserved. Explicit direct DeepSeek and Groq profiles, separate credentials, stage policy, multi-turn tools, validation, retries and usage. No live model comparison. |
| P1 B reporting | Partial | Coverage, period comparisons, filing provenance, risk explanations, interactive citations and print tested. Saved partial findings stay partial. Full editorial and PDF page-by-page review remains open. |

## Workflow

~~~text
Request -> clarification / bounded resume -> verified briefing -> plan and evidence requirements
  -> parallel independent specialists, shared job cache and limits
     -> Yahoo quotes, statements and prices / optional Finnhub news and US quote fallback
     -> missing statement fields, explicit filings or historical cutoff
        -> US ticker and venue -> CIK -> submissions -> Company Facts
        -> Indian listing -> operator manifest -> pinned consolidated XBRL
     -> missing issuer development -> eligible SEC 8-K heading
     -> local calculations and bounded tool turns
  -> supervisor inventory and conflicts -> targeted assignments while useful and affordable
  -> aggregation -> eligible metrics and comparisons -> structured narrative or deterministic fallback
  -> publication checks -> API snapshot -> report, citation inspector and print
~~~

## Setup and policy

Startup commands remain in README.md. Use the existing backend/.env privately. Restart the backend after changing it. No database or saved-report migration. New metadata and checklist fields are additive. Existing jobs remain process-local.

- The verified local configuration has Sarvam and Finnhub credentials present. No credentials were validated over the network. SEC_USER_AGENT, INDIA_RESULTS_DIR and the direct DeepSeek key were unset. Yahoo and optional Finnhub remain available without the new adapters.
- US activation requires a real descriptive application name and monitored email in SEC_USER_AGENT. No SEC API key. Follow [EDGAR interfaces](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) and [access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data). Exact supported Nasdaq/NYSE listing required. Only selected US-GAAP concepts, compatible contexts and narrowly allowed visible event headings. A filing heading establishes publication only. No arbitrary URLs, redirects or external search. Five starts per second per process, shared in-flight access, 120-second successful and 10-second negative cache. Coordinate separately before multi-process deployment.
- Indian activation requires an operator-approved private archive. Follow [the import guide](backend/INDIA_RESULTS.md) and [NSE XBRL resources](https://www.nseindia.com/static/companies-listing/xbrl-information). Match .NS or .BO listing, venue, issuer, taxonomy, digest, INR, consolidated context, period and publication. Manual acquisition only. Taxonomy download timed out during investigation. A live version and the operator's permission to store it must be checked. Synthetic instances prove parser behavior only.
- Date-only publications enter on the following day. Dated timestamps use UTC cutoff dates. Current Yahoo statements can lack release dates and are excluded from historical statement work. Quarterly and annual coverage screens use 155 and 475 days respectively. Annual comparisons allow 350-380 days and sequential quarters 80-105. This is a recency screen, not a guarantee the latest filing was found. No inference of quarterly flows from a cumulative balance or EPS. Compatible fiscal YTD operating cash flow can be differenced with both source filings retained.
- Comparable final closes differing by at least 1% are flagged. Different currencies, intraday snapshots and unconfirmed closes cannot substantiate a same-close discrepancy. Calendar coverage is bounded to implemented 2025-26 NYSE/Nasdaq and NSE rules. See [NYSE](https://www.nyse.com/trade/hours-calendars) and [NSE circular](https://archives.nseindia.com/content/circulars/CMTR71775.pdf). BSE and other unsupported dates remain unconfirmed. Corporate action attribution and complete multi-year histories are unavailable.
- WORKFLOW_DATA_LIMIT defaults to 40 provider attempts per job, distinct from 48 tool and 32 model admissions. SDK internals may perform additional HTTP exchanges. Session tool cache expiry is 180 seconds with shorter empty-result caching. Historical cutoffs are screened even on reuse. Three specialist workers, two concurrent model slots, two reviews, up to three follow-ups, 360 seconds and 120000 hard admission tokens by default. Environment values override defaults.
- SARVAM_TARGET_TOKENS=60000 is a soft managed-provider review target. Follow-up planning allows 6000 tokens per proposed role and 7500 for reporting. The initial wave and final report can exceed that estimate. No demonstrated 50-60k live outcome. Low effort by default for clarification, briefing, planning, review, fundamental, valuation, risk and report. Routine technical, news, tool selection and repair default to none. Conflict and actual valuation scenarios can escalate.
- LLM_PROVIDER=sarvam uses SARVAM_MODEL for every role. Direct DeepSeek requires LLM_PROVIDER=deepseek and DEEPSEEK_API_KEY. DEEPSEEK_MODEL=deepseek-flash is inherited unless DEEPSEEK_ROLE_MODELS overrides a role. The commented mixed example in backend/.env.example assigns deepseek-v4-pro to supervisor, fundamental, risk, valuation and report. Use DEEPSEEK_STAGES for per-stage overrides. Groq remains an explicit separate profile. Recheck [model availability and rates](https://api-docs.deepseek.com/quick_start/pricing/), [JSON](https://api-docs.deepseek.com/guides/json_mode/), [thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/) and [rate limits](https://api-docs.deepseek.com/quick_start/rate_limit/) before use. No cross-provider fallback. Sarvam INR estimates do not price direct DeepSeek.

## Verification and evidence

All values below except saved-report identifiers are synthetic test observations or local test measurements.

| Reproducer | Fix and checks | Observed outcome |
| --- | --- | --- |
| Quarterly revenue, unrelated profile gaps | test_research_quality.py, real job creation and report retrieval with mocked transports | Same two malformed-draft cases went from 0/2 to 2/2 complete, 2 to 1 fundamental attempts, 9 to 4 mock model calls each, 2 to 2 tool admissions. No second specialist needed. |
| Missing or incompatible reporting currency | test_research_quality.py, test_sec.py | Two of two incomplete cases trigger three SEC requests each, no repeat on warm replay. Compatible complete case uses zero SEC calls. |
| Stale or future information, amendments, identity | test_sec.py, test_india_results.py, test_sessions.py, test_phase6.py | Historical ACME retains USD 110M, excludes later USD 108M amendment. Date-only Indian results require a later cutoff. Wrong listing, basis and fiscal context rejected. |
| Crowded headlines, injection, unsafe links | test_research_quality.py, test_sec.py | One eligible 8-K retained ahead of 50 other headlines. Hidden text and injected headlines excluded. |
| Wrong quarterly comparison or risk request | test_research_quality.py, test_quality_calculations.py | Prior-year quarter survives compaction. Sequential and annual changes use different pairs. Cached price path has zero second stock downloads. Standalone volatility and drawdown requests use two tools. |
| Incompatible calculations | test_quality_calculations.py, test_research_quality.py, test_phase6.py | Same-period USD 12M operating cash less 5M spending gives 7M free cash flow. Mismatched starts withhold the calculation. No annual P/E across share classes. |
| Concurrency, interrupted work, conflict, timeout, 429 and low budget | test_phase5.py, test_phase6.py, test_sarvam_migration.py, test_deepseek.py | Five-role execution, targeted recovery, preservation of earlier findings, bounded failure and separate usage accounting pass. |
| Model or citation failure | test_phase6.py, test_research_quality.py, terminal.test.mjs | Both valid regional drafts succeeded without repair. Both deliberate invalid drafts preserved the observations after one repair and deterministic fallback. |

### Report examples and measurements

Before, an optional quote gap made the narrow quarterly result partial. After, both regional snapshots show "1 of 1 essential objectives supported" with a direct link to the filing. ACME's Sep 30 revenue was USD 110M, up from USD 103M in June. The source is synthetic Form 10-Q accession 0000012345-25-000002, published November 5 before the November 10 cutoff. Net income of USD 20M divided by revenue gives 18.18% margin. The Indian example shows INR 110M for June 30 and withholds growth for lack of an earlier comparison. An observed quote alone cannot establish fair value.

| Mock API job | Published figures / claims / evidence | Model / tool / data attempts | Errors / repairs | Mock tokens | Local job seconds |
| --- | --- | --- | --- | --- | --- |
| ACME valid | 18 / 1 / 4 | 3 / 2 / 4 | 0 / 0 | 210 | 0.469 |
| EXAMPLE.NS valid | 3 / 1 / 2 | 3 / 2 / 1 | 0 / 0 | 210 | 0.062 |
| ACME deliberately malformed | 18 / 1 / 4 | 4 / 2 / 4 | 2 / 1 | 280 | 0.485 |
| EXAMPLE.NS deliberately malformed | 3 / 1 / 2 | 4 / 2 / 1 | 2 / 1 | 280 | 0.063 |

Each run had one completed specialist, one supported essential and zero tool cache hits. Mock tokens come from the test double. Data attempts include one Yahoo profile lookup plus three SEC HTTP calls for ACME. Indian archive access is local. No comparable earlier latency or paid token baseline was recorded. The separate five-role fixture had 5/5 sections complete, 4/4 modeled objectives, 23 metrics, 6 claims and 7 evidence records. Across the five snapshots, 65/65 metrics and 10/10 claims resolved their evidence references. This checks reference integrity. Semantic accuracy still requires review. The saved NVIDIA and Apple reports remain partial. No Micron snapshot was available.

### Commands and browser checks

- From backend, ..\.venv\Scripts\python.exe -m pytest -q passed 297 tests in 42.09 seconds, baseline 161. The same interpreter with -m pip check reported no broken requirements. Settings loaded backend/.env.example.
- From frontend, npm run typecheck, npm run lint, node --test tests/terminal.test.mjs (28/28, baseline 26), node scripts/count-useful-lines.mjs --check and npm run build all passed. git diff --check passed.
- Isolated Chrome with external URLs and APIs blocked loaded the two API reports via the saved-report adapter. Paper and charcoal switching, source drawers, Escape focus restoration, report reload, mobile anchors, the Apple chart tooltip, DCF sensitivity reset and annual/quarterly switching worked. Period switch used a separate UI-only composite with matching IDs and a long display name. It is excluded from financial measurements.
- Saved Apple before/after captures at 1440, 1280, 768 and 390 CSS pixels. The 390 and 1280 captures were byte-identical. ACME captured at all four widths, EXAMPLE.NS at 1280. Forced colors and reduced motion at 640, 390 and 320 passed horizontal width checks after correcting a 15-pixel overrun at 320. A CSS zoom probe caused overflow. Narrow viewport tests at device scale two passed, but native 200% zoom remains unverified.
- Four print renders (Apple, US, India, five-role) had 392/392 working internal citation targets and no research-notes heading. ACME-print.pdf has three pages. Browser images and PDF capture the earlier 15-metric US fixture. The final JSON replay has three additional cash conversion measures and fresh job IDs. Manual review of all page breaks and every chart is outstanding.

## Change map

Paths are relative to backend/app unless stated otherwise.

| Files | Responsibility |
| --- | --- |
| tools/sec.py, tools/india_results.py, backend/INDIA_RESULTS.md | SEC identity, filings, event extraction and Indian archive validation and setup |
| tools/source_selection.py, tools/financial_data.py | Per-job source routing, gap handling, filing ratios, alias normalization, currency and period checks |
| tools/market_data.py, tools/sessions.py, tools/news_search.py | Profile and quote checks, session rules, headline safety and deduplication |
| tools/calculator.py, tools/technical_indicators.py | Numerical domains, cash flow, risk and aligned return calculations |
| models/evidence.py, models/schemas.py, models/orchestration.py | Lineage, requirements, coverage, comparison windows and job usage contracts |
| core/config.py, core/llm.py, core/telemetry.py, core/execution.py | Provider and stage settings, request shaping, usage, cost and attempt admission |
| agents/guardrails.py, agents/research_tools.py, agents/specialist_base.py | Structured response handling, cache and cutoff filters, compact context and tool loop |
| agents/fundamental.py, agents/risk.py, agents/observed_findings.py | Frequency-aware prefetch, cached indicators and direct source fallback |
| agents/calculation_sources.py, agents/supervisor.py | Operand checks, role selection, inventory and conflict review |
| workflow/requirements.py, workflow/graph.py, workflow/aggregation.py | Scoring, dispatch, follow-up budget, annual returns and eligible P/E |
| agents/report_generator.py, agents/report_summary.py | Publication checks, comparison pairs, unsupported findings and interpretation |
| frontend/src/types/index.ts, frontend/src/components/report/Briefing.tsx, briefing.css, EvidenceInspector.tsx, PrintReport.tsx | Optional coverage, objective references, filing detail and paper layout |
| frontend/src/styles/index.css, frontend/line-count-report.json, frontend/tests/terminal.test.mjs | Narrow viewport, refreshed audit and browser contract tests |
| backend/tests/test_sec.py, test_india_results.py, test_sessions.py, test_quality_calculations.py, test_research_quality.py, test_deepseek.py | Adapter, calendar, numerical, job and transport regressions |
| backend/tests/test_contracts.py, test_phase5.py, test_phase6.py, test_sarvam_migration.py | Updated contract, orchestration, report fixtures and stage defaults |
| backend/.env.example, README.md, FINPILOT_CONTEXT.md, PROGRESS.md, RESEARCH_QUALITY_REVIEW.md | Configuration, status and recovery |

## Recovery and remaining work

The local review folder is %TEMP%\finpilot-quality-20261223-173120. It contains rollback.zip and manifest.json, before-*.png and after-*.png, ACME.json, EXAMPLE.NS.json, their -validated.json variants, ACME-print.pdf, five-role.json and verification.json. Index 0 is Apple, 1 sample, 2 NVIDIA, 3 US fixture, 4 Indian fixture. Temporary storage can expire. The archive preserves the pre-mission working tree at f10859de2aad1e61951e0b4f7584e030401fa64f including uncommitted source. All 140 archived files rechecked against SHA-256. Secrets, dependencies and private outputs are excluded. To recover, extract to a separate directory, compare the manifest and local changes, restore only affected files and move aside only verified mission additions. Preserve later user edits and .env. Re-run the commands above. No reset or clean.

Remaining gaps include original-source coverage for business and regulatory risks, verified guidance, historical peers, ROIC tax and invested-capital policy, PEG growth basis, a fully sourced enterprise-to-equity bridge and diluted share count. Some qualitative objectives conservatively remain unresolved. No licensed secondary feed, macro vintage service or general web discovery was added. No live accuracy or speed claims.

With separate authorization only, first check one exact US listing with at most four SEC requests (directory, submissions, facts, one 8-K) and one authorized local Indian instance with no network requests. Check issuer, original values, dates and URLs against the documents. Then replay the same nonprivate evidence with at most one Sarvam and one direct DeepSeek request, no retries, <=4000 input and <=1000 output tokens each. At configured introductory Sarvam rates, 4000 uncached input and 1000 total output would be INR 0.111. Recheck actual rates and direct pricing before approving a cap. No new full paid report is authorized. A separate comprehensive run is needed to measure the 50-60k target.

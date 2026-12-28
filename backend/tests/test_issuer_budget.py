"""Issuer discovery, bank-specific coverage and auditable execution. All network traffic is mocked."""
from decimal import Decimal
from unittest.mock import patch

import httpx
import pytest

from app.agents.briefing import _collect_tool_facts, _compact_payload
from app.agents.fundamental import FUNDAMENTAL_SPEC
from app.agents.specialist_base import _source_plan
from app.core.config import ROLE_TOKENS, Settings
from app.core.execution import ExecutionLimit, ProviderGate, WorkflowExecution
from app.tools import company_inv_rel as ir
from app.tools.market_data import market_data
from app.workflow.requirements import assess, checklist, is_bank
from test_agent_tuning import DOC, brief
from test_phase5 import _request, _workflow


def config():
    return Settings(_env_file=None, investor_relations_enabled=True, workflow_llm_interval_seconds=0,
                    tavily_credit_limit=0, finnhub_api_key="")


def test_unlisted_company_routes_from_exact_profile_to_investor_site():
    issuer = brief().model_copy(update={"ticker": "NEWCO.NS"})
    info = {"symbol": issuer.ticker, "longName": issuer.company, "website": "http://www.exampleco.example",
            "industry": "Banks - Regional", "sector": "Financial Services", "currency": "USD"}
    with patch("app.tools.market_data.yf.Ticker") as yf:
        yf.return_value.info = info
        data = market_data(issuer.ticker).model_dump(mode="json")
        assert not market_data("OTHER.NS").data
    quotes = {}
    _collect_tool_facts("market_data", data, quotes, {}, {}, [])
    assert "exampleco.example" not in _compact_payload(data)
    profile = quotes[issuer.ticker]
    issuer = issuer.model_copy(update={k: profile[k] for k in ("issuer_sites", "sector", "industry")})
    assert is_bank(issuer)
    pages = [b'<a href="https://exampleco.example.bad.example/results">Financial results</a>'
             b'<a href="https://ir.exampleco.example">Investors</a>',
             b'<a href="/results">Quarterly results</a>', DOC]
    seen = []

    def transport(request):
        assert request.url.host == "93.184.216.34"
        assert request.extensions["sni_hostname"] == request.headers["host"]
        seen.append(request.headers["host"])
        return httpx.Response(200, content=pages.pop(0), headers={"content-type": "text/html"})

    cfg = config()
    runtime = WorkflowExecution(cfg, ProviderGate(cfg))
    addresses = [(2, 1, 6, "", ("93.184.216.34", 443))]
    original = httpx.Client
    with runtime.active(), runtime.agent("fundamental:1"), patch.object(
        ir.socket, "getaddrinfo", return_value=addresses
    ), patch.object(ir.httpx, "Client", side_effect=lambda **_: original(transport=httpx.MockTransport(transport))):
        result = ir.bind_documents(issuer, cfg).invoke({"ticker": issuer.ticker})
    assert seen == ["www.exampleco.example", "ir.exampleco.example", "ir.exampleco.example"]
    assert result["evidence"][0]["source"]["listing"] == issuer.ticker
    assert runtime.usage().source_requests == {"Investor relations": 3}


def test_unknown_domain_and_private_addresses_fail_closed():
    with patch.object(ir, "_download") as download:
        out = ir.bind_documents(brief(), config()).invoke({"ticker": "EXM"})
        assert out["unavailable_data"] and not download.called
    with patch.object(ir.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
        with pytest.raises(ValueError):
            ir._public_url("https://issuer.example/investors")


def test_bank_metrics_require_explicit_percentages_and_never_scale_ratios_as_currency():
    bank = brief().model_copy(update={"industry": "Banks - Regional"})
    doc = DOC.replace(b"Revenue", b"Net interest income").replace(b"</table>", b"""
    <tr><td>Net interest margin (%)</td><td>3.7</td><td>3.6</td></tr>
    <tr><td>CASA</td><td>45</td><td>44</td></tr>
    <tr><td>Gross NPA</td><td>1.25%</td><td>1.23%</td></tr></table>""")
    evidence = ir.extract_document(doc, "https://issuer.example/results", bank, "results").evidence
    points = {p.metric: p for p in evidence[0].observations}
    assert points["Net interest income"].value == 10_350_000
    assert points["Net interest margin"].value == Decimal("0.037")
    assert points["Gross NPA ratio"].unit == "fraction"
    assert "CASA ratio" not in points
    bank.checklist = checklist("Comprehensive annual analysis", bank, {"fundamental", "risk", "valuation"})
    metrics = {m for req in bank.checklist for m in req.metrics}
    assert {"Price / book", "Net NPA ratio", "CET1 ratio", "Net interest income"} <= metrics
    assert not metrics.intersection({"Total debt", "Operating cash flow"})
    statuses = {r.requirement.objective: r.status for r in assess(bank, evidence, [])}
    assert statuses["Lending profitability"] == "supported"
    assert statuses["Asset quality"] != "supported"
    assert not is_bank(brief().model_copy(update={"sector": "Financial Services", "industry": "Insurance"}))


def test_mandatory_sources_and_local_actions_are_auditable():
    plan = list(_source_plan(FUNDAMENTAL_SPEC, brief(), None, {"company_inv_rel"}, []))
    assert [name for name, _ in plan[:2]] == ["financial_data", "company_inv_rel"]
    workflow, _ = _workflow()
    state = workflow.session().start(_request())
    controls = {e.code for e in state["events"] if e.event == "control_tool"}
    assert {"think_tool", "conduct_research", "verify_findings", "clarifier_tool", "generate_research_brief"} <= controls
    assert any(e.event == "tool_cache_hit" and e.code for e in state["events"])
    assert any(e.event == "tool_data" and e.code == "technical_indicators" for e in state["events"])


def test_runtime_clamps_settings_copy_and_counts_unmetered_sarvam_attempt():
    cfg = config().model_copy(update={"workflow_token_budget": 120000, "llm_provider": "sarvam"})
    runtime = WorkflowExecution(cfg, ProviderGate(cfg))
    with runtime.active(), runtime.agent():
        runtime.model(lambda: None, agent="technical", model="mock", reserve=5000, estimated_input=1500, timeout=1)
        with pytest.raises(ExecutionLimit, match="Role allocation exhausted"):
            runtime.model(lambda: None, agent="technical", model="mock", reserve=1000, timeout=1)
    usage = runtime.usage()
    assert usage.token_limit == 86000 and usage.bucket_limits == ROLE_TOKENS
    assert usage.bucket_tokens["technical"] == usage.charged_tokens == 5000
    assert not usage.bucket_overruns and usage.llm_calls == 1


def test_bank_release_preserves_distinct_margin_bases_and_rejects_lookahead():
    from datetime import datetime, timezone, timedelta
    from types import SimpleNamespace
    from app.agents.research_tools import scope_tool_payload

    date = datetime(2026, 5, 10, tzinfo=timezone.utc)
    bank = brief().model_copy(update={"industry": "Banks - Diversified", "currency": "INR", "as_of": date.date()})
    text = """NEWS RELEASE EXAMPLECO
    The Board of Directors of ExampleCo approved the results for the quarter ended March 31, 2026,
    at its meeting held in Exampleville on Tuesday, April 28, 2026. STANDALONE FINANCIAL RESULTS
    Net interest income for the quarter ended March 31, 2026 grew by 5% to ₹ 10.5 billion
    from ₹ 10.0 billion. Net interest margin was at 2.5% on total assets, and 3.2% based on interest earning assets.
    Gross non-performing assets were at 1.2% of gross advances as on March 31, 2026.
    CONSOLIDATED FINANCIAL RESULTS Gross advances were at ₹ 9 billion as of March 31, 2026."""
    page = SimpleNamespace(page_number=1, extract_text=lambda: text)
    class FixtureDate(type(date.date())):
        @classmethod
        def today(cls):
            return date.date()

    with patch.object(ir, "now", return_value=date), patch("pdfplumber.open") as reader, patch(
        "app.agents.research_tools.date", FixtureDate
    ):
        reader.return_value.__enter__.return_value.pages = [page]
        result = ir._bank_release(b"fixture", "https://exampleco.example/release", bank)
        record, = result.evidence
        assert record.source.published_on is None and record.source.reporting_basis == "standalone"
        assert {p.metric: p.value for p in record.observations} == {
            "Net interest income": Decimal("10500000000"),
            "Net interest margin (total assets)": Decimal("0.025"),
            "Net interest margin (interest earning assets)": Decimal("0.032"),
            "Gross NPA ratio": Decimal("0.012"),
        }
        old = date.date() - timedelta(days=1)
        assert not ir._bank_release(b"fixture", "https://exampleco.example/release",
                                    bank.model_copy(update={"as_of": old})).data
        payload = result.model_dump(mode="json")
        assert scope_tool_payload("company_inv_rel", payload, bank.ticker, bank.as_of)["data"]
        assert not scope_tool_payload("company_inv_rel", payload, bank.ticker, old)["data"]
        text = text.replace("ExampleCo", "OtherCo").replace("EXAMPLECO", "OTHERCO")
        assert not ir._bank_release(b"fixture", "https://exampleco.example/release", bank).data


def test_link_rank_prefers_recent_results_release_over_old_reports():
    links = ["annual-report.pdf", "quarter-1/press-release-2026.pdf",
             "quarter-2/press-release-2026.pdf", "quarter-4/press-release-2025.pdf"]
    assert min(links, key=ir._link_rank) == links[2]


def test_sarvam_keeps_reply_headroom_and_rejects_a_role_overrun():
    from app.agents.guardrails import AgentBudget, model_call_limits, model_prompt_cost
    from langchain_core.messages import AIMessage, HumanMessage

    cfg = config().model_copy(update={"llm_provider": "sarvam"})
    runtime = WorkflowExecution(cfg, ProviderGate(cfg))
    budget = AgentBudget("risk", 16000, 5, 20)
    messages = [HumanMessage(content="test " * 200)]
    estimated = model_prompt_cost(messages, {})
    with runtime.active(), runtime.agent("risk:1"):
        reply, _ = model_call_limits(messages, {}, budget, 8000)
        assert 0 < reply < ROLE_TOKENS["risk"] - estimated
        response = AIMessage(content="", usage_metadata={
            "input_tokens": 3600, "output_tokens": 4000, "total_tokens": 7600,
        })
        runtime.model(lambda: response, agent="risk", model="mock", reserve=7500, estimated_input=3500, timeout=1)
        assert runtime.usage().bucket_overruns == {"risk": 100}
        with pytest.raises(ExecutionLimit):
            model_call_limits(messages, {}, budget, 8000)

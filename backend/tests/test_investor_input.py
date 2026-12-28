"""Investment amount validation and listing-only clarification recovery."""
import json

import pytest

from app.agents.clarifier import ClarifierInput, clarify_request, clarifier_tool, listing_answer
from app.agents.money import contains_money, parse_amount
from app.core.config import ROLE_TOKENS
from app.models.schemas import Clarification, ResearchRequest
from test_agent_tuning import ANSWERS
from test_phase5 import _workflow


def test_applovin_buy_question_pauses_before_research_and_preserves_horizon():
    request = ResearchRequest(query="Can i buy applovin Research horizon: 3 years.")
    workflow, calls = _workflow()
    state = workflow.session().start(request)
    assert state["status"] == "needs_clarification" and not calls
    assert set(state["questions"]) == set(ANSWERS) - {"horizon"}
    first = state["clarification"]
    assert first.investment_horizon == "3 years"
    assert first.answers == {"horizon": "3 years"}
    result, usage = clarify_request(
        request, previous=first, new_answers={key: ANSWERS[key] for key in first.questions},
        llm_factory=lambda _: pytest.fail("Profile completion needs no model call"),
    )
    assert result.is_sufficient and result.answers == ANSWERS and not usage.usage.llm_calls


@pytest.mark.parametrize("query", [
    "Could we buy APP after earnings?", "Can I hold APP?", "Should I hold APP?",
    "I want to purchase APP", "Is now a good time to buy APP?", "Can I sell APP?",
    "When should I buy APP?",
])
def test_personal_decisions_require_explicit_profile_even_with_ticker(query):
    first, _ = clarify_request(ResearchRequest(query=query, ticker="APP"))
    assert set(first.questions) == set(ANSWERS)


@pytest.mark.parametrize("query", [
    "Where can I buy APP?", "How can I buy APP shares?", "Can I see APP buy ratings?",
    "Can I see APP's share buyback details?", "What was APP's holding company called?",
])
def test_trading_mechanics_and_factual_questions_skip_profile(query):
    assert clarifier_tool(ClarifierInput(query=query, answers={})) == ({}, {})


@pytest.mark.parametrize("value,expected", [
    ("10000rs", "INR 10,000"), ("Rs 10000", "INR 10,000"), ("Rs. 10000", "INR 10,000"),
    ("10000 INR", "INR 10,000"), ("₹10,000", "INR 10,000"), ("10,000 rupees", "INR 10,000"),
    ("10000$", "USD 10,000"), ("$10000", "USD 10,000"), ("usd 10000", "USD 10,000"),
    ("10000 dollars", "USD 10,000"), ("10000 USD", "USD 10,000"), ("$10k", "USD 10,000"),
    ("Rs 1.5 lakh", "INR 150,000"), ("₹1,00,000", "INR 100,000"), ("USD 1.5M", "USD 1,500,000"),
    ("€10.50", "EUR 10.50"), ("GBP 5", "GBP 5"), ("10.55 GBP", "GBP 10.55"),
])
def test_currency_forms_work_in_query_answer_and_search_guard(value, expected):
    assert parse_amount(value) == expected and contains_money(f"Apple {value}")
    for query, answers in [
        (f"Should I invest {value} in Apple?", {}),
        ("Analyze Apple stock", {"investment_amount": value}),
    ]:
        profile, missing = clarifier_tool(ClarifierInput(query=query, answers=answers))
        assert "investment_amount" not in missing
        assert parse_amount(profile["investment_amount"]) == expected


@pytest.mark.parametrize("value", [
    "100", "0rs", "$0.00", "USD 5 INR", "-10$", "$-10", "Rs. 10,00", "Rs 10.123",
    "10000rupeesx", "1,0,0$", "₹1,,000", "$5 crore", "10k USD and ₹5k", "USD 10 or USD 20",
])
def test_invalid_amounts_are_not_guessed(value):
    assert parse_amount(value) is None
    _, missing = clarifier_tool(ClarifierInput(query=f"Should I invest {value} in Apple?", answers={}))
    assert "investment_amount" in missing


def test_target_is_not_an_investment_budget():
    query = "Should I invest in Apple at a target price of $140?"
    _, missing = clarifier_tool(ClarifierInput(query=query, answers={}))
    assert "investment_amount" in missing
    profile, _ = clarifier_tool(ClarifierInput(query=query + " My budget is 10k USD.", answers={}))
    assert profile["investment_amount"] == "10k USD"


def test_budget_and_amount_handoff():
    assert "clarifier" not in ROLE_TOKENS and "briefing" not in ROLE_TOKENS and "followup" not in ROLE_TOKENS
    workflow, _ = _workflow()
    session = workflow.session()
    session.start(ResearchRequest(query="Analyze AAPL stock", ticker="AAPL"))
    report = session.resume(dict(ANSWERS, investment_amount="10000rs"))
    assert json.loads(report["brief"].supervisor_brief)["profile"]["investment_amount"] == "INR 10,000"


def test_listing_exchange_answer_resolves_without_model_call():
    prior = Clarification(
        normalized_query="Show Tata Motors earnings", status="needs_clarification", is_sufficient=False,
        answers={"horizon": "1 year"}, questions={"listing_exchange": "Which listing?"},
        missing_essential=["listing exchange"], investment_horizon="1 year",
    )
    answers = {"listing_exchange": "TATAmotors.ns"}
    ticker = listing_answer(answers)
    assert ticker == "TATAMOTORS.NS" and not listing_answer({"listing_exchange": "NSE"})
    assert listing_answer({"listing_exchange": "msft"}) == "MSFT"
    assert not listing_answer({"listing_exchange": "NASDAQ"})
    assert not listing_answer({"listing_exchange": "Microsoft Corporation"})
    result, usage = clarify_request(
        ResearchRequest(query=prior.normalized_query, ticker=ticker), previous=prior, new_answers=answers,
        llm_factory=lambda _: pytest.fail("The ticker answer is complete"),
    )
    assert result.status == "complete" and not usage.usage.llm_calls
    assert result.companies == [ticker] and result.answers["horizon"] == "1 year"

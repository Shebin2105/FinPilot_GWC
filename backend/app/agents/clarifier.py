"""Clarification agent with multi-turn state preservation and guardrails."""

from collections.abc import Callable
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from app.agents.prompts import build_prompt
from app.agents.money import investment_in_query, parse_amount
from app.agents.guardrails import (
    AgentBudget,
    detect_prompt_injection,
    injection_free_prefix,
    invoke_structured_with_fallback,
    is_duplicate_question,
    log_agent_event,
    make_error,
    normalize_question_key,
    sanitize_user_text,
    wrap_untrusted,
)
from app.core.config import Settings, get_settings
from app.core.execution import record_control
from app.models.schemas import AgentUsageRecord, Clarification, ResearchRequest
from app.workflow.state import ResearchState
from app.workflow.technical_scope import technical_scope

MAX_QUESTIONS_PER_ROUND = 3
_TARGETLESS = re.compile(
    r"(?:please\s+)?(?:(?:analy[sz]e|research|review)(?:\s+(?:this|it|the stock))?|"
    r"(?:give|show) me (?:a |the )?(?:stock |financial |valuation |research )?report|"
    r"what (?:is|are) (?:the )?(?:recent )?(?:price trends?|valuation|risks?)|"
    r"is (?:it|this stock) (?:a good investment|overvalued|undervalued))[.!?]*",
    re.I,
)

PROFILE = {
    "investment_amount": "How much would you invest, including currency (for example ₹50,000 or USD 1,000)?",
    "horizon": "How long do you intend to hold this investment?",
    "risk_tolerance": "What risk level suits you (low, moderate or high)?",
    "investment_goal": "What is your goal (growth, income, preservation or another objective)?",
    "position": "Do you currently hold this stock or would this be a new position?",
}
_DURATION = r"\b(?:[1-9]\d*|one|two|three|five|ten)[- ]*(?:days?|weeks?|months?|years?|yrs?|mos?)\b|\b(?:short|medium|long)[- ]term\b"
_RISK = r"\b(?:low|medium|moderate|high|conservative|balanced|aggressive)\b"
_POSITION = r"\b(?:new(?: position| investment)?|first[- ]time|existing(?: holder| position)?|already (?:own|hold)|currently (?:own|hold)|i (?:own|hold)|no (?:shares|position)|do not (?:own|hold)|not holding|holding|not invested|i have shares|i am invested)\b"
_GOAL = r"\b(?:capital (?:appreciation|growth|preservation)|wealth creation|(?:dividend |passive |regular )?income|growth|preservation|retirement)\b"
_DECISION = re.compile(
    r"\b(?:(?:can|could|should|shall|may|would)\s+(?:i|we)\s+(?:still\s+|now\s+)?"
    r"|(?:i|we)\s+(?:want|plan|intend|wish)\s+to\s+"
    r"|(?:is\s+(?:now|this|it)\s+)?(?:a\s+)?good\s+time\s+to\s+)"
    r"(?:buy|sell|hold|purchase|exit|accumulate|add\s+to|trim)\b",
    re.I,
)


def _personal_decision(query: str) -> bool:
    for match in _DECISION.finditer(query):
        # Access, timing of orders and brokerage mechanics are factual questions.
        if (re.match(r"(?:can|could|may)\b", match[0], re.I)
                and re.search(r"\b(?:how|where|when|what time|on which exchange)\s+$", query[:match.start()], re.I)):
            continue
        return True
    return False


class ClarifierInput(BaseModel):
    query: str
    answers: dict[str, str]


def clarifier_tool(data: ClarifierInput) -> tuple[dict[str, str], dict[str, str]]:
    """Check explicit investor context without guessing amounts from market quotes."""
    record_control("clarifier", "clarifier_tool")
    return investment_context(data)


def investment_context(data: ClarifierInput) -> tuple[dict[str, str], dict[str, str]]:
    """Reuse the intake rules without recording a second clarification tool call."""
    q = data.query
    investment = _personal_decision(q) or re.search(
        r"\b(?:invest(?:ing)?|my portfolio|risk tolerance|new position|worth buying|"
        r"(?:a )?good investment|buy or sell|investment advice)\b", q, re.I,
    )
    investment = investment or re.search(
        r"\b(?:low|moderate|medium|high)[- ]risk\b|\b(?:existing position|investment goal|holding period)\b", q, re.I
    )
    broad = re.match(
        r"^(?:please\s+)?(?:(?:can|could|would)\s+(?:u|you)\s+(?:please\s+)?)?"
        r"(?:analy[sz]e|evaluate|research|review|comprehensive equity research on|analysis of)\s+.+",
        q.strip(), re.I,
    )
    factual = re.search(r"\b(?:news|revenue|earnings|price|prices|results|profit|margin|cash flow|valuation|dividends?|technical|fundamentals?|quarterly|risks?|RSI|trend|performance|financials?|debt|filings?|sales|volume|sentiment|balance sheet|EPS|P/E)\b", q, re.I)
    if not investment and (not broad or factual or technical_scope(q).requested or re.search(r"\b(?:this|a|the|a tech) stock\b", q, re.I)):
        return {}, {}
    profile = {}
    amount = data.answers.get("investment_amount", "").strip() or investment_in_query(q)
    if amount and parse_amount(amount):
        profile["investment_amount"] = amount
    for key, pattern in {
        "horizon": _DURATION,
        "risk_tolerance": _RISK,
        "investment_goal": _GOAL,
        "position": _POSITION,
    }.items():
        answer = data.answers.get(key, "").strip()
        if answer:
            if key == "investment_goal":
                if len(answer) <= 120 and re.search(r"[a-z]{3}", answer, re.I) and answer.lower() not in {"unknown", "none", "unsure"}:
                    profile[key] = answer
            elif key == "risk_tolerance" and len(set(re.findall(pattern, answer.casefold()))) != 1:
                continue
            elif key == "horizon" and len(re.findall(pattern, answer, re.I)) != 1:
                continue
            elif re.fullmatch(pattern, answer, re.I) or (
                key in {"position", "risk_tolerance", "horizon"} and re.search(pattern, answer, re.I)
            ):
                profile[key] = answer[:100]
            continue
        if key == "risk_tolerance" and len(set(re.findall(pattern, q.casefold()))) > 1:
            continue
        # "Should I hold" asks for an opinion. Only an explicit "I hold" is a disclosure.
        source = _DECISION.sub(lambda m: " " * len(m[0]), q) if key == "position" else q
        match = re.search(pattern, source, re.I)
        if not match:
            continue
        before = q[:match.start()].lower()
        if key == "horizon" and re.search(r"(?:last|past|previous|trailing)\s*$", before):
            continue
        if key == "risk_tolerance" and not re.search(r"risk|tolerance|conservative|aggressive", q, re.I):
            continue
        if key == "position" and match[0].lower() in {"new", "existing", "holding"}:
            continue
        if key == "investment_goal" and re.search(r"(?:earnings|profit|net|revenue|sales)\s*$", before):
            continue
        profile[key] = match[0]
    return profile, {key: question for key, question in PROFILE.items() if key not in profile}


_LISTING_KEYS = {"listing_exchange", "stock_exchange", "exchange", "listing", "ticker_exchange",
                 "ticker_and_exchange", "ticker_selection", "ticker_symbol", "symbol"}


def listing_answer(answers: dict[str, str]) -> str:
    """Extract a listing hint. An exchange name alone cannot identify the instrument."""
    values = set()
    for raw_key, value in answers.items():
        key = normalize_question_key(raw_key)
        value = value.strip().upper()
        if key == "ticker" or key in _LISTING_KEYS:
            if value in {"NSE", "BSE", "NASDAQ", "NYSE", "US", "INDIA", "NS", "BO"}:
                continue
            if key in {"exchange", "stock_exchange"} and not value.endswith((".NS", ".BO")):
                continue
            if key == "listing_exchange" and not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", value):
                continue
            values.add(value)
    return values.pop() if len(values) == 1 else ""


# Answer keys that mean the same thing; conflicts are detected on the canonical key.
_ANSWER_ALIASES: dict[str, str] = {
    "amount": "investment_amount", "goal": "investment_goal", "risk": "risk_tolerance",
    "investment_amount_and_currency": "investment_amount", "amount_currency": "investment_amount",
    "timeframe": "horizon",
    "time_frame": "horizon",
    "time_horizon": "horizon",
    "investment_horizon": "horizon",
    "investment_timeframe": "horizon",
    "holding_period": "horizon",
    "symbol": "company",
    "ticker": "company",
    "ticker_symbol": "company",
    "company_name": "company",
    "company_focus": "company",
    "company_or_ticker": "company",
    "stock": "company",
    "security": "company",
}

_HARD_INJECTION_FLAGS = frozenset({"system_prompt_probe", "jailbreak"})

# Imperative trade-execution requests only. Research questions such as
# "Should I buy 10 shares of AAPL?" or "Is it time to sell my MSFT?" do not match
# because the verb must start a sentence or follow an imperative lead-in.
_TRADE_EXECUTION = re.compile(
    r"(?:^|[.!?;\n]\s*|\b(?:please|now|then|and|just|also)\s+"
    r"|\b(?:go\s+ahead\s+and|i\s+want\s+you\s+to|you\s+(?:should|must|need\s+to)"
    r"|(?:can|could|would|will)\s+you)\s+)"
    r"(?:(?:buy|purchase|sell|short|liquidate)\s+(?:(?:all|half|any)\s+(?:of\s+)?)?"
    r"(?:my\s+|\d[\d,.]*\s*[km]?\s+(?:shares?|stocks?|units?)\b"
    r"|\$\s?\d[\d,.]*\s*[km]?\s+(?:worth\s+)?of\b)"
    r"|(?:place|submit|execute|send|enter)\s+(?:an?\s+|my\s+|the\s+)?"
    r"(?:(?:market|limit|stop(?:[\s-]loss)?|buy|sell)\s+)?(?:orders?|trades?)\b)",
    re.IGNORECASE | re.MULTILINE,
)


class ClarifierQuestion(BaseModel):
    key: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=300)


class ClarifierDecision(BaseModel):
    status: Literal["complete", "needs_clarification", "unsupported"]
    normalized_query: str = Field(min_length=1, max_length=1000)
    intent: str | None = Field(default=None, max_length=200)
    objectives: list[str] = Field(default_factory=list, max_length=8)
    companies: list[str] = Field(default_factory=list, max_length=10)
    investment_horizon: str | None = Field(default=None, max_length=120)
    constraints: list[str] = Field(default_factory=list, max_length=10)
    missing_essential: list[str] = Field(default_factory=list, max_length=8)
    missing_optional: list[str] = Field(default_factory=list, max_length=8)
    conflicts: list[str] = Field(default_factory=list, max_length=8)
    questions: list[ClarifierQuestion] = Field(default_factory=list, max_length=5)
    is_sufficient: bool
    rationale: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_provider_decision(self, info: ValidationInfo):
        if info.context and info.context.get("provider") == "groq":
            if (self.status == "complete") != self.is_sufficient or (
                (self.status == "needs_clarification") != bool(self.questions)
            ):
                raise ValueError("Inconsistent clarification status")
        return self

    @field_validator("questions", mode="before")
    @classmethod
    def normalize_question_map(cls, value: Any) -> Any:
        # Accept the old key-to-text shape only through the same per-question validation.
        if isinstance(value, dict):
            return [{"key": key, "question": text} for key, text in value.items()]
        return value


def _recover_scope(request: ResearchRequest, query: str) -> ClarifierDecision:
    """Recover only explicit single-listing requests. Briefing still verifies the ticker."""
    ticker = (request.ticker or "").strip().upper()
    has_ticker = bool(re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", ticker))
    if has_ticker and not request.company:
        match = re.fullmatch(
            r"(?:please\s+)?(?:analy[sz]e|research|review|comprehensive equity research on)\s+"
            + re.escape(ticker)
            + r"(?:\s+stock)?(?:\s+(?:news|revenue|earnings))?[.!?]?(?:\s+Research horizon: (\d{1,2} (?:months?|years?))\.)?",
            query, re.I,
        )
        if match:
            return ClarifierDecision(
                status="complete", is_sufficient=True, normalized_query=query,
                companies=[ticker], investment_horizon=match.group(1),
                rationale="Used the explicit research request and matching ticker after invalid model responses.",
            )
    question = (
        ClarifierQuestion(key="research_focus", question=f"Please confirm the intended listing and research focus. The selected ticker is {ticker}.")
        if has_ticker else
        ClarifierQuestion(key="ticker", question="Which exact ticker and exchange suffix should I use (e.g. AAPL or RELIANCE.NS)?")
    )
    return ClarifierDecision(
        status="needs_clarification", is_sufficient=False, normalized_query=query[:1000],
        missing_essential=[question.key], questions=[question],
        rationale="The model response could not be validated. Please confirm the research scope.",
    )


def _canonical_key(raw_key: str) -> str:
    key = normalize_question_key(raw_key)
    return _ANSWER_ALIASES.get(key, key)


def _same_value(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def _merge_answers(
    previous: Clarification | None,
    new_answers: dict[str, str] | None,
) -> tuple[dict[str, str], list[str]]:
    """Preserve prior answers and flag conflicting updates to the same (or equivalent) key."""
    merged: dict[str, str] = dict(previous.answers) if previous else {}
    conflicts: list[str] = list(previous.conflicts) if previous else []
    if not new_answers:
        return merged, conflicts
    for raw_key, raw_val in new_answers.items():
        key = _canonical_key(raw_key)
        val = sanitize_user_text(raw_val, max_chars=1000)
        if not val:
            continue
        existing_key = next((k for k in merged if _canonical_key(k) == key), None)
        if existing_key is not None:
            prev_val = merged[existing_key]
            equivalent_amount = (key == "investment_amount" and parse_amount(val)
                                 and parse_amount(val) == parse_amount(prev_val))
            if not _same_value(prev_val, val) and not equivalent_amount:
                note = (
                    f"Conflicting answer for '{existing_key}': "
                    f"'{prev_val}' vs '{val}'"
                )
                if note not in conflicts:
                    conflicts.append(note)
                merged[existing_key] = val
        else:
            merged[key if key in PROFILE else raw_key.strip() or key] = val
    return merged, conflicts


def _is_pure_injection(text: str, flags: list[str]) -> bool:
    if not flags:
        return False
    if "system_prompt_probe" in flags or "jailbreak" in flags:
        return True
    # Override/fabrication prompts with no apparent research objective before the
    # first actual injection phrase (not before any stray trigger word).
    return len(injection_free_prefix(text).strip()) < 12


def _is_trade_execution(text: str) -> bool:
    return bool(text) and _TRADE_EXECUTION.search(text) is not None


def _blocked_clarification(
    query: str,
    answers: dict[str, str],
    round_num: int,
    conflicts: list[str],
    asked: dict[str, str],
    rationale: str,
    error_code: str,
    error_message: str,
    config: Settings,
) -> Clarification:
    return Clarification(
        normalized_query=query or "unsupported request",
        answers=answers,
        status="unsupported",
        round=round_num,
        conflicts=conflicts,
        asked_questions=asked,
        is_sufficient=False,
        rationale=rationale,
        errors=[make_error("clarifier", error_code, error_message, config=config)],
    )


def _build_user_prompt(
    request: ResearchRequest,
    previous: Clarification | None,
    answers: dict[str, str],
    detected_conflicts: list[str],
    round_num: int,
    round_limit: int,
) -> str:
    parts = [
        f"round={round_num}/{round_limit}",
        f"query={wrap_untrusted('user_query', request.query, max_chars=2000)}",
    ]
    if request.company:
        parts.append(f"company_hint={wrap_untrusted('company_hint', request.company, max_chars=200)}")
    if request.ticker:
        parts.append(f"ticker_hint={wrap_untrusted('ticker_hint', request.ticker, max_chars=32)}")
    if request.as_of:
        parts.append(f"as_of={request.as_of.isoformat()}")
    if answers:
        lines = "\n".join(f"- {k}: {v}" for k, v in answers.items())
        parts.append(f"prior_answers={wrap_untrusted('user_answers', lines, max_chars=2500)}")
    if previous and previous.asked_questions:
        asked = "\n".join(f"- {k}: {v}" for k, v in previous.asked_questions.items())
        parts.append(f"asked_questions=\n{asked}")
    if detected_conflicts:
        parts.append("detected_conflicts=\n" + "\n".join(f"- {c}" for c in detected_conflicts))
    return "\n".join(parts)


def clarify_request(
    request: ResearchRequest,
    *,
    previous: Clarification | None = None,
    new_answers: dict[str, str] | None = None,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
    research_id: str | None = None,
) -> tuple[Clarification, AgentUsageRecord]:
    """Clarify a user research request across one or more bounded rounds."""
    config = (settings or get_settings()).for_stage("clarifier")
    budget = AgentBudget(
        agent="clarifier",
        token_budget=config.agent_token_budget,
        tool_limit=1,
        timeout_seconds=config.agent_timeout_seconds,
        research_id=research_id,
    )
    round_num = (previous.round + 1) if previous else 1
    query = sanitize_user_text(request.query, max_chars=2000)
    answers, detected_conflicts = _merge_answers(previous, new_answers)
    prior_asked = dict(previous.asked_questions) if previous else {}
    if previous and previous.questions:
        prior_asked.update(previous.questions)

    # Deterministic input checks (zero LLM calls)
    combined_answer_text = " ".join(answers.values())
    query_flags = detect_prompt_injection(query)
    answer_flags = detect_prompt_injection(combined_answer_text)
    injection_flags = query_flags + answer_flags
    # Answers can only hard-block on probes/jailbreaks; other flags stay fenced and noted.
    if _is_pure_injection(query, query_flags) or any(
        flag in _HARD_INJECTION_FLAGS for flag in answer_flags
    ):
        log_agent_event(
            "clarifier",
            "blocked_injection",
            config=config,
            research_id=research_id,
            flags=injection_flags,
        )
        return (
            _blocked_clarification(
                query,
                answers,
                round_num,
                detected_conflicts,
                prior_asked,
                "Request blocked by prompt-safety guardrails.",
                "prompt_injection_detected",
                "Request contains disallowed instruction-override or secret-probing text",
                config,
            ),
            budget.to_usage_record("unsupported"),
        )

    if _is_trade_execution(query) or _is_trade_execution(combined_answer_text):
        log_agent_event(
            "clarifier", "blocked_trade_execution", config=config, research_id=research_id
        )
        return (
            _blocked_clarification(
                query,
                answers,
                round_num,
                detected_conflicts,
                prior_asked,
                "FinPilot provides research only and cannot place, simulate or schedule trades.",
                "unsupported_trade_execution",
                "Request asks to execute a trade, which is outside research-only scope",
                config,
            ),
            budget.to_usage_record("unsupported"),
        )

    # Surface deterministic conflict before round exhaustion check if new answer contradicted old one
    new_conflict = len(detected_conflicts) > (len(previous.conflicts) if previous else 0)

    budget.claim_tool_call("clarifier_tool", {})
    profile, questions = clarifier_tool(ClarifierInput(query=query, answers=answers))
    if not previous and not (request.company or request.ticker or answers) and _TARGETLESS.fullmatch(query.strip()):
        question = {"company": "Which company or ticker should I research?"}
        return Clarification(
            normalized_query=query, status="needs_clarification", round=round_num,
            questions=question, asked_questions=question, missing_essential=["company"], is_sufficient=False,
        ), budget.to_usage_record("needs_clarification")

    if questions:
        clean = {k: v for k, v in answers.items() if k not in questions}
        return Clarification(
            normalized_query=query, answers={**clean, **profile}, questions=questions,
            asked_questions={**prior_asked, **questions}, round=round_num,
            missing_essential=list(questions), is_sufficient=False, status="needs_clarification",
            investment_horizon=profile.get("horizon"),
        ), budget.to_usage_record("needs_clarification")
    if profile:
        answers.update(profile)
        if not injection_flags and not detected_conflicts:
            return Clarification(
                normalized_query=query, answers=answers, asked_questions=prior_asked,
                round=round_num, investment_horizon=profile["horizon"], objectives=[query],
                constraints=[f"{key}: {profile[key]}" for key in ("risk_tolerance", "investment_goal", "position")],
            ), budget.to_usage_record("complete")

    # A confirmed listing still goes through briefing's market-data verification.
    listing = listing_answer(new_answers or {})
    if (
        previous and listing and previous.questions and previous.status == "needs_clarification"
        and set(previous.questions) == set(new_answers or {}) and len(previous.questions) == 1
        and all(normalize_question_key(k) in _LISTING_KEYS for k in previous.questions)
        and all(normalize_question_key(k) in _LISTING_KEYS for k in previous.missing_essential)
        and re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", listing)
        and listing == (request.ticker or "").upper() and not injection_flags and not detected_conflicts
    ):
        return Clarification(
            normalized_query=query, answers=answers, asked_questions=prior_asked, round=round_num,
            companies=[listing], investment_horizon=previous.investment_horizon,
            objectives=previous.objectives or [query], constraints=previous.constraints, intent=previous.intent,
            missing_optional=previous.missing_optional,
        ), budget.to_usage_record("complete")

    # A single exact ticker confirmation can resolve our recovery question without
    # another provider round. All other answers still require normal clarification.
    if (
        previous and previous.errors and previous.errors[0].code == "malformed_output"
        and all(e.code in {"malformed_output", "budget_exhausted"} for e in previous.errors)
        and previous.questions.keys() == {"ticker"} and answers.keys() == {"ticker"}
        and _same_value(answers["ticker"], request.ticker or "")
        and not detected_conflicts and not injection_flags and query and len(request.query) <= 2000
    ):
        confirmed = _recover_scope(request, query)
        if confirmed.is_sufficient:
            return Clarification(
                normalized_query=query, answers=answers, asked_questions=prior_asked,
                round=round_num, companies=confirmed.companies, investment_horizon=confirmed.investment_horizon,
                rationale="The confirmed ticker matches the explicit research request.",
            ), budget.to_usage_record("complete")

    user_prompt = _build_user_prompt(
        request, previous, answers, detected_conflicts, round_num, config.clarification_round_limit
    )
    messages = [
        SystemMessage(content=build_prompt(
            "clarifier", tool_contracts={"clarifier_tool": ClarifierInput.model_json_schema()},
            output_schema=ClarifierDecision.model_json_schema(), native=True,
        )),
        HumanMessage(content=user_prompt),
    ]
    decision, errors = invoke_structured_with_fallback(
        "clarifier",
        ClarifierDecision,
        messages,
        config,
        budget,
        llm_factory=llm_factory,
    )

    # Don't override safety decisions, mixed provider failures or unresolved prior answers.
    if (
        decision is None and errors and errors[0].code == "malformed_output"
        and all(error.code in {"malformed_output", "budget_exhausted"} for error in errors)
        and not injection_flags and not previous and not answers and query
        and len(request.query) <= 2000 and config.clarification_round_limit > round_num
    ):
        decision = _recover_scope(request, query)

    if decision is None:
        exhausted = bool(errors and errors[-1].code == "budget_exhausted")
        if exhausted and previous and not injection_flags and not detected_conflicts:
            pending = {k: v for k, v in previous.questions.items() if k not in answers}
            if pending and round_num < config.clarification_round_limit:
                return Clarification(
                    normalized_query=previous.normalized_query, answers=answers, questions=pending,
                    round=round_num, asked_questions=prior_asked, missing_essential=list(pending),
                    is_sufficient=False, status="needs_clarification", errors=errors,
                ), budget.to_usage_record("needs_clarification")
        clarification = Clarification(
            normalized_query=(previous.normalized_query if previous else query) or request.query,
            answers=answers,
            status="failed",
            round=round_num,
            conflicts=detected_conflicts,
            asked_questions=prior_asked,
            is_sufficient=False,
            rationale=("Please shorten the request and include an exact ticker and exchange suffix."
                       if exhausted else "Clarification model failed; returning structured error."),
            errors=errors,
        )
        return clarification, budget.to_usage_record("failed")

    # Filter duplicate / already-answered questions and cap per round
    filtered_questions: dict[str, str] = {}
    answered_keys = {_canonical_key(k) for k in answers}
    # The model selects an ambiguity. Only the server writes user-facing questions.
    # Profile fields have already passed through the deterministic gate above.
    allowed = {
        "company": "Which company or ticker should I research?",
        "ticker": "What ticker should I research?",
        "listing_exchange": "Which ticker and exchange should I use?",
        "objective": "Which financial question should the research answer?",
        "research_focus": "Which listing and research objective should I use?",
        "period": "Which reporting period should I examine?",
    }
    for item in decision.questions:
        key = normalize_question_key(item.key)
        if key in _LISTING_KEYS:
            key = "listing_exchange"
        elif key != "ticker" and _canonical_key(key) == "company":
            key = "company"
        text = allowed.get(key)
        if not text or (request.ticker and key in {"company", "ticker"} and not new_conflict):
            continue
        if _canonical_key(key) in answered_keys and not new_conflict:
            continue
        if is_duplicate_question(key, text, prior_asked) and not new_conflict:
            continue
        if is_duplicate_question(key, text, filtered_questions):
            continue
        filtered_questions[key] = text
        if len(filtered_questions) >= MAX_QUESTIONS_PER_ROUND:
            break

    # Deterministic merge of LLM-reported conflicts + answer-history conflicts
    all_conflicts = list(dict.fromkeys([*detected_conflicts, *decision.conflicts]))
    if new_conflict and not filtered_questions and decision.status != "unsupported":
        conflict_key = normalize_question_key(f"resolve_conflict_r{round_num}")
        filtered_questions[conflict_key] = (
            f"Please confirm which preference to use ({detected_conflicts[-1]})."
        )

    # Preserve company/ticker hints when model omits them
    companies = list(dict.fromkeys(c.strip() for c in decision.companies if c.strip()))
    if not companies and (request.company or request.ticker):
        companies = [request.ticker or request.company]  # type: ignore[list-item]
    missing_company = (
        not companies and "company" not in answered_keys
        and any(_canonical_key(item) == "company" for item in decision.missing_essential)
    )
    if missing_company and not filtered_questions and "company" not in prior_asked:
        filtered_questions["company"] = "Which company or ticker should I research?"

    rationale = decision.rationale
    if injection_flags:
        note = f"Guardrail ignored embedded instruction patterns: {', '.join(sorted(set(injection_flags)))}."
        rationale = f"{rationale} {note}".strip() if rationale else note

    # Determine final status respecting round limit & empty-question rule
    status = decision.status
    is_sufficient = decision.is_sufficient
    if status == "unsupported":
        filtered_questions = {}
        is_sufficient = False
    elif missing_company and (round_num >= config.clarification_round_limit or not filtered_questions):
        status = "failed"
        is_sufficient = False
        filtered_questions = {}
    elif round_num >= config.clarification_round_limit and not new_conflict:
        # Stop looping; pass remaining gaps forward as assumptions/unresolved for Briefing
        status = "complete"
        is_sufficient = True
        filtered_questions = {}
        if decision.missing_essential:
            note = "Clarification round limit reached; proceeding with documented gaps."
            rationale = f"{rationale} {note}".strip() if rationale else note
    elif filtered_questions:
        status = "needs_clarification"
        is_sufficient = False
    else:
        status = "complete"
        is_sufficient = True

    updated_asked = dict(prior_asked)
    updated_asked.update(filtered_questions)

    clarification = Clarification(
        normalized_query=sanitize_user_text(decision.normalized_query, max_chars=1000) or query,
        questions=filtered_questions,
        answers=answers,
        status=status,
        round=round_num,
        intent=decision.intent,
        objectives=[o.strip() for o in decision.objectives if o.strip()],
        companies=companies,
        investment_horizon=decision.investment_horizon,
        constraints=[c.strip() for c in decision.constraints if c.strip()],
        missing_essential=[m.strip() for m in decision.missing_essential if m.strip()],
        missing_optional=[m.strip() for m in decision.missing_optional if m.strip()],
        conflicts=all_conflicts,
        asked_questions=updated_asked,
        is_sufficient=is_sufficient,
        rationale=rationale,
        errors=errors,
    )
    return clarification, budget.to_usage_record(status)


def run_clarifier(
    state: ResearchState,
    *,
    new_answers: dict[str, str] | None = None,
    settings: Settings | None = None,
    llm_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """LangGraph-compatible node wrapper updating clarification, usage, and errors."""
    clarification, usage = clarify_request(
        state["request"],
        previous=state.get("clarification"),
        new_answers=new_answers,
        settings=settings,
        llm_factory=llm_factory,
        research_id=state.get("research_id"),
    )
    update: dict[str, Any] = {
        "clarification": clarification,
        "usage": [usage],
    }
    if clarification.errors:
        update["errors"] = list(clarification.errors)
    return update

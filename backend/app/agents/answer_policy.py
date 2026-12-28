"""Question routing and reproducible investor-fit explanations."""
import re

from app.agents.answer_questions import assessment_gaps, decision_reason, measures, supports_question
from app.agents.answer_evidence import AnswerEvidence, safe_text
from app.agents.clarifier import ClarifierInput, investment_context, _canonical_key
from app.agents.money import parse_amount
from app.models.assessment import (
    AnswerContext, AnswerPlan, Fit, InvestmentAssessment, InvestorProfile, Selection, Signal, Topic,
)


SUBJECTS: dict[Topic, str] = {
    "sales": r"revenue|sales|turnover",
    "earnings": r"eps|earnings|net income|profits?",
    "profitability": r"profitability|margins?|roe|return on equity",
    "cash": r"cash flows?|fcf|ocf|cash generation",
    "debt": r"debt|leverage|borrowings?",
    "liquidity": r"liquidity|current ratio",
    "income": r"dividends?|payout|passive income",
    "price": r"quote|share price|stock price|current price",
    "trend": r"rsi|macd|technical|momentum|price trends?",
    "risk": r"risks?|beta|drawdown|volatility|downside",
    "news": r"news|events?|announcements?|developments?|catalysts?",
    "valuation": r"fair value|valuation|intrinsic value|overpriced|cheap|expensive|undervalued|p/e|dcf",
    "business": r"competitors?|market share|management|moat|competitive position",
}
LABELS = {
    "sales": "revenue", "earnings": "earnings", "profitability": "profitability",
    "cash": "cash flow", "debt": "debt", "liquidity": "liquidity", "income": "dividends",
    "price": "the market price", "trend": "technical momentum", "risk": "downside risk",
    "news": "recent events", "valuation": "valuation", "business": "competitive position",
}


def topics_for(question: str) -> tuple[Topic, ...]:
    text = re.sub(r"\b(?:margin of safety|risk tolerance|(?:high|medium|moderate|low)[ -]risk)\b", "", question, flags=re.I)
    hits = []
    for topic, pattern in SUBJECTS.items():
        match = re.search(rf"\b(?:{pattern})\b", text, re.I)
        if match:
            hits.append((match.start(), topic))
    return tuple(topic for _, topic in sorted(hits))


def question_context(query: str, answers: dict[str, str]) -> AnswerContext:
    query = " ".join(query.split())
    restricted = not safe_text(query, 1200)
    if restricted:
        query = "Review the verified findings for this company."
    explicit = {
        _canonical_key(key): " ".join(value.split())
        for key, value in answers.items()
        if safe_text(value, 120)
    }
    profile, missing = investment_context(ClarifierInput(query=query, answers=explicit))
    investing = bool(profile or missing)
    if not investing and explicit.keys() & {"investment_goal", "investment_amount", "position"}:
        profile, _ = investment_context(ClarifierInput(query="Should I invest?", answers=explicit))
        investing = bool(profile)
    if restricted:
        investing = False
        profile = {}
    topics = topics_for(query)
    return AnswerContext(
        question=query,
        investment=investing,
        restricted=restricted,
        profile=InvestorProfile(
            amount=parse_amount(profile.get("investment_amount", "")),
            horizon=profile.get("horizon"),
            risk=profile.get("risk_tolerance"),
            goal=profile.get("investment_goal"),
            position=profile.get("position"),
        ),
        topics=topics,
        targeted=bool(topics and not investing),
    )


def priority(context: AnswerContext) -> tuple[Topic, ...]:
    topics = list(context.topics)
    goal = (context.profile.goal or "").lower()
    if re.search(r"income|dividend", goal):
        topics.extend(["income", "cash"])
    if re.search(r"preserv|capital protection", goal):
        topics.extend(["risk", "liquidity", "debt"])
    if re.search(r"growth|appreciation", goal):
        topics.extend(["earnings", "sales", "cash"])
    if context.investment:
        topics.extend(["valuation", "risk"])
    topics.extend(["earnings", "cash", "sales", "profitability", "valuation", "risk"])
    return tuple(dict.fromkeys([*topics, *SUBJECTS]))


def ordered(context: AnswerContext, candidates: dict[str, Signal]) -> list[Signal]:
    topics = priority(context)
    exact = list(measures(context.question))
    if not exact and "model" in candidates:
        exact.append("model")

    def rank(item: Signal):
        return (
            topics.index(item.topic),
            item.key not in exact,
            item.basis != "comparison",
            item.direction == "context",
        )

    return sorted(candidates.values(), key=rank)


def lead_options(context: AnswerContext, candidates: dict[str, Signal]) -> list[str]:
    entries = [item for item in ordered(context, candidates) if supports_question(context, item)]
    if not entries:
        return []
    if not context.investment and not context.topics and not measures(context.question):
        # A general review may use a representative finding. Do not answer an
        # unrelated narrow question with a convenient earnings figure.
        if not re.search(r"\b(?:overview|summari[sz]e|performance|financials?|fundamentals?|research|analysis|review)\b",
                         context.question, re.I):
            return []
    if context.targeted and entries[0].topic not in context.topics:
        return []
    if context.topics:
        focus = entries[0].topic
        choices = [item.key for item in entries if item.topic == focus]
        exact = [key for key in choices if key in measures(context.question)]
        return exact or choices
    if context.investment:
        return [item.key for item in entries if item.topic not in {"price", "news", "trend"}][:5]
    return [entry.key for entry in entries[:4]]


def selection_options(context: AnswerContext, choices: dict[str, Signal]) -> dict[str, list[str]]:
    """The wire contract and saved-report checks use the same polarity and scope rules."""
    return {
        "lead": lead_options(context, choices),
        "supporting": [k for k, s in choices.items() if s.direction == "support"],
        "counterpoints": [k for k, s in choices.items() if s.direction == "concern"],
        "watch": [k for k, s in choices.items() if not context.targeted or s.topic in context.topics],
    }


def validate_selection(context: AnswerContext, choices: dict[str, Signal], selected: Selection) -> None:
    options = selection_options(context, choices)
    for field, allowed in options.items():
        keys = (selected.lead,) if field == "lead" else getattr(selected, field)
        if any(key not in allowed for key in keys):
            raise ValueError(f"Ineligible finding in {field}")


def risk_fit(profile: InvestorProfile, signals: dict[str, Signal]) -> Fit:
    risk = (profile.risk or "").lower()
    point = signals.get("drawdown") or signals.get("exposure") or signals.get("volatility") or signals.get("beta")
    if not risk:
        text = "Risk tolerance was not specified. The evidence cannot establish personal suitability."
    elif not point:
        text = "Downside evidence is too thin to assess the stated tolerance. Missing risk data does not imply safety."
    elif point.key == "beta" and re.search(r"low|conservative", risk):
        text = "Beta alone cannot establish capital protection. Review past losses and credit exposure before judging conservative fit."
    elif re.search(r"low|conservative", risk):
        text = "Capital protection matters at this tolerance. Check whether a repeat of the recorded stress would disrupt the goal."
        if point.key != "drawdown":
            text = "A conservative profile calls for a loss limit. The recorded risk evidence cannot guarantee capital protection."
    elif point.key == "beta":
        text = "Market sensitivity alone cannot show how much you could lose. Check drawdown and business risks against your loss capacity."
    elif re.search(r"high|aggressive", risk):
        text = "Willingness to accept volatility cannot establish capacity to absorb a permanent loss."
    else:
        text = "Compare the downside evidence with a loss you could absorb without delaying the goal."
    return Fit(dimension="Risk", detail=text, references=point.references if point else ())


def horizon_fit(profile: InvestorProfile, signals: dict[str, Signal]) -> Fit:
    horizon = (profile.horizon or "").lower()
    if not horizon:
        return Fit(dimension="Horizon", detail="No holding period was stated. The findings are historical.")
    short = re.search(r"\b(days?|weeks?|months?|mos?|short)\b", horizon)
    if short:
        point = signals.get("event") or signals.get("rsi")
        text = (
            "For this window, focus on dated catalysts and the next results. A multi-year fair value is not a timing signal."
            if point else "The record does not establish a catalyst within this window. Long-term value may take longer to emerge."
        )
    else:
        point = signals.get("cash") or signals.get("earnings")
        text = (
            "For a multi-period thesis, check whether cash generation and earnings repeat across results. "
            "Recent momentum cannot establish the return over this horizon."
        )
    return Fit(dimension="Horizon", detail=text, references=point.references if point else ())


def goal_fit(profile: InvestorProfile, signals: dict[str, Signal]) -> Fit:
    goal = (profile.goal or "").lower()
    point = None
    if re.search(r"income|dividend", goal):
        point = signals.get("dividend")
        text = (
            "Past dividends are relevant to income. Check payout coverage and the next declaration before assuming continuity."
            if point else "Dividend sustainability is unresolved. Earnings alone cannot establish dependable income."
        )
    elif re.search(r"preserv|protection", goal):
        point = signals.get("drawdown") or signals.get("debt")
        text = "A single equity can lose capital. The financial record cannot establish a protected principal."
    elif re.search(r"growth|appreciation|creation", goal):
        point = signals.get("earnings") or signals.get("eps") or signals.get("sales")
        if point and point.direction == "support":
            text = "The reported improvement supports a growth thesis, provided it persists and converts to cash."
        elif point and point.direction == "concern":
            text = "The reported weakness challenges a growth thesis. Look for a recovery in comparable results."
        else:
            text = "A durable growth case needs comparable earnings and cash flows across periods."
    else:
        text = "The available history does not establish whether the stated goal can be met."
    return Fit(dimension="Goal", detail=text, references=point.references if point else ())


def profile_fit(context: AnswerContext, evidence: AnswerEvidence, signals: dict[str, Signal]) -> tuple[Fit, ...]:
    if not context.investment:
        return ()
    profile = context.profile
    result = [goal_fit(profile, signals), horizon_fit(profile, signals), risk_fit(profile, signals)]
    if profile.position:
        existing = re.search(r"existing|already|currently|i (?:own|hold)|holder", profile.position, re.I)
        detail = (
            "For an existing position, compare the latest evidence with the original thesis and total portfolio exposure."
            if existing else "For a new position, separate business quality from the price and the risk of concentration."
        )
        result.append(Fit(dimension="Position", detail=detail))
    if profile.amount:
        currency = profile.amount.split()[0]
        if currency != evidence.currency:
            detail = "The amount and listing currency differ or the listing currency is unclear. No exchange rate has been assumed."
        else:
            detail = "The amount alone does not establish a prudent allocation. Portfolio size and liquidity needs also matter."
        result.append(Fit(dimension="Amount", detail=detail))
    price = signals.get("model")
    result.append(Fit(
        dimension="Valuation",
        detail=price.meaning if price else "There is no reliable modeled price comparison to anchor an entry level.",
        references=price.references if price else (),
    ))
    return tuple(result)


def uncertainties(context: AnswerContext, evidence: AnswerEvidence, choices: dict[str, Signal]) -> tuple[str, ...]:
    notes = []
    if context.restricted:
        notes.append("Only the verified financial record was considered because the request could not be safely interpreted.")
    if evidence.has_conflict:
        notes.append("Sources disagree. Disputed observations are excluded from this assessment.")
    missing = [LABELS[t] for t in context.topics if not any(x.topic == t for x in choices.values())]
    if missing:
        notes.append("The reviewed evidence does not resolve " + ", ".join(missing) + ".")
    notes.extend(assessment_gaps(context, choices))
    if context.investment or "valuation" in context.topics:
        model = evidence.valuation
        if model and model.disagreement:
            notes.append("The valuation methods disagree materially. Treat modeled prices as indicative.")
        if model and model.confidence_notes:
            notes.append("Model assumptions or history limit confidence. Review the valuation inputs below.")
        if "model" not in choices:
            notes.append("An intrinsic value comparison could not be verified.")
    if context.investment:
        if not any(x.topic == "risk" for x in choices.values()):
            notes.append("Company-specific downside has not been established.")
        if not all(context.profile.model_dump().values()):
            notes.append("Some investment preferences are unspecified. Personal fit remains uncertain.")
    return tuple(notes)


def conclusion(context: AnswerContext, evidence: AnswerEvidence, signals: dict[str, Signal],
               lead: Signal | None, limits: tuple[str, ...]):
    if lead is None or context.restricted:
        return "Evidence limited", "The reviewed findings do not establish a direct answer to this request."
    if not context.investment:
        return "Research finding", lead.fact + " " + lead.meaning
    risk = (context.profile.risk or "").lower()
    price = signals.get("model")
    stress = signals.get("drawdown") or signals.get("exposure")
    if evidence.valuation and evidence.valuation.disagreement:
        return "Mixed evidence", (
            f"{evidence.ticker} merits a closer look only after reconciling the valuation gap. "
            "The two methods give materially different prices, so neither establishes an entry point."
        )
    if evidence.has_conflict:
        return "Mixed evidence", "Keep the investment case open. Conflicting evidence prevents a firm conclusion about the price or the business."
    if stress and stress.direction == "concern" and re.search(r"low|conservative", risk):
        return "Risk warrants caution", "The downside evidence deserves priority for a conservative investor. A comfortable fit has not been demonstrated."
    if price and price.direction == "concern":
        return "Price warrants caution", (
            f"The quote for {evidence.ticker} is above the base estimate. "
            "The investment case depends on stronger performance than the model assumes."
        )
    if limits or not price or not any(s.direction == "support" and s.topic in {"earnings", "cash", "sales", "profitability"} for s in signals.values()):
        return "Evidence limited", "The findings do not yet establish a compelling fit. Check the business trend, downside and price together before drawing a conclusion."
    return "Worth further research", "The business merits further research. Test whether operating gains can persist at the quoted price and within your risk tolerance."


def assemble(plan: AnswerPlan, evidence: AnswerEvidence, *,
             choices: dict[str, Signal] | None = None) -> InvestmentAssessment:
    context = plan.context
    if choices is None:
        choices = evidence.collect(context)
    selected = plan.selection
    if selected:
        validate_selection(context, choices, selected)
    candidates = ordered(context, choices)
    if context.targeted:
        candidates = [s for s in candidates if s.topic in context.topics]
    eligible = lead_options(context, choices)
    lead = choices[selected.lead] if selected else choices[eligible[0]] if eligible else None
    seen = {lead.key} if lead else set()

    def take(direction, keys):
        items = []
        for key in [*keys, *(s.key for s in candidates)]:
            signal = choices[key]
            if key not in seen and signal in candidates and signal.direction == direction:
                items.append(signal)
                seen.add(key)
                if len(items) == 3:
                    break
        return tuple(items)

    support = take("support", selected.supporting if selected else ()) if lead else ()
    concerns = take("concern", selected.counterpoints if selected else ()) if lead else ()
    other = []
    required = set(context.topics)
    exact = measures(context.question)
    if context.investment:
        required.update(("valuation", "risk"))
        if "roe" in choices:
            required.add("profitability")
    for signal in candidates:
        if signal.topic in required and signal.key not in seen:
            if signal.key in exact or not any(choices[k].topic == signal.topic for k in seen):
                other.append(signal)
                seen.add(signal.key)
    if not lead and not context.investment:
        watch = ()
    elif selected:
        watch = selected.watch
    else:
        priorities = [lead.key] if lead else []
        if context.investment:
            priorities.extend(key for key in ("model", "roe", "drawdown", "free_cash") if key in choices)
        priorities.extend(s.key for s in candidates)
        watch = tuple(dict.fromkeys(priorities))[:3]
    limits = uncertainties(context, evidence, choices)
    verdict, answer = conclusion(context, evidence, choices, lead, limits)
    if context.investment and lead:
        basis = {key: choices[key] for key in seen}
        for key in ("event", "dividend"):
            if key in choices:
                basis[key] = choices[key]
        reason = decision_reason(context, basis)
        if reason:
            answer += " " + reason
        if watch and context.profile.horizon and len(context.profile.horizon) < 40:
            answer += f" For the stated horizon ({context.profile.horizon}), use the milestones below to reassess."
    return InvestmentAssessment(
        plan=plan,
        conclusion=verdict,
        direct_answer=answer,
        confidence="limited" if limits or not lead or verdict == "Evidence limited" else "moderate",
        lead=lead,
        supporting=support,
        counterpoints=concerns,
        context=tuple(other),
        fit=profile_fit(context, evidence, choices),
        monitoring=tuple(choices[key] for key in watch),
        uncertainties=limits,
    )

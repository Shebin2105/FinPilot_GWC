"""Deterministic, scope-preserving question planning for document research."""

import re
from typing import Literal
from uuid import UUID

from app.vault.chunks import METRICS, period_labels
from pydantic import BaseModel, ConfigDict, Field, field_validator

Intent = Literal["lookup", "compare", "explain", "risk", "outlook", "summary"]
ALIASES = {
    **METRICS,
    "customer_concentration": (
        "customer concentration",
        "largest customer",
        "single buyer",
        "customer share",
        "reliance on one customer",
        "dependence on a single buyer",
    ),
    "mitigation": ("mitigation", "mitigate", "diversification", "mitigating factors", "contingency"),
    "guidance": ("guidance", "forecast", "outlook", "projection"),
    "exclusions": ("exclusions", "exceptions", "excluded", "unless", "except"),
    "method": ("method", "methodology", "approach", "trial design"),
    "decisions": ("decision", "decisions", "approved", "resolved", "agreed"),
}
STOP = set(
    (
        "a an and as at by can could did do does for from had has have how i in into is it its of on or our "
        "the their these this that to was were what when where which who why will with would you your about "
        "compare between document documents change changed reported show give explain only tell me please "
        "provide summarize summary"
    ).split()
)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision_ids: list[UUID] = Field(min_length=1, max_length=5)
    question: str = Field(min_length=1, max_length=1200)
    context_id: UUID | None = None

    @field_validator("revision_ids")
    @classmethod
    def unique(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("Select each revision only once")
        return values

    @field_validator("question")
    @classmethod
    def usable(cls, q):
        if not re.search(r"[a-zA-Z0-9]", q) or "\x00" in q:
            raise ValueError("Ask a question in English")
        return q


class QuestionPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    question: str
    intent: Intent
    entities: tuple[str, ...]
    periods: tuple[str, ...]
    topics: tuple[str, ...]
    queries: tuple[str, ...]
    scope: str | None
    clarification: str | None = None

    def context(self):
        return self.model_dump(mode="json", include={"entities", "periods", "intent", "topics", "scope"})


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{1,64}", text.lower())) - STOP


def subjects(text: str) -> list[str]:
    value = " " + re.sub(r"[\W_]+", " ", text.casefold()).strip() + " "
    matches = []
    for topic, aliases in ALIASES.items():
        for alias in aliases:
            if " " + alias + " " in value:
                matches.append((len(alias), alias, topic))
    topics = []
    for _, alias, topic in sorted(matches, reverse=True):
        if " " + alias + " " in value:
            if topic not in topics:
                topics.append(topic)
            value = value.replace(" " + alias + " ", " ")
    return topics


def revision_question(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:revised|revisions?|restated|restatement|corrected|amended|versions?)\b", text, re.I
        )
        and re.search(r"\b(?:chang\w*|compar\w*|differ\w*|versus|vs)\b", text, re.I)
    )


def growth_quality(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:improve\w* (?:the |this )?business|quality of growth|growth quality|healthy growth|sustainable growth)\b",
            text,
            re.I,
        )
    )


def analytical_topics(text: str, topics: list[str]) -> list[str]:
    """Retrieve formula operands even when the filing never names the requested ratio."""
    requirements = {
        r"\b(?:net margin|profit margin|profitability|profitable|margin|profit)\b": (
            "revenue",
            "net_income",
            "net_margin",
        ),
        r"\b(?:cash conversion|earnings quality)\b": ("operating_cash_flow", "net_income"),
        r"\b(?:free cash flow|fcf|cash generation)\b": (
            "operating_cash_flow",
            "capital_expenditure",
            "free_cash_flow",
        ),
        r"\bnet debt\b": ("debt", "cash"),
        r"\b(?:current ratio|short.term liquidity)\b": ("current_assets", "current_liabilities"),
    }
    result = list(topics)
    if growth_quality(text):
        result.extend(["revenue", "net_income", "operating_cash_flow", "free_cash_flow"])
    if not topics and revision_question(text):
        result.extend(["revenue", "net_income", "operating_cash_flow", "free_cash_flow"])
    for pattern, needs in requirements.items():
        if re.search(pattern, text) and not ("operating_margin" in result and "net_margin" in needs):
            result.extend(needs)
    return list(dict.fromkeys(result))


def plan(
    request: SearchRequest,
    previous: dict | None = None,
    *,
    issuers: tuple[str, ...] = (),
    analytical: bool = False,
) -> QuestionPlan:
    raw = request.question.strip()
    text = raw.casefold()
    periods = period_labels(raw)
    topics = subjects(text)
    entities = [
        name for name in issuers if re.search(r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)", text)
    ]
    follow = bool(
        re.search(
            r"^(?:and |what about|how about|why\b|what changed|what else|did (?:it|that)|what happened)|\b(?:those|same|previously)\b",
            text,
        )
    )
    scope = next(iter(re.findall(r"\b(?:consolidated|standalone)\b", text)), None)
    if "standalone" in text and "consolidated" in text:
        scope = None
    clarification = None
    if previous and follow:
        entities = entities or [name for name in previous.get("entities", []) if name in issuers]
        periods = periods or previous.get("periods", [])
        scope = scope or previous.get("scope")
        if not topics and not words(text) - {"happened", "else", "same", "periods", "those"}:
            topics = previous.get("topics", [])
    if (
        topics == ["cash"]
        and not (
            analytical and ("net debt" in text or "cash conversion" in text or "cash generation" in text)
        )
        and not re.search(r"balances?|equivalents?|in hand", text)
    ):
        if (
            previous
            and follow
            and set(previous.get("topics", []))
            & {"revenue", "net_income", "operating_cash_flow", "free_cash_flow"}
        ):
            topics = [
                "operating_cash_flow",
                "investing_cash_flow",
                "capital_expenditure",
                "free_cash_flow",
            ]
        else:
            clarification = "Do you mean the cash balance or cash generated during the period?"
    if not words(text) and not topics and not re.search(r"summar|overview", text):
        clarification = "Which result, topic or period should I look for?"
    if re.search(r"\b(?:summari[sz]e|summary|overview|key takeaways|main points)\b", text):
        intent = "summary"
    elif re.search(r"\b(?:why|reason|drivers?|caused?|explain)\b", text):
        intent = "explain"
    elif re.search(r"\b(?:risk|risks|exposure|concentration|threat)\b", text):
        intent = "risk"
    elif re.search(r"\b(?:outlook|forecast|guidance|projected|expect)\b", text):
        intent = "outlook"
    elif len(periods) >= 2 or re.search(
        r"\b(?:compar\w*|versus|vs|growth|grow|grew|improve\w*|chang\w*|declin\w*|fell|rose|difference)\b",
        text,
    ):
        intent = "compare"
    else:
        intent = "lookup"
    if re.search(r"\b(?:profitable|profitability)\b", text):
        topics.extend(["revenue", "net_income", "net_margin"])
    if analytical:
        topics = analytical_topics(text, topics)
        movement = re.search(
            r"\b(?:cagr|annualized growth|growth rate|bridge|higher|lower|more profitable|less profitable|expand\w*|shrank|rising|falling)\b",
            text,
        )
        if intent == "lookup" and (growth_quality(text) or movement):
            intent = "compare"
    topics = list(dict.fromkeys(topics))
    aliases = [phrase for topic in topics for phrase in ALIASES.get(topic, ())]
    base = " ".join([raw, scope or "", *(name for name in entities[:3] if name.casefold() not in text)])
    if not subjects(raw) or topics != subjects(raw):
        base += " " + " ".join(t.replace("_", " ") for t in topics)
    if len(periods) > 1:
        # Search for either operand independently. The original question remains immutable.
        from app.vault.chunks import PERIOD

        queries = [
            PERIOD.sub(" ", base) + " " + year + " " + " ".join(aliases[:10]) for year in periods[:2]
        ]
    elif len(entities) > 1:
        objective = base
        for name in entities:
            objective = re.sub(re.escape(name), " ", objective, flags=re.IGNORECASE)
        queries = [" ".join([objective, name, *aliases[:8]]) for name in entities[:2]]
    else:
        queries = [base + " " + " ".join(periods)]
        if aliases:
            queries.append(" ".join([*aliases[:12], *periods]))
    if intent == "explain":
        queries.append(
            "management attributed due to explained costs pricing margin " + " ".join(periods)
        )
    if intent == "risk":
        queries.append("risk concentration mitigation exposure dependence uncertainty renewal")
    if intent == "outlook":
        queries.append("management guidance forecast assumptions expectations limitations")
    return QuestionPlan(
        question=request.question,
        intent=intent,
        entities=tuple(entities),
        topics=tuple(topics),
        periods=tuple(periods),
        scope=scope,
        queries=tuple(dict.fromkeys(q.strip() for q in queries))[:3],
        clarification=clarification,
    )

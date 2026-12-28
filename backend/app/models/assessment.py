"""Closed contracts for the answering stage and the saved assessment."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)


Topic = Literal[
    "earnings", "sales", "profitability", "cash", "debt", "liquidity",
    "income", "price", "trend", "risk", "news", "valuation", "business",
]
Direction = Literal["support", "concern", "context"]
Key = Annotated[str, Field(pattern=r"^[a-z_]{2,40}$")]
Text = Annotated[str, Field(min_length=1, max_length=400)]
Reference = Annotated[str, Field(min_length=1, max_length=512)]

# Each block is rendered in a single AnswerSection (1,400 characters including spaces).
ANALYSIS_LIMIT = 3
ANALYSIS_CHARS = 460
OUTLOOK_LIMIT = 2
OUTLOOK_CHARS = 650
FINDINGS_PER_ENTRY = 3


class InvestorProfile(Contract):
    amount: Text | None = None
    horizon: Text | None = None
    risk: Text | None = None
    goal: Text | None = None
    position: Text | None = None


class AnswerContext(Contract):
    question: Annotated[str, Field(min_length=1, max_length=1200)]
    investment: bool
    profile: InvestorProfile
    topics: tuple[Topic, ...] = Field(max_length=13)
    targeted: bool
    restricted: bool = False


class GroundedEntry(Contract):
    keys: tuple[Key, ...] = Field(min_length=1, max_length=FINDINGS_PER_ENTRY)

    @model_validator(mode="after")
    def distinct_findings(self):
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("Use distinct findings within each entry")
        return self


class Implication(GroundedEntry):
    condition: str = Field(min_length=1, max_length=OUTLOOK_CHARS)


class Interpretation(GroundedEntry):
    """A qualitative reading of cited findings. References are bound from the report."""
    focus: Literal["meaning", "case", "risk"] = "meaning"
    text: str = Field(min_length=1, max_length=ANALYSIS_CHARS)


class Selection(Contract):
    """No arbitrary model-authored prices, instructions or citations cross this boundary."""
    lead: Key
    supporting: tuple[Key, ...] = Field(max_length=3)
    counterpoints: tuple[Key, ...] = Field(max_length=3)
    watch: tuple[Key, ...] = Field(min_length=1, max_length=3)
    analysis: tuple[Interpretation, ...] = Field(default=(), max_length=ANALYSIS_LIMIT)
    outlook: tuple[Implication, ...] = Field(default=(), max_length=OUTLOOK_LIMIT)

    @model_validator(mode="after")
    def unique(self):
        ordered = (self.lead, *self.supporting, *self.counterpoints)
        if len(ordered) != len(set(ordered)) or len(self.watch) != len(set(self.watch)):
            raise ValueError("A finding may occur only once per list")
        return self


class AnswerPlan(Contract):
    edition: Literal[2, 3] = 2
    context: AnswerContext
    selection: Selection | None = None
    mode: Literal["model", "deterministic"]

    @model_validator(mode="after")
    def valid_mode(self):
        if (self.mode == "model") != (self.selection is not None):
            raise ValueError("An assisted assessment needs a validated selection")
        return self


class Signal(Contract):
    key: Key
    topic: Topic
    label: Text
    fact: Text
    meaning: Text
    watch: Text
    direction: Direction
    references: tuple[Reference, ...] = Field(min_length=1, max_length=256)
    period: Text | None = None
    basis: Literal["comparison", "observation", "model", "interpretation", "calculation", "calculated_change"]


class Fit(Contract):
    dimension: Literal["Goal", "Horizon", "Risk", "Position", "Amount", "Valuation"]
    detail: Text
    references: tuple[Reference, ...] = Field(default=(), max_length=256)


class AnswerSeries(Contract):
    """A chronological slice of existing report metrics. Never copy chart values from prose."""
    references: tuple[Reference, ...] = Field(min_length=2, max_length=5)
    comparison: Reference
    change: Text


class AnswerSection(Contract):
    title: Text
    text: Annotated[str, Field(min_length=1, max_length=1400)]
    references: tuple[Reference, ...] = Field(min_length=1, max_length=512)
    series: tuple[AnswerSeries, ...] = Field(default=(), max_length=6)


class OpeningSource(Contract):
    """One set of citations per paragraph in the Python opening."""
    title: Text
    references: tuple[Reference, ...] = Field(min_length=1, max_length=512)


class InvestmentAssessment(Contract):
    version: Literal[1, 2, 3] = 1
    sections: tuple[AnswerSection, ...] = Field(default=(), max_length=18)
    direct_references: tuple[Reference, ...] = Field(default=(), max_length=512)
    opening_sources: tuple[OpeningSource, ...] = Field(default=(), max_length=3)
    plan: AnswerPlan
    conclusion: Literal[
        "Evidence limited", "Mixed evidence", "Worth further research",
        "Price warrants caution", "Risk warrants caution", "Research finding",
    ]
    direct_answer: Annotated[str, Field(min_length=1, max_length=1200)]
    confidence: Literal["limited", "moderate"]
    lead: Signal | None
    supporting: tuple[Signal, ...] = Field(max_length=4)
    counterpoints: tuple[Signal, ...] = Field(max_length=4)
    context: tuple[Signal, ...] = Field(max_length=24)
    fit: tuple[Fit, ...] = Field(max_length=6)
    monitoring: tuple[Signal, ...] = Field(max_length=3)
    uncertainties: tuple[Text, ...] = Field(max_length=12)

    def cited(self):
        yield from self.opening_sources
        yield from self.sections
        if self.lead:
            yield self.lead
        yield from self.supporting
        yield from self.counterpoints
        yield from self.context
        yield from self.monitoring
        yield from self.fit

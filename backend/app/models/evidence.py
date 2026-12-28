"""Evidence contracts shared by research specialists and reports."""
from datetime import date, timezone
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, Field, HttpUrl, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class FinancialPeriod(BaseModel):
    start: date | None = None
    end: date
    label: Text | None = None

    @model_validator(mode="after")
    def check_dates(self):
        if self.start and self.start > self.end:
            raise ValueError("Period start must precede its end")
        return self


class Source(BaseModel):
    name: Text
    url: HttpUrl | None = None
    reference: Text | None = None
    retrieved_at: AwareDatetime
    published_at: AwareDatetime | None = None
    published_on: date | None = None
    listing: Text | None = None
    issuer_id: Text | None = None
    accession: Text | None = None
    form: Text | None = None
    fiscal_year: Text | None = None
    fiscal_quarter: Text | None = None
    reporting_basis: Text | None = None
    related_urls: dict[Text, HttpUrl] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_locator(self):
        if self.url is None and self.reference is None:
            raise ValueError("A source URL or reference is required")
        return self


class DailyBar(BaseModel):
    date: date
    close: Decimal = Field(gt=0, allow_inf_nan=False)
    open: Decimal | None = Field(default=None, allow_inf_nan=False)
    high: Decimal | None = Field(default=None, allow_inf_nan=False)
    low: Decimal | None = Field(default=None, allow_inf_nan=False)
    volume: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)


class FinancialObservation(BaseModel):
    """A numeric value supplied by a data tool with its own reporting period."""

    metric: Text
    value: Decimal = Field(allow_inf_nan=False)
    unit: Text
    period: FinancialPeriod | None = None
    original_label: Text | None = None
    original_unit: Text | None = None
    original_value: Text | None = None
    method: Text | None = None
    price_basis: Literal["session_close", "snapshot"] | None = None
    as_of: AwareDatetime | None = None
    operands: dict[Text, Decimal] = Field(default_factory=dict)

    @model_validator(mode="after")
    def dates_and_values(self):
        if self.as_of and self.period and self.as_of.astimezone(timezone.utc).date() != self.period.end:
            raise ValueError("Observation timestamp and period end disagree")
        if self.price_basis and self.value <= 0:
            raise ValueError("Trading prices must be positive")
        if any(not value.is_finite() for value in self.operands.values()):
            raise ValueError("Observation inputs must be finite")
        ratio_fields = {
            "Net margin": ("net income", "revenue"), "Gross margin": ("gross profit", "revenue"),
            "Operating margin": ("operating income", "revenue"),
            "Debt-to-equity": ("debt", "stockholders’ equity"),
            "Current ratio": ("current assets", "current liabilities"),
            "Net debt / EBITDA": ("net debt", "EBITDA"),
            "Free cash flow margin": ("free cash flow", "revenue"),
            "Cash conversion": ("operating cash flow", "net income"),
            "Interest coverage": ("EBIT", "interest expense"),
            "Quick ratio": ("quick assets", "current liabilities"),
        }
        if self.operands and self.metric in ratio_fields:
            numerator, denominator = (self.operands.get(field) for field in ratio_fields[self.metric])
            if numerator is None or not denominator:
                raise ValueError("Derived ratio requires both inputs and a nonzero denominator")
            expected = numerator / denominator
            if abs(self.value - expected) > Decimal("1e-12") * max(1, abs(expected)):
                raise ValueError("Derived ratio disagrees with its input values")
        if self.metric == "Free cash flow" and self.operands:
            if set(self.operands) != {"operating cash flow", "capital expenditure"} or self.operands["capital expenditure"] < 0:
                raise ValueError("Calculated free cash flow requires cash flow and nonnegative capital spending")
            expected = self.operands["operating cash flow"] - self.operands["capital expenditure"]
            if abs(self.value - expected) > Decimal("1e-12") * max(1, abs(expected)):
                raise ValueError("Free cash flow disagrees with its inputs")
        if self.metric == "Net debt" and self.operands:
            if set(self.operands) != {"total debt", "cash and equivalents"}:
                raise ValueError("Net debt requires debt and cash inputs")
            expected = self.operands["total debt"] - self.operands["cash and equivalents"]
            if abs(self.value - expected) > Decimal("1e-12") * max(1, abs(expected)):
                raise ValueError("Net debt disagrees with its input values")
        return self


class NewsEvent(BaseModel):
    category: Text
    authority: Literal["disclosure", "article", "summary", "headline", "commentary", "speculation"]
    excerpt: str | None = Field(default=None, max_length=420)
    event_date: date | None = None
    publisher_host: Text


class Evidence(BaseModel):
    event: NewsEvent | None = None
    evidence_id: Text
    source: Source
    observation: Text
    period: FinancialPeriod | None = None
    value: Decimal | None = Field(default=None, allow_inf_nan=False)
    unit: Text | None = None
    assumptions: list[Text] = Field(default_factory=list)
    observations: list[FinancialObservation] = Field(default_factory=list)
    price_bars: list[DailyBar] = Field(default_factory=list, max_length=400)

    def available_by(self, cutoff: date) -> bool:
        return (
            (self.period is None or self.period.end <= cutoff)
            and (self.source.published_on is None or self.source.published_on < cutoff)
            and not (self.period and self.period.label in {"annual", "quarterly"}
                     and self.source.retrieved_at.date() > cutoff
                     and not self.source.published_at and not self.source.published_on
                     and self.source.name != "FinPilot calculator")
            and (self.source.published_at is None or self.source.published_at.astimezone(timezone.utc).date() <= cutoff)
        )

    @model_validator(mode="after")
    def check_unit(self):
        if self.value is not None and self.unit is None:
            raise ValueError("Numeric evidence requires a unit")
        if self.price_bars:
            dates = [bar.date for bar in self.price_bars]
            if dates != sorted(set(dates)) or self.period is None or dates[-1] > self.period.end:
                raise ValueError("Historical bars require distinct ordered dates within the evidence period")
        return self

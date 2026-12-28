"""Issuer research lenses. Industry is provider metadata, never inferred from the ticker."""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Sector:
    name: str
    match: str
    metrics: tuple[str, ...]
    exposure: str


PROFILES = (
    Sector("Banking", r"banks?|banking", ("Net interest margin", "Net interest income", "CASA ratio",
           "Gross NPA ratio", "Net NPA ratio", "CET1 ratio"), "funding mix, credit losses and capital buffers"),
    Sector("NBFC", r"nbfc|non.bank(?:ing)? financial", ("AUM", "Disbursements", "Credit cost", "Borrowing cost"),
           "funding tenor versus loan maturity"),
    Sector("IT services", r"it services|information technology services|it consulting",
           ("Deal wins", "Attrition", "Utilisation", "Constant currency growth"), "deal conversion and wage pressure"),
    Sector("SaaS", r"saas|software as a service|subscription software",
           ("ARR", "Net revenue retention", "Recurring revenue", "Customer acquisition cost"), "churn versus acquisition spend"),
    Sector("Semiconductors", r"semiconductors?|chips?", ("Inventory", "Gross margin", "Product mix", "Customer concentration"),
           "inventory cycle, end demand and customer dependence"),
    Sector("FMCG", r"fmcg|packaged foods|tobacco|household.*personal|beverages|consumer staples",
           ("Volume growth", "Market share", "Distribution", "Input costs"), "price versus volume and input inflation"),
    Sector("Pharmaceuticals", r"pharma\w*|drug manufacturers|biotechnology",
           ("Drug pipeline", "Approvals", "Patent expiry", "Research and development"), "pipeline attrition and patent cliffs"),
    Sector("Automobiles", r"auto manufacturers|automobiles?|automotive",
           ("Deliveries", "Capacity utilisation", "Order book"), "utilisation and order cancellations"),
    Sector("Oil and gas", r"oil (?:&|and) gas|petroleum", ("Production", "Refining margins", "Reserves"),
           "commodity price and reserve replacement"),
    Sector("Insurance", r"insurance|insurers?", ("APE", "VNB", "Solvency ratio", "Persistency"),
           "capital adequacy and lapses, use APE/VNB only for life business"),
    Sector("Retail", r"retail\w*|discount stores", ("Same-store sales", "Inventory turnover", "Store expansion"),
           "like-for-like demand versus new openings"),
    Sector("Real estate", r"real estate|property development", ("Bookings", "Collections", "Project pipeline"),
           "conversion to cash and execution delays"),
    Sector("Utilities", r"utilities|electric power", ("Installed capacity", "Capacity utilisation", "Regulated returns"),
           "tariff resets and capacity ramp"),
    Sector("Telecom", r"telecom\w*|wireless carriers", ("ARPU", "Subscribers", "Churn", "Spectrum liabilities"),
           "subscriber economics and spectrum funding"),
)


def profile(brief):
    for field in (brief.industry, brief.sector):
        if field:
            for candidate in PROFILES:
                if re.search(r"\b(?:" + candidate.match + r")\b", field, re.I):
                    return candidate
    return None


def guidance(brief, role):
    sector = profile(brief)
    if not sector and role != "technical":
        if re.search(r"software", brief.industry or "", re.I):
            return "Verify subscription exposure first. If relevant, check recurring revenue, ARR, retention and acquisition costs."
        if re.search(r"credit services", brief.industry or "", re.I):
            return "Check the lending model before using AUM, disbursements, funding cost and credit losses."
    if not sector or role == "technical":
        return ""
    return (f"{sector.name}: check {', '.join(sector.metrics)} where applicable. "
            f"Explain {sector.exposure} using dated issuer evidence. Never infer unavailable KPIs.")


def named(text, metric):
    aliases = {"Net revenue retention": "nrr|retention", "Research and development": "r&d",
               "Capacity utilisation": "capacity utilization", "Utilisation": "utilization",
               "Constant currency growth": "constant-currency growth", "Same-store sales": "same store sales"}
    return bool(re.search(r"\b(?:" + re.escape(metric) + "s?|" + aliases.get(metric, r"(?!)") + r")\b", text, re.I))

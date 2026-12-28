"""Bounded event extraction. Preserve the source headline and keep dates distinct."""
from datetime import date
import re
from urllib.parse import urlsplit

from app.agents.guardrails import detect_prompt_injection
from app.models.evidence import NewsEvent

CATEGORIES = (
    ("Speculation", r"rumou?r|speculat\w*|reportedly|unconfirmed|in talks|may (?:buy|sell|acquire)"),
    ("Analyst commentary", r"analysts?|price target|upgrade[ds]?|downgrade[ds]?|brokerage"),
    ("Regulation", r"regulator\w*|antitrust|fines?|penalt\w*|lawsuit|tax|gst|probe|ruling|approval"),
    ("Acquisition", r"acquir\w*|acquisition|merger|demerger|takeover|buyout"),
    ("Management", r"appoint\w*|resign\w*|steps down|succession|retires"),
    ("Capital allocation", r"buyback|repurchas\w*|dividend\w*|capex|capital spending"),
    ("Material contract", r"contract\w*|deal win|order win|supply agreement|material definitive agreement"),
    ("Product launch", r"launch\w*|unveil\w*|introduces|rolls out"),
    ("Earnings", r"earnings|results|guidance|profit\w*|revenue|eps"),
)
RANK = {"disclosure": 5, "article": 4, "summary": 3, "headline": 2, "commentary": 1, "speculation": 0}


def relevant_headline(headline: str, event: NewsEvent | None = None) -> bool:
    """Narrative eligibility only. Retain every retrieved record in the evidence register."""
    if detect_prompt_injection(headline) or re.search(
        r"\b(?:who is|meet the|biograph\w*|personal life|net worth|profile of|company profile|"
        r"on (?:instagram|facebook|linkedin)|how to recover|share price today|stock price,? chart|"
        r"latest stock news|financials: revenue|price, chart|price today|step.by.step guide|profile:|"
        r"top \d+|\d+ (?:best |top )?(?:stocks|things|reasons|facts|companies|picks))\b",
        headline, re.I,
    ):
        return False
    if event and (event.event_date or event.category not in {"Other development", "Speculation"}):
        return True
    content = headline + " " + (event.excerpt if event and event.excerpt else "")
    return bool(re.search(
        r"\b(?:earnings|results|guidance|profit\w*|revenue|margins?|expenses?|cash flow|growth|"
        r"regulat\w*|litigation|liabilities|risk\w*|debt|cash|filing\w*|8-k|10-[kq]|sales|"
        r"settle\w*|disputes?|deals?|contracts?|agreements?|supply|valuation\w*|analysts?|"
        r"buyback|dividends?|capex|capital spending|merger|demerger|acqui\w*|"
        r"appoint\w*|resign\w*|launch\w*|introduc\w*|expan\w*|approv\w*|investment\w*)\b",
        content, re.I,
    ))


def event_for(headline, source, raw=None, summary=None, official=False):
    host = urlsplit(str(source.url)).hostname
    if not host:
        return None
    excerpt, authority = None, "headline"
    for value, label in ((raw, "article"), (summary, "summary")):
        if not isinstance(value, str):
            continue
        content = " ".join(value[:16000].split())
        if detect_prompt_injection(content) or re.search(r"<script|javascript:", content, re.I):
            continue
        terms = set(re.findall(r"\w{4,}", headline.casefold()))
        candidates = [s for s in re.split(r"(?<=[.!?])\s+", content)
                      if 35 <= len(s) <= 420 and "http" not in s and "|" not in s and s != headline]
        score = lambda s: len(terms.intersection(re.findall(r"\w{4,}", s.casefold())))
        excerpt = max(filter(score, candidates), key=score, default=None)
        if excerpt:
            authority = label
            break
    category = next((name for name, pattern in CATEGORIES if re.search(r"\b(?:" + pattern + r")\b", headline, re.I)),
                    "Other development")
    if category == "Speculation":
        authority = "speculation"
    elif category == "Analyst commentary":
        authority = "commentary"
    elif official:
        authority = "disclosure"
    published = source.published_at.date() if source.published_at else source.published_on
    # Only an explicit completed-event date qualifies. No inferred dates from adjacent article metadata.
    days = set(re.findall(r"\b(?:announced|launched|signed|completed|approved|closed) on (\d{4}-\d\d-\d\d)\b",
                          headline + " " + (excerpt or ""), re.I))
    day = None
    if len(days) == 1 and published:
        try:
            candidate = date.fromisoformat(days.pop())
            if candidate <= published:
                day = candidate
        except ValueError:
            pass
    return NewsEvent(category=category, authority=authority, publisher_host=host, excerpt=excerpt, event_date=day)


def attach_event(result, **kwargs):
    record = result.evidence[-1]
    event = event_for(record.observation, record.source, **kwargs)
    if event:
        record.event = event
        result.data[-1]["event"] = event.model_dump(mode="json", exclude_none=True)


def distinct(rows, limit=8):
    """Rank before collapsing syndicated headlines. Never discard the original evidence."""
    def order(row):
        event = row.get("event") or {}
        return (6 if row.get("filing_form") else RANK.get(event.get("authority"), 2),
                bool(event.get("excerpt")), str(row.get("published_at") or ""))

    settlements = set()
    kept, seen = [], []
    for row in sorted(rows, key=order, reverse=True):
        title = row.get("headline") or row.get("title") or ""
        tokens = set(re.findall(r"\w+", re.split(r"\s[|–-]\s", title)[0].lower()))
        # Collapse differently worded reports only for the same issuer, amount, subject
        # and payment event in the same month. Do not merge unrelated announcements.
        amount = re.search(r"([$₹€£])\s*(\d+(?:\.\d+)?)\s*(bn|billion|million|mn|crore)\b", title, re.I)
        published = str(row.get("published_at") or "")[:7]
        subjects = tokens & {"gas", "oil", "tax", "patent", "debt", "antitrust"}
        if (amount and published and subjects and tokens & {"dispute", "lawsuit", "settlement"}
                and tokens & {"pay", "pays", "settles", "settle"}):
            scale = amount[3].lower()
            key = (published, amount[1], amount[2], {"billion":"bn", "million":"mn"}.get(scale, scale),
                   frozenset(subjects), title.split()[0].casefold())
            if key in settlements:
                continue
            settlements.add(key)
        url = str(row.get("url") or "").split("#")[0].split("?")[0]
        if any((url and url == old_url) or (tokens and (tokens == old or
               len(tokens & old) >= 5 and len(tokens & old) / len(tokens | old) >= .8))
               for old, old_url in seen):
            continue
        seen.append((tokens, url))
        kept.append(row)
        if len(kept) >= limit:
            break
    return kept

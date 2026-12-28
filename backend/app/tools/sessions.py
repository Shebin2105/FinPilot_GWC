"""Bounded cash-equity trading calendars. Outside verified coverage return unconfirmed.

NYSE https://www.nyse.com/trade/hours-calendars
NYSE https://www.nyse.com/publicdocs/ICE_NYSE_2025_Yearly_Trading_Calendar.pdf
Nasdaq https://www.nasdaqtrader.com/TraderNews.aspx?id=ETA2025-1
NSE circulars https://archives.nseindia.com/content/circulars/CMTR71775.pdf
and CMTR65587, 72260, 65729, 72349, 70319 and 76941 (closures and special sessions).
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True)
class Session:
    status: Literal["open", "closed", "unconfirmed"]
    opens: datetime | None = None
    closes: datetime | None = None


_NEW_YORK = "America/New_York"
_INDIA = "Asia/Kolkata"
_US = {"NASDAQ", "NASDAQGS", "NASDAQGM", "NASDAQCM", "NMS", "NGM", "NCM", "NYSE", "NYQ"}
_NSE = {"NSE", "NSI", "NATIONAL STOCK EXCHANGE OF INDIA"}
_CLOSED = {
    (_NEW_YORK, 2025): {"01-01", "01-09", "01-20", "02-17", "04-18", "05-26", "06-19", "07-04",
                       "09-01", "11-27", "12-25"},
    (_NEW_YORK, 2026): {"01-01", "01-19", "02-16", "04-03", "05-25", "06-19", "07-03", "09-07",
                       "11-26", "12-25"},
    (_INDIA, 2025): {"02-26", "03-14", "03-31", "04-10", "04-14", "04-18", "05-01", "08-15",
                     "08-27", "10-02", "10-22", "11-05", "12-25"},
    (_INDIA, 2026): {"01-15", "01-26", "03-03", "03-26", "03-31", "04-03", "04-14", "05-01",
                     "05-28", "06-26", "09-14", "10-02", "10-20", "11-10", "11-24", "12-25"},
}
_US_EARLY = {"2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"}
_NSE_SPECIAL = {
    "2025-02-01": (time(9, 15), time(15, 30)),
    "2026-02-01": (time(9, 15), time(15, 30)),
    "2025-10-21": (time(13, 45), time(14, 45)),
    "2026-11-08": (time(14, 20), time(15, 35)),
}


def exchange_zone(exchange: str | None) -> str | None:
    venue = str(exchange or "").strip().upper()
    if venue in _US:
        return _NEW_YORK
    if venue in _NSE or venue in {"BSE", "BOM"}:
        return _INDIA
    return None


def session_for(exchange: str | None, day: date) -> Session:
    """Scheduled local open and conservative daily-bar completion time."""
    venue = str(exchange or "").strip().upper()
    zone = exchange_zone(venue)
    if venue not in _US | _NSE or (zone, day.year) not in _CLOSED:
        return Session("unconfirmed")
    try:
        tz = ZoneInfo(zone)
    except ZoneInfoNotFoundError:
        return Session("unconfirmed")
    stamp = day.isoformat()
    if venue in _NSE and stamp in _NSE_SPECIAL:
        start, end = _NSE_SPECIAL[stamp]
    elif day.weekday() >= 5 or stamp[5:] in _CLOSED[(zone, day.year)]:
        return Session("closed")
    elif venue in _US:
        start, end = time(9, 30), time(13 if stamp in _US_EARLY else 16)
    else:
        # Allow for the closing auction when the instrument's auction eligibility is unknown.
        start, end = time(9, 15), time(15, 35 if day >= date(2026, 8, 3) else 30)
    return Session("open", datetime.combine(day, start, tz), datetime.combine(day, end, tz))


def quote_status(exchange: str | None, zone: str | None, stamp: datetime, current: datetime) -> str:
    """Judge currency against completed trading sessions, so weekends do not age a close."""
    if stamp > current:
        return "future"
    expected = exchange_zone(exchange)
    if not expected or zone and zone not in {expected, "Asia/Calcutta" if expected == _INDIA else "US/Eastern"}:
        return "unconfirmed"
    try:
        local = ZoneInfo(expected)
    except ZoneInfoNotFoundError:
        return "unconfirmed"
    day = stamp.astimezone(local).date()
    session = session_for(exchange, day)
    if session.status != "open":
        return session.status
    if stamp < session.opens or stamp > session.closes + timedelta(minutes=5):
        return "outside"
    for offset in range(10):
        candidate = current.astimezone(local).date() - timedelta(days=offset)
        if candidate <= day:
            return "close" if stamp >= session.closes else "snapshot"
        recent = session_for(exchange, candidate)
        if recent.status == "unconfirmed":
            return "unconfirmed"
        if recent.closes and recent.closes <= current:
            return "stale"
    return "unconfirmed"

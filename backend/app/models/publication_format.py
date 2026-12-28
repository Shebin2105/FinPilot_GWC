"""Display-only conversions. All underlying amounts retain Decimal precision."""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP


def day(value):
    d = date.fromisoformat(str(value)[:10])
    month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[d.month - 1]
    return f"{d.day} {month} {d.year}"


def _round(value, digits=2):
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def _sign(value, signed):
    return "−" if value < 0 else "+" if signed and value > 0 else ""


def pct(fraction, signed=False):
    value = _round(Decimal(str(fraction)) * 100)
    return f"{_sign(value, signed)}{abs(value)}%"


def multiple(value):
    rounded = _round(value, 1)
    return f"{_sign(rounded, False)}{abs(rounded)}×"


def money(value, currency, per_share=False):
    value = Decimal(str(value))
    code = currency.split("/")[0]
    symbol = {"USD": "$", "INR": "₹"}.get(code, code + " ")
    scales = ((12, " lakh crore"), (7, " crore")) if code == "INR" else (
        (12, "T"), (9, "B"), (6, "M"), (3, "K"))
    magnitude, label = (0, "") if per_share or "/" in currency else next(
        ((n, unit) for n, unit in scales if abs(value) >= 10**n), (0, ""))
    amount = _round(abs(value) / 10**magnitude)
    number = f"{amount:,}"
    if code == "INR":
        whole, fraction = str(amount).split(".")
        groups = [whole[-3:]]
        whole = whole[:-3]
        while whole:
            groups.insert(0, whole[-2:])
            whole = whole[:-2]
        number = ",".join(groups) + ("" if label and fraction == "00" else "." + fraction)
    return _sign(value, False) + symbol + number + label

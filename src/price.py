"""Price limits written inside a query: "shoes under $20" -> ("shoes", None, 20.0)."""
import re

from .config import INR_PER_USD

_NOT_MONEY = (r"(?!\s*-?\s*(?:gb|tb|mb|mah|mp|hz|ghz|mhz|mbps|inch|inches|in\b|mm|cm|m\b|w\b|watts?|v\b|g\b|kg|"
              r"ml|cells?|cores?|ports?|years?|months?|days?|stars?|persons?|people|pcs|pieces|%|\"))")
_AMOUNT = (r"(?P<pre{n}>\$|usd|₹|rs\.?|inr)?\s*(?P<num{n}>\d[\d,]*(?:\.\d+)?)(?P<k{n}>k\b)?(?![\w.]*\w)" + _NOT_MONEY
           + r"\s*(?P<post{n}>\$|usd\b|dollars?\b|bucks\b|₹|rs\b\.?|rupees?\b|inr\b)?")
_A, _B = _AMOUNT.replace("{n}", "1"), _AMOUNT.replace("{n}", "2")
_MAX = r"(?:under|below|less than|lower than|cheaper than|up ?to|at most|no more than|not more than|maximum|max|within|budget(?: of| is)?|<=?)"
_MIN = r"(?:over|above|more than|higher than|at least|no less than|minimum|min|starting (?:at|from)|>=?)"

_BETWEEN = re.compile(rf"\b(?:between|from)\s+{_A}\s*(?:and|to|-)\s*{_B}", re.I)
_RANGE = re.compile(rf"{_A}\s*(?:-|to)\s*{_B}", re.I)
_UPPER = re.compile(rf"(?<!\w){_MAX}\s*{_A}", re.I)
_LOWER = re.compile(rf"(?<!\w){_MIN}\s*{_A}", re.I)
_OR_LESS = re.compile(rf"{_A}\s*(?:or (?:less|under|below|cheaper)|max(?:imum)?)\b", re.I)


def _usd(match: re.Match, n: int, currency: str = "") -> float:
    value = float(match[f"num{n}"].replace(",", "")) * (1000 if match[f"k{n}"] else 1)
    unit = (match[f"pre{n}"] or match[f"post{n}"] or currency).lower()
    return value / INR_PER_USD if unit.startswith(("₹", "rs", "rupee", "inr")) else value


def _unit(match: re.Match) -> str:
    return next((match[g] for g in ("pre1", "post1", "pre2", "post2") if match[g]), "")


def parse_price_limits(query: str) -> tuple[str, float | None, float | None]:
    """Return (query without the price phrase, minimum, maximum) in dollars."""
    low = high = None
    for pattern in (_BETWEEN, _RANGE):
        match = pattern.search(query)
        if match and (pattern is _BETWEEN or _unit(match)):
            low, high = sorted((_usd(match, 1, _unit(match)), _usd(match, 2, _unit(match))))
            query = query[:match.start()] + " " + query[match.end():]
            break
    else:
        for pattern in (_UPPER, _OR_LESS):
            match = pattern.search(query)
            if match:
                high = _usd(match, 1)
                query = query[:match.start()] + " " + query[match.end():]
                break
        match = _LOWER.search(query)
        if match:
            low = _usd(match, 1)
            query = query[:match.start()] + " " + query[match.end():]
    return re.sub(r"\s+", " ", query).strip(), low, high

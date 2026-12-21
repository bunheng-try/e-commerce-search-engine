"""Text normalisation shared by documents and queries."""
import re
import unicodedata

STOPWORDS = frozenset(
    """a an and are as at be been but by can do does for from had has have he her
    his i if in into is it its me my no nor not of on or our she so some such than
    that the their them then there these they this those to too under up us very was we
    were what when where which while who why will with you your""".split()
)

BOILERPLATE = [
    re.compile(p, re.I)
    for p in (
        r"\.{3}\s*view more",
        r"only genuine products\.?",
        r"\b\d+\s+day replacement guarantee\.?",
        r"free shipping\.?",
        r"cash on delivery!?",
        r"\bat best prices?( with)?",
        r"(from|at|on|only at)?\s*flipkart\.com",
        r"\bonline (at|in) (rs\.?\s*[\d,]+|india)( in india)?",
        r"\bfor rs\.?\s*[\d,]+( online)?",
        r"\bprice:?\s*rs\.?\s*[\d,]+",
        r"\brs\.?\s*[\d,]+",
    )
]

IRREGULAR = {"woman": "women", "man": "men", "child": "kid", "children": "kid"}

VARIANTS = [
    (re.compile(rf"\b{a}[\s-]?{b}"), a + b)
    for a, b in (("pen", "drive"), ("power", "bank"), ("smart", "watch"), ("head", "phone"),
                 ("ear", "phone"), ("head", "set"), ("key", "board"), ("lap", "top"),
                 ("mouse", "pad"), ("flip", "flop"), ("sweat", "shirt"), ("t", "shirt"),
                 ("wi", "fi"), ("blue", "tooth"))
] + [
    (re.compile(r"\b(smart|cell)[\s-]?phone"), "mobile phone"),
    (re.compile(r"\badaptor"), "adapter"),
    (re.compile(r"\bcolour"), "color"),
    (re.compile(r"\bgrey\b"), "gray"),
]

UNITS = r"mah|gb|tb|mb|mbps|ghz|mhz|mm|cm|inch|w|v|ml|kg|g"
_UNIT_RE = re.compile(rf"\b(\d+(?:\.\d+)?)\s+({UNITS})\b")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./_][a-z0-9]+)*")
_DECIMAL_RE = re.compile(r"\d+\.\d+[a-z]*")


def strip_boilerplate(text: str) -> str:
    for pattern in BOILERPLATE:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalise(text: str) -> str:
    """Lowercase, fold accents, and unify the spellings we know are equivalent."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("\u2019", "'").replace("`", "'")
    text = re.sub(r"'s\b|s'(?=\s|$)", "s", text)
    text = text.replace("'", "")
    for pattern, replacement in VARIANTS:
        text = pattern.sub(replacement, text)
    return _UNIT_RE.sub(r"\1\2", text)


def stem(token: str) -> str:
    """Light plural stemmer (shoes -> shoe, watches -> watch)."""
    if token in IRREGULAR:
        return IRREGULAR[token]
    if len(token) <= 3 or not token.isalpha():
        return token
    if token == "womens":
        return "women"
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "sses", "xes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def surface_tokens(text: str) -> list[str]:
    """Unstemmed tokens. Compound tokens give their joined form and their parts."""
    out = []
    for raw in _TOKEN_RE.findall(normalise(text)):
        parts = re.split(r"[-./_]", raw)
        if len(parts) == 1 or _DECIMAL_RE.fullmatch(raw):
            candidates = [raw]
        else:
            candidates = ["".join(parts)] + parts
        for token in candidates:
            if token in STOPWORDS or (len(token) == 1 and not token.isdigit()):
                continue
            out.append(token)
    return out


def tokenize(text: str) -> list[str]:
    """Index terms: surface tokens after stemming."""
    return [stem(t) for t in surface_tokens(text)]

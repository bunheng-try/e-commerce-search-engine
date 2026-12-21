"""Stage 3: query processing and typo recovery (owner: Ki Arifin)."""
import math
import re
from collections.abc import Callable

from rapidfuzz import process
from rapidfuzz.distance import OSA

from .text import STOPWORDS, normalise, stem, surface_tokens

ABBREVIATIONS = {
    "bt": "bluetooth", "hdfone": "headphone", "hdphone": "headphone",
    "chgr": "charger", "spkr": "speaker", "lappy": "laptop",
    "mob": "mobile", "batt": "battery", "wrls": "wireless", "wless": "wireless",
    "snkrs": "sneakers", "blk": "black", "wht": "white", "wmn": "women",
    "wmns": "women", "cam": "camera", "pwr": "power", "scrn": "screen",
    "tee": "tshirt", "tees": "tshirt",
}

MIN_LEN = 4
MIN_TARGET_DF = 2
RARE_DF = 3
COMMON_RATIO = 25


def max_distance(length: int) -> int:
    return 1 if length <= 5 else 2 if length <= 9 else 3


class TypoCorrector:
    def __init__(self, surface_df: dict[str, int],
                 cooccurs: Callable[[str, str], int] | None = None,
                 stem_df: Callable[[str], int] | None = None,
                 protected: frozenset[str] = frozenset()):
        self.df = surface_df
        self.stems = {stem(w) for w in surface_df}
        self.cooccurs, self.stem_df = cooccurs, stem_df
        self.protected = protected
        self.by_length: dict[int, list[str]] = {}
        for w, n in surface_df.items():
            if n >= MIN_TARGET_DF and len(w) >= 3 and w.isalpha():
                self.by_length.setdefault(len(w), []).append(w)

    def known(self, word: str) -> bool:
        return word in self.df or stem(word) in self.stems

    def split(self, word: str) -> list[str] | None:
        """Best split into two catalogue words that occur together in a product."""
        best, best_score = None, 0
        for i in range(3, len(word) - 2):
            left, right = word[:i], word[i:]
            if self.df.get(left, 0) >= MIN_TARGET_DF and self.df.get(right, 0) >= MIN_TARGET_DF:
                together = self.cooccurs(stem(left), stem(right)) if self.cooccurs else 1
                if together > best_score:
                    best, best_score = [left, right], together
        return best

    def neighbours(self, word: str, limit: int) -> list[tuple[str, int, int]]:
        """Catalogue words within `limit` edits. Only similar lengths can qualify."""
        pool = [w for n in range(len(word) - limit, len(word) + limit + 1)
                for w in self.by_length.get(n, ())]
        return process.extract(word, pool, scorer=OSA.distance, score_cutoff=limit, limit=None)

    def seller_typo(self, word: str) -> str | None:
        """'battrey' occurs in the catalogue, but 'battery' is far more common."""
        n = self.df.get(word, 0)
        if n > RARE_DF or len(word) < 6 or word in self.protected or not word.isalpha():
            return None
        near = [(self.df[w], w) for w, d, _ in self.neighbours(word, 1)
                if d == 1 and stem(w) != stem(word)]
        if near and max(near)[0] >= COMMON_RATIO * max(n, 1):
            return max(near)[1]
        return None

    def closest(self, word: str, context: list[str]) -> str | None:
        matches = self.neighbours(word, max_distance(len(word)))

        def score(match) -> float:
            candidate, distance, _ = match
            value = -float(distance)
            value += 0.5 if candidate[0] == word[0] else 0.0
            value += 0.12 * math.log(self.df[candidate])
            value += 0.2 if len(candidate) >= len(word) else 0.0
            if self.cooccurs and self.stem_df and context:
                target = stem(candidate)
                value += 1.5 * max(self.cooccurs(target, stem(c)) for c in context) / self.stem_df(target)
            return value

        return max(matches, key=score)[0] if matches else None

    def correct(self, query: str) -> dict:
        words = [w for w in re.findall(r"[a-z0-9]+(?:[-./_][a-z0-9]+)*", normalise(query))]
        context = [w for w in words if w not in STOPWORDS and self.known(w)]
        output: list[str] = []
        changes: list[dict] = []
        for word in words:
            new, kind = word, None
            if word in STOPWORDS:
                pass
            elif word in ABBREVIATIONS:
                new, kind = ABBREVIATIONS[word], "abbreviation"
            elif self.known(word):
                fixed = self.seller_typo(word)
                if fixed:
                    new, kind = fixed, "spelling"
            elif not word.isalpha() or len(word) < MIN_LEN:
                pass
            else:
                parts = self.split(word)
                if parts:
                    new, kind = " ".join(parts), "split"
                else:
                    candidate = self.closest(word, context)
                    if candidate:
                        new, kind = candidate, "spelling"
            output.append(new)
            if kind:
                changes.append({"from": word, "to": new, "type": kind})
        return {"original": query, "corrected": " ".join(output), "changes": changes}


def query_terms(text: str, known_stems) -> list[str]:
    """Distinct index terms for a query."""
    terms = dict.fromkeys(stem(t) for t in surface_tokens(text))
    return [t for t in terms if t in known_stems]

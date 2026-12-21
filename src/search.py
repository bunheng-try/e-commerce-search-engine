"""Stage 4: BM25 ranking and metadata filtering (owner: Try Bunheng)."""
import heapq
import json
import math
from dataclasses import dataclass, field, replace

from .config import B, CATEGORY_BOOST, CLEAN_JSON, INDEX_JSON, K1, TOP_K
from .indexer import InvertedIndex
from .price import parse_price_limits
from .text import stem, surface_tokens, tokenize
from .typo import TypoCorrector, query_terms


@dataclass
class Filters:
    department: str | None = None
    category: str | None = None
    brands: list[str] = field(default_factory=list)
    min_price: float | None = None
    max_price: float | None = None

    def accepts(self, p: dict) -> bool:
        return ((not self.department or p["department"] == self.department)
                and (not self.category or p["category"] == self.category)
                and (not self.brands or p["brand"] in self.brands)
                and (self.min_price is None or p["price"] >= self.min_price)
                and (self.max_price is None or p["price"] <= self.max_price))

    def narrowed(self, low: float | None, high: float | None) -> "Filters":
        """Combine with limits written in the query; the stricter limit wins."""
        lows = [x for x in (self.min_price, low) if x is not None]
        highs = [x for x in (self.max_price, high) if x is not None]
        return replace(self, min_price=max(lows, default=None), max_price=min(highs, default=None))


class SearchEngine:
    def __init__(self, products: list[dict], index: InvertedIndex, k1: float = K1,
                 b: float = B, boost: float = CATEGORY_BOOST):
        if len(products) != index.n_docs:
            raise ValueError("Index and product file do not match; rebuild the index.")
        self.products, self.index, self.k1, self.b = products, index, k1, b
        self.boost = boost
        self.doc_of = {p["product_id"]: d for d, p in enumerate(products)}
        self.category_terms = {p["category"]: frozenset(tokenize(p["category"])) for p in products}
        brand_words = frozenset(w for p in products for w in surface_tokens(p["brand"]))
        self.corrector = TypoCorrector(index.surface_df, self._cooccurrence, index.df, brand_words)

    @classmethod
    def load(cls, products_path=CLEAN_JSON, index_path=INDEX_JSON) -> "SearchEngine":
        with open(products_path, encoding="utf-8") as f:
            products = json.load(f)
        return cls(products, InvertedIndex.load(index_path))

    def _cooccurrence(self, a: str, b: str) -> int:
        """Number of products that contain both terms."""
        pa, pb = self.index.postings.get(a, {}), self.index.postings.get(b, {})
        return len(pa.keys() & pb.keys())

    def idf(self, term: str) -> float:
        n = self.index.df(term)
        return math.log(1 + (self.index.n_docs - n + 0.5) / (n + 0.5))

    def bm25(self, terms: list[str]) -> dict[int, float]:
        """Scores for every product containing at least one query term."""
        k1, b, avg = self.k1, self.b, self.index.avg_len
        doc_len = self.index.doc_len
        scores: dict[int, float] = {}
        for term in terms:
            idf = self.idf(term)
            for doc, tf in self.index.postings.get(term, {}).items():
                norm = k1 * (1 - b + b * doc_len[doc] / avg)
                scores[doc] = scores.get(doc, 0.0) + idf * tf * (k1 + 1) / (tf + norm)
        return scores

    def covers(self, terms: list[str], doc: int) -> bool:
        return all(doc in self.index.postings.get(t, ()) for t in terms)

    def matching(self, response: dict) -> list[dict]:
        """Results that contain every query word and share the best one's category."""
        full = [p for p in response["results"] if self.covers(response["terms"], self.doc_of[p["product_id"]])]
        return [p for p in full if p["category"] == full[0]["category"]]

    def score(self, terms: list[str]) -> dict[int, float]:
        """BM25, raised for products whose category the query names."""
        scores = self.bm25(terms)
        wanted = set(terms)
        named = {c for c, words in self.category_terms.items() if words and words <= wanted}
        if named and self.boost != 1:
            for doc in scores:
                if self.products[doc]["category"] in named and self.covers(terms, doc):
                    scores[doc] *= self.boost
        return scores

    def search(self, query: str, filters: Filters | None = None,
               top_k: int | None = TOP_K, fix_typos: bool = True) -> dict:
        text, low, high = parse_price_limits(query)
        filters = (filters or Filters()).narrowed(low, high)
        correction = (self.corrector.correct(text) if fix_typos
                      else {"original": text, "corrected": text, "changes": []})
        terms = query_terms(correction["corrected"], self.index.postings)
        scores = self.score(terms)
        if filters != Filters():
            scores = {d: s for d, s in scores.items() if filters.accepts(self.products[d])}
        top = heapq.nsmallest(top_k or len(scores), scores.items(), key=lambda x: (-x[1], x[0]))
        return {
            "query": query,
            "correction": correction,
            "terms": terms,
            "unmatched": [w for w in dict.fromkeys(surface_tokens(correction["corrected"]))
                          if not self.index.df(stem(w))],
            "price_limits": (low, high),
            "filters": filters,
            "total": len(scores),
            "results": [{**self.products[d], "score": round(s, 4)} for d, s in top],
        }

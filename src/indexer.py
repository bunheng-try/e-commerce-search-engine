"""Stage 2: inverted index and document statistics (owner: Try Bunheng)."""
import json
from collections import Counter, defaultdict

from .config import CLEAN_JSON, FIELD_WEIGHTS, INDEX_JSON
from .text import stem, surface_tokens


def field_text(product: dict, field: str) -> str:
    if field == "specifications":
        return " ".join(f"{k} {v}" for k, v in product["specifications"].items()
                        if v.lower() not in ("no", "yes"))
    return product[field] or ""


class InvertedIndex:
    def __init__(self):
        self.postings: dict[str, dict[int, int]] = {}
        self.doc_len: list[int] = []
        self.avg_len = 0.0
        self.surface_df: dict[str, int] = {}

    @property
    def n_docs(self) -> int:
        return len(self.doc_len)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    @classmethod
    def build(cls, products: list[dict], weights: dict[str, int] = FIELD_WEIGHTS) -> "InvertedIndex":
        index = cls()
        postings: dict[str, dict[int, int]] = defaultdict(dict)
        surface_df: Counter = Counter()
        for doc, product in enumerate(products):
            tf: Counter = Counter()
            words = set()
            for field, weight in weights.items():
                for word in surface_tokens(field_text(product, field)):
                    tf[stem(word)] += weight
                    words.add(word)
            for term, freq in tf.items():
                postings[term][doc] = freq
            surface_df.update(words)
            index.doc_len.append(sum(tf.values()))
        index.postings = dict(postings)
        index.avg_len = sum(index.doc_len) / max(1, index.n_docs)
        index.surface_df = dict(sorted(surface_df.items()))
        return index

    def save(self, path=INDEX_JSON) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "doc_len": self.doc_len,
                "avg_len": self.avg_len,
                "surface_df": self.surface_df,
                "postings": {t: [list(p), list(p.values())] for t, p in self.postings.items()},
            }, f, separators=(",", ":"))

    @classmethod
    def load(cls, path=INDEX_JSON) -> "InvertedIndex":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        index = cls()
        index.doc_len, index.avg_len = data["doc_len"], data["avg_len"]
        index.surface_df = data["surface_df"]
        index.postings = {t: dict(zip(d, f)) for t, (d, f) in data["postings"].items()}
        return index


if __name__ == "__main__":
    with open(CLEAN_JSON, encoding="utf-8") as f:
        built = InvertedIndex.build(json.load(f))
    built.save()
    print(f"Indexed {built.n_docs:,} products, {len(built.postings):,} terms, "
          f"average length {built.avg_len:.1f}")

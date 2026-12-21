"""Stage 5: retrieval evaluation (owner: Ki Arifin)."""
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter

from .config import B, CATEGORY_BOOST, FIELD_WEIGHTS, K1, QUERIES_JSON, RESULTS_JSON, TUNING_JSON
from .indexer import InvertedIndex
from .search import SearchEngine
from .typo import query_terms


def precision_at_k(ranked, relevant, k):
    return sum(d in relevant for d in ranked[:k]) / k


def recall_at_k(ranked, relevant, k):
    return sum(d in relevant for d in ranked[:k]) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked, relevant):
    return next((1 / i for i, d in enumerate(ranked, 1) if d in relevant), 0.0)


def average_precision(ranked, relevant):
    hits = total = 0
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant) if relevant else 0.0


def ndcg_at_k(ranked, grades, k):
    def dcg(values):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(values))
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return dcg([grades.get(d, 0) for d in ranked[:k]]) / ideal if ideal else 0.0


def field_value(product: dict, name: str) -> str:
    if name == "text":
        return product["title"] + " " + " ".join(product["specifications"].values())
    if name in ("title", "brand", "description"):
        return product[name]
    return product["specifications"].get(name, "")


def judge(rule: dict, products: list[dict]) -> dict[int, int]:
    """Grade every product for one query; 'A|B' means field A or field B."""
    grades = {}
    for doc, product in enumerate(products):
        if not re.search(rule["category"], product["category"]):
            continue
        ok = all(any(re.search(pattern, field_value(product, name), re.I) for name in fields.split("|"))
                 for fields, pattern in rule.items() if fields != "category")
        grades[doc] = 2 if ok else 1
    return grades


class TfIdf:
    """Cosine TF-IDF baseline over the same index."""

    def __init__(self, engine: SearchEngine):
        self.index = engine.index
        self.idf = {t: math.log(self.index.n_docs / len(p)) for t, p in self.index.postings.items()}
        norms = [0.0] * self.index.n_docs
        for term, posting in self.index.postings.items():
            for doc, tf in posting.items():
                norms[doc] += (tf * self.idf[term]) ** 2
        self.norms = [math.sqrt(n) or 1.0 for n in norms]

    def rank(self, query: str) -> list[int]:
        scores: Counter = Counter()
        for term in query_terms(query, self.index.postings):
            for doc, tf in self.index.postings[term].items():
                scores[doc] += tf * self.idf[term] ** 2 / self.norms[doc]
        return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def bm25_rank(engine: SearchEngine, query: str, fix: bool, boost: bool = True) -> list[int]:
    text = engine.corrector.correct(query)["corrected"] if fix else query
    terms = query_terms(text, engine.index.postings)
    scores = engine.score(terms) if boost else engine.bm25(terms)
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def measure(rank, queries, judgments, key) -> tuple[dict, list[dict]]:
    rows = []
    for q in queries:
        grades = judgments[q["id"]]
        relevant = {d for d, g in grades.items() if g == 2}
        ranked = rank(q[key])
        rows.append({
            "id": q["id"], "query": q[key], "relevant": len(relevant),
            "P@5": precision_at_k(ranked, relevant, 5),
            "P@10": precision_at_k(ranked, relevant, 10),
            "R@5": recall_at_k(ranked, relevant, 5),
            "R@10": recall_at_k(ranked, relevant, 10),
            "R@50": recall_at_k(ranked, relevant, 50),
            "MRR": reciprocal_rank(ranked, relevant),
            "MAP": average_precision(ranked, relevant),
            "NDCG@10": ndcg_at_k(ranked, grades, 10),
        })
    names = [n for n in rows[0] if n not in ("id", "query", "relevant")]
    return {n: round(statistics.mean(r[n] for r in rows), 4) for n in names}, rows


def tune(products, queries, judgments) -> list[dict]:
    """Grid search on the tuning queries only."""
    flat = {f: 1 for f in FIELD_WEIGHTS}
    rows = []
    for label, weights in (("flat", flat), ("weighted", FIELD_WEIGHTS)):
        index = InvertedIndex.build(products, weights)
        for k1 in (0.8, 1.2, 1.6, 2.0):
            for b in (0.3, 0.5, 0.75, 0.9):
                engine = SearchEngine(products, index, k1, b)
                for boost in (1.0, 1.25, 1.5, 2.0):
                    engine.boost = boost
                    mean, _ = measure(lambda q: bm25_rank(engine, q, False), queries, judgments, "query")
                    rows.append({"fields": label, "k1": k1, "b": b, "boost": boost, **mean})
    return sorted(rows, key=lambda r: (-r["NDCG@10"], -r["MAP"]))


def misspell(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(("swap", "drop", "double", "replace"))
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "drop":
        return word[:i] + word[i + 1:]
    if kind == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i + 1:]


def typo_accuracy(engine: SearchEngine, queries, n=500, seed=7) -> dict:
    """Isolated-word correction on random one-edit typos, without query context."""
    rng = random.Random(seed)
    words = sorted(w for w, df in engine.index.surface_df.items()
                   if df >= 5 and len(w) >= 5 and w.isalpha())
    tested = fixed = 0
    while tested < n:
        word = rng.choice(words)
        typo = misspell(word, rng)
        if engine.corrector.known(typo):
            continue
        tested += 1
        result = engine.corrector.correct(typo)["corrected"]
        fixed += query_terms(result, engine.index.postings) == query_terms(word, engine.index.postings)
    changed = [q["query"] for q in queries if engine.corrector.correct(q["query"])["changes"]]
    return {"random typos tested": tested, "corrected to the right word": round(fixed / tested, 4),
            "clean queries tested": len(queries), "clean queries wrongly changed": len(changed),
            "wrongly changed": changed}


def latency(engine: SearchEngine, queries, rounds=20) -> dict:
    out = {}
    for label, key in (("clean queries", "query"), ("misspelled queries", "typo_query")):
        times = []
        for _ in range(rounds):
            for q in queries:
                start = time.perf_counter()
                engine.search(q[key])
                times.append((time.perf_counter() - start) * 1000)
        times.sort()
        out[label] = {"mean ms": round(statistics.mean(times), 2),
                      "median ms": round(statistics.median(times), 2),
                      "p95 ms": round(times[int(0.95 * len(times))], 2)}
    return out


def evaluate() -> dict:
    engine = SearchEngine.load()
    with open(QUERIES_JSON, encoding="utf-8") as f:
        queries = json.load(f)
    judgments = {q["id"]: judge(q["relevant"], engine.products) for q in queries}
    test = [q for q in queries if q["split"] == "test"]
    tfidf = TfIdf(engine)
    systems = {
        "TF-IDF cosine": tfidf.rank,
        "BM25": lambda q: bm25_rank(engine, q, False, boost=False),
        "BM25 + category": lambda q: bm25_rank(engine, q, False),
        "Full system": lambda q: bm25_rank(engine, q, True),
    }
    results = {"settings": {"k1": K1, "b": B, "category boost": CATEGORY_BOOST, "field weights": FIELD_WEIGHTS},
               "products": len(engine.products), "test queries": len(test),
               "clean": {}, "misspelled": {}}
    for name, rank in systems.items():
        results["clean"][name], clean_rows = measure(rank, test, judgments, "query")
        results["misspelled"][name], typo_rows = measure(rank, test, judgments, "typo_query")
    sizes = [sum(g == 2 for g in judgments[q["id"]].values()) for q in test]
    results["best possible recall"] = {
        f"R@{k}": round(statistics.mean(min(k, n) / n for n in sizes), 4) for k in (5, 10, 50)}
    results["per query (final system)"] = {"clean": clean_rows, "misspelled": typo_rows}
    results["typo recovery"] = typo_accuracy(engine, queries)
    results["latency"] = latency(engine, queries)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    return results


def run_tuning() -> None:
    engine = SearchEngine.load()
    with open(QUERIES_JSON, encoding="utf-8") as f:
        queries = [q for q in json.load(f) if q["split"] == "tune"]
    rows = tune(engine.products, queries, {q["id"]: judge(q["relevant"], engine.products) for q in queries})
    with open(TUNING_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print(f"{len(rows)} settings on {len(queries)} tuning queries. Put the best one in src/config.py.")
    for row in rows[:8]:
        print({k: row[k] for k in ("fields", "k1", "b", "boost", "P@5", "MAP", "NDCG@10")})


def print_report(r: dict) -> None:
    for block in ("clean", "misspelled"):
        print(f"\n{block.upper()} QUERIES ({r['test queries']} test queries)")
        names = list(next(iter(r[block].values())))
        print(f"{'':<22}" + "".join(f"{n:>9}" for n in names))
        for system, row in r[block].items():
            print(f"{system:<22}" + "".join(f"{row[n]:>9.3f}" for n in names))
    print("\nBEST POSSIBLE RECALL", r["best possible recall"])
    print("TYPO RECOVERY", r["typo recovery"])
    print("LATENCY", r["latency"])


if __name__ == "__main__":
    if sys.argv[1:] == ["tune"]:
        run_tuning()
    else:
        print_report(evaluate())

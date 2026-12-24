"""Evaluation of the RAG retrieval step: BM25, embeddings, and both combined.

Uses the metrics and rule-based judgments of src/evaluate.py on two kinds of
query in data/rag_queries.json: "natural" (a need, in words that products often
do not contain) and "keyword". Generated answers are not scored here.

Settings are chosen on the 26 "dev" queries; the 22 "test" queries are reported.
`python -m src.evaluate_rag tune` tries the settings.
`python -m src.evaluate_rag` prints a table and writes data/rag_results.json.
"""
import json
import sys

from .config import CONTEXT_SIZE, COVERAGE_POWER, DATA, EMBEDDING_MODEL, RAG_RESULTS_JSON
from .dense import DenseIndex
from .evaluate import judge, measure
from .rag import HybridRetriever
from .search import SearchEngine

METRICS = ("P@5", "P@10", "MRR", "NDCG@10")


def evaluate(engine: SearchEngine, dense: DenseIndex, split: str = "test", power: float = COVERAGE_POWER) -> dict:
    queries = json.loads((DATA / "rag_queries.json").read_text(encoding="utf-8"))
    queries = [q for q in queries if q["split"] == split]
    judgments = {q["id"]: judge(q["relevant"], engine.products) for q in queries}
    empty = [i for i, grades in judgments.items() if 2 not in grades.values()]
    if empty:
        raise ValueError(f"No product is relevant to {empty}; fix the rule.")
    retriever = HybridRetriever(engine, dense)
    retriever.coverage_power = power
    systems = {
        "BM25": retriever.bm25,
        "Embeddings": retriever.semantic,
        "Hybrid (RRF)": lambda q: [engine.doc_of[h.product["product_id"]] for h in retriever.fuse(q)],
    }
    out = {"model": EMBEDDING_MODEL, "context size": CONTEXT_SIZE, "coverage power": power, "split": split}
    for kind in ("natural", "keyword"):
        chosen = [q for q in queries if q["type"] == kind]
        out[kind] = {"queries": len(chosen), "systems": {}, "per query NDCG@10": {}}
        for name, rank in systems.items():
            mean, rows = measure(rank, chosen, judgments, "query")
            out[kind]["systems"][name] = {m: mean[m] for m in METRICS}
            for row in rows:
                out[kind]["per query NDCG@10"].setdefault(row["query"], {})[name] = round(row["NDCG@10"], 3)
    return out


def print_report(results: dict) -> None:
    for kind in ("natural", "keyword"):
        print(f"\n{kind.upper()} QUERIES ({results[kind]['queries']})")
        print(f"{'':<14}" + "".join(f"{m:>9}" for m in METRICS))
        for name, row in results[kind]["systems"].items():
            print(f"{name:<14}" + "".join(f"{row[m]:>9.3f}" for m in METRICS))


if __name__ == "__main__":
    search_engine = SearchEngine.load()
    dense_index = DenseIndex.load(search_engine.products)
    if sys.argv[1:] == ["tune"]:
        for value in (0, 1, 2, 3):
            print(f"\n=== coverage power {value} ===", end="")
            print_report(evaluate(search_engine, dense_index, "dev", value))
        sys.exit()
    report = evaluate(search_engine, dense_index)
    RAG_RESULTS_JSON.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print_report(report)

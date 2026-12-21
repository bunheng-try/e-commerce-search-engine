"""Human relevance judgments."""
import json
import random
import statistics
import sys
from collections import Counter
from itertools import combinations

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .config import QUERIES_JSON, ROOT
from .evaluate import TfIdf, bm25_rank, judge, ndcg_at_k, precision_at_k
from .search import SearchEngine

FOLDER = ROOT / "judging"
JUDGES = ("Try Bunheng", "Ki Arifin", "Sorn Leang")
N_QUERIES = 20
DEPTH = 5
HEADERS = ("Row", "Shopper searched for", "Product", "Category", "Brand", "Price",
           "Main specifications", "Grade (0, 1 or 2)")
GUIDE = [
    "How to grade",
    "Imagine you typed the words in the column 'Shopper searched for'. Is this product what you wanted?",
    "2 = Yes. It is the right kind of product and fits every word of the search.",
    "1 = Partly. Right kind of product, but something is different (brand, size, material).",
    "0 = No. It is a different kind of product.",
    "Work alone and do not discuss grades until all three sheets are finished.",
    "Fill in every yellow cell on the sheet 'Grades', save, and close Excel.",
]


def sheet_path(name: str, folder=None):
    return (folder or FOLDER) / f"judgments_{name.replace(' ', '_')}.xlsx"


def systems(engine: SearchEngine) -> dict:
    return {"TF-IDF cosine": TfIdf(engine).rank,
            "BM25": lambda q: bm25_rank(engine, q, False, boost=False),
            "BM25 + category": lambda q: bm25_rank(engine, q, False),
            "Full system": lambda q: bm25_rank(engine, q, True)}


def chosen_queries() -> list[dict]:
    with open(QUERIES_JSON, encoding="utf-8") as f:
        test = [q for q in json.load(f) if q["split"] == "test"]
    return random.Random(2026).sample(test, N_QUERIES)


def pool(engine: SearchEngine) -> list[tuple[dict, int]]:
    """Top results of every system, for the correct and the misspelled query."""
    rng = random.Random(2026)
    ranks, rows = systems(engine), []
    for query in chosen_queries():
        docs = sorted({d for rank in ranks.values() for key in ("query", "typo_query")
                       for d in rank(query[key])[:DEPTH]})
        rng.shuffle(docs)
        rows += [(query, d) for d in docs]
    return rows


def write_sheet(judge_name: str, rows: list, engine: SearchEngine, path) -> None:
    book = Workbook()
    guide = book.active
    guide.title = "Read first"
    guide.column_dimensions["A"].width = 100
    for line in [f"Judge: {judge_name}"] + GUIDE:
        guide.append([line])
    guide["A1"].font = guide["A2"].font = Font(bold=True, size=13)

    sheet = book.create_sheet("Grades")
    sheet.append(HEADERS)
    for i, (query, d) in enumerate(rows, 1):
        p = engine.products[d]
        specs = "; ".join(f"{k}: {v}" for k, v in list(p["specifications"].items())[:6])
        sheet.append([i, query["query"], p["title"], p["category"], p["brand"], p["price"], specs, None])
    for letter, width in zip("ABCDEFGH", (6, 28, 52, 24, 18, 11, 70, 18)):
        sheet.column_dimensions[letter].width = width
    for cell in sheet[1]:
        cell.font, cell.fill = Font(bold=True), PatternFill("solid", fgColor="DDEFEC")
    band = False
    for r in range(2, len(rows) + 2):
        if sheet.cell(r, 2).value != sheet.cell(r - 1, 2).value:
            band = not band
        for c in range(1, 8):
            cell = sheet.cell(r, c)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if band:
                cell.fill = PatternFill("solid", fgColor="F3F4F6")
        sheet.cell(r, 6).number_format = '"$"#,##0.00'
        sheet.cell(r, 8).fill = PatternFill("solid", fgColor="FFF9C4")
    choice = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Grade", error="Enter 0, 1 or 2.")
    sheet.add_data_validation(choice)
    choice.add(f"H2:H{len(rows) + 1}")
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = f"A1:H{len(rows) + 1}"
    book.save(path)


def make(engine: SearchEngine, folder=None) -> int:
    folder = folder or FOLDER
    existing = [sheet_path(j, folder).name for j in JUDGES if sheet_path(j, folder).exists()]
    if existing:
        raise SystemExit(f"Already there, not overwritten: {', '.join(existing)}. Move them away to start again.")
    folder.mkdir(exist_ok=True)
    rows = pool(engine)
    key = [{"row": i, "query": q["id"], "product_id": engine.products[d]["product_id"]}
           for i, (q, d) in enumerate(rows, 1)]
    (folder / "key.json").write_text(json.dumps(key, indent=0), encoding="utf-8")
    for judge_name in JUDGES:
        write_sheet(judge_name, rows, engine, sheet_path(judge_name, folder))
    return len(rows)


def read_grades(path, expected: int) -> list[int]:
    book = load_workbook(path, read_only=True, data_only=True)
    grades: dict[int, int] = {}
    for row in book["Grades"].iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        value = str(row[7]).strip().removesuffix(".0")
        if value in ("0", "1", "2"):
            grades[int(row[0])] = int(value)
    book.close()
    missing = sorted(set(range(1, expected + 1)) - set(grades))
    if missing:
        raise SystemExit(f"{path.name}: {len(missing)} rows have no valid grade. First ones: {missing[:10]}")
    return [grades[i] for i in range(1, expected + 1)]


def weighted_kappa(a: list[int], b: list[int]) -> float:
    """Cohen's kappa with linear weights: 0 against 2 is a bigger disagreement than 1 against 2."""
    n, ca, cb = len(a), Counter(a), Counter(b)
    observed = sum(abs(x - y) for x, y in zip(a, b)) / n
    expected = sum(ca[x] * cb[y] * abs(x - y) for x in ca for y in cb) / n**2
    return 1 - observed / expected if expected else 1.0


def score(engine: SearchEngine, folder=None) -> dict:
    folder = folder or FOLDER
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    sheets = {j: read_grades(sheet_path(j, folder), len(key)) for j in JUDGES}
    final = [int(statistics.median(g)) for g in zip(*sheets.values())]
    human: dict[str, dict[int, int]] = {}
    for item, grade in zip(key, final):
        human.setdefault(item["query"], {})[engine.doc_of[item["product_id"]]] = grade
    with open(QUERIES_JSON, encoding="utf-8") as f:
        queries = [q for q in json.load(f) if q["id"] in human]

    result = {"judged products": len(key), "queries": len(queries), "agreement": {}, "systems": {}}
    for a, b in combinations(JUDGES, 2):
        same = sum(x == y for x, y in zip(sheets[a], sheets[b])) / len(key)
        result["agreement"][f"{a} / {b}"] = {
            "same grade": round(same, 3),
            "weighted kappa": round(weighted_kappa(sheets[a], sheets[b]), 3)}
    for name, rank in systems(engine).items():
        for label, query_field in (("clean", "query"), ("misspelled", "typo_query")):
            precision, ndcg, unjudged = [], [], 0
            for q in queries:
                grades, ranked = human[q["id"]], rank(q[query_field])[:DEPTH]
                unjudged += sum(d not in grades for d in ranked)
                precision.append(precision_at_k(ranked, {d for d, g in grades.items() if g == 2}, DEPTH))
                ndcg.append(ndcg_at_k(ranked, grades, DEPTH))
            result["systems"][f"{name}, {label}"] = {
                "P@5": round(statistics.mean(precision), 3), "NDCG@5": round(statistics.mean(ndcg), 3),
                "unjudged results": unjudged}
    rules = {q["id"]: judge(q["relevant"], engine.products) for q in queries}
    same = sum((rules[i["query"]].get(engine.doc_of[i["product_id"]], 0) == 2) == (g == 2)
               for i, g in zip(key, final))
    result["rules agree with people"] = round(same / len(key), 3)
    (folder / "human_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command == "make":
        print(f"Created {len(JUDGES)} sheets with {make(SearchEngine.load())} products each in {FOLDER}")
    elif command == "score":
        print(json.dumps(score(SearchEngine.load()), indent=1))
    else:
        raise SystemExit(__doc__)

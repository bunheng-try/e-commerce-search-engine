"""Paths and tunable parameters, kept in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEVICES_CSV = DATA / "kotoporbe_models_2026-12-02.csv"
RAW_CSV = DATA / "flipkart_com-ecommerce_sample.csv"
CLEAN_JSON = DATA / "products_clean.json"
INDEX_JSON = DATA / "index.json"
QUERIES_JSON = DATA / "eval_queries.json"
RESULTS_JSON = DATA / "eval_results.json"
TUNING_JSON = DATA / "tuning_results.json"

INR_PER_USD = 92.67
BDT_PER_USD = 124.61

K1 = 1.2
B = 0.9
CATEGORY_BOOST = 2.0

FIELD_WEIGHTS = {
    "title": 3,
    "brand": 2,
    "category": 2,
    "specifications": 1,
    "description": 1,
}

TOP_K = 5

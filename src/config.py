"""Paths and tunable parameters, kept in one place."""
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
load_dotenv(ROOT / ".env", override=True)      # the chatbot settings, see src/llm.py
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

# --- RAG (see src/dense.py and src/rag.py) ---
EMBEDDING_MODEL = "minishlab/potion-retrieval-32M"   # chosen in src/evaluate_rag.py
EMBEDDER_DIR = DATA / "embedder"          # local copy, so the app works offline
EMBEDDINGS_NPZ = DATA / "embeddings.npz"
RAG_RESULTS_JSON = DATA / "rag_results.json"

RRF_K = 60            # usual constant for reciprocal rank fusion, not tuned here
COVERAGE_POWER = 3    # chosen on the dev queries: python -m src.evaluate_rag tune
CANDIDATES = 50       # results taken from each retriever before fusion
CONTEXT_SIZE = 8      # products given to the language model
HISTORY_TURNS = 4     # earlier questions the assistant remembers

CLAUDE_MODEL = "claude-opus-5-6"      # used when CHATBOT_MODEL is empty in .env

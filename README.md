# e-commerce-search-engine

Product search over 6,688 products (electronics, footwear, clothing), with BM25
ranking, typo correction, and a RAG assistant that answers questions and cites
the products it used.

## Run

Double-click `run_app.bat`, or:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.indexer      # BM25 index
python -m src.dense        # embeddings; downloads the model once
streamlit run app.py
```

## Turn on written answers

Copy `.env.example` to `.env`, fill it in, and restart the app:

```
CHATBOT_PROVIDER=claude      # or openai, gemini, groq, openrouter, ollama
CHATBOT_API_KEY=your-key
CHATBOT_MODEL=               # required, except for claude
```

Each person uses their own key; the service may bill it. `.env` is ignored by git:
never commit a key. `claude-code` needs no
key: it uses your own Claude Code sign-in and plan, for trying the app on your own
computer. Ollama runs on your own computer and needs no key. Another
service with an OpenAI-compatible API works with `CHATBOT_BASE_URL`. Without a key,
the tab still retrieves and shows the matching products.

## How the RAG works

| Step | What happens | Code |
|---|---|---|
| Rewrite | A follow-up ("a cheaper one?") becomes a full question | `src/rag.py` |
| Retrieve | BM25 and embeddings each return 50 products; price limits apply to both | `src/search.py`, `src/dense.py` |
| Fuse | Reciprocal rank fusion. A BM25 vote counts less if the product lacks some query words | `HybridRetriever.fuse` |
| Augment | The top 8 product records go into the prompt, numbered. "Cheapest" is computed over all matching products | `src/rag.py` |
| Generate | The language model answers from those records only, citing them as [1], [2] | `RagAssistant.generate` |

## Evaluation

`python -m src.evaluate_rag` measures retrieval on 22 held-out queries (NDCG@10):

| | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| Everyday questions (12) | 0.320 | 0.385 | 0.406 |
| Product keywords (10) | 0.945 | 0.826 | 0.925 |

Relevance comes from rules on product metadata, not human judges, and the set is
small. The quality of the generated answers has not been measured.

Tests: `python -m pytest`

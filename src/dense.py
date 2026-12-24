"""Dense (semantic) index for RAG: one embedding per product.

BM25 only finds words that occur in a product. Embeddings also find products
that mean the same thing: "shoes for jogging" -> running shoes. Product records
are short, so each product is one chunk. The model is a small static embedding
model that needs only NumPy, no GPU.

`python -m src.dense` downloads the model once and builds the index.
"""
import hashlib
import json

import numpy as np

from .config import CLEAN_JSON, EMBEDDER_DIR, EMBEDDING_MODEL, EMBEDDINGS_NPZ
from .indexer import field_text


def document(product: dict) -> str:
    """The text that represents a product in the embedding space."""
    return (f"{product['title']}. {product['category']}. {product['brand']}. "
            f"{field_text(product, 'specifications')}")


def fingerprint(documents: list[str], model: str) -> str:
    return hashlib.sha256("\n".join([model, *documents]).encode("utf-8")).hexdigest()


def normalised(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class DenseIndex:
    def __init__(self, vectors: np.ndarray, encoder):
        """`encoder.encode(list of texts)` returns one vector per text."""
        self.vectors, self.encoder = vectors, encoder

    @classmethod
    def build(cls, products: list[dict], encoder) -> "DenseIndex":
        vectors = normalised(np.asarray(encoder.encode([document(p) for p in products]), dtype=np.float32))
        return cls(vectors, encoder)

    def similarities(self, query: str) -> np.ndarray:
        """Cosine similarity of the query to every product."""
        return self.vectors @ normalised(np.asarray(self.encoder.encode([query])[0], dtype=np.float32))

    def save(self, products: list[dict], path=EMBEDDINGS_NPZ, model: str = EMBEDDING_MODEL) -> None:
        np.savez(path, vectors=self.vectors.astype(np.float16),
                 fingerprint=fingerprint([document(p) for p in products], model))

    @classmethod
    def load(cls, products: list[dict], path=EMBEDDINGS_NPZ) -> "DenseIndex":
        """Raises FileNotFoundError if not built, ValueError if built from other data."""
        with np.load(path) as data:
            vectors, saved = data["vectors"].astype(np.float32), str(data["fingerprint"])
        if saved != fingerprint([document(p) for p in products], EMBEDDING_MODEL):
            raise ValueError("The embeddings do not match the products. Run: python -m src.dense")
        from model2vec import StaticModel
        return cls(vectors, StaticModel.from_pretrained(EMBEDDER_DIR))


if __name__ == "__main__":
    from model2vec import StaticModel
    with open(CLEAN_JSON, encoding="utf-8") as f:
        catalogue = json.load(f)
    embedder = StaticModel.from_pretrained(EMBEDDING_MODEL)
    embedder.save_pretrained(EMBEDDER_DIR)
    built = DenseIndex.build(catalogue, embedder)
    built.save(catalogue)
    print(f"Embedded {len(catalogue):,} products, {built.vectors.shape[1]} dimensions")

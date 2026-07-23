"""Embedding model wrapper. Loaded once at startup (see main.py lifespan)
so requests never pay the model-load cost."""
import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None


def load_model() -> None:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)


def embed(texts: list[str]) -> np.ndarray:
    """Returns L2-normalized embeddings (float32) so inner-product search
    in FAISS is equivalent to cosine similarity."""
    if _model is None:
        raise RuntimeError("Embedding model not loaded — call load_model() at startup")
    vectors = _model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vectors.astype("float32")
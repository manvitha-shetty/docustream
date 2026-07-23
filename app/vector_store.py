"""In-memory, per-document FAISS index.

Design decision: one small FAISS IndexFlatIP per document_id rather than a
single global index with metadata filtering. Simpler correctness (no risk of
leaking chunks across documents), and these documents are small enough that
per-document flat indexes are plenty fast. Trade-off: nothing persists across
process restarts — documented as a known limitation in the README.
"""
import faiss
import numpy as np


class VectorStore:
    def __init__(self):
        self._indexes: dict[str, faiss.IndexFlatIP] = {}
        self._chunks: dict[str, list[str]] = {}

    def add(self, document_id: str, chunks: list[str], vectors: np.ndarray) -> None:
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        self._indexes[document_id] = index
        self._chunks[document_id] = chunks

    def exists(self, document_id: str) -> bool:
        return document_id in self._indexes

    def search(self, document_id: str, query_vector: np.ndarray, top_k: int = 3):
        """Returns list of (chunk_index, chunk_text, score)."""
        index = self._indexes[document_id]
        chunks = self._chunks[document_id]
        k = min(top_k, index.ntotal)
        scores, indices = index.search(query_vector, k)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            results.append((int(idx), chunks[idx], float(score)))
        return results

    def num_chunks(self, document_id: str) -> int:
        return len(self._chunks.get(document_id, []))

    def get_chunks(self, document_id: str, limit: int | None = None) -> list[str]:
        chunks = self._chunks.get(document_id, [])
        return chunks[:limit] if limit else chunks


vector_store = VectorStore()
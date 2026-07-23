"""In-memory document metadata + dedup tracking.

Design decision: duplicate uploads are detected by SHA-256 hash of the raw
PDF bytes. If a hash was already ingested, we return the existing
document_id/num_chunks instead of re-embedding — avoids wasted compute and
keeps document_id stable for a given file. Documented as a decision, not a
silent behavior.
"""
import hashlib
import uuid


class DocumentStore:
    def __init__(self):
        self._hash_to_id: dict[str, str] = {}
        self._metadata: dict[str, dict] = {}

    @staticmethod
    def hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def find_by_hash(self, file_hash: str) -> str | None:
        return self._hash_to_id.get(file_hash)

    def register(self, file_hash: str, num_chunks: int) -> str:
        document_id = uuid.uuid4().hex[:8]
        self._hash_to_id[file_hash] = document_id
        self._metadata[document_id] = {"num_chunks": num_chunks, "status": "ready"}
        return document_id

    def get(self, document_id: str) -> dict | None:
        return self._metadata.get(document_id)

    def exists(self, document_id: str) -> bool:
        return document_id in self._metadata


document_store = DocumentStore()
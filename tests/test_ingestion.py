"""Tests for the ingestion endpoint and chunking logic.

Run with: pytest -v
Note: this loads the real sentence-transformers model, so the first run
downloads ~80MB and takes a few seconds.
"""
import io

import fitz
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.pdf_utils import chunk_text

client = TestClient(app)


def make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    buffer = io.BytesIO()
    doc.save(buffer)
    doc.close()
    return buffer.getvalue()


def make_empty_pdf_bytes() -> bytes:
    doc = fitz.open()
    doc.new_page()  # blank page, no text
    buffer = io.BytesIO()
    doc.save(buffer)
    doc.close()
    return buffer.getvalue()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ingest_valid_pdf():
    pdf_bytes = make_pdf_bytes("This is a test document about invoices and payments.")
    response = client.post("/documents", files={"file": ("test.pdf", pdf_bytes, "application/pdf")})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["num_chunks"] >= 1
    assert "document_id" in body


def test_ingest_empty_pdf_returns_422():
    pdf_bytes = make_empty_pdf_bytes()
    response = client.post("/documents", files={"file": ("empty.pdf", pdf_bytes, "application/pdf")})
    assert response.status_code == 422


def test_ingest_duplicate_returns_same_document_id():
    pdf_bytes = make_pdf_bytes("Duplicate detection test content.")
    first = client.post("/documents", files={"file": ("dup.pdf", pdf_bytes, "application/pdf")})
    second = client.post("/documents", files={"file": ("dup.pdf", pdf_bytes, "application/pdf")})
    assert first.json()["document_id"] == second.json()["document_id"]


def test_query_nonexistent_document_returns_404():
    response = client.post("/documents/doesnotexist/query", json={"question": "What is this?"})
    assert response.status_code == 404


def test_summary_nonexistent_document_returns_404():
    response = client.get("/documents/doesnotexist/summary")
    assert response.status_code == 404


def test_chunk_text_respects_overlap():
    text = "a" * 2500
    chunks = chunk_text(text, chunk_size=1000, overlap=150)
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)


def test_chunk_text_empty_input():
    assert chunk_text("") == []
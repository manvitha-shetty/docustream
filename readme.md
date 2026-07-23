# DocuStream — Document Q&A Microservice

A backend service (with a small web UI on top) that ingests a PDF, embeds it
into a per-document vector index, and answers questions about it with a real
streaming (SSE) response.

## Setup and Run

**Requirements:** Docker + Docker Compose. A free [Groq API key](https://console.groq.com/keys).

```bash

docker compose up --build
```

Open **http://localhost:8000/** for the web UI, or **http://localhost:8000/docs**
for interactive Swagger docs.

### Try it via the UI

1. Upload a PDF — you'll get a `document_id` back.
2. Ask a question — the answer streams in token by token.
3. Click "Summarize" — get the structured JSON summary.


### Local dev without Docker

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

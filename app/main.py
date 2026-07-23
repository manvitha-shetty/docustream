import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse

from app import embeddings, pdf_utils
from app.json_repair import parse_and_validate
from app.llm import generate_json, stream_answer
from app.models import IngestResponse, QueryRequest, SummaryResponse
from app.store import document_store
from app.vector_store import vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("docustream")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading embedding model...")
    embeddings.load_model()
    logger.info("Model loaded. Ready.")
    yield


app = FastAPI(title="DocuStream", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/", include_in_schema=False)
async def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration_ms = int((time.time() - start) * 1000)
    logger.info(f"{request.method} {request.url.path} -> {response.status_code} ({duration_ms}ms)")
    return response


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/documents", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only PDF files are supported.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")

    file_hash = document_store.hash_bytes(raw_bytes)
    existing_id = document_store.find_by_hash(file_hash)
    if existing_id:
        metadata = document_store.get(existing_id)
        return IngestResponse(document_id=existing_id, num_chunks=metadata["num_chunks"], status="ready")

    text = await run_in_threadpool(pdf_utils.extract_text, raw_bytes)
    if not text:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found. The PDF may be empty, corrupted, or scanned/image-only (OCR is not supported).",
        )

    chunks = pdf_utils.chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=422, detail="Document produced no usable text chunks.")

    vectors = await run_in_threadpool(embeddings.embed, chunks)

    document_id = document_store.register(file_hash, num_chunks=len(chunks))
    vector_store.add(document_id, chunks, vectors)

    return IngestResponse(document_id=document_id, num_chunks=len(chunks), status="ready")


@app.post("/documents/{document_id}/query")
async def query_document(document_id: str, body: QueryRequest, request: Request):
    if not document_store.exists(document_id):
        raise HTTPException(status_code=404, detail=f"document_id '{document_id}' not found.")

    query_vector = await run_in_threadpool(embeddings.embed, [body.question])
    results = vector_store.search(document_id, query_vector, top_k=3)
    chunk_indices = [idx for idx, _, _ in results]
    context_chunks = [text for _, text, _ in results]

    async def event_stream():
        start = time.time()
        try:
            async for token in stream_answer(body.question, context_chunks):
                if await request.is_disconnected():
                    logger.info(f"Client disconnected mid-stream for document {document_id}")
                    return
                yield f"data: {token}\n\n"
        except Exception as e:
            logger.exception(f"Groq streaming failed for document {document_id}")
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"
            return

        latency_ms = int((time.time() - start) * 1000)
        sources_payload = {"chunks_used": chunk_indices, "latency_ms": latency_ms}
        yield f"event: sources\ndata: {json.dumps(sources_payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/documents/{document_id}/summary", response_model=SummaryResponse)
async def summarize_document(document_id: str):
    if not document_store.exists(document_id):
        raise HTTPException(status_code=404, detail=f"document_id '{document_id}' not found.")

    sample_chunks = vector_store.get_chunks(document_id, limit=5)
    sample_text = "\n\n".join(sample_chunks)

    prompt = (
        "Analyze this document excerpt and return ONLY a JSON object with exactly these keys: "
        'title (string), document_type (one of "invoice", "report", "resume", "other"), '
        "key_entities (array of strings), one_line_summary (string).\n\n"
        f"Document:\n{sample_text}"
    )

    try:
        raw_text = await generate_json(prompt)
    except Exception as e:
        logger.exception(f"Groq call failed while summarizing document {document_id}")
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}") from e

    result = parse_and_validate(raw_text)

    if result is None:
        repair_prompt = (
            "Your previous response was not valid JSON matching the required schema. "
            "Return ONLY a valid JSON object (no markdown fences, no extra text) with exactly these keys: "
            'title (string), document_type ("invoice"|"report"|"resume"|"other"), '
            "key_entities (array of strings), one_line_summary (string).\n\n"
            f"Document:\n{sample_text}"
        )
        try:
            raw_text = await generate_json(repair_prompt)
        except Exception as e:
            logger.exception(f"Groq retry call failed while summarizing document {document_id}")
            raise HTTPException(status_code=502, detail=f"LLM request failed on retry: {e}") from e
        result = parse_and_validate(raw_text)

    if result is None:
        raise HTTPException(status_code=502, detail="LLM failed to produce valid structured output after retry.")

    return result
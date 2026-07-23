from typing import List, Literal
from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    document_id: str
    num_chunks: int
    status: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)


class SourcesEvent(BaseModel):
    chunks_used: List[int]
    latency_ms: int


class SummaryResponse(BaseModel):
    title: str
    document_type: Literal["invoice", "report", "resume", "other"]
    key_entities: List[str]
    one_line_summary: str
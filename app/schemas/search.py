from enum import Enum
from uuid import UUID

from pydantic import BaseModel, Field


class SearchMode(str, Enum):
    BM25 = "bm25"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: SearchMode = SearchMode.HYBRID
    top_k: int = Field(default=10, ge=1, le=50)
    rerank: bool = False
    rerank_candidates: int | None = Field(default=None, ge=5, le=50)
    bm25_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    semantic_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    location: str | None = Field(default=None, max_length=100)
    max_min_experience: int | None = Field(default=None, ge=0, le=50)
    active_only: bool = True


class ScoreBreakdown(BaseModel):
    bm25_score: float | None = None
    bm25_rank: int | None = None
    semantic_score: float | None = None
    semantic_rank: int | None = None
    rrf_score: float | None = None
    rerank_logit: float | None = None
    rerank_score: float | None = None


class SearchResultItem(BaseModel):
    rank: int
    job_id: UUID
    external_id: str | None = None
    title: str
    company: str
    location: str | None = None
    min_experience: int | None = None
    max_experience: int | None = None
    skills: list[str] = Field(default_factory=list)
    description_snippet: str
    score: float
    score_breakdown: ScoreBreakdown


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    reranked: bool
    total_returned: int
    latency_ms: float
    results: list[SearchResultItem]


class SearchCompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    location: str | None = Field(default=None, max_length=100)
    max_min_experience: int | None = Field(default=None, ge=0, le=50)
    include_rerank: bool = True


class SearchCompareResponse(BaseModel):
    query: str
    bm25: SearchResponse
    semantic: SearchResponse
    hybrid: SearchResponse
    hybrid_reranked: SearchResponse | None = None

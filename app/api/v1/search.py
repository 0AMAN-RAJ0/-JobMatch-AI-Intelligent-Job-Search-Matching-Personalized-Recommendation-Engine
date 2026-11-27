from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.search import (
    SearchCompareRequest,
    SearchCompareResponse,
    SearchMode,
    SearchRequest,
    SearchResponse,
)
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.reranker import CrossEncoderReranker, get_reranker_service
from app.services.retrieval import RetrievalService

router = APIRouter(prefix="/api/v1/search", tags=["search"])


def get_retrieval_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    reranker: CrossEncoderReranker = Depends(get_reranker_service),
) -> RetrievalService:
    return RetrievalService(
        embedding_service=embedding_service,
        reranker=reranker,
    )


@router.post("", response_model=SearchResponse)
def search_jobs(
    payload: SearchRequest,
    db: Session = Depends(get_db),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> SearchResponse:
    if payload.mode == SearchMode.HYBRID and (
        payload.bm25_weight + payload.semantic_weight == 0.0
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="bm25_weight + semantic_weight must be greater than 0",
        )

    return retrieval_service.search(
        db=db,
        query=payload.query,
        mode=payload.mode,
        top_k=payload.top_k,
        rerank=payload.rerank,
        rerank_candidates=payload.rerank_candidates,
        bm25_weight=payload.bm25_weight,
        semantic_weight=payload.semantic_weight,
        location=payload.location,
        max_min_experience=payload.max_min_experience,
        active_only=payload.active_only,
    )


@router.post("/compare", response_model=SearchCompareResponse)
def compare_search_modes(
    payload: SearchCompareRequest,
    db: Session = Depends(get_db),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> SearchCompareResponse:
    bm25_res = retrieval_service.search(
        db=db,
        query=payload.query,
        mode=SearchMode.BM25,
        top_k=payload.top_k,
        rerank=False,
        location=payload.location,
        max_min_experience=payload.max_min_experience,
    )
    semantic_res = retrieval_service.search(
        db=db,
        query=payload.query,
        mode=SearchMode.SEMANTIC,
        top_k=payload.top_k,
        rerank=False,
        location=payload.location,
        max_min_experience=payload.max_min_experience,
    )
    hybrid_res = retrieval_service.search(
        db=db,
        query=payload.query,
        mode=SearchMode.HYBRID,
        top_k=payload.top_k,
        rerank=False,
        location=payload.location,
        max_min_experience=payload.max_min_experience,
    )
    hybrid_reranked = (
        retrieval_service.search(
            db=db,
            query=payload.query,
            mode=SearchMode.HYBRID,
            top_k=payload.top_k,
            rerank=True,
            location=payload.location,
            max_min_experience=payload.max_min_experience,
        )
        if payload.include_rerank
        else None
    )

    return SearchCompareResponse(
        query=payload.query,
        bm25=bm25_res,
        semantic=semantic_res,
        hybrid=hybrid_res,
        hybrid_reranked=hybrid_reranked,
    )

from dataclasses import dataclass, field
from datetime import datetime
import logging
import re
from threading import Lock
import time
from uuid import UUID

from rank_bm25 import BM25Okapi
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Job
from app.schemas.search import (
    ScoreBreakdown,
    SearchMode,
    SearchResponse,
    SearchResultItem,
)
from app.services.embeddings import EmbeddingService
from app.services.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

# Keeps C++, C#, Node.js, Scikit-Learn intact while splitting slashes/punctuation cleanly.
TOKEN_PATTERN = re.compile(r"[a-z0-9]+[+#]+|[a-z0-9]+(?:[.-][a-z0-9]+)*")


def tokenize(text_value: str) -> list[str]:
    return TOKEN_PATTERN.findall(text_value.lower())


def build_bm25_document_text(job: Job) -> str:
    # Repeat title and skills slightly to reflect field importance in lexical matching.
    skills_str = " ".join(job.skills or [])
    return f"{job.title} {job.title} {job.company} {skills_str} {skills_str} {job.description}"


@dataclass
class RetrievedCandidate:
    job: Job
    score: float
    breakdown: ScoreBreakdown = field(default_factory=ScoreBreakdown)


@dataclass
class _BM25DocEntry:
    job_id: UUID
    location_lower: str
    min_experience: int | None
    is_active: bool


class BM25IndexManager:
    # In-memory BM25 index lazily synchronized against PostgreSQL job state.

    def __init__(self) -> None:
        self._lock = Lock()
        self._watermark: tuple[int, datetime | None] | None = None
        self._bm25: BM25Okapi | None = None
        self._entries: list[_BM25DocEntry] = []

    def _fetch_watermark(self, db: Session) -> tuple[int, datetime | None]:
        count, max_updated = db.execute(
            select(func.count(Job.id), func.max(Job.updated_at))
        ).one()
        return int(count or 0), max_updated

    def _rebuild(self, db: Session, watermark: tuple[int, datetime | None]) -> None:
        jobs = db.execute(select(Job)).scalars().all()
        entries: list[_BM25DocEntry] = []
        tokenized_corpus: list[list[str]] = []

        for job in jobs:
            tokens = tokenize(build_bm25_document_text(job))
            tokenized_corpus.append(tokens or ["empty"])
            entries.append(
                _BM25DocEntry(
                    job_id=job.id,
                    location_lower=(job.location or "").lower(),
                    min_experience=job.min_experience,
                    is_active=bool(job.is_active),
                )
            )

        self._entries = entries
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self._watermark = watermark
        logger.info("Rebuilt in-memory BM25 index with %d jobs", len(entries))

    def ensure_synced(self, db: Session) -> None:
        current_watermark = self._fetch_watermark(db)
        if self._watermark == current_watermark and (
            self._bm25 is not None or current_watermark[0] == 0
        ):
            return
        with self._lock:
            # Double-check inside lock
            current_watermark = self._fetch_watermark(db)
            if self._watermark == current_watermark and (
                self._bm25 is not None or current_watermark[0] == 0
            ):
                return
            self._rebuild(db, current_watermark)

    def search(
        self,
        db: Session,
        query: str,
        limit: int,
        location: str | None = None,
        max_min_experience: int | None = None,
        active_only: bool = True,
    ) -> list[tuple[UUID, float]]:
        self.ensure_synced(db)
        if self._bm25 is None or not self._entries:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        loc_filter = location.strip().lower() if location else None

        scored: list[tuple[UUID, float]] = []
        for entry, raw_score in zip(self._entries, scores):
            score = float(raw_score)
            if score <= 0.0:
                continue
            if active_only and not entry.is_active:
                continue
            if loc_filter and loc_filter not in entry.location_lower:
                continue
            if max_min_experience is not None:
                if entry.min_experience is not None and entry.min_experience > max_min_experience:
                    continue
            scored.append((entry.job_id, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]


_bm25_manager = BM25IndexManager()


def get_bm25_manager() -> BM25IndexManager:
    return _bm25_manager


def _apply_sql_filters(
    stmt,
    location: str | None,
    max_min_experience: int | None,
    active_only: bool,
):
    if active_only:
        stmt = stmt.where(Job.is_active.is_(True))
    if location and location.strip():
        stmt = stmt.where(Job.location.ilike(f"%{location.strip()}%"))
    if max_min_experience is not None:
        stmt = stmt.where(
            (Job.min_experience.is_(None)) | (Job.min_experience <= max_min_experience)
        )
    return stmt


class RetrievalService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker | None = None,
        bm25_manager: BM25IndexManager | None = None,
    ) -> None:
        settings = get_settings()
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.bm25_manager = bm25_manager or get_bm25_manager()
        self.rrf_k = settings.rrf_k
        self.default_rerank_candidates = settings.reranker_max_candidates

    def retrieve_bm25(
        self,
        db: Session,
        query: str,
        limit: int,
        location: str | None = None,
        max_min_experience: int | None = None,
        active_only: bool = True,
    ) -> list[RetrievedCandidate]:
        hits = self.bm25_manager.search(
            db=db,
            query=query,
            limit=limit,
            location=location,
            max_min_experience=max_min_experience,
            active_only=active_only,
        )
        if not hits:
            return []

        job_ids = [job_id for job_id, _ in hits]
        jobs_by_id = {
            job.id: job
            for job in db.execute(select(Job).where(Job.id.in_(job_ids))).scalars().all()
        }

        candidates: list[RetrievedCandidate] = []
        for rank_idx, (job_id, score) in enumerate(hits, start=1):
            job = jobs_by_id.get(job_id)
            if job is None:
                continue
            candidates.append(
                RetrievedCandidate(
                    job=job,
                    score=score,
                    breakdown=ScoreBreakdown(
                        bm25_score=round(score, 6),
                        bm25_rank=rank_idx,
                    ),
                )
            )
        return candidates

    def retrieve_semantic_by_vector(
        self,
        db: Session,
        query_vector: list[float],
        limit: int,
        location: str | None = None,
        max_min_experience: int | None = None,
        active_only: bool = True,
    ) -> list[RetrievedCandidate]:
        has_extra_filters = bool(
            (location and location.strip()) or max_min_experience is not None
        )
        # Increase HNSW search breadth when metadata filters are applied to protect recall.
        ef_search = 250 if has_extra_filters else max(100, limit * 2)
        db.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef_search)}"))

        distance_expr = Job.embedding.cosine_distance(query_vector).label("distance")
        stmt = select(Job, distance_expr).where(Job.embedding.is_not(None))
        stmt = _apply_sql_filters(stmt, location, max_min_experience, active_only)
        stmt = stmt.order_by(distance_expr).limit(limit)

        rows = db.execute(stmt).all()
        candidates: list[RetrievedCandidate] = []
        for rank_idx, (job, distance) in enumerate(rows, start=1):
            cosine_sim = max(-1.0, min(1.0, 1.0 - float(distance)))
            candidates.append(
                RetrievedCandidate(
                    job=job,
                    score=cosine_sim,
                    breakdown=ScoreBreakdown(
                        semantic_score=round(cosine_sim, 6),
                        semantic_rank=rank_idx,
                    ),
                )
            )
        return candidates

    def retrieve_semantic(
        self,
        db: Session,
        query: str,
        limit: int,
        location: str | None = None,
        max_min_experience: int | None = None,
        active_only: bool = True,
    ) -> list[RetrievedCandidate]:
        query_vector = self.embedding_service.encode_text(query)
        return self.retrieve_semantic_by_vector(
            db=db,
            query_vector=query_vector,
            limit=limit,
            location=location,
            max_min_experience=max_min_experience,
            active_only=active_only,
        )

    def retrieve_hybrid(
        self,
        db: Session,
        query: str,
        limit: int,
        bm25_weight: float = 0.5,
        semantic_weight: float = 0.5,
        location: str | None = None,
        max_min_experience: int | None = None,
        active_only: bool = True,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedCandidate]:
        pool_size = max(limit * 3, 30)
        bm25_hits = self.retrieve_bm25(
            db=db,
            query=query,
            limit=pool_size,
            location=location,
            max_min_experience=max_min_experience,
            active_only=active_only,
        )
        if query_vector is not None:
            sem_hits = self.retrieve_semantic_by_vector(
                db=db,
                query_vector=query_vector,
                limit=pool_size,
                location=location,
                max_min_experience=max_min_experience,
                active_only=active_only,
            )
        else:
            sem_hits = self.retrieve_semantic(
                db=db,
                query=query,
                limit=pool_size,
                location=location,
                max_min_experience=max_min_experience,
                active_only=active_only,
            )

        weight_sum = bm25_weight + semantic_weight
        w_bm25 = (bm25_weight / weight_sum) if weight_sum > 0 else 0.5
        w_sem = (semantic_weight / weight_sum) if weight_sum > 0 else 0.5

        merged: dict[UUID, RetrievedCandidate] = {}

        for item in bm25_hits:
            rank = item.breakdown.bm25_rank or 1
            rrf_part = w_bm25 / (self.rrf_k + rank)
            merged[item.job.id] = RetrievedCandidate(
                job=item.job,
                score=rrf_part,
                breakdown=ScoreBreakdown(
                    bm25_score=item.breakdown.bm25_score,
                    bm25_rank=rank,
                    rrf_score=rrf_part,
                ),
            )

        for item in sem_hits:
            rank = item.breakdown.semantic_rank or 1
            rrf_part = w_sem / (self.rrf_k + rank)
            existing = merged.get(item.job.id)
            if existing is None:
                merged[item.job.id] = RetrievedCandidate(
                    job=item.job,
                    score=rrf_part,
                    breakdown=ScoreBreakdown(
                        semantic_score=item.breakdown.semantic_score,
                        semantic_rank=rank,
                        rrf_score=rrf_part,
                    ),
                )
            else:
                existing.score += rrf_part
                existing.breakdown.semantic_score = item.breakdown.semantic_score
                existing.breakdown.semantic_rank = rank
                existing.breakdown.rrf_score = existing.score

        ranked = sorted(merged.values(), key=lambda c: c.score, reverse=True)
        for item in ranked:
            if item.breakdown.rrf_score is not None:
                item.breakdown.rrf_score = round(item.breakdown.rrf_score, 6)
        return ranked[:limit]

    def rerank_candidates(
        self,
        query: str,
        candidates: list[RetrievedCandidate],
        top_k: int,
    ) -> list[RetrievedCandidate]:
        if not candidates:
            return []
        if self.reranker is None:
            raise RuntimeError("Cross-encoder reranker is not configured")

        scores = self.reranker.score_pairs(query, [c.job for c in candidates])
        for cand, (logit, prob_like) in zip(candidates, scores):
            cand.breakdown.rerank_logit = round(logit, 6)
            cand.breakdown.rerank_score = round(prob_like, 6)
            cand.score = prob_like

        candidates.sort(
            key=lambda c: (
                c.breakdown.rerank_logit if c.breakdown.rerank_logit is not None else -1e9
            ),
            reverse=True,
        )
        return candidates[:top_k]

    def search(
        self,
        db: Session,
        query: str,
        mode: SearchMode = SearchMode.HYBRID,
        top_k: int = 10,
        rerank: bool = False,
        rerank_candidates: int | None = None,
        bm25_weight: float = 0.5,
        semantic_weight: float = 0.5,
        location: str | None = None,
        max_min_experience: int | None = None,
        active_only: bool = True,
    ) -> SearchResponse:
        start = time.perf_counter()

        stage1_limit = (
            min(50, max(top_k, rerank_candidates or self.default_rerank_candidates))
            if rerank
            else top_k
        )

        if mode == SearchMode.BM25:
            candidates = self.retrieve_bm25(
                db=db,
                query=query,
                limit=stage1_limit,
                location=location,
                max_min_experience=max_min_experience,
                active_only=active_only,
            )
        elif mode == SearchMode.SEMANTIC:
            candidates = self.retrieve_semantic(
                db=db,
                query=query,
                limit=stage1_limit,
                location=location,
                max_min_experience=max_min_experience,
                active_only=active_only,
            )
        else:
            candidates = self.retrieve_hybrid(
                db=db,
                query=query,
                limit=stage1_limit,
                bm25_weight=bm25_weight,
                semantic_weight=semantic_weight,
                location=location,
                max_min_experience=max_min_experience,
                active_only=active_only,
            )

        if rerank and candidates:
            candidates = self.rerank_candidates(query=query, candidates=candidates, top_k=top_k)
        else:
            candidates = candidates[:top_k]

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        items = [
            SearchResultItem(
                rank=idx,
                job_id=cand.job.id,
                external_id=cand.job.external_id,
                title=cand.job.title,
                company=cand.job.company,
                location=cand.job.location,
                min_experience=cand.job.min_experience,
                max_experience=cand.job.max_experience,
                skills=cand.job.skills or [],
                description_snippet=(
                    cand.job.description[:240] + "..."
                    if len(cand.job.description) > 240
                    else cand.job.description
                ),
                score=round(cand.score, 6),
                score_breakdown=cand.breakdown,
            )
            for idx, cand in enumerate(candidates, start=1)
        ]

        return SearchResponse(
            query=query,
            mode=mode,
            reranked=rerank,
            total_returned=len(items),
            latency_ms=elapsed_ms,
            results=items,
        )

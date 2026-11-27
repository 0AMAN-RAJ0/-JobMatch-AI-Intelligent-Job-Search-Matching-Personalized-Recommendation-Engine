import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Job
from app.db.session import get_db
from app.schemas.job import JobExpireResponse, JobIngestSummary, JobResponse
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.job_ingestion import (
    JobIngestionError,
    expire_outdated_jobs,
    ingest_job_records,
    parse_jobs_csv,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])

MAX_CSV_BYTES = 10 * 1024 * 1024  # 10 MB


def _to_job_response(job: Job) -> JobResponse:
    has_emb = job.embedding is not None
    emb_dim = len(job.embedding) if has_emb else None
    return JobResponse(
        id=job.id,
        external_id=job.external_id,
        content_hash=job.content_hash,
        title=job.title,
        company=job.company,
        description=job.description,
        skills=job.skills or [],
        location=job.location,
        min_experience=job.min_experience,
        max_experience=job.max_experience,
        posted_at=job.posted_at,
        expires_at=job.expires_at,
        is_active=job.is_active,
        has_embedding=has_emb,
        embedding_dim=emb_dim,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.post("/ingest", response_model=JobIngestSummary)
async def ingest_jobs_csv_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> JobIngestSummary:
    filename = (file.filename or "").lower()
    content_type = (file.content_type or "").lower()
    if not (filename.endswith(".csv") or "csv" in content_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV files are supported",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="CSV file exceeds 10 MB limit",
        )

    try:
        csv_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file must be UTF-8 encoded",
        ) from exc

    try:
        records, parse_errors = parse_jobs_csv(csv_text)
    except JobIngestionError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return ingest_job_records(
        db=db,
        records=records,
        embedding_service=embedding_service,
        parse_errors=parse_errors,
    )


@router.get("", response_model=list[JobResponse])
def list_jobs(
    active_only: bool = Query(default=True),
    location: str | None = Query(default=None),
    company: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[JobResponse]:
    stmt = select(Job)
    if active_only:
        stmt = stmt.where(Job.is_active.is_(True))
    if location:
        stmt = stmt.where(Job.location.ilike(f"%{location.strip()}%"))
    if company:
        stmt = stmt.where(Job.company.ilike(f"%{company.strip()}%"))

    rows = db.execute(
        stmt.order_by(Job.created_at.desc()).offset(offset).limit(limit)
    ).scalars().all()
    return [_to_job_response(row) for row in rows]


@router.get("/{job_id}", response_model=JobResponse)
def get_job(job_id: UUID, db: Session = Depends(get_db)) -> JobResponse:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )
    return _to_job_response(job)


@router.post("/expire", response_model=JobExpireResponse)
def expire_jobs_endpoint(db: Session = Depends(get_db)) -> JobExpireResponse:
    expired_count, ref_time = expire_outdated_jobs(db)
    return JobExpireResponse(expired_count=expired_count, reference_time=ref_time)

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Candidate
from app.db.session import get_db
from app.schemas.candidate import (
    CandidateCreate,
    CandidateResponse,
    CandidateUpdate,
    ParsedResumeResponse,
)
from app.services.embeddings import (
    EmbeddingService,
    build_candidate_embedding_text,
    get_embedding_service,
)
from app.services.resume_parser import ResumeParseError, parse_resume_pdf

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/candidates", tags=["candidates"])

MAX_RESUME_BYTES = 5 * 1024 * 1024  # 5 MB


def _to_candidate_response(candidate: Candidate) -> CandidateResponse:
    has_emb = candidate.embedding is not None
    emb_dim = len(candidate.embedding) if has_emb else None
    return CandidateResponse(
        id=candidate.id,
        name=candidate.name,
        email=candidate.email,
        raw_resume_text=candidate.raw_resume_text,
        skills=candidate.skills or [],
        education=candidate.education or [],
        experience=candidate.experience or [],
        projects=candidate.projects or [],
        preferences=candidate.preferences or {},
        has_embedding=has_emb,
        embedding_dim=emb_dim,
        created_at=candidate.created_at,
        updated_at=candidate.updated_at,
    )


@router.post("/parse-resume", response_model=ParsedResumeResponse)
async def parse_resume_endpoint(file: UploadFile = File(...)) -> ParsedResumeResponse:
    filename = (file.filename or "").lower()
    content_type = (file.content_type or "").lower()
    if not (filename.endswith(".pdf") or content_type == "application/pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported",
        )

    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_RESUME_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Resume PDF exceeds 5 MB limit",
        )

    try:
        return parse_resume_pdf(pdf_bytes)
    except ResumeParseError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("", response_model=CandidateResponse, status_code=status.HTTP_201_CREATED)
def create_candidate(
    payload: CandidateCreate,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> CandidateResponse:
    existing = db.execute(
        select(Candidate).where(Candidate.email == payload.email)
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Candidate with email '{payload.email}' already exists",
        )

    education_data = [item.model_dump() for item in payload.education]
    experience_data = [item.model_dump() for item in payload.experience]
    projects_data = [item.model_dump() for item in payload.projects]
    preferences_data = payload.preferences.model_dump()

    embed_text = build_candidate_embedding_text(
        skills=payload.skills,
        experience=experience_data,
        projects=projects_data,
        education=education_data,
        preferences=preferences_data,
    )
    vector = embedding_service.encode_text(embed_text)

    candidate = Candidate(
        name=payload.name.strip(),
        email=payload.email,
        raw_resume_text=payload.raw_resume_text,
        skills=payload.skills,
        education=education_data,
        experience=experience_data,
        projects=projects_data,
        preferences=preferences_data,
        embedding=vector,
    )
    db.add(candidate)
    db.commit()
    db.refresh(candidate)
    logger.info("Created candidate %s (%s)", candidate.id, candidate.email)
    return _to_candidate_response(candidate)


@router.get("", response_model=list[CandidateResponse])
def list_candidates(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[CandidateResponse]:
    rows = db.execute(
        select(Candidate).order_by(Candidate.created_at.desc()).offset(offset).limit(limit)
    ).scalars().all()
    return [_to_candidate_response(row) for row in rows]


@router.get("/{candidate_id}", response_model=CandidateResponse)
def get_candidate(candidate_id: UUID, db: Session = Depends(get_db)) -> CandidateResponse:
    candidate = db.get(Candidate, candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate not found",
        )
    return _to_candidate_response(candidate)


@router.put("/{candidate_id}", response_model=CandidateResponse)
def update_candidate(
    candidate_id: UUID,
    payload: CandidateUpdate,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> CandidateResponse:
    candidate = db.get(Candidate, candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate not found",
        )

    if payload.email is not None and payload.email != candidate.email:
        conflict = db.execute(
            select(Candidate).where(Candidate.email == payload.email)
        ).scalar_one_or_none()
        if conflict is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Candidate with email '{payload.email}' already exists",
            )
        candidate.email = payload.email

    old_embed_text = build_candidate_embedding_text(
        skills=candidate.skills or [],
        experience=candidate.experience or [],
        projects=candidate.projects or [],
        education=candidate.education or [],
        preferences=candidate.preferences or {},
    )

    if payload.name is not None:
        candidate.name = payload.name.strip()
    if payload.raw_resume_text is not None:
        candidate.raw_resume_text = payload.raw_resume_text
    if payload.skills is not None:
        candidate.skills = payload.skills
    if payload.education is not None:
        candidate.education = [item.model_dump() for item in payload.education]
    if payload.experience is not None:
        candidate.experience = [item.model_dump() for item in payload.experience]
    if payload.projects is not None:
        candidate.projects = [item.model_dump() for item in payload.projects]
    if payload.preferences is not None:
        candidate.preferences = payload.preferences.model_dump()

    new_embed_text = build_candidate_embedding_text(
        skills=candidate.skills or [],
        experience=candidate.experience or [],
        projects=candidate.projects or [],
        education=candidate.education or [],
        preferences=candidate.preferences or {},
    )

    if candidate.embedding is None or new_embed_text != old_embed_text:
        logger.info("Recomputing embedding for candidate %s", candidate.id)
        candidate.embedding = embedding_service.encode_text(new_embed_text)

    db.commit()
    db.refresh(candidate)
    return _to_candidate_response(candidate)

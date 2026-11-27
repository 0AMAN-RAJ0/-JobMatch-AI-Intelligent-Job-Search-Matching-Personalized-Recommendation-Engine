from collections import Counter
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Candidate, InteractionAction, Job, UserInteraction
from app.db.session import get_db
from app.schemas.interaction import (
    CandidateInteractionsSummary,
    InteractionCreate,
    InteractionResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/interactions", tags=["interactions"])


@router.post("", response_model=InteractionResponse, status_code=status.HTTP_201_CREATED)
def create_interaction(
    payload: InteractionCreate,
    db: Session = Depends(get_db),
) -> InteractionResponse:
    candidate = db.get(Candidate, payload.candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate not found",
        )

    job = db.get(Job, payload.job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )

    interaction = UserInteraction(
        candidate_id=payload.candidate_id,
        job_id=payload.job_id,
        action=payload.action,
    )
    db.add(interaction)
    db.commit()
    db.refresh(interaction)
    logger.info(
        "Logged interaction action=%s candidate=%s job=%s",
        interaction.action.value,
        interaction.candidate_id,
        interaction.job_id,
    )
    return InteractionResponse.model_validate(interaction)


@router.get("/{candidate_id}", response_model=CandidateInteractionsSummary)
def list_candidate_interactions(
    candidate_id: UUID,
    action: InteractionAction | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> CandidateInteractionsSummary:
    candidate = db.get(Candidate, candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate not found",
        )

    all_rows = db.execute(
        select(UserInteraction).where(UserInteraction.candidate_id == candidate_id)
    ).scalars().all()
    counts = Counter(row.action.value for row in all_rows)

    filtered_stmt = select(UserInteraction).where(UserInteraction.candidate_id == candidate_id)
    if action is not None:
        filtered_stmt = filtered_stmt.where(UserInteraction.action == action)
    filtered_rows = (
        db.execute(filtered_stmt.order_by(UserInteraction.created_at.desc()).limit(limit))
        .scalars()
        .all()
    )

    return CandidateInteractionsSummary(
        candidate_id=candidate_id,
        total_count=len(all_rows),
        counts_by_action=dict(counts),
        interactions=[InteractionResponse.model_validate(r) for r in filtered_rows],
    )

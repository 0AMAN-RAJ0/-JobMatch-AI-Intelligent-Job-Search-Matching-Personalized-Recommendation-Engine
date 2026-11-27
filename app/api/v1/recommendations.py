from enum import Enum
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.models import Candidate
from app.db.session import get_db
from app.schemas.recommendation import RecommendationResponse
from app.services.ltr_ranker import (
    LTRModelNotFoundError,
    XGBoostLTRRanker,
    get_ltr_ranker,
)
from app.services.ranker import ExplainableWeightedRanker

router = APIRouter(prefix="/api/v1/recommendations", tags=["recommendations"])


class RankingMode(str, Enum):
    WEIGHTED = "weighted"
    LTR = "ltr"


def get_ranker() -> ExplainableWeightedRanker:
    return ExplainableWeightedRanker()


def get_ltr_ranker_dep() -> XGBoostLTRRanker:
    return get_ltr_ranker()


@router.get("/{candidate_id}", response_model=RecommendationResponse)
def get_recommendations(
    candidate_id: UUID,
    mode: RankingMode = Query(default=RankingMode.WEIGHTED),
    top_k: int = Query(default=10, ge=1, le=50),
    location: str | None = Query(default=None, max_length=100),
    active_only: bool = Query(default=True),
    exclude_applied: bool = Query(default=False),
    db: Session = Depends(get_db),
    ranker: ExplainableWeightedRanker = Depends(get_ranker),
    ltr_ranker: XGBoostLTRRanker = Depends(get_ltr_ranker_dep),
) -> RecommendationResponse:
    candidate = db.get(Candidate, candidate_id)
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Candidate not found",
        )

    if mode == RankingMode.LTR:
        try:
            return ltr_ranker.recommend(
                db=db,
                candidate=candidate,
                top_k=top_k,
                location=location,
                active_only=active_only,
                exclude_applied=exclude_applied,
            )
        except LTRModelNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return ranker.recommend(
        db=db,
        candidate=candidate,
        top_k=top_k,
        location=location,
        active_only=active_only,
        exclude_applied=exclude_applied,
    )

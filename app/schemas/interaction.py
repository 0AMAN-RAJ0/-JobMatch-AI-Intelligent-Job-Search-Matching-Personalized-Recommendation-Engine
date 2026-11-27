from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import InteractionAction


class InteractionCreate(BaseModel):
    candidate_id: UUID
    job_id: UUID
    action: InteractionAction


class InteractionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    candidate_id: UUID
    job_id: UUID
    action: InteractionAction
    created_at: datetime


class CandidateInteractionsSummary(BaseModel):
    candidate_id: UUID
    total_count: int
    counts_by_action: dict[str, int] = Field(default_factory=dict)
    interactions: list[InteractionResponse] = Field(default_factory=list)

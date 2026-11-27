from uuid import UUID

from pydantic import BaseModel, Field


class ScoreComponentBreakdown(BaseModel):
    semantic_similarity: float
    skill_match: float
    role_match: float
    experience_match: float
    location_match: float
    interaction_adjustment: float
    weights_used: dict[str, float] = Field(default_factory=dict)


class MatchExplanation(BaseModel):
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    reasons_matching: list[str] = Field(default_factory=list)
    reasons_mismatch: list[str] = Field(default_factory=list)
    interaction_notes: list[str] = Field(default_factory=list)


class RecommendationItem(BaseModel):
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
    relevance_score: float
    score_breakdown: ScoreComponentBreakdown
    explanation: MatchExplanation


class RecommendationResponse(BaseModel):
    candidate_id: UUID
    ranking_mode: str = "weighted_explainable"
    score_disclaimer: str = (
        "Relevance score reflects profile, preference, and interaction alignment; "
        "it is not a calibrated probability of getting hired."
    )
    total_returned: int
    latency_ms: float
    recommendations: list[RecommendationItem]

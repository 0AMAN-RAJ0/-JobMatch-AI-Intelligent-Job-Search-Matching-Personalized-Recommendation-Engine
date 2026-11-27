from datetime import datetime, timezone
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class JobIngestRecord(BaseModel):
    external_id: str | None = Field(default=None, max_length=255)
    title: str = Field(..., min_length=1, max_length=255)
    company: str = Field(..., min_length=1, max_length=255)
    description: str = Field(..., min_length=10)
    skills: list[str] = Field(default_factory=list)
    location: str | None = Field(default=None, max_length=255)
    min_experience: int | None = Field(default=None, ge=0, le=50)
    max_experience: int | None = Field(default=None, ge=0, le=50)
    posted_at: datetime | None = None
    expires_at: datetime | None = None
    is_active: bool = True

    @field_validator("external_id", "title", "company", "description", "location")
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("posted_at", "expires_at")
    @classmethod
    def normalize_dt(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def validate_experience_range(self) -> "JobIngestRecord":
        if (
            self.min_experience is not None
            and self.max_experience is not None
            and self.min_experience > self.max_experience
        ):
            raise ValueError("min_experience cannot exceed max_experience")
        return self


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    external_id: str | None = None
    content_hash: str
    title: str
    company: str
    description: str
    skills: list[str] = Field(default_factory=list)
    location: str | None = None
    min_experience: int | None = None
    max_experience: int | None = None
    posted_at: datetime | None = None
    expires_at: datetime | None = None
    is_active: bool
    has_embedding: bool
    embedding_dim: int | None = None
    created_at: datetime
    updated_at: datetime


class JobIngestSummary(BaseModel):
    total_rows: int
    inserted: int
    updated: int
    reembedded: int
    skipped_duplicates: int
    expired_marked: int
    failed_rows: int
    errors: list[str] = Field(default_factory=list)


class JobExpireResponse(BaseModel):
    expired_count: int
    reference_time: datetime

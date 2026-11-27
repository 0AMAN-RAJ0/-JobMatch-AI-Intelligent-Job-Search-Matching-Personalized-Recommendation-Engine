from functools import lru_cache
import logging
from typing import Any

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def build_candidate_embedding_text(
    skills: list[str],
    experience: list[dict[str, Any]],
    projects: list[dict[str, Any]],
    education: list[dict[str, Any]],
    preferences: dict[str, Any],
) -> str:
    parts: list[str] = []

    target_roles = preferences.get("target_roles") or []
    if target_roles:
        parts.append("Target Roles: " + ", ".join(str(r) for r in target_roles))

    if skills:
        parts.append("Skills: " + ", ".join(skills))

    exp_chunks: list[str] = []
    for item in experience:
        title = item.get("title", "")
        company = item.get("company", "")
        highlights = " ".join(item.get("highlights") or [])
        chunk = f"{title} at {company}. {highlights}".strip(" .")
        if chunk:
            exp_chunks.append(chunk)
    if exp_chunks:
        parts.append("Experience: " + " | ".join(exp_chunks))

    proj_chunks: list[str] = []
    for item in projects:
        name = item.get("name", "")
        desc = item.get("description", "")
        techs = ", ".join(item.get("technologies") or [])
        chunk = f"{name}: {desc} ({techs})".strip(" :()")
        if chunk:
            proj_chunks.append(chunk)
    if proj_chunks:
        parts.append("Projects: " + " | ".join(proj_chunks))

    edu_chunks: list[str] = []
    for item in education:
        degree = item.get("degree", "")
        inst = item.get("institution", "")
        chunk = f"{degree} {inst}".strip()
        if chunk:
            edu_chunks.append(chunk)
    if edu_chunks:
        parts.append("Education: " + " | ".join(edu_chunks))

    return "\n".join(parts).strip() or "General software candidate profile"


def build_job_embedding_text(
    title: str,
    company: str,
    description: str,
    skills: list[str],
) -> str:
    parts = [f"Role: {title.strip()} at {company.strip()}"]
    if skills:
        parts.append("Required Skills: " + ", ".join(skills))
    parts.append("Description: " + description.strip())
    return "\n".join(parts)


class EmbeddingService:
    def __init__(self, model_name: str, expected_dim: int) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading local embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode_text(self, text: str) -> list[float]:
        cleaned = text.strip() or "empty"
        model = self._get_model()
        vector = model.encode(
            cleaned,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        result = vector.astype(float).tolist()
        if len(result) != self.expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.expected_dim}, got {len(result)}"
            )
        return result

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [t.strip() or "empty" for t in texts]
        model = self._get_model()
        vectors = model.encode(
            cleaned,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=32,
        )
        results = vectors.astype(float).tolist()
        if results and len(results[0]) != self.expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.expected_dim}, got {len(results[0])}"
            )
        return results


@lru_cache
def get_embedding_service() -> EmbeddingService:
    settings = get_settings()
    return EmbeddingService(
        model_name=settings.embedding_model,
        expected_dim=settings.embedding_dim,
    )

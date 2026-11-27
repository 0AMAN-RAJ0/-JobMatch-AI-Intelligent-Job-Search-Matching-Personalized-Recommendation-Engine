from functools import lru_cache
import logging
import math

from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.db.models import Job

logger = logging.getLogger(__name__)


def _stable_sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def build_rerank_job_text(job: Job) -> str:
    skills_str = ", ".join(job.skills or [])
    snippet = (job.description or "")[:1200]
    parts = [f"{job.title} at {job.company}"]
    if skills_str:
        parts.append(f"Skills: {skills_str}")
    if snippet:
        parts.append(snippet)
    return ". ".join(parts)


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self._model: CrossEncoder | None = None

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            logger.info("Loading local cross-encoder reranker: %s", self.model_name)
            self._model = CrossEncoder(
                self.model_name,
                device="cpu",
                max_length=self.max_length,
            )
        return self._model

    def score_pairs(self, query: str, jobs: list[Job]) -> list[tuple[float, float]]:
        # Return list of (raw_logit, sigmoid_score) aligned with input jobs.
        if not jobs:
            return []
        model = self._get_model()
        pairs = [(query, build_rerank_job_text(job)) for job in jobs]
        logits = model.predict(pairs, batch_size=16, show_progress_bar=False)
        results: list[tuple[float, float]] = []
        for raw in logits:
            logit = float(raw)
            results.append((logit, _stable_sigmoid(logit)))
        return results


@lru_cache
def get_reranker_service() -> CrossEncoderReranker:
    settings = get_settings()
    return CrossEncoderReranker(model_name=settings.reranker_model)

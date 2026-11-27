from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session
from xgboost import XGBRanker

from app.core.config import get_settings
from app.db.models import Candidate, InteractionAction, Job
from app.schemas.recommendation import (
    MatchExplanation,
    RecommendationItem,
    RecommendationResponse,
    ScoreComponentBreakdown,
)
from app.services.ranker import (
    _InteractionContext,
    _build_interaction_context,
    _compute_interaction_adjustment,
    _compute_semantic_similarity,
    _score_experience,
    _score_location,
    _score_role,
    _score_skills,
)

logger = logging.getLogger(__name__)

FEATURE_NAMES: list[str] = [
    "semantic_similarity",
    "skill_match_ratio",
    "matched_skill_count",
    "missing_skill_count",
    "role_match",
    "experience_match",
    "experience_gap",
    "location_match",
    "interaction_adjustment",
    "job_skill_count",
]


class LTRModelNotFoundError(FileNotFoundError):
    pass


def _stable_sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _compute_experience_gap(
    cand_years: int | None,
    min_exp: int | None,
    max_exp: int | None,
) -> float:
    if cand_years is None:
        return 0.0
    if min_exp is not None and cand_years < min_exp:
        return float(cand_years - min_exp)  # Negative when under-experienced
    if max_exp is not None and cand_years > max_exp:
        return float(cand_years - max_exp)  # Positive when over-experienced
    return 0.0


@dataclass
class PairFeatureBundle:
    features: list[float]
    breakdown: ScoreComponentBreakdown
    explanation: MatchExplanation


def extract_pair_features(
    candidate: Candidate,
    job: Job,
    interaction_ctx: _InteractionContext,
) -> PairFeatureBundle:
    prefs = candidate.preferences or {}
    preferred_locations = prefs.get("preferred_locations") or []
    target_roles = prefs.get("target_roles") or []
    cand_years = prefs.get("years_of_experience")
    if cand_years is not None:
        try:
            cand_years = int(cand_years)
        except (TypeError, ValueError):
            cand_years = None

    cand_emb = list(candidate.embedding) if candidate.embedding is not None else None
    job_emb = list(job.embedding) if job.embedding is not None else None

    sem_score = _compute_semantic_similarity(cand_emb, job_emb)
    skill_score, matched_skills, missing_skills = _score_skills(
        candidate.skills or [], job.skills or []
    )
    role_score, role_hit = _score_role(
        target_roles, candidate.experience or [], job.title or ""
    )
    exp_score, exp_match_note, exp_mismatch_note = _score_experience(
        cand_years, job.min_experience, job.max_experience
    )
    loc_score, loc_match_note, loc_mismatch_note = _score_location(
        preferred_locations, job.location
    )
    inter_adj, inter_match_notes, inter_mismatch_notes, inter_notes = (
        _compute_interaction_adjustment(job, interaction_ctx)
    )
    exp_gap = _compute_experience_gap(cand_years, job.min_experience, job.max_experience)

    features = [
        float(sem_score),
        float(skill_score),
        float(len(matched_skills)),
        float(len(missing_skills)),
        float(role_score),
        float(exp_score),
        float(exp_gap),
        float(loc_score),
        float(inter_adj),
        float(len(job.skills or [])),
    ]

    reasons_matching: list[str] = []
    reasons_mismatch: list[str] = []
    if matched_skills:
        reasons_matching.append(f"Matched skills: {', '.join(matched_skills)}")
    if missing_skills:
        reasons_mismatch.append(f"Missing listed skills: {', '.join(missing_skills)}")
    if role_hit:
        reasons_matching.append("Role title aligns with target roles or past experience")
    elif target_roles:
        reasons_mismatch.append("Title does not directly match target roles")
    if exp_match_note:
        reasons_matching.append(exp_match_note)
    if exp_mismatch_note:
        reasons_mismatch.append(exp_mismatch_note)
    if loc_match_note:
        reasons_matching.append(loc_match_note)
    if loc_mismatch_note:
        reasons_mismatch.append(loc_mismatch_note)
    if sem_score >= 0.72:
        reasons_matching.append(
            f"Strong semantic profile-to-description similarity ({sem_score:.2f})"
        )
    reasons_matching.extend(inter_match_notes)
    reasons_mismatch.extend(inter_mismatch_notes)

    breakdown = ScoreComponentBreakdown(
        semantic_similarity=round(sem_score, 4),
        skill_match=round(skill_score, 4),
        role_match=round(role_score, 4),
        experience_match=round(exp_score, 4),
        location_match=round(loc_score, 4),
        interaction_adjustment=round(inter_adj, 4),
        weights_used={},
    )
    explanation = MatchExplanation(
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        reasons_matching=reasons_matching,
        reasons_mismatch=reasons_mismatch,
        interaction_notes=inter_notes,
    )
    return PairFeatureBundle(
        features=features,
        breakdown=breakdown,
        explanation=explanation,
    )


class XGBoostLTRRanker:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self._model: XGBRanker | None = None
        self._loaded_mtime: float | None = None

    def _get_model(self) -> XGBRanker:
        if not self.model_path.exists():
            raise LTRModelNotFoundError(
                f"LTR model artifact not found at '{self.model_path}'. "
                "Run 'python scripts/train_ltr.py' first or use mode=weighted."
            )
        mtime = self.model_path.stat().st_mtime
        if self._model is None or self._loaded_mtime != mtime:
            logger.info("Loading XGBoost LTR model from %s", self.model_path)
            model = XGBRanker()
            model.load_model(str(self.model_path))
            self._model = model
            self._loaded_mtime = mtime
        return self._model

    def recommend(
        self,
        db: Session,
        candidate: Candidate,
        top_k: int = 10,
        location: str | None = None,
        active_only: bool = True,
        exclude_applied: bool = False,
    ) -> RecommendationResponse:
        start = time.perf_counter()
        model = self._get_model()

        stmt = select(Job)
        if active_only:
            stmt = stmt.where(Job.is_active.is_(True))
        if location and location.strip():
            stmt = stmt.where(Job.location.ilike(f"%{location.strip()}%"))
        jobs = db.execute(stmt).scalars().all()

        interaction_ctx = _build_interaction_context(db, candidate.id)

        eligible_jobs: list[Job] = []
        bundles: list[PairFeatureBundle] = []
        for job in jobs:
            job_actions = interaction_ctx.job_actions.get(job.id, set())
            if exclude_applied and InteractionAction.APPLIED in job_actions:
                continue
            eligible_jobs.append(job)
            bundles.append(extract_pair_features(candidate, job, interaction_ctx))

        if not eligible_jobs:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return RecommendationResponse(
                candidate_id=candidate.id,
                ranking_mode="xgboost_ltr",
                score_disclaimer=(
                    "Relevance score is a monotonically scaled XGBoost LambdaMART ranking score; "
                    "it is not a calibrated probability of getting hired."
                ),
                total_returned=0,
                latency_ms=elapsed_ms,
                recommendations=[],
            )

        feature_matrix = np.asarray([b.features for b in bundles], dtype=np.float32)
        raw_margins = model.predict(feature_matrix)

        # Sort by raw LambdaMART margin to avoid floating-point saturation near 0 or 1.
        indexed_order = sorted(
            range(len(eligible_jobs)),
            key=lambda idx: float(raw_margins[idx]),
            reverse=True,
        )[:top_k]

        top_items: list[RecommendationItem] = []
        for rank_idx, idx in enumerate(indexed_order, start=1):
            job = eligible_jobs[idx]
            bundle = bundles[idx]
            margin = float(raw_margins[idx])
            display_score = round(_stable_sigmoid(margin), 4)
            bundle.breakdown.weights_used = {"xgb_raw_margin": round(margin, 4)}

            top_items.append(
                RecommendationItem(
                    rank=rank_idx,
                    job_id=job.id,
                    external_id=job.external_id,
                    title=job.title,
                    company=job.company,
                    location=job.location,
                    min_experience=job.min_experience,
                    max_experience=job.max_experience,
                    skills=job.skills or [],
                    description_snippet=(
                        job.description[:240] + "..."
                        if len(job.description) > 240
                        else job.description
                    ),
                    relevance_score=display_score,
                    score_breakdown=bundle.breakdown,
                    explanation=bundle.explanation,
                )
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return RecommendationResponse(
            candidate_id=candidate.id,
            ranking_mode="xgboost_ltr",
            score_disclaimer=(
                "Relevance score is a monotonically scaled XGBoost LambdaMART ranking score; "
                "it is not a calibrated probability of getting hired."
            ),
            total_returned=len(top_items),
            latency_ms=elapsed_ms,
            recommendations=top_items,
        )


_ltr_ranker_cache: dict[str, XGBoostLTRRanker] = {}


def get_ltr_ranker(model_path: str | Path | None = None) -> XGBoostLTRRanker:
    resolved = str(model_path or get_settings().ltr_model_path)
    if resolved not in _ltr_ranker_cache:
        _ltr_ranker_cache[resolved] = XGBoostLTRRanker(resolved)
    return _ltr_ranker_cache[resolved]

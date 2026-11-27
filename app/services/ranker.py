from collections import Counter
from dataclasses import dataclass
import math
import time
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Candidate, InteractionAction, Job, UserInteraction
from app.schemas.recommendation import (
    MatchExplanation,
    RecommendationItem,
    RecommendationResponse,
    ScoreComponentBreakdown,
)

# Transparent base weights summing to 1.0 before bounded interaction adjustment.
DEFAULT_WEIGHTS: dict[str, float] = {
    "semantic": 0.35,
    "skill": 0.30,
    "role": 0.15,
    "experience": 0.10,
    "location": 0.10,
}


@dataclass
class _InteractionContext:
    job_actions: dict[UUID, set[InteractionAction]]
    liked_skill_counts: Counter[str]
    rejected_skill_counts: Counter[str]
    liked_title_tokens: set[str]
    rejected_title_tokens: set[str]


def _tokenize_words(text_val: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text_val)
    return {tok for tok in cleaned.split() if len(tok) > 1}


def _compute_semantic_similarity(
    candidate_emb: list[float] | None,
    job_emb: list[float] | None,
) -> float:
    if not candidate_emb or not job_emb or len(candidate_emb) != len(job_emb):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(candidate_emb, job_emb))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in candidate_emb))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in job_emb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    cos_sim = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    # Map [-1, 1] -> [0, 1] so non-negative weighted scoring stays intuitive.
    return (cos_sim + 1.0) / 2.0


def _score_skills(
    candidate_skills: list[str],
    job_skills: list[str],
) -> tuple[float, list[str], list[str]]:
    if not job_skills:
        return (0.6 if candidate_skills else 0.5), [], []

    cand_map = {s.strip().lower(): s.strip() for s in candidate_skills if s.strip()}
    job_map = {s.strip().lower(): s.strip() for s in job_skills if s.strip()}

    matched_keys = sorted(set(cand_map.keys()) & set(job_map.keys()))
    missing_keys = sorted(set(job_map.keys()) - set(cand_map.keys()))

    matched = [job_map[k] for k in matched_keys]
    missing = [job_map[k] for k in missing_keys]

    ratio = len(matched) / len(job_map)
    return round(ratio, 4), matched, missing


def _score_role(
    target_roles: list[str],
    experience: list[dict],
    job_title: str,
) -> tuple[float, bool]:
    role_phrases: list[str] = [str(r) for r in target_roles if str(r).strip()]
    for exp in experience or []:
        t = exp.get("title")
        if t:
            role_phrases.append(str(t))

    if not role_phrases:
        return 0.5, False

    title_lower = job_title.lower()
    title_tokens = _tokenize_words(job_title)

    for phrase in role_phrases:
        p_lower = phrase.lower().strip()
        if p_lower and (p_lower in title_lower or title_lower in p_lower):
            return 1.0, True

    role_tokens: set[str] = set()
    for phrase in role_phrases:
        role_tokens.update(_tokenize_words(phrase))

    if not role_tokens or not title_tokens:
        return 0.5, False

    overlap = len(role_tokens & title_tokens) / max(1, len(role_tokens))
    return round(min(1.0, overlap * 1.25), 4), overlap > 0


def _score_experience(
    cand_years: int | None,
    min_exp: int | None,
    max_exp: int | None,
) -> tuple[float, str | None, str | None]:
    if cand_years is None:
        return 0.6, None, "Candidate years of experience not specified in preferences"

    if min_exp is None and max_exp is None:
        return 0.8, "No strict experience range specified on listing", None

    if min_exp is not None and max_exp is not None:
        if min_exp <= cand_years <= max_exp:
            return (
                1.0,
                f"Experience ({cand_years} yr) fits required range ({min_exp}-{max_exp} yr)",
                None,
            )
        if cand_years < min_exp:
            gap = min_exp - cand_years
            score = max(0.0, 1.0 - 0.25 * gap)
            return (
                round(score, 4),
                None,
                f"Requires at least {min_exp} yr experience (candidate has {cand_years} yr)",
            )
        # cand_years > max_exp: mild over-qualified penalty for entry/intern roles
        gap = cand_years - max_exp
        score = max(0.35, 1.0 - 0.12 * gap)
        return (
            round(score, 4),
            None,
            f"Listing targets up to {max_exp} yr experience (candidate has {cand_years} yr)",
        )

    if min_exp is not None:
        if cand_years >= min_exp:
            return 1.0, f"Meets minimum {min_exp} yr experience requirement", None
        gap = min_exp - cand_years
        return (
            round(max(0.0, 1.0 - 0.25 * gap), 4),
            None,
            f"Requires {min_exp}+ yr experience (candidate has {cand_years} yr)",
        )

    # Only max_exp set
    assert max_exp is not None
    if cand_years <= max_exp:
        return 1.0, f"Within maximum {max_exp} yr experience cap", None
    gap = cand_years - max_exp
    return (
        round(max(0.35, 1.0 - 0.12 * gap), 4),
        None,
        f"Exceeds maximum {max_exp} yr target (candidate has {cand_years} yr)",
    )


def _score_location(
    preferred_locations: list[str],
    job_location: str | None,
) -> tuple[float, str | None, str | None]:
    prefs = [loc.strip().lower() for loc in preferred_locations if loc and loc.strip()]
    if not prefs:
        return 0.6, None, "No preferred locations set in candidate profile"

    job_loc = (job_location or "").strip().lower()
    if not job_loc:
        return 0.4, None, "Job location not specified"

    if "remote" in prefs and "remote" in job_loc:
        return 1.0, "Matches preferred Remote work option", None

    for p in prefs:
        if p == "remote":
            continue
        if p in job_loc or job_loc in p:
            return 1.0, f"Matches preferred location ({job_location})", None

    return 0.1, None, f"Location '{job_location}' is outside preferred locations"


def _build_interaction_context(
    db: Session,
    candidate_id: UUID,
) -> _InteractionContext:
    rows = db.execute(
        select(UserInteraction, Job)
        .join(Job, UserInteraction.job_id == Job.id)
        .where(UserInteraction.candidate_id == candidate_id)
    ).all()

    job_actions: dict[UUID, set[InteractionAction]] = {}
    liked_skills: Counter[str] = Counter()
    rejected_skills: Counter[str] = Counter()
    liked_title_tokens: set[str] = set()
    rejected_title_tokens: set[str] = set()

    for interaction, job in rows:
        job_actions.setdefault(job.id, set()).add(interaction.action)
        norm_skills = [s.strip().lower() for s in (job.skills or []) if s.strip()]
        title_toks = _tokenize_words(job.title or "")

        if interaction.action in {InteractionAction.APPLIED, InteractionAction.SAVED}:
            liked_skills.update(norm_skills)
            liked_title_tokens.update(title_toks)
        elif interaction.action == InteractionAction.CLICKED:
            for sk in norm_skills:
                liked_skills[sk] += 0.3  # type: ignore[assignment]
            liked_title_tokens.update(title_toks)
        elif interaction.action == InteractionAction.REJECTED:
            rejected_skills.update(norm_skills)
            rejected_title_tokens.update(title_toks)

    return _InteractionContext(
        job_actions=job_actions,
        liked_skill_counts=liked_skills,
        rejected_skill_counts=rejected_skills,
        liked_title_tokens=liked_title_tokens,
        rejected_title_tokens=rejected_title_tokens,
    )


def _compute_interaction_adjustment(
    job: Job,
    ctx: _InteractionContext,
) -> tuple[float, list[str], list[str], list[str]]:
    adj = 0.0
    matching_notes: list[str] = []
    mismatch_notes: list[str] = []
    interaction_notes: list[str] = []

    actions = ctx.job_actions.get(job.id, set())
    if InteractionAction.REJECTED in actions:
        adj -= 0.35
        msg = "Previously marked as rejected by candidate"
        mismatch_notes.append(msg)
        interaction_notes.append(msg)
    if InteractionAction.APPLIED in actions:
        adj -= 0.15
        msg = "Already marked as applied"
        interaction_notes.append(msg)
    elif InteractionAction.SAVED in actions:
        adj += 0.08
        msg = "Previously saved by candidate"
        matching_notes.append(msg)
        interaction_notes.append(msg)
    elif InteractionAction.CLICKED in actions:
        adj += 0.03
        msg = "Previously clicked by candidate"
        interaction_notes.append(msg)

    job_skills_lower = {s.strip().lower() for s in (job.skills or []) if s.strip()}
    job_title_tokens = _tokenize_words(job.title or "")

    liked_overlap = sorted(job_skills_lower & set(ctx.liked_skill_counts.keys()))
    if liked_overlap:
        bonus = min(0.08, 0.02 * len(liked_overlap))
        adj += bonus
        note = f"Aligns with skills from saved/applied jobs: {', '.join(liked_overlap[:4])}"
        matching_notes.append(note)
        interaction_notes.append(note)

    rejected_overlap = sorted(job_skills_lower & set(ctx.rejected_skill_counts.keys()))
    if rejected_overlap and InteractionAction.REJECTED not in actions:
        penalty = min(0.08, 0.02 * len(rejected_overlap))
        adj -= penalty
        note = f"Shares skills with previously rejected jobs: {', '.join(rejected_overlap[:4])}"
        mismatch_notes.append(note)
        interaction_notes.append(note)

    if ctx.liked_title_tokens and (job_title_tokens & ctx.liked_title_tokens):
        adj += 0.02

    clamped = max(-0.40, min(0.20, round(adj, 4)))
    return clamped, matching_notes, mismatch_notes, interaction_notes


class ExplainableWeightedRanker:
    def __init__(self, weights: dict[str, float] | None = None) -> None:
        raw = weights or DEFAULT_WEIGHTS
        total = sum(raw.values())
        if total <= 0:
            raise ValueError("Ranking weights must sum to a positive value")
        self.weights = {k: v / total for k, v in raw.items()}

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

        stmt = select(Job)
        if active_only:
            stmt = stmt.where(Job.is_active.is_(True))
        if location and location.strip():
            stmt = stmt.where(Job.location.ilike(f"%{location.strip()}%"))
        jobs = db.execute(stmt).scalars().all()

        prefs = candidate.preferences or {}
        preferred_locations = prefs.get("preferred_locations") or []
        target_roles = prefs.get("target_roles") or []
        cand_years = prefs.get("years_of_experience")
        if cand_years is not None:
            try:
                cand_years = int(cand_years)
            except (TypeError, ValueError):
                cand_years = None

        interaction_ctx = _build_interaction_context(db, candidate.id)
        cand_emb = list(candidate.embedding) if candidate.embedding is not None else None

        scored_entries: list[tuple[float, RecommendationItem]] = []

        for job in jobs:
            job_actions = interaction_ctx.job_actions.get(job.id, set())
            if exclude_applied and InteractionAction.APPLIED in job_actions:
                continue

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

            weighted_base = (
                self.weights["semantic"] * sem_score
                + self.weights["skill"] * skill_score
                + self.weights["role"] * role_score
                + self.weights["experience"] * exp_score
                + self.weights["location"] * loc_score
            )
            final_score = max(0.0, min(1.0, round(weighted_base + inter_adj, 4)))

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

            item = RecommendationItem(
                rank=0,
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
                relevance_score=final_score,
                score_breakdown=ScoreComponentBreakdown(
                    semantic_similarity=round(sem_score, 4),
                    skill_match=round(skill_score, 4),
                    role_match=round(role_score, 4),
                    experience_match=round(exp_score, 4),
                    location_match=round(loc_score, 4),
                    interaction_adjustment=round(inter_adj, 4),
                    weights_used={k: round(v, 4) for k, v in self.weights.items()},
                ),
                explanation=MatchExplanation(
                    matched_skills=matched_skills,
                    missing_skills=missing_skills,
                    reasons_matching=reasons_matching,
                    reasons_mismatch=reasons_mismatch,
                    interaction_notes=inter_notes,
                ),
            )
            scored_entries.append((final_score, item))

        scored_entries.sort(key=lambda pair: pair[0], reverse=True)
        top_items: list[RecommendationItem] = []
        for idx, (_, rec_item) in enumerate(scored_entries[:top_k], start=1):
            rec_item.rank = idx
            top_items.append(rec_item)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return RecommendationResponse(
            candidate_id=candidate.id,
            ranking_mode="weighted_explainable",
            total_returned=len(top_items),
            latency_ms=elapsed_ms,
            recommendations=top_items,
        )


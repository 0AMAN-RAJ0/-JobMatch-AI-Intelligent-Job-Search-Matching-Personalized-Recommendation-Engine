import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
import json
import logging
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.db.models import Job
from app.schemas.job import JobIngestRecord, JobIngestSummary
from app.services.embeddings import EmbeddingService, build_job_embedding_text
from app.services.resume_parser import extract_skills

logger = logging.getLogger(__name__)

TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "data" / "taxonomy" / "skills.json"
REQUIRED_CSV_COLUMNS = {"title", "company", "description"}


class JobIngestionError(ValueError):
    pass


@lru_cache
def _load_skill_alias_map() -> dict[str, str]:
    with TAXONOMY_PATH.open("r", encoding="utf-8") as fh:
        raw_taxonomy: dict[str, list[str]] = json.load(fh)

    alias_map: dict[str, str] = {}
    for canonical, aliases in raw_taxonomy.items():
        alias_map[canonical.lower()] = canonical
        for alias in aliases:
            if len(alias) == 1:
                continue
            alias_map[alias.lower()] = canonical
    return alias_map


def normalize_and_enrich_skills(
    raw_skills: list[str],
    title: str,
    description: str,
) -> list[str]:
    alias_map = _load_skill_alias_map()
    canonical_by_key: dict[str, str] = {}

    for skill in raw_skills:
        cleaned = skill.strip()
        if not cleaned:
            continue
        if cleaned == "C":
            mapped = "C"
        else:
            mapped = alias_map.get(cleaned.lower(), cleaned)
        canonical_by_key[mapped.lower()] = mapped

    for detected in extract_skills(f"{title}\n{description}"):
        canonical_by_key[detected.lower()] = detected

    return sorted(canonical_by_key.values(), key=lambda s: s.lower())


def compute_job_content_hash(
    title: str,
    company: str,
    description: str,
    skills: list[str],
) -> str:
    norm_title = " ".join(title.lower().split())
    norm_company = " ".join(company.lower().split())
    norm_desc = " ".join(description.lower().split())
    norm_skills = ",".join(sorted({s.strip().lower() for s in skills if s.strip()}))
    payload = f"{norm_title}\n{norm_company}\n{norm_desc}\n{norm_skills}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return int(raw.strip())


def _parse_optional_datetime(raw: str | None) -> datetime | None:
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_skills_cell(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return []
    delimiter = ";" if ";" in raw else ","
    return [item.strip() for item in raw.split(delimiter) if item.strip()]


def _dt_equal(a: datetime | None, b: datetime | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    a_utc = a.replace(tzinfo=timezone.utc) if a.tzinfo is None else a.astimezone(timezone.utc)
    b_utc = b.replace(tzinfo=timezone.utc) if b.tzinfo is None else b.astimezone(timezone.utc)
    return a_utc == b_utc


def parse_jobs_csv(csv_content: str) -> tuple[list[JobIngestRecord], list[str]]:
    if not csv_content or not csv_content.strip():
        raise JobIngestionError("Uploaded CSV file is empty")

    reader = csv.DictReader(io.StringIO(csv_content.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise JobIngestionError("CSV file is missing a header row")

    normalized_headers = {h.strip().lower() for h in reader.fieldnames if h}
    missing = REQUIRED_CSV_COLUMNS - normalized_headers
    if missing:
        raise JobIngestionError(
            f"CSV is missing required columns: {', '.join(sorted(missing))}"
        )

    records: list[JobIngestRecord] = []
    errors: list[str] = []

    for row_idx, raw_row in enumerate(reader, start=2):
        row = {
            (k.strip().lower() if k else ""): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
        }
        if not any(row.values()):
            continue

        try:
            is_active_raw = row.get("is_active", "").lower()
            is_active = False if is_active_raw in {"false", "0", "no"} else True

            record = JobIngestRecord(
                external_id=row.get("external_id") or None,
                title=row.get("title", ""),
                company=row.get("company", ""),
                description=row.get("description", ""),
                skills=_parse_skills_cell(row.get("skills")),
                location=row.get("location") or None,
                min_experience=_parse_optional_int(row.get("min_experience")),
                max_experience=_parse_optional_int(row.get("max_experience")),
                posted_at=_parse_optional_datetime(row.get("posted_at")),
                expires_at=_parse_optional_datetime(row.get("expires_at")),
                is_active=is_active,
            )
            records.append(record)
        except (ValidationError, ValueError) as exc:
            errors.append(f"Row {row_idx}: {exc}")

    return records, errors


def ingest_job_records(
    db: Session,
    records: list[JobIngestRecord],
    embedding_service: EmbeddingService,
    parse_errors: list[str] | None = None,
    reference_time: datetime | None = None,
) -> JobIngestSummary:
    now = reference_time or datetime.now(timezone.utc)
    errors = list(parse_errors or [])

    if not records:
        return JobIngestSummary(
            total_rows=len(errors),
            inserted=0,
            updated=0,
            reembedded=0,
            skipped_duplicates=0,
            expired_marked=0,
            failed_rows=len(errors),
            errors=errors,
        )

    prepared: list[tuple[JobIngestRecord, list[str], str]] = []
    batch_ext_ids: set[str] = set()
    batch_hashes: set[str] = set()

    for rec in records:
        enriched_skills = normalize_and_enrich_skills(rec.skills, rec.title, rec.description)
        content_hash = compute_job_content_hash(
            title=rec.title,
            company=rec.company,
            description=rec.description,
            skills=enriched_skills,
        )
        prepared.append((rec, enriched_skills, content_hash))
        if rec.external_id:
            batch_ext_ids.add(rec.external_id)
        batch_hashes.add(content_hash)

    existing_by_ext_id: dict[str, Job] = {}
    if batch_ext_ids:
        rows = db.execute(
            select(Job).where(Job.external_id.in_(batch_ext_ids))
        ).scalars().all()
        existing_by_ext_id = {job.external_id: job for job in rows if job.external_id}

    existing_by_hash: dict[str, Job] = {}
    if batch_hashes:
        rows = db.execute(
            select(Job).where(Job.content_hash.in_(batch_hashes))
        ).scalars().all()
        for job in rows:
            existing_by_hash.setdefault(job.content_hash, job)

    inserted = 0
    updated = 0
    skipped_duplicates = 0
    expired_marked = 0
    pending_embeddings: list[tuple[Job, str]] = []
    seen_ext_in_batch: set[str] = set()
    seen_hash_in_batch: set[str] = set()

    for rec, enriched_skills, content_hash in prepared:
        if rec.external_id and rec.external_id in seen_ext_in_batch:
            skipped_duplicates += 1
            continue
        if not rec.external_id and content_hash in seen_hash_in_batch:
            skipped_duplicates += 1
            continue

        is_expired = rec.expires_at is not None and rec.expires_at <= now
        effective_active = rec.is_active and not is_expired

        existing: Job | None = (
            existing_by_ext_id.get(rec.external_id) if rec.external_id else None
        )

        if existing is not None:
            if rec.external_id:
                seen_ext_in_batch.add(rec.external_id)
            seen_hash_in_batch.add(content_hash)

            content_changed = (
                existing.content_hash != content_hash or existing.embedding is None
            )
            metadata_changed = (
                existing.location != rec.location
                or existing.min_experience != rec.min_experience
                or existing.max_experience != rec.max_experience
                or not _dt_equal(existing.posted_at, rec.posted_at)
                or not _dt_equal(existing.expires_at, rec.expires_at)
                or existing.is_active != effective_active
            )

            if not content_changed and not metadata_changed:
                skipped_duplicates += 1
                continue

            if existing.is_active and not effective_active and is_expired:
                expired_marked += 1

            existing.location = rec.location
            existing.min_experience = rec.min_experience
            existing.max_experience = rec.max_experience
            existing.posted_at = rec.posted_at
            existing.expires_at = rec.expires_at
            existing.is_active = effective_active

            if content_changed:
                existing.title = rec.title
                existing.company = rec.company
                existing.description = rec.description
                existing.skills = enriched_skills
                existing.content_hash = content_hash
                embed_text = build_job_embedding_text(
                    title=rec.title,
                    company=rec.company,
                    description=rec.description,
                    skills=enriched_skills,
                )
                pending_embeddings.append((existing, embed_text))
                existing_by_hash[content_hash] = existing

            updated += 1
            continue

        # No existing match by external_id; check duplicate by semantic content hash
        if content_hash in existing_by_hash or content_hash in seen_hash_in_batch:
            skipped_duplicates += 1
            continue

        if rec.external_id:
            seen_ext_in_batch.add(rec.external_id)
        seen_hash_in_batch.add(content_hash)

        if is_expired:
            expired_marked += 1

        job = Job(
            external_id=rec.external_id,
            content_hash=content_hash,
            title=rec.title,
            company=rec.company,
            description=rec.description,
            skills=enriched_skills,
            location=rec.location,
            min_experience=rec.min_experience,
            max_experience=rec.max_experience,
            posted_at=rec.posted_at,
            expires_at=rec.expires_at,
            is_active=effective_active,
        )
        db.add(job)
        if rec.external_id:
            existing_by_ext_id[rec.external_id] = job
        existing_by_hash[content_hash] = job

        embed_text = build_job_embedding_text(
            title=rec.title,
            company=rec.company,
            description=rec.description,
            skills=enriched_skills,
        )
        pending_embeddings.append((job, embed_text))
        inserted += 1

    if pending_embeddings:
        texts = [text for _, text in pending_embeddings]
        vectors = embedding_service.encode_batch(texts)
        for (job_obj, _), vec in zip(pending_embeddings, vectors):
            job_obj.embedding = vec

    db.commit()
    logger.info(
        "Ingested jobs: inserted=%d updated=%d reembedded=%d skipped=%d expired=%d failed=%d",
        inserted,
        updated,
        len(pending_embeddings),
        skipped_duplicates,
        expired_marked,
        len(errors),
    )

    return JobIngestSummary(
        total_rows=len(records) + len(errors),
        inserted=inserted,
        updated=updated,
        reembedded=len(pending_embeddings),
        skipped_duplicates=skipped_duplicates,
        expired_marked=expired_marked,
        failed_rows=len(errors),
        errors=errors,
    )


def expire_outdated_jobs(
    db: Session,
    reference_time: datetime | None = None,
) -> tuple[int, datetime]:
    now = reference_time or datetime.now(timezone.utc)
    stmt = (
        update(Job)
        .where(
            Job.is_active.is_(True),
            Job.expires_at.is_not(None),
            Job.expires_at <= now,
        )
        .values(is_active=False)
    )
    result = db.execute(stmt)
    db.commit()
    expired_count = int(result.rowcount or 0)
    logger.info("Expired %d outdated job listings", expired_count)
    return expired_count, now

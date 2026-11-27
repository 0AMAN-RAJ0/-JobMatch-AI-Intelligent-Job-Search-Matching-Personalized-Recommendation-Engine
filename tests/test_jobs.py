from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from app.db.models import Job
from app.db.session import SessionLocal
from app.main import app
from app.services.embeddings import get_embedding_service

client = TestClient(app)


def _cleanup_jobs(ext_ids: list[str]) -> None:
    db = SessionLocal()
    try:
        db.execute(delete(Job).where(Job.external_id.in_(ext_ids)))
        db.commit()
    finally:
        db.close()


def test_ingest_csv_inserts_and_deduplicates() -> None:
    tag = uuid4().hex[:8]
    ext1 = f"TEST-{tag}-1"
    ext2 = f"TEST-{tag}-2"
    ext3 = f"TEST-{tag}-3"
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()

    csv_body = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext1},ML Engineer Intern,AlphaAI,Build semantic retrieval pipelines with Python and PyTorch.,python; pytorch,Bengaluru,0,1,{future}\n"
        f"{ext2},Backend Engineer,BetaTech,Design FastAPI REST services backed by PostgreSQL and Docker.,fastapi; postgres,Remote,1,3,{future}\n"
        f"{ext3},ML Engineer Intern,AlphaAI,Build semantic retrieval pipelines with Python and PyTorch.,python; pytorch,Bengaluru,0,1,{future}\n"
    )

    try:
        resp1 = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("jobs.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert resp1.status_code == 200
        s1 = resp1.json()
        assert s1["total_rows"] == 3
        assert s1["inserted"] == 2
        assert s1["skipped_duplicates"] == 1  # ext3 shares identical content_hash with ext1
        assert s1["reembedded"] == 2
        assert s1["failed_rows"] == 0

        # Re-ingesting exact same CSV must not re-embed anything
        emb_service = get_embedding_service()
        with patch.object(emb_service, "encode_batch", wraps=emb_service.encode_batch) as spy:
            resp2 = client.post(
                "/api/v1/jobs/ingest",
                files={"file": ("jobs.csv", csv_body.encode("utf-8"), "text/csv")},
            )
            assert resp2.status_code == 200
            s2 = resp2.json()
            assert s2["inserted"] == 0
            assert s2["updated"] == 0
            assert s2["reembedded"] == 0
            assert s2["skipped_duplicates"] == 3
            assert spy.call_count == 0
    finally:
        _cleanup_jobs([ext1, ext2, ext3])


def test_incremental_update_metadata_vs_content_change() -> None:
    tag = uuid4().hex[:8]
    ext_id = f"TEST-INC-{tag}"
    future = (datetime.now(timezone.utc) + timedelta(days=45)).isoformat()

    initial_csv = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext_id},AI Engineer,NovaLabs,Build RAG search engines using Python and pgvector.,Python; pgvector,Bengaluru,0,2,{future}\n"
    )
    metadata_only_csv = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext_id},AI Engineer,NovaLabs,Build RAG search engines using Python and pgvector.,Python; pgvector,Hyderabad,1,3,{future}\n"
    )
    content_changed_csv = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext_id},Senior AI Engineer,NovaLabs,Lead cross-encoder reranking and XGBoost learning-to-rank pipelines.,Python; XGBoost; PyTorch,Hyderabad,3,6,{future}\n"
    )

    try:
        r1 = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("init.csv", initial_csv.encode("utf-8"), "text/csv")},
        )
        assert r1.status_code == 200
        assert r1.json()["inserted"] == 1

        db = SessionLocal()
        try:
            job_before = db.execute(select(Job).where(Job.external_id == ext_id)).scalar_one()
            old_hash = job_before.content_hash
            job_id = str(job_before.id)
        finally:
            db.close()

        emb_service = get_embedding_service()

        # Metadata-only update: should update row WITHOUT calling encode_batch
        with patch.object(emb_service, "encode_batch", wraps=emb_service.encode_batch) as spy:
            r2 = client.post(
                "/api/v1/jobs/ingest",
                files={"file": ("meta.csv", metadata_only_csv.encode("utf-8"), "text/csv")},
            )
            assert r2.status_code == 200
            s2 = r2.json()
            assert s2["updated"] == 1
            assert s2["reembedded"] == 0
            assert spy.call_count == 0

        get_after_meta = client.get(f"/api/v1/jobs/{job_id}")
        assert get_after_meta.status_code == 200
        assert get_after_meta.json()["location"] == "Hyderabad"
        assert get_after_meta.json()["content_hash"] == old_hash

        # Semantic content change: MUST recompute embedding and update content_hash
        with patch.object(emb_service, "encode_batch", wraps=emb_service.encode_batch) as spy:
            r3 = client.post(
                "/api/v1/jobs/ingest",
                files={"file": ("content.csv", content_changed_csv.encode("utf-8"), "text/csv")},
            )
            assert r3.status_code == 200
            s3 = r3.json()
            assert s3["updated"] == 1
            assert s3["reembedded"] == 1
            assert spy.call_count == 1

        get_after_content = client.get(f"/api/v1/jobs/{job_id}")
        assert get_after_content.status_code == 200
        assert get_after_content.json()["content_hash"] != old_hash
        assert "XGBoost" in get_after_content.json()["skills"]
    finally:
        _cleanup_jobs([ext_id])


def test_expired_jobs_detection_and_expire_endpoint() -> None:
    tag = uuid4().hex[:8]
    ext_expired = f"TEST-EXP-{tag}-1"
    ext_active = f"TEST-EXP-{tag}-2"
    past = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()

    csv_body = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext_expired},Data Engineer,OldCorp,Maintain Spark and Airflow ETL pipelines for analytics.,Python; Spark; Airflow,Pune,2,4,{past}\n"
        f"{ext_active},Systems Engineer,FastCore,Optimize C++ multithreaded query execution engines on Linux.,C++; Linux,Bengaluru,1,3,{future}\n"
    )

    try:
        resp = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("exp.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert resp.status_code == 200
        assert resp.json()["inserted"] == 2
        assert resp.json()["expired_marked"] == 1

        db = SessionLocal()
        try:
            expired_job = db.execute(select(Job).where(Job.external_id == ext_expired)).scalar_one()
            active_job = db.execute(select(Job).where(Job.external_id == ext_active)).scalar_one()
            assert expired_job.is_active is False
            assert active_job.is_active is True

            # Move active job's expiry into the past and trigger /expire
            active_job.expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
            active_job_id = str(active_job.id)
            db.commit()
        finally:
            db.close()

        exp_resp = client.post("/api/v1/jobs/expire")
        assert exp_resp.status_code == 200
        assert exp_resp.json()["expired_count"] >= 1

        check = client.get(f"/api/v1/jobs/{active_job_id}")
        assert check.status_code == 200
        assert check.json()["is_active"] is False
    finally:
        _cleanup_jobs([ext_expired, ext_active])


def test_ingest_rejects_non_csv_and_reports_row_errors() -> None:
    bad_file = client.post(
        "/api/v1/jobs/ingest",
        files={"file": ("jobs.txt", b"hello", "text/plain")},
    )
    assert bad_file.status_code == 400

    tag = uuid4().hex[:8]
    ext_good = f"TEST-ERR-{tag}-1"
    ext_bad = f"TEST-ERR-{tag}-2"
    csv_body = (
        "external_id,title,company,description,skills,location,min_experience,max_experience\n"
        f"{ext_good},Full-Stack Engineer,WebWorks,Build React and Node.js applications with PostgreSQL.,React; Node.js,Remote,1,3\n"
        f"{ext_bad},Broken Role,WebWorks,Invalid experience range should fail validation.,Python,Remote,5,2\n"
    )
    try:
        resp = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("partial.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert resp.status_code == 200
        summary = resp.json()
        assert summary["inserted"] == 1
        assert summary["failed_rows"] == 1
        assert len(summary["errors"]) == 1
    finally:
        _cleanup_jobs([ext_good, ext_bad])

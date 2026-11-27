from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from app.db.models import Candidate, Job, UserInteraction
from app.db.session import SessionLocal
from app.main import app

client = TestClient(app)


def test_interactions_and_explainable_recommendations() -> None:
    tag = uuid4().hex[:8]
    loc = f"RecLab-{tag}"
    email = f"rec-{tag}@example.com"
    ext_good = f"REC-{tag}-GOOD"
    ext_other = f"REC-{tag}-OTHER"
    future = (datetime.now(timezone.utc) + timedelta(days=45)).isoformat()

    csv_body = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext_good},ML Engineer Intern,MatchLab,Build Python and PyTorch recommendation systems with PostgreSQL.,Python; PyTorch; PostgreSQL,{loc},0,1,{future}\n"
        f"{ext_other},Frontend Engineer,UiCorp,Build React and TypeScript interfaces for dashboards.,React; TypeScript,{loc},3,5,{future}\n"
    )

    candidate_id: str | None = None
    try:
        ingest_resp = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("rec_jobs.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert ingest_resp.status_code == 200

        db = SessionLocal()
        try:
            job_good = db.execute(select(Job).where(Job.external_id == ext_good)).scalar_one()
            job_other = db.execute(select(Job).where(Job.external_id == ext_other)).scalar_one()
            good_id = str(job_good.id)
            other_id = str(job_other.id)
        finally:
            db.close()

        cand_resp = client.post(
            "/api/v1/candidates",
            json={
                "name": "Test Candidate",
                "email": email,
                "skills": ["Python", "PyTorch", "PostgreSQL", "Machine Learning"],
                "education": [],
                "experience": [],
                "projects": [],
                "preferences": {
                    "preferred_locations": [loc],
                    "target_roles": ["ML Engineer Intern"],
                    "years_of_experience": 0,
                },
            },
        )
        assert cand_resp.status_code == 201
        candidate_id = cand_resp.json()["id"]

        rec_before = client.get(
            f"/api/v1/recommendations/{candidate_id}",
            params={"top_k": 10, "location": loc},
        )
        assert rec_before.status_code == 200
        before_payload = rec_before.json()
        assert before_payload["ranking_mode"] == "weighted_explainable"
        assert "not a calibrated probability of getting hired" in before_payload["score_disclaimer"]
        assert before_payload["total_returned"] == 2

        by_ext_before = {r["external_id"]: r for r in before_payload["recommendations"]}
        assert by_ext_before[ext_good]["rank"] == 1
        assert by_ext_before[ext_good]["relevance_score"] > by_ext_before[ext_other]["relevance_score"]
        assert "Python" in by_ext_before[ext_good]["explanation"]["matched_skills"]
        assert by_ext_before[ext_good]["score_breakdown"]["skill_match"] == 1.0

        score_good_before = by_ext_before[ext_good]["relevance_score"]
        score_other_before = by_ext_before[ext_other]["relevance_score"]

        # Log saved on job_good and rejected on job_other
        save_resp = client.post(
            "/api/v1/interactions",
            json={"candidate_id": candidate_id, "job_id": good_id, "action": "saved"},
        )
        assert save_resp.status_code == 201

        rej_resp = client.post(
            "/api/v1/interactions",
            json={"candidate_id": candidate_id, "job_id": other_id, "action": "rejected"},
        )
        assert rej_resp.status_code == 201

        list_inter = client.get(f"/api/v1/interactions/{candidate_id}")
        assert list_inter.status_code == 200
        assert list_inter.json()["total_count"] == 2
        assert list_inter.json()["counts_by_action"]["saved"] == 1
        assert list_inter.json()["counts_by_action"]["rejected"] == 1

        rec_after = client.get(
            f"/api/v1/recommendations/{candidate_id}",
            params={"top_k": 10, "location": loc},
        )
        assert rec_after.status_code == 200
        by_ext_after = {r["external_id"]: r for r in rec_after.json()["recommendations"]}

        assert by_ext_after[ext_good]["relevance_score"] >= score_good_before
        assert by_ext_after[ext_good]["score_breakdown"]["interaction_adjustment"] > 0

        assert by_ext_after[ext_other]["relevance_score"] < score_other_before
        assert by_ext_after[ext_other]["score_breakdown"]["interaction_adjustment"] < 0
        assert any(
            "rejected" in note.lower()
            for note in by_ext_after[ext_other]["explanation"]["interaction_notes"]
        )
    finally:
        db = SessionLocal()
        try:
            db.execute(delete(Job).where(Job.external_id.in_([ext_good, ext_other])))
            if candidate_id is not None:
                cand_obj = db.get(Candidate, UUID(candidate_id))
                if cand_obj is not None:
                    db.execute(
                        delete(UserInteraction).where(
                            UserInteraction.candidate_id == cand_obj.id
                        )
                    )
                    db.delete(cand_obj)
            db.commit()
        finally:
            db.close()

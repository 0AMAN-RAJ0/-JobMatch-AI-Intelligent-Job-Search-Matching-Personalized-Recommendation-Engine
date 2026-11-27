from unittest.mock import patch
from uuid import UUID, uuid4

import fitz
from fastapi.testclient import TestClient

from app.db.models import Candidate
from app.db.session import SessionLocal
from app.main import app
from app.services.embeddings import get_embedding_service

client = TestClient(app)


def _make_sample_resume_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    resume_text = "\n".join(
        [
            "Alex Verma",
            "alex.verma@example.com",
            "SKILLS",
            "Python, C++, FastAPI, PostgreSQL, Docker, PyTorch, Git",
            "EDUCATION",
            "IIT Ropar | B.Tech Computer Science | 2024-2028",
            "EXPERIENCE",
            "Backend Intern | FinTech Labs | 2026-Present",
            "- Built REST APIs with FastAPI and PostgreSQL",
            "- Reduced search latency using Dockerized services",
            "PROJECTS",
            "JobMatch AI | Semantic job search engine",
            "- Implemented retrieval pipeline with Python, PyTorch, and pgvector",
        ]
    )
    page.insert_text((50, 50), resume_text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_parse_resume_pdf() -> None:
    pdf_bytes = _make_sample_resume_pdf()
    response = client.post(
        "/api/v1/candidates/parse-resume",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Alex Verma"
    assert data["email"] == "alex.verma@example.com"
    assert {"Python", "C++", "FastAPI", "PostgreSQL", "Docker", "PyTorch", "pgvector"}.issubset(
        set(data["skills"])
    )
    assert len(data["education"]) >= 1
    assert len(data["experience"]) >= 1
    assert len(data["projects"]) >= 1


def test_parse_resume_rejects_non_pdf() -> None:
    response = client.post(
        "/api/v1/candidates/parse-resume",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400


def test_candidate_crud_and_conditional_reembedding() -> None:
    test_email = f"candidate-{uuid4().hex[:8]}@example.com"
    created_id: str | None = None

    try:
        payload = {
            "name": "Alex Verma",
            "email": test_email,
            "skills": ["Python", "FastAPI", "PostgreSQL", "python"],
            "education": [{"institution": "IIT Ropar", "degree": "B.Tech CSE", "year": "2024-2028"}],
            "experience": [
                {
                    "title": "Backend Intern",
                    "company": "FinTech Labs",
                    "duration": "2026",
                    "highlights": ["Built REST APIs with FastAPI"],
                }
            ],
            "projects": [
                {
                    "name": "JobMatch AI",
                    "description": "Semantic job matching engine",
                    "technologies": ["Python", "PostgreSQL"],
                }
            ],
            "preferences": {
                "preferred_locations": ["Bengaluru", "Remote"],
                "target_roles": ["ML Engineer Intern", "Backend Engineer Intern"],
                "years_of_experience": 0,
            },
        }

        create_resp = client.post("/api/v1/candidates", json=payload)
        assert create_resp.status_code == 201
        created = create_resp.json()
        created_id = created["id"]
        assert created["has_embedding"] is True
        assert created["embedding_dim"] == 384
        assert created["skills"] == ["Python", "FastAPI", "PostgreSQL"]

        # Duplicate email rejected
        dup_resp = client.post("/api/v1/candidates", json=payload)
        assert dup_resp.status_code == 409

        # Fetch by ID
        get_resp = client.get(f"/api/v1/candidates/{created_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["email"] == test_email

        emb_service = get_embedding_service()

        # Updating non-semantic field (name only) must NOT recompute embedding
        with patch.object(emb_service, "encode_text", wraps=emb_service.encode_text) as spy:
            put_name_resp = client.put(
                f"/api/v1/candidates/{created_id}",
                json={"name": "Alex K. Verma"},
            )
            assert put_name_resp.status_code == 200
            assert put_name_resp.json()["name"] == "Alex K. Verma"
            assert spy.call_count == 0

        # Updating skills MUST recompute embedding
        with patch.object(emb_service, "encode_text", wraps=emb_service.encode_text) as spy:
            put_skills_resp = client.put(
                f"/api/v1/candidates/{created_id}",
                json={"skills": ["Python", "FastAPI", "PostgreSQL", "PyTorch"]},
            )
            assert put_skills_resp.status_code == 200
            assert "PyTorch" in put_skills_resp.json()["skills"]
            assert spy.call_count == 1
    finally:
        if created_id is not None:
            db = SessionLocal()
            try:
                obj = db.get(Candidate, UUID(created_id))
                if obj is not None:
                    db.delete(obj)
                    db.commit()
            finally:
                db.close()

from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import numpy as np
from sqlalchemy import delete
from xgboost import XGBRanker

from app.api.v1.recommendations import get_ltr_ranker_dep
from app.db.models import Candidate, Job
from app.db.session import SessionLocal
from app.main import app
from app.services.ltr_ranker import (
    FEATURE_NAMES,
    XGBoostLTRRanker,
    extract_pair_features,
)
from app.services.ranker import _InteractionContext

client = TestClient(app)


def _train_dummy_ltr_model(model_path: Path) -> None:
    rng = np.random.default_rng(7)
    X_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    groups: list[int] = []

    for _ in range(12):
        n_docs = 15
        sem = rng.uniform(0.3, 0.95, size=n_docs)
        skill = rng.uniform(0.0, 1.0, size=n_docs)
        matched = np.round(skill * 5.0)
        missing = 5.0 - matched
        role = rng.uniform(0.0, 1.0, size=n_docs)
        exp = rng.uniform(0.0, 1.0, size=n_docs)
        exp_gap = rng.uniform(-3.0, 3.0, size=n_docs)
        loc = rng.choice([0.1, 1.0], size=n_docs)
        inter = rng.uniform(-0.2, 0.1, size=n_docs)
        job_sk = np.full(n_docs, 5.0)

        X_g = np.column_stack(
            [sem, skill, matched, missing, role, exp, exp_gap, loc, inter, job_sk]
        ).astype(np.float32)
        composite = 0.35 * sem + 0.35 * skill + 0.15 * exp + 0.15 * loc
        y_g = np.digitize(composite, bins=[0.45, 0.65, 0.80]).astype(np.int32)
        X_rows.append(X_g)
        y_rows.append(y_g)
        groups.append(n_docs)

    model = XGBRanker(
        objective="rank:ndcg",
        n_estimators=25,
        max_depth=3,
        learning_rate=0.1,
        tree_method="hist",
        random_state=42,
    )
    model.fit(np.vstack(X_rows), np.concatenate(y_rows), group=groups)
    model.save_model(str(model_path))


def test_feature_extraction_shape_and_values() -> None:
    cand = Candidate(
        id=uuid4(),
        name="Feat Test",
        email="feat@example.com",
        skills=["Python", "PyTorch"],
        education=[],
        experience=[],
        projects=[],
        preferences={
            "preferred_locations": ["Bengaluru"],
            "target_roles": ["ML Engineer"],
            "years_of_experience": 1,
        },
        embedding=[1.0] + [0.0] * 383,
    )
    job = Job(
        id=uuid4(),
        external_id="FEAT-1",
        content_hash="abc",
        title="ML Engineer",
        company="Lab",
        description="Build ML models",
        skills=["Python", "PyTorch", "Docker"],
        location="Bengaluru",
        min_experience=0,
        max_experience=2,
        is_active=True,
        embedding=[1.0] + [0.0] * 383,
    )
    ctx = _InteractionContext(
        job_actions={},
        liked_skill_counts=Counter(),
        rejected_skill_counts=Counter(),
        liked_title_tokens=set(),
        rejected_title_tokens=set(),
    )
    bundle = extract_pair_features(cand, job, ctx)
    assert len(bundle.features) == len(FEATURE_NAMES)
    assert bundle.features[0] == 1.0  # identical unit embeddings -> 1.0
    assert bundle.features[2] == 2.0  # matched_skill_count
    assert bundle.features[3] == 1.0  # missing_skill_count (Docker)
    assert bundle.features[7] == 1.0  # location_match


def test_recommendations_ltr_mode_and_missing_model_503(tmp_path: Path) -> None:
    tag = uuid4().hex[:8]
    loc = f"LtrLab-{tag}"
    email = f"ltr-{tag}@example.com"
    ext_good = f"LTR-{tag}-GOOD"
    ext_bad = f"LTR-{tag}-BAD"
    future = (datetime.now(timezone.utc) + timedelta(days=45)).isoformat()

    csv_body = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext_good},ML Engineer Intern,RankLabs,Build Python and PyTorch ML models with PostgreSQL.,Python; PyTorch; PostgreSQL; Machine Learning,{loc},0,1,{future}\n"
        f"{ext_bad},Senior Frontend Engineer,UiShop,Lead React and Tailwind CSS design systems.,React; TypeScript; Tailwind CSS,Mumbai,5,8,{future}\n"
    )

    candidate_id: str | None = None
    missing_model_path = tmp_path / "does_not_exist.json"
    trained_model_path = tmp_path / "xgb_ltr_test.json"
    _train_dummy_ltr_model(trained_model_path)

    try:
        ingest = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("ltr_jobs.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert ingest.status_code == 200

        cand_resp = client.post(
            "/api/v1/candidates",
            json={
                "name": "LTR Candidate",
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

        # 1. Missing model artifact returns clear 503
        app.dependency_overrides[get_ltr_ranker_dep] = lambda: XGBoostLTRRanker(missing_model_path)
        resp_503 = client.get(
            f"/api/v1/recommendations/{candidate_id}",
            params={"mode": "ltr", "top_k": 5, "location": loc},
        )
        assert resp_503.status_code == 503

        # 2. Trained model ranks relevant ML job #1 with full explanations and disclaimer
        app.dependency_overrides[get_ltr_ranker_dep] = lambda: XGBoostLTRRanker(trained_model_path)
        resp_ok = client.get(
            f"/api/v1/recommendations/{candidate_id}",
            params={"mode": "ltr", "top_k": 5},
        )
        assert resp_ok.status_code == 200
        payload = resp_ok.json()
        assert payload["ranking_mode"] == "xgboost_ltr"
        assert "not a calibrated probability of getting hired" in payload["score_disclaimer"]
        assert payload["total_returned"] >= 1
        assert "xgb_raw_margin" in payload["recommendations"][0]["score_breakdown"]["weights_used"]

        resp_loc = client.get(
            f"/api/v1/recommendations/{candidate_id}",
            params={"mode": "ltr", "top_k": 5, "location": loc},
        )
        assert resp_loc.status_code == 200
        assert resp_loc.json()["recommendations"][0]["external_id"] == ext_good
    finally:
        app.dependency_overrides.pop(get_ltr_ranker_dep, None)
        db = SessionLocal()
        try:
            db.execute(delete(Job).where(Job.external_id.in_([ext_good, ext_bad])))
            if candidate_id is not None:
                cand_obj = db.get(Candidate, UUID(candidate_id))
                if cand_obj is not None:
                    db.delete(cand_obj)
            db.commit()
        finally:
            db.close()

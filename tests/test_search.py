from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.db.models import Job
from app.db.session import SessionLocal
from app.main import app

client = TestClient(app)


def _cleanup_jobs(ext_ids: list[str]) -> None:
    db = SessionLocal()
    try:
        db.execute(delete(Job).where(Job.external_id.in_(ext_ids)))
        db.commit()
    finally:
        db.close()


def test_bm25_semantic_hybrid_and_rerank_search() -> None:
    tag = uuid4().hex[:8]
    loc = f"SearchLab-{tag}"
    future = (datetime.now(timezone.utc) + timedelta(days=60)).isoformat()
    past = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()

    ext_rag = f"SRCH-{tag}-RAG"
    ext_cpp = f"SRCH-{tag}-CPP"
    ext_fe = f"SRCH-{tag}-FE"
    ext_exp = f"SRCH-{tag}-EXP"
    all_ext = [ext_rag, ext_cpp, ext_fe, ext_exp]

    csv_body = (
        "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
        f"{ext_rag},AI Retrieval Engineer,VectorWorks,Build semantic document search and question answering pipelines using embeddings and vector databases.,Python; pgvector; RAG; Sentence Transformers,{loc},0,2,{future}\n"
        f"{ext_cpp},Low Latency Systems Engineer,CoreMetal,Optimize C++ lock-free memory allocators and Linux kernel networking stacks.,C++; C; Linux,{loc},2,5,{future}\n"
        f"{ext_fe},Frontend UI Engineer,PixelCraft,Build accessible React and Tailwind CSS design systems for mobile web apps.,React; TypeScript; Tailwind CSS,{loc},1,3,{future}\n"
        f"{ext_exp},Expired AI Retrieval Engineer,OldWorks,Build semantic document search and question answering pipelines using embeddings.,Python; RAG,{loc},0,1,{past}\n"
    )

    try:
        ingest_resp = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("search_seed.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["inserted"] == 4

        # 1. BM25 exact keyword match (C++ special token + Linux)
        bm25_resp = client.post(
            "/api/v1/search",
            json={"query": "C++ Linux lock-free memory", "mode": "bm25", "top_k": 3, "location": loc},
        )
        assert bm25_resp.status_code == 200
        bm25_data = bm25_resp.json()
        assert bm25_data["total_returned"] >= 1
        assert bm25_data["results"][0]["external_id"] == ext_cpp
        assert bm25_data["results"][0]["score_breakdown"]["bm25_score"] > 0

        # 2. Semantic search conceptual match (no exact overlap with "RAG" or "pgvector")
        sem_resp = client.post(
            "/api/v1/search",
            json={
                "query": "meaning based neural text lookup and knowledge retrieval",
                "mode": "semantic",
                "top_k": 3,
                "location": loc,
            },
        )
        assert sem_resp.status_code == 200
        sem_data = sem_resp.json()
        returned_ids = [item["external_id"] for item in sem_data["results"]]
        assert ext_exp not in returned_ids  # Expired job must be excluded
        assert sem_data["results"][0]["external_id"] == ext_rag
        assert sem_data["results"][0]["score_breakdown"]["semantic_score"] > 0

        # 3. Hybrid (RRF) search combines both lexical and dense signals
        hyb_resp = client.post(
            "/api/v1/search",
            json={
                "query": "Python vector search embeddings",
                "mode": "hybrid",
                "top_k": 3,
                "location": loc,
            },
        )
        assert hyb_resp.status_code == 200
        hyb_data = hyb_resp.json()
        assert hyb_data["results"][0]["external_id"] == ext_rag
        assert hyb_data["results"][0]["score_breakdown"]["rrf_score"] > 0

        # 4. Hybrid + Cross-Encoder reranking
        rerank_resp = client.post(
            "/api/v1/search",
            json={
                "query": "Python semantic document search and vector databases",
                "mode": "hybrid",
                "top_k": 3,
                "rerank": True,
                "rerank_candidates": 5,
                "location": loc,
            },
        )
        assert rerank_resp.status_code == 200
        rerank_data = rerank_resp.json()
        assert rerank_data["reranked"] is True
        assert rerank_data["results"][0]["external_id"] == ext_rag
        assert rerank_data["results"][0]["score_breakdown"]["rerank_score"] is not None
        assert rerank_data["results"][0]["score_breakdown"]["rerank_logit"] is not None

        # 5. Experience filter (max_min_experience=1 excludes ext_cpp with min_experience=2)
        exp_filter_resp = client.post(
            "/api/v1/search",
            json={
                "query": "software engineering",
                "mode": "semantic",
                "top_k": 5,
                "location": loc,
                "max_min_experience": 1,
            },
        )
        assert exp_filter_resp.status_code == 200
        filtered_ids = {item["external_id"] for item in exp_filter_resp.json()["results"]}
        assert ext_cpp not in filtered_ids
        assert ext_rag in filtered_ids

        # 6. Compare endpoint returns all 4 views
        cmp_resp = client.post(
            "/api/v1/search/compare",
            json={"query": "React TypeScript UI components", "top_k": 2, "location": loc},
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["bm25"]["results"][0]["external_id"] == ext_fe
        assert cmp_data["hybrid_reranked"]["reranked"] is True
    finally:
        _cleanup_jobs(all_ext)


def test_bm25_lazy_refresh_picks_up_newly_ingested_job() -> None:
    tag = uuid4().hex[:8]
    loc = f"RefreshLab-{tag}"
    rare_token = f"quantumledger{tag}"
    ext_new = f"SRCH-NEW-{tag}"
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()

    try:
        before = client.post(
            "/api/v1/search",
            json={"query": rare_token, "mode": "bm25", "top_k": 5, "location": loc},
        )
        assert before.status_code == 200
        assert before.json()["total_returned"] == 0

        csv_body = (
            "external_id,title,company,description,skills,location,min_experience,max_experience,expires_at\n"
            f"{ext_new},Distributed Engineer,LedgerCo,Design {rare_token} consensus storage pipelines in Go.,Go; PostgreSQL,{loc},1,3,{future}\n"
        )
        ingest = client.post(
            "/api/v1/jobs/ingest",
            files={"file": ("new_job.csv", csv_body.encode("utf-8"), "text/csv")},
        )
        assert ingest.status_code == 200
        assert ingest.json()["inserted"] == 1

        after = client.post(
            "/api/v1/search",
            json={"query": rare_token, "mode": "bm25", "top_k": 5, "location": loc},
        )
        assert after.status_code == 200
        assert after.json()["total_returned"] == 1
        assert after.json()["results"][0]["external_id"] == ext_new
    finally:
        _cleanup_jobs([ext_new])

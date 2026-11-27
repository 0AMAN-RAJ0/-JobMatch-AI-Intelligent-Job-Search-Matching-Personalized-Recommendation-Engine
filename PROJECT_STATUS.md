# PROJECT_STATUS.md

## Completed Features
- Milestones 1–5 (Verified): FastAPI + `pgvector` schema & migrations, PDF resume parser + `all-MiniLM-L6-v2` embeddings, incremental CSV job ingestion (220 jobs), BM25 + Semantic + Hybrid RRF + Cross-Encoder reranking, interaction logging, and explainable weighted recommendations.
- Milestone 6 (Verified): Offline evaluation metrics (`P@K`, `R@K`, `MRR`, `NDCG@K`), documented 20-case evaluation dataset, and 5-way benchmark (16/16 tests passed; observed `NDCG@10`: BM25 `0.4403`, Semantic `0.4596`, Hybrid `0.4601`, Hybrid+Rerank `0.4841`, Weighted Personalized `0.7783`).
- Milestone 7 (Implemented, awaiting local install/train/test run): 10-feature tabular extractor, `XGBRanker` (`rank:ndcg`) training script with 5-fold GroupKFold CV (`scripts/train_ltr.py`), and optional `?mode=ltr` recommendations endpoint.

## Current Architecture
- Modular monolith: FastAPI -> Services (`resume_parser`, `embeddings`, `job_ingestion`, `retrieval`, `reranker`, `ranker`, `ltr_ranker`) -> SQLAlchemy -> PostgreSQL (`pgvector`), plus `app/evaluation` and `scripts/train_ltr.py`.

## Database Tables
- `candidates`, `jobs` (220 starter jobs ingested), `user_interactions`.

## Implemented APIs
- `GET /health`
- `POST /api/v1/candidates/parse-resume`, `POST/GET /api/v1/candidates`, `GET/PUT /api/v1/candidates/{candidate_id}`
- `POST /api/v1/jobs/ingest`, `GET /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, `POST /api/v1/jobs/expire`
- `POST /api/v1/search`, `POST /api/v1/search/compare`
- `POST /api/v1/interactions`, `GET /api/v1/interactions/{candidate_id}`
- `GET /api/v1/recommendations/{candidate_id}` (supports `mode=weighted` default and `mode=ltr`)

## Dependencies
- Added `xgboost==2.1.3`.

## Tests & Status
- Milestones 1–6 tests: 16 passed (observed).
- `tests/test_ltr.py`: 2 tests written; awaiting local execution.
- `scripts/train_ltr.py` 5-fold GroupKFold CV: awaiting local execution (no metrics fabricated).

## Known Bugs
- None reported yet.

## Remaining Milestones
- Milestone 8: Streamlit UI & Full Dockerization

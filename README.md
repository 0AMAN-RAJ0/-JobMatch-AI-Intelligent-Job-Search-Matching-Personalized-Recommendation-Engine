# JobMatch AI — Intelligent Job Search, Matching & Personalized Recommendation Engine

A 100% open-source, locally executed job search and recommendation platform built with **FastAPI**, **PostgreSQL + `pgvector`**, **Sentence Transformers**, **Cross-Encoder reranking**, **XGBoost Learning-to-Rank**, and **Streamlit** — zero paid APIs or external vector databases.

## Architecture

- **Frontend (`ui/streamlit_app.py` + `ui/api_client.py`):** PDF resume upload + human-in-the-loop JSON editor, multi-strategy job search & comparison, explainable recommendations, saved/feedback history, and CSV ingestion/benchmark viewer.
- **API & Services (`app/`):** Modular monolith exposing validated REST endpoints over SQLAlchemy + Alembic migrations.
- **Retrieval & Ranking Pipeline:**
  1. **Lexical (BM25):** Technical-token-aware `BM25Okapi` lazily synchronized via PostgreSQL `(COUNT(*), MAX(updated_at))` watermark.
  2. **Semantic (`pgvector`):** Local `all-MiniLM-L6-v2` (384-dim, unit-normalized) with HNSW cosine index (`m=16, ef_construction=64`).
  3. **Hybrid (RRF):** Scale-invariant Reciprocal Rank Fusion (`k=60`) merging BM25 and Semantic rankings.
  4. **Neural Reranking:** Local Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) over capped Stage-1 candidate pools.
  5. **Personalized Ranking:** Explainable weighted baseline (default) + optional `XGBRanker` (`rank:ndcg`) trained on 10 structured candidate-job features.

## Quickstart (Local Development)

```bash
cp .env.example .env
python -m venv .venv
source .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt

docker compose up -d db
alembic upgrade head
python scripts/ingest_csv.py data/raw/sample_jobs.csv
python scripts/train_ltr.py

# Terminal 1 (API)
uvicorn app.main:app --reload

# Terminal 2 (UI)
streamlit run ui/streamlit_app.py
# -JobMatch-AI-Intelligent-Job-Search-Matching-Personalized-Recommendation-Engine

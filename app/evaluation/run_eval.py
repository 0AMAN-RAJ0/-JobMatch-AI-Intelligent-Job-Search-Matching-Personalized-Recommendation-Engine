from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.logging import setup_logging
from app.db.models import Candidate, Job
from app.db.session import SessionLocal
from app.evaluation.metrics import evaluate_ranking
from app.schemas.search import SearchMode
from app.services.embeddings import build_candidate_embedding_text, get_embedding_service
from app.services.ranker import ExplainableWeightedRanker
from app.services.reranker import get_reranker_service
from app.services.retrieval import RetrievalService

EVAL_DATASET_PATH = ROOT / "data" / "eval" / "eval_dataset.json"
EVAL_RESULTS_PATH = ROOT / "data" / "eval" / "eval_results.json"

SYSTEM_ORDER = [
    "bm25",
    "semantic",
    "hybrid",
    "hybrid_rerank",
    "personalized_weighted",
]

SYSTEM_LABELS = {
    "bm25": "BM25 Baseline",
    "semantic": "Semantic (pgvector)",
    "hybrid": "Hybrid (BM25 + Semantic RRF)",
    "hybrid_rerank": "Hybrid + Cross-Encoder Rerank",
    "personalized_weighted": "Personalized Weighted Ranker",
}


def _make_ephemeral_candidate(cand_cfg: dict, embedding_service) -> Candidate:
    preferences = {
        "preferred_locations": cand_cfg.get("preferred_locations", []),
        "target_roles": cand_cfg.get("target_roles", []),
        "years_of_experience": cand_cfg.get("years_of_experience"),
    }
    embed_text = build_candidate_embedding_text(
        skills=cand_cfg.get("skills", []),
        experience=cand_cfg.get("experience", []),
        projects=cand_cfg.get("projects", []),
        education=cand_cfg.get("education", []),
        preferences=preferences,
    )
    vector = embedding_service.encode_text(embed_text)
    return Candidate(
        id=uuid4(),
        name=cand_cfg.get("name", "Eval Candidate"),
        email=f"eval-{uuid4().hex[:8]}@example.com",
        skills=cand_cfg.get("skills", []),
        education=cand_cfg.get("education", []),
        experience=cand_cfg.get("experience", []),
        projects=cand_cfg.get("projects", []),
        preferences=preferences,
        embedding=vector,
    )


def run_offline_evaluation(
    dataset_path: Path = EVAL_DATASET_PATH,
    output_path: Path = EVAL_RESULTS_PATH,
    ks: tuple[int, int] = (5, 10),
    rerank_candidates: int = 25,
) -> dict:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found at {dataset_path}. Run scripts/build_eval_dataset.py first."
        )

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    metadata = dataset["metadata"]
    cases = dataset["cases"]
    binary_threshold = int(metadata.get("binary_relevance_threshold", 2))
    max_k = max(ks)

    embedding_service = get_embedding_service()
    reranker_service = get_reranker_service()
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        reranker=reranker_service,
    )
    weighted_ranker = ExplainableWeightedRanker()

    db = SessionLocal()
    try:
        active_ext_ids = set(
            db.execute(
                select(Job.external_id).where(
                    Job.is_active.is_(True), Job.external_id.is_not(None)
                )
            )
            .scalars()
            .all()
        )
        if not active_ext_ids:
            raise RuntimeError(
                "No active jobs found in PostgreSQL. Run: python scripts/ingest_csv.py data/raw/sample_jobs.csv"
            )

        # Warm up models once outside latency measurement so timings reflect steady-state query latency.
        embedding_service.encode_text("warmup query")
        sample_job = db.execute(select(Job).where(Job.is_active.is_(True)).limit(1)).scalar_one()
        reranker_service.score_pairs("warmup query", [sample_job])

        per_system_metrics: dict[str, list[dict[str, float]]] = {s: [] for s in SYSTEM_ORDER}
        per_system_latencies: dict[str, list[float]] = {s: [] for s in SYSTEM_ORDER}
        case_details: list[dict] = []

        for case in cases:
            query = case["query"]
            grades: dict[str, int] = {
                k: int(v) for k, v in case["relevance_grades"].items() if k in active_ext_ids
            }
            if not any(g >= binary_threshold for g in grades.values()):
                raise RuntimeError(
                    f"Eval case {case['case_id']} has no matching relevant jobs in DB. "
                    "Ensure sample_jobs.csv is ingested."
                )

            case_record: dict = {"case_id": case["case_id"], "query": query, "systems": {}}

            # 1. BM25
            res_bm25 = retrieval_service.search(
                db=db, query=query, mode=SearchMode.BM25, top_k=max_k, rerank=False
            )
            ids_bm25 = [item.external_id or str(item.job_id) for item in res_bm25.results]
            m_bm25 = evaluate_ranking(ids_bm25, grades, ks=ks, binary_threshold=binary_threshold)
            per_system_metrics["bm25"].append(m_bm25)
            per_system_latencies["bm25"].append(res_bm25.latency_ms)
            case_record["systems"]["bm25"] = {"metrics": m_bm25, "latency_ms": res_bm25.latency_ms}

            # 2. Semantic
            res_sem = retrieval_service.search(
                db=db, query=query, mode=SearchMode.SEMANTIC, top_k=max_k, rerank=False
            )
            ids_sem = [item.external_id or str(item.job_id) for item in res_sem.results]
            m_sem = evaluate_ranking(ids_sem, grades, ks=ks, binary_threshold=binary_threshold)
            per_system_metrics["semantic"].append(m_sem)
            per_system_latencies["semantic"].append(res_sem.latency_ms)
            case_record["systems"]["semantic"] = {"metrics": m_sem, "latency_ms": res_sem.latency_ms}

            # 3. Hybrid
            res_hyb = retrieval_service.search(
                db=db, query=query, mode=SearchMode.HYBRID, top_k=max_k, rerank=False
            )
            ids_hyb = [item.external_id or str(item.job_id) for item in res_hyb.results]
            m_hyb = evaluate_ranking(ids_hyb, grades, ks=ks, binary_threshold=binary_threshold)
            per_system_metrics["hybrid"].append(m_hyb)
            per_system_latencies["hybrid"].append(res_hyb.latency_ms)
            case_record["systems"]["hybrid"] = {"metrics": m_hyb, "latency_ms": res_hyb.latency_ms}

            # 4. Hybrid + Cross-Encoder Reranking
            res_rerank = retrieval_service.search(
                db=db,
                query=query,
                mode=SearchMode.HYBRID,
                top_k=max_k,
                rerank=True,
                rerank_candidates=rerank_candidates,
            )
            ids_rerank = [item.external_id or str(item.job_id) for item in res_rerank.results]
            m_rerank = evaluate_ranking(ids_rerank, grades, ks=ks, binary_threshold=binary_threshold)
            per_system_metrics["hybrid_rerank"].append(m_rerank)
            per_system_latencies["hybrid_rerank"].append(res_rerank.latency_ms)
            case_record["systems"]["hybrid_rerank"] = {
                "metrics": m_rerank,
                "latency_ms": res_rerank.latency_ms,
            }

            # 5. Personalized Weighted Ranking (uses full structured candidate profile + vector)
            ephemeral_candidate = _make_ephemeral_candidate(case["candidate"], embedding_service)
            t0 = time.perf_counter()
            res_pers = weighted_ranker.recommend(
                db=db, candidate=ephemeral_candidate, top_k=max_k, active_only=True
            )
            pers_latency = round((time.perf_counter() - t0) * 1000.0, 2)
            ids_pers = [item.external_id or str(item.job_id) for item in res_pers.recommendations]
            m_pers = evaluate_ranking(ids_pers, grades, ks=ks, binary_threshold=binary_threshold)
            per_system_metrics["personalized_weighted"].append(m_pers)
            per_system_latencies["personalized_weighted"].append(pers_latency)
            case_record["systems"]["personalized_weighted"] = {
                "metrics": m_pers,
                "latency_ms": pers_latency,
            }

            case_details.append(case_record)
    finally:
        db.close()

    summary: dict[str, dict[str, float]] = {}
    metric_keys = list(per_system_metrics[SYSTEM_ORDER[0]][0].keys())
    for system_name in SYSTEM_ORDER:
        rows = per_system_metrics[system_name]
        lats = per_system_latencies[system_name]
        agg = {
            mk: round(sum(row[mk] for row in rows) / len(rows), 4)
            for mk in metric_keys
        }
        agg["avg_latency_ms"] = round(sum(lats) / len(lats), 2)
        summary[system_name] = agg

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_metadata": metadata,
        "num_cases_evaluated": len(cases),
        "rerank_candidates": rerank_candidates,
        "summary": summary,
        "cases": case_details,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_markdown_table(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "| System | P@5 | R@5 | P@10 | R@10 | MRR | NDCG@5 | NDCG@10 | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sys_key in SYSTEM_ORDER:
        m = summary[sys_key]
        lines.append(
            f"| {SYSTEM_LABELS[sys_key]} | "
            f"{m['precision@5']:.4f} | {m['recall@5']:.4f} | "
            f"{m['precision@10']:.4f} | {m['recall@10']:.4f} | "
            f"{m['mrr']:.4f} | {m['ndcg@5']:.4f} | {m['ndcg@10']:.4f} | "
            f"{m['avg_latency_ms']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    setup_logging("WARNING")
    report = run_offline_evaluation()
    print(f"\nOffline Evaluation Results ({report['num_cases_evaluated']} cases, "
          f"{report['dataset_metadata']['active_jobs_evaluated']} active jobs):\n")
    print(format_markdown_table(report))
    print(f"\nSaved full experimental results to {EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()

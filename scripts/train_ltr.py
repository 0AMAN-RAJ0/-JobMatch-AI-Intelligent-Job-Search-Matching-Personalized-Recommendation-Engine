from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
from sklearn.model_selection import GroupKFold
from sqlalchemy import select
from xgboost import XGBRanker

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.models import Candidate, Job
from app.db.session import SessionLocal
from app.evaluation.metrics import evaluate_ranking
from app.services.embeddings import build_candidate_embedding_text, get_embedding_service
from app.services.ltr_ranker import FEATURE_NAMES, extract_pair_features
from app.services.ranker import ExplainableWeightedRanker, _InteractionContext

EVAL_DATASET_PATH = ROOT / "data" / "eval" / "eval_dataset.json"
LTR_META_PATH = ROOT / "models" / "xgb_ltr_meta.json"


def _empty_interaction_ctx() -> _InteractionContext:
    return _InteractionContext(
        job_actions={},
        liked_skill_counts=Counter(),
        rejected_skill_counts=Counter(),
        liked_title_tokens=set(),
        rejected_title_tokens=set(),
    )


def _make_eval_candidate(cand_cfg: dict, embedding_service) -> Candidate:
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
        email=f"ltr-{uuid4().hex[:8]}@example.com",
        skills=cand_cfg.get("skills", []),
        education=cand_cfg.get("education", []),
        experience=cand_cfg.get("experience", []),
        projects=cand_cfg.get("projects", []),
        preferences=preferences,
        embedding=vector,
    )


def _make_xgb_ranker() -> XGBRanker:
    return XGBRanker(
        objective="rank:ndcg",
        n_estimators=60,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2.0,
        importance_type="gain",
        tree_method="hist",
        random_state=42,
    )


def _aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = list(rows[0].keys())
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}


def train_and_evaluate_ltr(
    dataset_path: Path = EVAL_DATASET_PATH,
    model_output_path: Path | None = None,
    meta_output_path: Path = LTR_META_PATH,
    n_splits: int = 5,
) -> dict:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found at {dataset_path}. Run scripts/build_eval_dataset.py first."
        )

    settings = get_settings()
    model_path = Path(model_output_path or (ROOT / settings.ltr_model_path))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    binary_threshold = int(dataset["metadata"].get("binary_relevance_threshold", 2))

    embedding_service = get_embedding_service()
    weighted_ranker = ExplainableWeightedRanker()
    empty_ctx = _empty_interaction_ctx()

    db = SessionLocal()
    try:
        active_jobs = (
            db.execute(
                select(Job)
                .where(Job.is_active.is_(True), Job.external_id.is_not(None))
                .order_by(Job.external_id.asc())
            )
            .scalars()
            .all()
        )
        if not active_jobs:
            raise RuntimeError(
                "No active jobs found in PostgreSQL. Run scripts/ingest_csv.py first."
            )

        # Build group-structured feature dataset: 1 group per candidate persona.
        case_blocks: list[dict] = []
        weighted_metrics_all: list[dict[str, float]] = []

        for case_idx, case in enumerate(cases):
            cand = _make_eval_candidate(case["candidate"], embedding_service)
            grades_map: dict[str, int] = {k: int(v) for k, v in case["relevance_grades"].items()}

            # Baseline weighted evaluation on the exact same active_jobs set
            res_w = weighted_ranker.recommend(db=db, candidate=cand, top_k=10, active_only=True)
            ids_w = [item.external_id or str(item.job_id) for item in res_w.recommendations]
            weighted_metrics_all.append(
                evaluate_ranking(ids_w, grades_map, ks=(5, 10), binary_threshold=binary_threshold)
            )

            feats: list[list[float]] = []
            labels: list[int] = []
            ext_ids: list[str] = []
            for job in active_jobs:
                bundle = extract_pair_features(cand, job, empty_ctx)
                feats.append(bundle.features)
                ext_id = job.external_id or str(job.id)
                ext_ids.append(ext_id)
                labels.append(grades_map.get(ext_id, 0))

            case_blocks.append(
                {
                    "case_id": case["case_id"],
                    "group_id": case_idx,
                    "X": np.asarray(feats, dtype=np.float32),
                    "y": np.asarray(labels, dtype=np.int32),
                    "ext_ids": ext_ids,
                    "grades_map": grades_map,
                }
            )
    finally:
        db.close()

    # 5-fold GroupKFold CV: candidate groups never leak across train/validation folds.
    num_groups = len(case_blocks)
    effective_splits = min(n_splits, num_groups)
    gkf = GroupKFold(n_splits=effective_splits)
    dummy_x = np.zeros((num_groups, 1))
    group_indices = np.arange(num_groups)

    ltr_oof_metrics: list[dict[str, float]] = []
    ltr_oof_latencies: list[float] = []

    for train_grp_idx, val_grp_idx in gkf.split(dummy_x, groups=group_indices):
        X_train = np.vstack([case_blocks[i]["X"] for i in train_grp_idx])
        y_train = np.concatenate([case_blocks[i]["y"] for i in train_grp_idx])
        train_groups = [len(case_blocks[i]["y"]) for i in train_grp_idx]

        fold_model = _make_xgb_ranker()
        fold_model.fit(X_train, y_train, group=train_groups)

        for val_i in val_grp_idx:
            block = case_blocks[val_i]
            t0 = time.perf_counter()
            preds = fold_model.predict(block["X"])
            ltr_oof_latencies.append((time.perf_counter() - t0) * 1000.0)

            order = np.argsort(-preds)[:10]
            ranked_ext_ids = [block["ext_ids"][j] for j in order]
            ltr_oof_metrics.append(
                evaluate_ranking(
                    ranked_ext_ids,
                    block["grades_map"],
                    ks=(5, 10),
                    binary_threshold=binary_threshold,
                )
            )

    # Train final deployable model on all labeled candidate groups
    X_full = np.vstack([b["X"] for b in case_blocks])
    y_full = np.concatenate([b["y"] for b in case_blocks])
    full_groups = [len(b["y"]) for b in case_blocks]

    final_model = _make_xgb_ranker()
    final_model.fit(X_full, y_full, group=full_groups)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(model_path))

    importances = {
        name: round(float(val), 4)
        for name, val in zip(FEATURE_NAMES, final_model.feature_importances_)
    }
    sorted_importances = dict(
        sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    )

    weighted_summary = _aggregate_metrics(weighted_metrics_all)
    ltr_cv_summary = _aggregate_metrics(ltr_oof_metrics)
    ltr_cv_summary["avg_predict_ms"] = round(
        sum(ltr_oof_latencies) / len(ltr_oof_latencies), 2
    )

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "objective": "rank:ndcg",
        "cv_strategy": f"{effective_splits}-fold GroupKFold (grouped by candidate persona; zero group leakage)",
        "num_candidate_groups": num_groups,
        "num_total_pairs": int(len(y_full)),
        "feature_names": FEATURE_NAMES,
        "feature_importances_gain": sorted_importances,
        "observed_cv_comparison": {
            "personalized_weighted_baseline": weighted_summary,
            "xgboost_ltr_oof": ltr_cv_summary,
        },
        "caveat": (
            "Trained on 20 labeled persona groups over ~210 synthetic active jobs. "
            "Use out-of-fold CV metrics as a relative proof-of-concept; retrain on real user interactions before production rollout."
        ),
    }

    meta_output_path.parent.mkdir(parents=True, exist_ok=True)
    meta_output_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    setup_logging("WARNING")
    meta = train_and_evaluate_ltr()
    comp = meta["observed_cv_comparison"]
    w = comp["personalized_weighted_baseline"]
    x = comp["xgboost_ltr_oof"]

    print(
        f"\nXGBoost LTR 5-Fold GroupKFold CV ({meta['num_candidate_groups']} groups, "
        f"{meta['num_total_pairs']} candidate-job pairs):\n"
    )
    print("| Ranker | P@5 | R@5 | P@10 | R@10 | MRR | NDCG@5 | NDCG@10 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    print(
        f"| Personalized Weighted Baseline | {w['precision@5']:.4f} | {w['recall@5']:.4f} | "
        f"{w['precision@10']:.4f} | {w['recall@10']:.4f} | {w['mrr']:.4f} | "
        f"{w['ndcg@5']:.4f} | {w['ndcg@10']:.4f} |"
    )
    print(
        f"| XGBoost LTR (5-Fold Out-of-Fold) | {x['precision@5']:.4f} | {x['recall@5']:.4f} | "
        f"{x['precision@10']:.4f} | {x['recall@10']:.4f} | {x['mrr']:.4f} | "
        f"{x['ndcg@5']:.4f} | {x['ndcg@10']:.4f} |"
    )
    print(f"\nAvg XGBoost batch predict latency: {x['avg_predict_ms']} ms")
    print("\nFeature Importances (Gain):")
    for feat, imp in meta["feature_importances_gain"].items():
        print(f"  - {feat}: {imp:.4f}")
    print(f"\nSaved model to {meta['model_path']}")
    print(f"Saved metadata to {LTR_META_PATH}")


if __name__ == "__main__":
    main()

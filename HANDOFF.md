# HANDOFF.md

## Current State
- Milestones 1–6 verified locally (16/16 tests passed; real 5-way offline benchmark recorded in `data/eval/eval_results.json`).
- Milestone 7 files written via `apply_m7.py`; awaiting `xgboost` install, `scripts/train_ltr.py` run, and Pytest verification.

## Important File Paths
- LTR Service & Training: `app/services/ltr_ranker.py`, `scripts/train_ltr.py`
- Router & Config: `app/api/v1/recommendations.py`, `app/core/config.py`
- Artifacts (created on train): `models/xgb_ltr.json`, `models/xgb_ltr_meta.json`
- Tests: `tests/test_ltr.py`

## Last Completed Milestone
- Milestone 6 (verified, 16/16 tests + observed 5-way eval table); Milestone 7 (code ready for local run).

## Pending Errors
- None.

## Next Action
- Run `python apply_m7.py`, `pip install -r requirements.txt`, `python scripts/train_ltr.py`, and `python -m pytest -v`, then request Milestone 8 (Streamlit UI & Full Dockerization).

## Key Implementation Decisions
- `XGBRanker` uses `objective="rank:ndcg"` (LambdaMART) with shallow trees (`max_depth=3`, `min_child_weight=5`, `reg_lambda=2.0`) to prevent overfitting on 20 labeled persona groups.
- Evaluation uses 5-fold `GroupKFold` grouped by candidate persona so the same candidate never appears in both train and validation folds.
- `mode=weighted` stays the default production-safe baseline; `mode=ltr` serves the serialized JSON model with full match explanations and an explicit non-probability disclaimer.

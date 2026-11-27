import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from ui.api_client import APIError, JobMatchAPIClient

EVAL_RESULTS_PATH = ROOT / "data" / "eval" / "eval_results.json"
LTR_META_PATH = ROOT / "models" / "xgb_ltr_meta.json"
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="JobMatch AI",
    layout="wide",
)


def _get_client() -> JobMatchAPIClient:
    st.session_state.setdefault("api_url", DEFAULT_API_URL)
    return JobMatchAPIClient(st.session_state["api_url"])


def _split_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_json_list(raw: str, field_name: str) -> list[dict[str, Any]]:
    cleaned = raw.strip()
    if not cleaned:
        return []
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError(f"{field_name} must be a JSON array")
    return parsed


def _init_profile_form_state(data: dict[str, Any]) -> None:
    prefs = data.get("preferences") or {}
    st.session_state["pf_name"] = data.get("name") or ""
    st.session_state["pf_email"] = data.get("email") or ""
    st.session_state["pf_raw_text"] = data.get("raw_resume_text") or ""
    st.session_state["pf_skills"] = ", ".join(data.get("skills") or [])
    st.session_state["pf_locations"] = ", ".join(prefs.get("preferred_locations") or [])
    st.session_state["pf_target_roles"] = ", ".join(prefs.get("target_roles") or [])
    yoe = prefs.get("years_of_experience")
    st.session_state["pf_yoe"] = int(yoe) if yoe is not None else 0
    st.session_state["pf_education"] = json.dumps(data.get("education") or [], indent=2)
    st.session_state["pf_experience"] = json.dumps(data.get("experience") or [], indent=2)
    st.session_state["pf_projects"] = json.dumps(data.get("projects") or [], indent=2)


def _render_sidebar(client: JobMatchAPIClient) -> dict[str, Any] | None:
    st.sidebar.title("JobMatch AI")
    st.sidebar.caption("Semantic Job Search, Reranking & Personalized Recommendations")

    st.session_state.setdefault("api_url", DEFAULT_API_URL)
    api_url = st.sidebar.text_input("Backend API URL", key="api_url")
    client.base_url = api_url.rstrip("/")

    try:
        health = client.health()
        st.sidebar.success(
            f"API Connected | DB: {health.get('database')} | pgvector: {health.get('pgvector')}"
        )
    except APIError as exc:
        st.sidebar.error(str(exc))
        return None

    st.sidebar.divider()
    st.sidebar.subheader("Active Candidate")
    candidates: list[dict[str, Any]] = []
    try:
        candidates = client.list_candidates(limit=50)
    except APIError as exc:
        st.sidebar.warning(f"Could not load candidates: {exc.message}")

    selected_candidate: dict[str, Any] | None = None
    if candidates:
        labels = [f"{c['name']} ({c['email']})" for c in candidates]
        default_idx = 0
        saved_id = st.session_state.get("active_candidate_id")
        if saved_id:
            for i, c in enumerate(candidates):
                if c["id"] == saved_id:
                    default_idx = i
                    break
        choice = st.sidebar.selectbox("Select profile", options=labels, index=default_idx)
        selected_candidate = candidates[labels.index(choice)]
        st.session_state["active_candidate_id"] = selected_candidate["id"]
        st.sidebar.caption(
            f"Skills: {len(selected_candidate.get('skills') or [])} | "
            f"Embedding: {selected_candidate.get('embedding_dim') or 'None'}d"
        )
    else:
        st.sidebar.info("No candidates saved yet. Upload a resume or create a profile.")

    return selected_candidate


def _render_profile_page(
    client: JobMatchAPIClient,
    active_candidate: dict[str, Any] | None,
) -> None:
    st.header("Candidate Profile & Resume Processing")
    st.write(
        "Upload a PDF resume to extract structured fields locally, review or edit every field, "
        "and save your profile to generate a 384-dim semantic embedding."
    )

    col_upload, col_load = st.columns([2, 1])
    with col_upload:
        uploaded_pdf = st.file_uploader("Upload Resume (PDF, max 5 MB)", type=["pdf"])
        if uploaded_pdf is not None and st.button("Extract & Parse Resume", type="primary"):
            try:
                parsed = client.parse_resume(uploaded_pdf.name, uploaded_pdf.getvalue())
                _init_profile_form_state(parsed)
                st.session_state["editing_candidate_id"] = None
                st.success("Resume parsed. Review and edit the fields below before saving.")
            except APIError as exc:
                st.error(exc.message)

    with col_load:
        if active_candidate is not None:
            st.write("Or load the selected sidebar profile to edit:")
            if st.button("Load Selected Profile into Editor"):
                _init_profile_form_state(active_candidate)
                st.session_state["editing_candidate_id"] = active_candidate["id"]
                st.info(f"Loaded {active_candidate['name']} for editing.")

    if "pf_name" not in st.session_state:
        _init_profile_form_state({})

    st.divider()
    with st.form("candidate_profile_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Full Name *", key="pf_name")
        email = c2.text_input("Email *", key="pf_email")

        skills_str = st.text_input(
            "Skills (comma-separated)",
            key="pf_skills",
            placeholder="Python, FastAPI, PostgreSQL, PyTorch, Docker",
        )

        p1, p2, p3 = st.columns([2, 2, 1])
        pref_locs_str = p1.text_input(
            "Preferred Locations (comma-separated)",
            key="pf_locations",
            placeholder="Bengaluru, Hyderabad, Remote",
        )
        target_roles_str = p2.text_input(
            "Target Roles (comma-separated)",
            key="pf_target_roles",
            placeholder="ML Engineer Intern, Backend Engineer Intern",
        )
        yoe = p3.number_input("Years of Experience", min_value=0, max_value=60, key="pf_yoe")

        with st.expander("Structured Education, Experience & Projects (JSON)", expanded=False):
            edu_raw = st.text_area("Education (JSON array)", height=110, key="pf_education")
            exp_raw = st.text_area("Experience (JSON array)", height=130, key="pf_experience")
            proj_raw = st.text_area("Projects (JSON array)", height=130, key="pf_projects")

        btn_create, btn_update = st.columns(2)
        submit_create = btn_create.form_submit_button("Create New Candidate Profile", type="primary")
        submit_update = btn_update.form_submit_button("Update Selected Candidate")

    if submit_create or submit_update:
        try:
            payload = {
                "name": name.strip(),
                "email": email.strip(),
                "raw_resume_text": st.session_state.get("pf_raw_text") or None,
                "skills": _split_csv_list(skills_str),
                "education": _parse_json_list(edu_raw, "Education"),
                "experience": _parse_json_list(exp_raw, "Experience"),
                "projects": _parse_json_list(proj_raw, "Projects"),
                "preferences": {
                    "preferred_locations": _split_csv_list(pref_locs_str),
                    "target_roles": _split_csv_list(target_roles_str),
                    "years_of_experience": int(yoe),
                },
            }
            if submit_create:
                created = client.create_candidate(payload)
                st.session_state["active_candidate_id"] = created["id"]
                st.success(f"Created profile for {created['name']} (ID: {created['id']}).")
                st.rerun()
            else:
                target_id = st.session_state.get("editing_candidate_id") or (
                    active_candidate["id"] if active_candidate else None
                )
                if not target_id:
                    st.warning("Select or load an existing candidate before updating.")
                else:
                    updated = client.update_candidate(target_id, payload)
                    st.success(
                        f"Updated profile for {updated['name']} "
                        f"(embedding dim: {updated.get('embedding_dim')})."
                    )
                    st.rerun()
        except (ValueError, json.JSONDecodeError) as exc:
            st.error(f"Validation error: {exc}")
        except APIError as exc:
            st.error(exc.message)


def _render_search_page(
    client: JobMatchAPIClient,
    active_candidate: dict[str, Any] | None,
) -> None:
    st.header("Multi-Strategy Job Search & Comparison")

    tab_single, tab_compare = st.tabs(["Single Search", "Side-by-Side Comparison"])

    with tab_single:
        q_col, mode_col, k_col = st.columns([3, 1, 1])
        query = q_col.text_input(
            "Search Query",
            value="Python semantic search vector database intern",
            key="search_query_single",
        )
        mode = mode_col.selectbox("Retrieval Mode", ["hybrid", "semantic", "bm25"])
        top_k = k_col.number_input("Top K", min_value=1, max_value=50, value=10)

        f1, f2, f3 = st.columns([2, 1, 1])
        location = f1.text_input("Location Filter (optional)", value="", key="search_loc")
        use_exp_filter = f2.checkbox("Filter Max Min-Exp", value=False)
        max_min_exp = (
            f2.number_input("Max Required Exp (yr)", min_value=0, max_value=20, value=2)
            if use_exp_filter
            else None
        )
        rerank = f3.checkbox("Cross-Encoder Rerank", value=True)

        if st.button("Run Search", type="primary"):
            payload: dict[str, Any] = {
                "query": query,
                "mode": mode,
                "top_k": int(top_k),
                "rerank": rerank,
            }
            if location.strip():
                payload["location"] = location.strip()
            if max_min_exp is not None:
                payload["max_min_experience"] = int(max_min_exp)

            try:
                res = client.search_jobs(payload)
                st.session_state["last_search_res"] = res
            except APIError as exc:
                st.error(exc.message)

        res = st.session_state.get("last_search_res")
        if res:
            st.caption(
                f"Mode: `{res['mode']}` | Reranked: `{res['reranked']}` | "
                f"Returned: `{res['total_returned']}` | Latency: `{res['latency_ms']} ms`"
            )
            for item in res["results"]:
                with st.container(border=True):
                    top_left, top_right = st.columns([4, 1])
                    top_left.markdown(
                        f"**#{item['rank']} {item['title']}** — {item['company']}  \n"
                        f"Location: `{item.get('location') or 'N/A'}` | "
                        f"Exp: `{item.get('min_experience')}-{item.get('max_experience')} yr` | "
                        f"ID: `{item.get('external_id') or item['job_id']}`"
                    )
                    top_right.metric("Score", f"{item['score']:.4f}")
                    st.write(item["description_snippet"])
                    if item.get("skills"):
                        st.caption("Skills: " + ", ".join(item["skills"]))

                    with st.expander("Score Breakdown"):
                        st.json(item["score_breakdown"])

                    if active_candidate is not None:
                        b1, b2, b3, b4 = st.columns(4)
                        for col_btn, action, label in [
                            (b1, "clicked", "Click"),
                            (b2, "saved", "Save"),
                            (b3, "applied", "Apply"),
                            (b4, "rejected", "Reject"),
                        ]:
                            if col_btn.button(
                                label,
                                key=f"srch_{action}_{item['job_id']}",
                                use_container_width=True,
                            ):
                                try:
                                    client.log_interaction(
                                        active_candidate["id"], item["job_id"], action
                                    )
                                    st.toast(f"Logged '{action}' for {item['title']}")
                                except APIError as exc:
                                    st.error(exc.message)

    with tab_compare:
        cmp_q = st.text_input(
            "Comparison Query",
            value="semantic document lookup neural text retrieval and vector indexing",
            key="cmp_query",
        )
        c_k, c_loc, c_rr = st.columns([1, 2, 1])
        cmp_top_k = c_k.number_input("Top K per Strategy", min_value=1, max_value=15, value=5)
        cmp_loc = c_loc.text_input("Location Filter (optional)", value="", key="cmp_loc")
        include_rerank = c_rr.checkbox("Include Cross-Encoder", value=True)

        if st.button("Compare All Strategies", type="primary"):
            req: dict[str, Any] = {
                "query": cmp_q,
                "top_k": int(cmp_top_k),
                "include_rerank": include_rerank,
            }
            if cmp_loc.strip():
                req["location"] = cmp_loc.strip()
            try:
                cmp_res = client.compare_search(req)
                cols = st.columns(4 if include_rerank else 3)
                sections = [
                    ("BM25 Baseline", cmp_res["bm25"]),
                    ("Semantic (pgvector)", cmp_res["semantic"]),
                    ("Hybrid (RRF)", cmp_res["hybrid"]),
                ]
                if include_rerank and cmp_res.get("hybrid_reranked"):
                    sections.append(("Hybrid + Rerank", cmp_res["hybrid_reranked"]))

                for col, (label, data) in zip(cols, sections):
                    with col:
                        st.subheader(label)
                        st.caption(f"Latency: {data['latency_ms']} ms")
                        for r in data["results"]:
                            st.markdown(
                                f"**{r['rank']}. {r['title']}**  \n"
                                f"{r['company']} ({r.get('location')})  \n"
                                f"Score: `{r['score']:.4f}`"
                            )
                            st.divider()
            except APIError as exc:
                st.error(exc.message)


def _render_recommendations_page(
    client: JobMatchAPIClient,
    active_candidate: dict[str, Any] | None,
) -> None:
    st.header("Explainable Personalized Recommendations")
    if active_candidate is None:
        st.info("Create or select a candidate profile in the sidebar first.")
        return

    c1, c2, c3, c4 = st.columns([1.4, 1, 1.4, 1.2])
    mode = c1.selectbox(
        "Ranking Mode",
        options=["weighted", "ltr"],
        format_func=lambda m: (
            "Weighted Explainable (Default)" if m == "weighted" else "XGBoost LTR (LambdaMART)"
        ),
    )
    top_k = c2.number_input("Top K", min_value=1, max_value=50, value=10, key="rec_top_k")
    location = c3.text_input("Filter Location (optional)", value="", key="rec_loc")
    exclude_applied = c4.checkbox("Hide Already Applied", value=False)

    if st.button("Fetch Personalized Recommendations", type="primary"):
        try:
            st.session_state["last_rec_res"] = client.get_recommendations(
                active_candidate["id"],
                mode=mode,
                top_k=int(top_k),
                location=location,
                exclude_applied=exclude_applied,
            )
        except APIError as exc:
            st.error(exc.message)

    rec_res = st.session_state.get("last_rec_res")
    if not rec_res or rec_res.get("candidate_id") != active_candidate["id"]:
        st.caption("Click 'Fetch Personalized Recommendations' to score active jobs for this profile.")
        return

    st.info(rec_res["score_disclaimer"])
    st.caption(
        f"Ranking Mode: `{rec_res['ranking_mode']}` | Returned: `{rec_res['total_returned']}` | "
        f"Latency: `{rec_res['latency_ms']} ms`"
    )

    for item in rec_res["recommendations"]:
        with st.container(border=True):
            h_left, h_right = st.columns([4, 1])
            h_left.markdown(
                f"### #{item['rank']} {item['title']} — {item['company']}  \n"
                f"Location: `{item.get('location') or 'N/A'}` | "
                f"Experience: `{item.get('min_experience')}-{item.get('max_experience')} yr` | "
                f"ID: `{item.get('external_id') or item['job_id']}`"
            )
            h_right.metric("Relevance Score", f"{item['relevance_score']:.4f}")
            st.write(item["description_snippet"])

            exp = item["explanation"]
            col_match, col_miss = st.columns(2)
            with col_match:
                st.markdown("**Why it matches**")
                if exp.get("matched_skills"):
                    st.success("Matched skills: " + ", ".join(exp["matched_skills"]))
                for reason in exp.get("reasons_matching") or []:
                    st.markdown(f"- {reason}")
            with col_miss:
                st.markdown("**Gaps / Mismatches**")
                if exp.get("missing_skills"):
                    st.warning("Missing skills: " + ", ".join(exp["missing_skills"]))
                for reason in exp.get("reasons_mismatch") or []:
                    st.markdown(f"- {reason}")

            if exp.get("interaction_notes"):
                st.caption("Interaction History: " + " | ".join(exp["interaction_notes"]))

            with st.expander("Component Score Breakdown"):
                st.json(item["score_breakdown"])

            b1, b2, b3, b4 = st.columns(4)
            for col_btn, action, label in [
                (b1, "clicked", "Mark Clicked"),
                (b2, "saved", "Save Job"),
                (b3, "applied", "Mark Applied"),
                (b4, "rejected", "Reject Job"),
            ]:
                if col_btn.button(
                    label,
                    key=f"rec_{action}_{item['job_id']}",
                    use_container_width=True,
                ):
                    try:
                        client.log_interaction(active_candidate["id"], item["job_id"], action)
                        st.toast(f"Logged '{action}' - refresh recommendations to see updated ranks.")
                    except APIError as exc:
                        st.error(exc.message)


def _render_interactions_page(
    client: JobMatchAPIClient,
    active_candidate: dict[str, Any] | None,
) -> None:
    st.header("Saved Jobs & Feedback History")
    if active_candidate is None:
        st.info("Select a candidate profile in the sidebar first.")
        return

    action_filter = st.selectbox(
        "Filter by Action",
        options=["all", "saved", "applied", "clicked", "rejected"],
    )
    try:
        summary = client.get_interactions(
            active_candidate["id"],
            action=None if action_filter == "all" else action_filter,
        )
    except APIError as exc:
        st.error(exc.message)
        return

    counts = summary.get("counts_by_action") or {}
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Saved", counts.get("saved", 0))
    m2.metric("Applied", counts.get("applied", 0))
    m3.metric("Clicked", counts.get("clicked", 0))
    m4.metric("Rejected", counts.get("rejected", 0))

    interactions = summary.get("interactions") or []
    if not interactions:
        st.caption("No interactions logged for this filter yet.")
        return

    job_cache: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for ev in interactions:
        jid = ev["job_id"]
        if jid not in job_cache:
            try:
                job_cache[jid] = client.get_job(jid)
            except APIError:
                job_cache[jid] = {"title": "Unknown", "company": "Unknown", "location": ""}
        job = job_cache[jid]
        rows.append(
            {
                "Action": ev["action"],
                "Job Title": job.get("title"),
                "Company": job.get("company"),
                "Location": job.get("location"),
                "External ID": job.get("external_id") or jid,
                "Timestamp": ev["created_at"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_admin_eval_page(client: JobMatchAPIClient) -> None:
    st.header("Job Ingestion & Offline Evaluation Benchmarks")

    col_ing, col_exp = st.columns([2, 1])
    with col_ing:
        st.subheader("Incremental CSV Job Ingestion")
        csv_file = st.file_uploader("Upload Jobs CSV (max 10 MB)", type=["csv"])
        if csv_file is not None and st.button("Ingest CSV Jobs", type="primary"):
            try:
                summary = client.ingest_jobs_csv(csv_file.name, csv_file.getvalue())
                st.success(
                    f"Inserted: {summary['inserted']} | Updated: {summary['updated']} | "
                    f"Re-embedded: {summary['reembedded']} | Skipped Duplicates: {summary['skipped_duplicates']}"
                )
                st.json(summary)
            except APIError as exc:
                st.error(exc.message)

    with col_exp:
        st.subheader("Listing Maintenance")
        if st.button("Mark Expired Listings Inactive"):
            try:
                res = client.expire_jobs()
                st.success(f"Marked {res['expired_count']} expired listings inactive.")
            except APIError as exc:
                st.error(exc.message)

    st.divider()
    st.subheader("Observed Offline Evaluation Results")
    if EVAL_RESULTS_PATH.exists():
        report = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        st.caption(
            f"Evaluated at `{report.get('evaluated_at')}` | "
            f"Cases: `{report.get('num_cases_evaluated')}` | "
            f"Active jobs: `{report.get('dataset_metadata', {}).get('active_jobs_evaluated')}`"
        )
        df = pd.DataFrame.from_dict(report["summary"], orient="index")
        df.index.name = "System"
        st.dataframe(df.reset_index(), use_container_width=True, hide_index=True)
        scope_note = report.get("dataset_metadata", {}).get("scope_note")
        if scope_note:
            st.caption(scope_note)
    else:
        st.info("No offline benchmark output found yet. Run `python -m app.evaluation.run_eval`.")

    st.subheader("XGBoost LTR Cross-Validation Metadata")
    if LTR_META_PATH.exists():
        meta = json.loads(LTR_META_PATH.read_text(encoding="utf-8"))
        st.caption(
            f"CV Strategy: `{meta.get('cv_strategy')}` | "
            f"Groups: `{meta.get('num_candidate_groups')}` | Pairs: `{meta.get('num_total_pairs')}`"
        )
        comp_df = pd.DataFrame.from_dict(meta["observed_cv_comparison"], orient="index")
        comp_df.index.name = "Ranker"
        st.dataframe(comp_df.reset_index(), use_container_width=True, hide_index=True)

        imp_df = pd.DataFrame(
            list(meta["feature_importances_gain"].items()),
            columns=["Feature", "Gain Importance"],
        )
        st.bar_chart(imp_df.set_index("Feature"))
        if meta.get("caveat"):
            st.caption(meta["caveat"])
    else:
        st.info("No LTR metadata found yet. Run `python scripts/train_ltr.py`.")


def main() -> None:
    client = _get_client()
    active_candidate = _render_sidebar(client)

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Profile & Resume",
            "Job Search & Compare",
            "Personalized Recommendations",
            "Saved Jobs & Feedback",
            "Ingestion & Benchmarks",
        ],
    )

    if page == "Profile & Resume":
        _render_profile_page(client, active_candidate)
    elif page == "Job Search & Compare":
        _render_search_page(client, active_candidate)
    elif page == "Personalized Recommendations":
        _render_recommendations_page(client, active_candidate)
    elif page == "Saved Jobs & Feedback":
        _render_interactions_page(client, active_candidate)
    else:
        _render_admin_eval_page(client)


if __name__ == "__main__":
    main()

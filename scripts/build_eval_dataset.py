import csv
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "raw" / "sample_jobs.csv"
EVAL_JSON = ROOT / "data" / "eval" / "eval_dataset.json"

# Deterministic track mapping from scripts/generate_sample_jobs.py: (job_index - 1) % 10
TRACK_BY_MOD: dict[int, str] = {
    0: "ml_engineer",
    1: "ai_rag_nlp",
    2: "backend_python",
    3: "distributed_systems",
    4: "data_scientist",
    5: "fullstack",
    6: "data_engineer",
    7: "mlops_devops",
    8: "systems_cpp",
    9: "computer_vision",
}

RELATED_TRACKS: dict[str, set[str]] = {
    "ml_engineer": {"ai_rag_nlp", "data_scientist", "computer_vision"},
    "ai_rag_nlp": {"ml_engineer", "backend_python"},
    "backend_python": {"distributed_systems", "ai_rag_nlp", "data_engineer"},
    "distributed_systems": {"backend_python", "systems_cpp", "mlops_devops"},
    "data_scientist": {"ml_engineer", "data_engineer"},
    "fullstack": {"backend_python"},
    "data_engineer": {"data_scientist", "backend_python", "distributed_systems"},
    "mlops_devops": {"distributed_systems", "backend_python"},
    "systems_cpp": {"distributed_systems", "computer_vision"},
    "computer_vision": {"ml_engineer", "systems_cpp"},
}

EVAL_PERSONAS: list[dict] = [
    {
        "case_id": "EVAL-01",
        "primary_track": "ml_engineer",
        "query": "machine learning intern recommendation ranking models python pytorch",
        "candidate": {
            "name": "ML Intern Persona",
            "skills": ["Python", "PyTorch", "Scikit-Learn", "SQL", "XGBoost", "Machine Learning"],
            "target_roles": ["Machine Learning Engineer Intern", "Recommendation Systems Engineer Intern"],
            "preferred_locations": ["Bengaluru", "Hyderabad", "Remote"],
            "years_of_experience": 0,
            "experience": [],
            "projects": [
                {
                    "name": "Job Recommender",
                    "description": "Built ranking pipeline with PyTorch and XGBoost",
                    "technologies": ["Python", "PyTorch", "XGBoost"],
                }
            ],
        },
    },
    {
        "case_id": "EVAL-02",
        "primary_track": "ml_engineer",
        "query": "senior applied ML engineer gradient boosted ranking drift monitoring",
        "candidate": {
            "name": "Senior ML Persona",
            "skills": ["Python", "PyTorch", "Scikit-Learn", "SQL", "LightGBM", "XGBoost", "Docker", "AWS"],
            "target_roles": ["Senior Machine Learning Engineer", "Applied ML Engineer"],
            "preferred_locations": ["Bengaluru", "Pune", "Mumbai"],
            "years_of_experience": 6,
            "experience": [{"title": "Machine Learning Engineer", "company": "DataCorp", "highlights": ["Owned ranking models"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-03",
        "primary_track": "ai_rag_nlp",
        "query": "semantic document lookup neural text retrieval and vector indexing intern",
        "candidate": {
            "name": "AI RAG Intern Persona",
            "skills": ["Python", "NLP", "RAG", "Hugging Face", "Sentence Transformers", "pgvector", "FastAPI"],
            "target_roles": ["AI Engineer Intern", "GenAI & RAG Engineer Intern"],
            "preferred_locations": ["Bengaluru", "Remote", "Gurugram"],
            "years_of_experience": 0,
            "experience": [],
            "projects": [
                {
                    "name": "Semantic Search Engine",
                    "description": "Hybrid BM25 and pgvector search with cross-encoder reranking",
                    "technologies": ["Python", "pgvector", "Sentence Transformers"],
                }
            ],
        },
    },
    {
        "case_id": "EVAL-04",
        "primary_track": "ai_rag_nlp",
        "query": "NLP transformer fine-tuning hybrid retrieval NDCG reranker engineer",
        "candidate": {
            "name": "Mid NLP Persona",
            "skills": ["Python", "NLP", "RAG", "Hugging Face", "Sentence Transformers", "PyTorch", "PostgreSQL"],
            "target_roles": ["NLP Engineer", "AI Engineer"],
            "preferred_locations": ["Hyderabad", "Bengaluru", "Chennai"],
            "years_of_experience": 3,
            "experience": [{"title": "NLP Engineer", "company": "SearchLab", "highlights": ["Fine-tuned bi-encoders"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-05",
        "primary_track": "backend_python",
        "query": "python fastapi backend intern postgres rest api sqlalchemy",
        "candidate": {
            "name": "Python Backend Intern Persona",
            "skills": ["Python", "FastAPI", "PostgreSQL", "REST API", "SQLAlchemy", "Pydantic", "Docker", "Pytest"],
            "target_roles": ["Backend Engineer (Python) Intern", "FastAPI Backend Engineer Intern"],
            "preferred_locations": ["Bengaluru", "Noida", "Remote"],
            "years_of_experience": 0,
            "experience": [],
            "projects": [
                {
                    "name": "REST API Service",
                    "description": "Built FastAPI service with SQLAlchemy migrations and pytest suite",
                    "technologies": ["Python", "FastAPI", "PostgreSQL"],
                }
            ],
        },
    },
    {
        "case_id": "EVAL-06",
        "primary_track": "backend_python",
        "query": "api platform service relational database schema migrations query optimization",
        "candidate": {
            "name": "Mid Python Backend Persona",
            "skills": ["Python", "FastAPI", "Django", "PostgreSQL", "Redis", "REST API", "SQLAlchemy", "Docker"],
            "target_roles": ["API Platform Engineer", "Backend Engineer (Python)"],
            "preferred_locations": ["Pune", "Mumbai", "Bengaluru"],
            "years_of_experience": 3,
            "experience": [{"title": "Backend Engineer", "company": "ApiWorks", "highlights": ["Scaled PostgreSQL APIs"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-07",
        "primary_track": "distributed_systems",
        "query": "golang fault tolerant event driven backend kafka distributed caching",
        "candidate": {
            "name": "Distributed Systems Persona",
            "skills": ["Go", "SQL", "PostgreSQL", "Docker", "System Design", "Kafka", "Redis", "Kubernetes"],
            "target_roles": ["Distributed Systems Engineer", "Platform Backend Engineer"],
            "preferred_locations": ["Bengaluru", "Hyderabad", "Mumbai"],
            "years_of_experience": 3,
            "experience": [{"title": "Backend Software Engineer", "company": "ScaleNet", "highlights": ["Built Kafka consumers in Go"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-08",
        "primary_track": "distributed_systems",
        "query": "senior high throughput message queue storage consistency architecture",
        "candidate": {
            "name": "Senior Platform Persona",
            "skills": ["Go", "Java", "SQL", "PostgreSQL", "Docker", "Kubernetes", "AWS", "System Design"],
            "target_roles": ["Senior Distributed Systems Engineer", "Senior Platform Backend Engineer"],
            "preferred_locations": ["Bengaluru", "Gurugram", "Remote"],
            "years_of_experience": 6,
            "experience": [{"title": "Senior Backend Engineer", "company": "LedgerSys", "highlights": ["Led storage failover design"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-09",
        "primary_track": "data_scientist",
        "query": "junior data scientist A/B experiments churn prediction pandas sql",
        "candidate": {
            "name": "Junior DS Persona",
            "skills": ["Python", "SQL", "Pandas", "NumPy", "Scikit-Learn", "PostgreSQL", "Streamlit"],
            "target_roles": ["Junior Data Scientist", "Applied Data Scientist"],
            "preferred_locations": ["Bengaluru", "Mumbai", "Pune"],
            "years_of_experience": 1,
            "experience": [{"title": "Data Science Intern", "company": "RetailIQ", "highlights": ["Built churn models"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-10",
        "primary_track": "data_scientist",
        "query": "statistical forecasting funnel diagnostics causal inference dashboards",
        "candidate": {
            "name": "Mid Decision Scientist Persona",
            "skills": ["Python", "SQL", "Pandas", "NumPy", "Scikit-Learn", "XGBoost", "Machine Learning"],
            "target_roles": ["Decision Scientist", "Data Scientist"],
            "preferred_locations": ["Hyderabad", "Chennai", "Remote"],
            "years_of_experience": 3,
            "experience": [{"title": "Data Scientist", "company": "FinMetrics", "highlights": ["Designed A/B tests"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-11",
        "primary_track": "fullstack",
        "query": "full stack web intern typescript react nextjs nodejs postgres",
        "candidate": {
            "name": "Fullstack Intern Persona",
            "skills": ["TypeScript", "React", "Next.js", "Node.js", "Express.js", "PostgreSQL", "Tailwind CSS", "REST API"],
            "target_roles": ["Full-Stack Software Engineer Intern", "Web Application Engineer Intern"],
            "preferred_locations": ["Bengaluru", "Noida", "Remote"],
            "years_of_experience": 0,
            "experience": [],
            "projects": [
                {
                    "name": "Real-Time Chat Platform",
                    "description": "Full-stack React and Node.js app with REST APIs",
                    "technologies": ["React", "Node.js", "TypeScript"],
                }
            ],
        },
    },
    {
        "case_id": "EVAL-12",
        "primary_track": "fullstack",
        "query": "product engineer responsive web dashboard frontend bundle performance",
        "candidate": {
            "name": "Mid Fullstack Persona",
            "skills": ["TypeScript", "React", "Node.js", "PostgreSQL", "REST API", "GraphQL", "Docker", "HTML", "CSS"],
            "target_roles": ["Product Engineer", "Full-Stack Software Engineer"],
            "preferred_locations": ["Mumbai", "Pune", "Gurugram"],
            "years_of_experience": 3,
            "experience": [{"title": "Full-Stack Engineer", "company": "AppCraft", "highlights": ["Shipped React dashboards"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-13",
        "primary_track": "data_engineer",
        "query": "etl batch streaming pipeline engineer apache spark airflow sql",
        "candidate": {
            "name": "Mid Data Engineer Persona",
            "skills": ["Python", "SQL", "Spark", "Airflow", "PostgreSQL", "Kafka", "AWS", "Docker"],
            "target_roles": ["Data Engineer", "ETL Pipeline Engineer"],
            "preferred_locations": ["Bengaluru", "Hyderabad", "Pune"],
            "years_of_experience": 3,
            "experience": [{"title": "Data Engineer", "company": "StreamFlow", "highlights": ["Managed Airflow DAGs"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-14",
        "primary_track": "data_engineer",
        "query": "junior analytics data warehouse partitioned tables ingestion quality checks",
        "candidate": {
            "name": "Junior Data Engineer Persona",
            "skills": ["Python", "SQL", "Spark", "Airflow", "PostgreSQL", "Pandas", "Linux"],
            "target_roles": ["Junior Data Engineer", "Analytics Data Engineer"],
            "preferred_locations": ["Chennai", "Noida", "Remote"],
            "years_of_experience": 1,
            "experience": [{"title": "Data Engineering Intern", "company": "MetricHub", "highlights": ["Built Spark jobs"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-15",
        "primary_track": "mlops_devops",
        "query": "containerization kubernetes autoscaling CI/CD model deployment infrastructure",
        "candidate": {
            "name": "MLOps Persona",
            "skills": ["Docker", "Kubernetes", "Linux", "CI/CD", "Python", "AWS", "FastAPI", "Git"],
            "target_roles": ["MLOps Engineer", "DevOps Engineer"],
            "preferred_locations": ["Bengaluru", "Pune", "Remote"],
            "years_of_experience": 3,
            "experience": [{"title": "DevOps Engineer", "company": "InfraPeak", "highlights": ["Automated K8s rollouts"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-16",
        "primary_track": "mlops_devops",
        "query": "senior cloud platform observability canary rollout cost profiling",
        "candidate": {
            "name": "Senior Cloud Infra Persona",
            "skills": ["Docker", "Kubernetes", "Linux", "CI/CD", "Python", "GCP", "AWS", "Azure"],
            "target_roles": ["Senior Cloud Infrastructure Engineer", "Senior MLOps Engineer"],
            "preferred_locations": ["Hyderabad", "Mumbai", "Gurugram"],
            "years_of_experience": 6,
            "experience": [{"title": "Senior DevOps Engineer", "company": "CloudNine", "highlights": ["Managed multi-region clusters"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-17",
        "primary_track": "systems_cpp",
        "query": "C++ linux low level memory profiling multithreaded storage engine",
        "candidate": {
            "name": "C++ Systems Intern Persona",
            "skills": ["C++", "C", "Linux", "Git", "System Design", "Python", "SQL"],
            "target_roles": ["Systems Engineer (C++) Intern", "Performance & Compiler Engineer Intern"],
            "preferred_locations": ["Bengaluru", "Hyderabad", "Noida"],
            "years_of_experience": 0,
            "experience": [],
            "projects": [
                {
                    "name": "B+ Tree & Memory Analyzer",
                    "description": "Implemented C++ B+ tree indexing and dynamic heap profiler on Linux",
                    "technologies": ["C++", "C", "Linux"],
                }
            ],
        },
    },
    {
        "case_id": "EVAL-18",
        "primary_track": "systems_cpp",
        "query": "compiler optimization CPU cache lock contention binary instrumentation",
        "candidate": {
            "name": "Mid Systems Persona",
            "skills": ["C++", "C", "Rust", "Linux", "Git", "System Design", "Docker"],
            "target_roles": ["Performance & Compiler Engineer", "Core Infrastructure Engineer"],
            "preferred_locations": ["Bengaluru", "Chennai", "Remote"],
            "years_of_experience": 3,
            "experience": [{"title": "Systems Engineer", "company": "KernelTech", "highlights": ["Optimized lock contention"]}],
            "projects": [],
        },
    },
    {
        "case_id": "EVAL-19",
        "primary_track": "computer_vision",
        "query": "object detection edge AI model quantization pytorch opencv camera",
        "candidate": {
            "name": "Edge CV Intern Persona",
            "skills": ["Python", "PyTorch", "Computer Vision", "Deep Learning", "NumPy", "C++", "Linux"],
            "target_roles": ["Computer Vision Engineer Intern", "Edge AI Engineer Intern"],
            "preferred_locations": ["Bengaluru", "Pune", "Remote"],
            "years_of_experience": 0,
            "experience": [],
            "projects": [
                {
                    "name": "Wearable Object Detection",
                    "description": "Deployed compressed object detection model on edge hardware",
                    "technologies": ["Python", "PyTorch", "Computer Vision"],
                }
            ],
        },
    },
    {
        "case_id": "EVAL-20",
        "primary_track": "computer_vision",
        "query": "deep learning image segmentation OCR perception dataset evaluation",
        "candidate": {
            "name": "Mid Deep Learning CV Persona",
            "skills": ["Python", "PyTorch", "TensorFlow", "Computer Vision", "Deep Learning", "NumPy", "Docker"],
            "target_roles": ["Deep Learning Engineer", "Computer Vision Engineer"],
            "preferred_locations": ["Hyderabad", "Mumbai", "Chennai"],
            "years_of_experience": 3,
            "experience": [{"title": "Computer Vision Engineer", "company": "VisionGrid", "highlights": ["Trained OCR models"]}],
            "projects": [],
        },
    },
]


def _parse_iso(dt_str: str) -> datetime:
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _experience_fit(cand_years: int, min_exp: int, max_exp: int) -> str:
    if min_exp <= cand_years <= max_exp:
        return "exact"
    if (min_exp - 1) <= cand_years <= (max_exp + 2):
        return "close"
    return "mismatch"


def _assign_grade(
    job_track: str,
    job_location: str,
    min_exp: int,
    max_exp: int,
    primary_track: str,
    cand_years: int,
    preferred_locations: list[str],
) -> int:
    exp_fit = _experience_fit(cand_years, min_exp, max_exp)
    pref_set = {loc.strip().lower() for loc in preferred_locations}
    loc_match = job_location.strip().lower() in pref_set

    if job_track == primary_track:
        if exp_fit == "exact" and loc_match:
            return 3
        if exp_fit == "exact":
            return 2
        if exp_fit == "close" and loc_match:
            return 2
        if exp_fit == "close":
            return 1
        return 0

    if job_track in RELATED_TRACKS.get(primary_track, set()):
        if exp_fit == "exact":
            return 1
        return 0

    return 0


def build_eval_dataset() -> Path:
    if not SAMPLE_CSV.exists():
        raise FileNotFoundError(
            f"Missing {SAMPLE_CSV}. Run scripts/generate_sample_jobs.py first."
        )

    now = datetime.now(timezone.utc)
    active_jobs: list[dict] = []

    with SAMPLE_CSV.open("r", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            ext_id = row["external_id"].strip()
            expires_at = _parse_iso(row["expires_at"].strip())
            if expires_at <= now:
                continue
            job_num = int(ext_id.split("-")[-1])
            track = TRACK_BY_MOD[(job_num - 1) % len(TRACK_BY_MOD)]
            active_jobs.append(
                {
                    "external_id": ext_id,
                    "track": track,
                    "location": row["location"].strip(),
                    "min_experience": int(row["min_experience"]),
                    "max_experience": int(row["max_experience"]),
                }
            )

    cases: list[dict] = []
    for persona in EVAL_PERSONAS:
        cand = persona["candidate"]
        grades: dict[str, int] = {}
        for job in active_jobs:
            grade = _assign_grade(
                job_track=job["track"],
                job_location=job["location"],
                min_exp=job["min_experience"],
                max_exp=job["max_experience"],
                primary_track=persona["primary_track"],
                cand_years=cand["years_of_experience"],
                preferred_locations=cand["preferred_locations"],
            )
            if grade > 0:
                grades[job["external_id"]] = grade

        cases.append(
            {
                "case_id": persona["case_id"],
                "primary_track": persona["primary_track"],
                "query": persona["query"],
                "candidate": cand,
                "relevance_grades": grades,
            }
        )

    payload = {
        "metadata": {
            "dataset_name": "JobMatch AI Controlled Offline Benchmark v1",
            "corpus_source": "data/raw/sample_jobs.csv (active listings only)",
            "active_jobs_evaluated": len(active_jobs),
            "num_cases": len(cases),
            "binary_relevance_threshold": 2,
            "grading_rubric": {
                "3": "Primary domain track + exact seniority fit + preferred location match",
                "2": "Primary domain track + exact seniority fit (any location) OR close seniority fit + preferred location",
                "1": "Primary track with close seniority (non-preferred location) OR adjacent domain track with exact seniority fit",
                "0": "Unrelated track or large seniority mismatch (omitted from sparse relevance_grades map)",
            },
            "scope_note": (
                "Small controlled offline benchmark over ~210 active synthetic listings. "
                "Measures relative retrieval/ranking behavior across approaches; does not claim web-scale production generalization."
            ),
        },
        "cases": cases,
    }

    EVAL_JSON.parent.mkdir(parents=True, exist_ok=True)
    EVAL_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    g3_counts = [sum(1 for g in c["relevance_grades"].values() if g == 3) for c in cases]
    rel_counts = [sum(1 for g in c["relevance_grades"].values() if g >= 2) for c in cases]
    print(
        f"Built {EVAL_JSON} with {len(cases)} cases over {len(active_jobs)} active jobs "
        f"(avg grade>=2: {sum(rel_counts)/len(cases):.1f}, min grade>=2: {min(rel_counts)}, "
        f"avg grade=3: {sum(g3_counts)/len(cases):.1f})"
    )
    return EVAL_JSON


if __name__ == "__main__":
    build_eval_dataset()

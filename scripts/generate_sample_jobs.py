import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "sample_jobs.csv"

COMPANIES = [
    ("FinPulse Labs", "fintech payments and fraud analytics"),
    ("KisanGrid AI", "agricultural advisory and rural supply chains"),
    ("CloudScale Systems", "developer infrastructure and observability"),
    ("MediSense Health", "clinical diagnostics and patient triage"),
    ("ShopVerve Commerce", "high-throughput e-commerce personalization"),
    ("Veloce Mobility", "autonomous fleet routing and telemetry"),
    ("EduSpark Learning", "adaptive assessment and tutoring platforms"),
    ("ShieldNet Security", "threat detection and anomaly monitoring"),
    ("DataWeave Analytics", "enterprise warehousing and BI automation"),
    ("Nimbus Pay", "real-time banking APIs and ledger engines"),
    ("Stratos Logistics", "warehouse optimization and demand forecasting"),
    ("Quanta Search", "enterprise semantic discovery and indexing"),
]

LOCATIONS = [
    "Bengaluru",
    "Hyderabad",
    "Pune",
    "Mumbai",
    "Gurugram",
    "Noida",
    "Chennai",
    "Remote",
]

SENIORITY_LEVELS = [
    ("Intern", 0, 0, "Work closely with senior engineers on scoped production modules and benchmarks."),
    ("Junior", 0, 2, "Own well-defined components, write thorough unit tests, and ship features iteratively."),
    ("", 2, 5, "Design end-to-end services, mentor junior peers, and drive reliability improvements."),
    ("Senior", 5, 8, "Lead architecture reviews, optimize latency at scale, and shape technical roadmaps."),
]

TRACKS = [
    {
        "titles": [
            "Machine Learning Engineer",
            "Applied ML Engineer",
            "Recommendation Systems Engineer",
        ],
        "core_skills": ["Python", "PyTorch", "Scikit-Learn", "SQL", "Machine Learning"],
        "optional_skills": ["XGBoost", "LightGBM", "Docker", "PostgreSQL", "NumPy", "Pandas", "AWS"],
        "focus_areas": [
            "Build ranking and personalization models combining tabular signals with dense representations.",
            "Train supervised classification and gradient-boosted models, run offline cross-validation, and monitor drift.",
            "Develop multi-stage retrieval and scoring pipelines that balance recall, precision, and inference latency.",
            "Design feature engineering workflows and reproducible evaluation harnesses for production ML models.",
        ],
    },
    {
        "titles": [
            "AI Engineer",
            "GenAI & RAG Engineer",
            "NLP Engineer",
        ],
        "core_skills": ["Python", "NLP", "RAG", "Hugging Face", "Sentence Transformers"],
        "optional_skills": ["PyTorch", "pgvector", "FastAPI", "PostgreSQL", "LangChain", "Docker"],
        "focus_areas": [
            "Build semantic search and retrieval-augmented generation pipelines with vector indexing and rerankers.",
            "Fine-tune open-source transformer encoders for document understanding, entity extraction, and text matching.",
            "Architect hybrid lexical-and-dense retrieval engines evaluated with NDCG, MRR, and recall benchmarks.",
            "Optimize local transformer inference latency on CPU and GPU clusters while preventing hallucinated outputs.",
        ],
    },
    {
        "titles": [
            "Backend Engineer (Python)",
            "FastAPI Backend Engineer",
            "API Platform Engineer",
        ],
        "core_skills": ["Python", "FastAPI", "PostgreSQL", "REST API", "SQLAlchemy"],
        "optional_skills": ["Django", "Flask", "Redis", "Docker", "Pytest", "Pydantic", "Linux", "Git"],
        "focus_areas": [
            "Design modular REST APIs with strict schema validation, clean relational modeling, and automated migrations.",
            "Build resilient ingestion pipelines with idempotent upserts, deduplication, and low-latency query indexing.",
            "Improve PostgreSQL query plans, connection pooling, and caching layers for high-concurrency traffic.",
            "Maintain clean backend services with structured logging, integration testing, and predictable SLAs.",
        ],
    },
    {
        "titles": [
            "Distributed Systems Engineer",
            "Backend Software Engineer",
            "Platform Backend Engineer",
        ],
        "core_skills": ["Go", "SQL", "PostgreSQL", "Docker", "System Design"],
        "optional_skills": ["Java", "Kafka", "Redis", "Kubernetes", "Linux", "AWS", "REST API"],
        "focus_areas": [
            "Build fault-tolerant event-driven services handling millions of daily transactions with low tail latency.",
            "Design high-throughput message ingestion queues, partitioning strategies, and distributed caching.",
            "Scale relational and key-value storage layers with automated failover and strict consistency guarantees.",
            "Collaborate on service architecture, observability instrumentation, and capacity planning.",
        ],
    },
    {
        "titles": [
            "Data Scientist",
            "Applied Data Scientist",
            "Decision Scientist",
        ],
        "core_skills": ["Python", "SQL", "Pandas", "NumPy", "Scikit-Learn"],
        "optional_skills": ["XGBoost", "PostgreSQL", "Machine Learning", "Streamlit", "Spark"],
        "focus_areas": [
            "Run A/B experiments, causal analyses, and funnel diagnostics to guide product and pricing strategy.",
            "Develop forecasting, churn prediction, and propensity models communicated through interactive dashboards.",
            "Translate messy transactional datasets into clean analytical features and statistically sound metrics.",
            "Partner with engineering teams to turn exploratory prototypes into monitored batch scoring jobs.",
        ],
    },
    {
        "titles": [
            "Full-Stack Software Engineer",
            "Product Engineer",
            "Web Application Engineer",
        ],
        "core_skills": ["TypeScript", "React", "Node.js", "PostgreSQL", "REST API"],
        "optional_skills": ["Next.js", "Express.js", "Tailwind CSS", "MongoDB", "Docker", "GraphQL", "HTML", "CSS"],
        "focus_areas": [
            "Deliver responsive web interfaces paired with strongly typed backend APIs and clean state management.",
            "Build customer-facing dashboards, search experiences, and real-time collaborative workflows.",
            "Optimize frontend bundle performance, API pagination, and database access patterns end-to-end.",
            "Work closely with designers and product leads to iterate quickly from prototype to production.",
        ],
    },
    {
        "titles": [
            "Data Engineer",
            "Analytics Data Engineer",
            "ETL Pipeline Engineer",
        ],
        "core_skills": ["Python", "SQL", "Spark", "Airflow", "PostgreSQL"],
        "optional_skills": ["Kafka", "AWS", "GCP", "Docker", "Pandas", "Linux"],
        "focus_areas": [
            "Build incremental batch and streaming ETL pipelines with automated data quality checks and lineage.",
            "Optimize analytical schemas, partitioned tables, and distributed transformations over multi-terabyte logs.",
            "Orchestrate scheduled ingestion DAGs that power downstream machine learning feature stores and BI reports.",
            "Design schema evolution strategies that prevent breaking downstream analytical consumers.",
        ],
    },
    {
        "titles": [
            "MLOps Engineer",
            "Cloud Infrastructure Engineer",
            "DevOps Engineer",
        ],
        "core_skills": ["Docker", "Kubernetes", "Linux", "CI/CD", "Python"],
        "optional_skills": ["AWS", "GCP", "Azure", "Git", "PostgreSQL", "FastAPI"],
        "focus_areas": [
            "Containerize backend and ML services, automate CI/CD pipelines, and enforce reproducible deployments.",
            "Manage Kubernetes clusters, autoscaling policies, secret rotation, and centralized log aggregation.",
            "Build model registry, automated regression testing, and canary rollout workflows for ML inference APIs.",
            "Reduce cloud compute costs through profiling, right-sizing, and automated infrastructure provisioning.",
        ],
    },
    {
        "titles": [
            "Systems Engineer (C++)",
            "Performance & Compiler Engineer",
            "Core Infrastructure Engineer",
        ],
        "core_skills": ["C++", "C", "Linux", "Git", "System Design"],
        "optional_skills": ["Rust", "Python", "Docker", "SQL", "PostgreSQL"],
        "focus_areas": [
            "Optimize memory-intensive algorithms, custom indexing structures, and multithreaded execution paths.",
            "Profile CPU caches, lock contention, and heap allocations to eliminate tail-latency bottlenecks.",
            "Develop low-level storage engines, query execution kernels, and binary instrumentation tools.",
            "Maintain deterministic test suites and cross-platform native build pipelines.",
        ],
    },
    {
        "titles": [
            "Computer Vision Engineer",
            "Edge AI Engineer",
            "Deep Learning Engineer",
        ],
        "core_skills": ["Python", "PyTorch", "Computer Vision", "Deep Learning", "NumPy"],
        "optional_skills": ["C++", "Docker", "Linux", "TensorFlow", "Machine Learning"],
        "focus_areas": [
            "Train and quantize object detection, segmentation, and OCR models for real-time edge inference.",
            "Build visual dataset curation, augmentation, and precision-recall evaluation pipelines.",
            "Optimize neural network throughput using model compression and hardware-aware runtime acceleration.",
            "Deploy end-to-end perception services from camera ingestion to actionable alerting APIs.",
        ],
    },
]


def generate_dataset(total_jobs: int = 220, expired_count: int = 10) -> Path:
    rng = random.Random(42)
    now = datetime.now(timezone.utc).replace(microsecond=0)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "external_id",
        "title",
        "company",
        "description",
        "skills",
        "location",
        "min_experience",
        "max_experience",
        "posted_at",
        "expires_at",
        "is_active",
    ]

    rows: list[dict[str, str | int]] = []
    for idx in range(1, total_jobs + 1):
        track = TRACKS[(idx - 1) % len(TRACKS)]
        base_title = rng.choice(track["titles"])
        prefix, min_exp, max_exp, level_blurb = rng.choice(SENIORITY_LEVELS)

        if prefix == "Intern":
            title = f"{base_title} Intern"
        elif prefix:
            title = f"{prefix} {base_title}"
        else:
            title = base_title

        company, domain = rng.choice(COMPANIES)
        location = rng.choice(LOCATIONS)
        chosen_optional = rng.sample(track["optional_skills"], k=rng.randint(2, 4))
        skills = sorted(set(track["core_skills"] + chosen_optional))

        focus_sentences = rng.sample(track["focus_areas"], k=2)
        description = (
            f"{company} is building next-generation platforms for {domain}. "
            f"As a {title}, you will: {focus_sentences[0]} {focus_sentences[1]} "
            f"{level_blurb} Key technologies include {', '.join(skills[:5])}."
        )

        is_expired_sample = idx > (total_jobs - expired_count)
        if is_expired_sample:
            posted_at = now - timedelta(days=rng.randint(45, 90))
            expires_at = now - timedelta(days=rng.randint(3, 25))
        else:
            posted_at = now - timedelta(days=rng.randint(1, 30))
            expires_at = now + timedelta(days=rng.randint(45, 180))

        rows.append(
            {
                "external_id": f"JOB-{idx:04d}",
                "title": title,
                "company": company,
                "description": description,
                "skills": "; ".join(skills),
                "location": location,
                "min_experience": min_exp,
                "max_experience": max_exp,
                "posted_at": posted_at.isoformat().replace("+00:00", "Z"),
                "expires_at": expires_at.isoformat().replace("+00:00", "Z"),
                "is_active": "true",
            }
        )

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} jobs ({expired_count} expired) at {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    generate_dataset()

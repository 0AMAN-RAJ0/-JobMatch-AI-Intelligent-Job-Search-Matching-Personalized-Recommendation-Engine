from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.logging import setup_logging
from app.db.session import SessionLocal
from app.services.embeddings import get_embedding_service
from app.services.job_ingestion import ingest_job_records, parse_jobs_csv


def main() -> None:
    setup_logging("INFO")
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "sample_jobs.csv"
    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        sys.exit(1)

    csv_text = csv_path.read_text(encoding="utf-8-sig")
    records, parse_errors = parse_jobs_csv(csv_text)

    db = SessionLocal()
    try:
        summary = ingest_job_records(
            db=db,
            records=records,
            embedding_service=get_embedding_service(),
            parse_errors=parse_errors,
        )
    finally:
        db.close()

    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

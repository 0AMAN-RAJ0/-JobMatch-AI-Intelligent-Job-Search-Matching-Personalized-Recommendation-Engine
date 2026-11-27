from fastapi.testclient import TestClient
from sqlalchemy import inspect

from app.db.session import engine
from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "connected",
        "pgvector": "enabled",
    }


def test_core_tables_exist() -> None:
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"candidates", "jobs", "user_interactions"}.issubset(tables)
from contextlib import asynccontextmanager
import logging

from fastapi import Depends, FastAPI, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.v1.candidates import router as candidates_router
from app.api.v1.interactions import router as interactions_router
from app.api.v1.jobs import router as jobs_router
from app.api.v1.recommendations import router as recommendations_router
from app.api.v1.search import router as search_router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.session import get_db

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Starting %s in %s mode", settings.app_name, settings.app_env)
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version="0.5.0",
    lifespan=lifespan,
)

app.include_router(candidates_router)
app.include_router(jobs_router)
app.include_router(search_router)
app.include_router(interactions_router)
app.include_router(recommendations_router)


@app.get("/health", tags=["system"])
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
        ext = db.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        logger.exception("Database health check failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        ) from exc

    if ext != "vector":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="pgvector extension is not enabled",
        )

    return {
        "status": "ok",
        "database": "connected",
        "pgvector": "enabled",
    }

"""Private AI Server — FastAPI entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from app.api.routes import ask, chat, health
from app.core.auth import hash_api_key, verify_api_key
from app.core.config import (
    API_KEY,
    DEFAULT_MODEL,
    HOST,
    MAX_CONCURRENT,
    OLLAMA_BASE_URL,
    RAG_DB_PATH,
    validate_api_key,
    validate_local_host,
    validate_local_url,
)
from app.core.ollama import create_ollama_client
from app.services.vector_store import SQLiteHybridStore

logger = logging.getLogger("private-ai-server")


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    validate_local_host(HOST)
    validate_local_url(OLLAMA_BASE_URL)
    validate_api_key(API_KEY)

    client = create_ollama_client()
    app.state.ollama_client = client
    app.state.api_key_hash = hash_api_key(API_KEY)
    app.state.rag_store = SQLiteHybridStore(RAG_DB_PATH)
    app.state.active_inferences = 0
    app.state.max_concurrent = MAX_CONCURRENT

    logger.info(
        "Private AI Server started | host=%s | default_model=%s | max_concurrent=%d",
        HOST,
        DEFAULT_MODEL,
        MAX_CONCURRENT,
    )
    try:
        yield
    finally:
        await client.aclose()
        app.state.ollama_client = None


app = FastAPI(
    title="Private AI Server",
    description="Local-only API server for Ollama.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(chat.router, dependencies=[Depends(verify_api_key)])
app.include_router(ask.router, dependencies=[Depends(verify_api_key)])

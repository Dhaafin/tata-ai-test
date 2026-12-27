"""Private AI Server — FastAPI entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import chat, health
from app.core.config import DEFAULT_MODEL, OLLAMA_BASE_URL, validate_local_url
from app.core.ollama import close_client, init_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("private-ai-server")

validate_local_url()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_client()
    logger.info(
        "Private AI Server started | ollama=%s | default_model=%s",
        OLLAMA_BASE_URL,
        DEFAULT_MODEL,
    )
    try:
        yield
    finally:
        await close_client()


app = FastAPI(
    title="Private AI Server",
    description="Local-only API server for Ollama.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(chat.router)

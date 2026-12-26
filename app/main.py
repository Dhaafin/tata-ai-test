"""FastAPI entry point for the Tata.id Private AI Server."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1 import assistant as assistant_routes
from app.api.v1 import gateway as gateway_routes
from app.api.v1 import indicators as indicator_routes
from app.core.config import settings
from app.core.logging import audit_log_middleware, audit_logger
from app.rag.retriever import retriever

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    audit_logger.info(
        "startup app=%s ollama=%s llm=%s embed=%s",
        settings.APP_NAME,
        settings.OLLAMA_HOST,
        settings.LLM_MODEL,
        settings.EMBED_MODEL,
    )
    await retriever.build_index(force=False)
    yield
    audit_logger.info("shutdown app=%s", settings.APP_NAME)


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "Private AI Server (100% local / offline) for a consulting firm: "
        "API-key-protected LLM gateway, Hybrid RRF RAG document assistant with guardrails, "
        "and a deterministic CSV indicator pipeline."
    ),
    lifespan=lifespan,
)

app.middleware("http")(audit_log_middleware)

app.include_router(gateway_routes.router, prefix="/api/v1")
app.include_router(assistant_routes.router, prefix="/api/v1")
app.include_router(indicator_routes.router, prefix="/api/v1")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": f"{settings.APP_NAME} is running. Open /docs for Swagger UI."}

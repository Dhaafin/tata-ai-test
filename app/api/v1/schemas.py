"""Pydantic request and response schemas for API v1."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.core.config import validate_local_url


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=16000)


class LLMChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=30)
    model: Optional[str] = Field(default=None, description="Optional, defaults to LLM_MODEL in .env")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    num_ctx: Optional[int] = Field(default=None, ge=512, le=8192)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=8)
    model: Optional[str] = Field(default=None, description="Optional, defaults to LLM_MODEL in .env")


class SyncIndicatorsRequest(BaseModel):
    target_url: Optional[str] = Field(
        default=None,
        description="Optional, defaults to MOCK_API_URL (http://127.0.0.1:8099/hasil)",
    )
    max_retries: int = Field(default=6, ge=1, le=15)

    @field_validator("target_url")
    @classmethod
    def enforce_local_target_url(cls, value: Optional[str]) -> Optional[str]:
        return validate_local_url(value) if value is not None else None


class HealthResponse(BaseModel):
    status: str
    local_only: bool
    ollama_host: str
    default_llm_model: str
    embed_model: str
    ollama_reachable: bool
    available_models: list[str]
    documents_loaded: int
    active_documents: int
    revoked_documents: int
    blocked_injections_total: int

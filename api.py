"""FastAPI server exposing GET /health, POST /ask, and the mobile-friendly web UI."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from insurance_rag.config import Settings, load_settings
from insurance_rag.generate import DISCLAIMER_TEXT
from insurance_rag.pipeline import InsuranceRAGPipeline
from insurance_rag.retriever import FlashRankReranker, GeminiEmbedder, HybridRetriever

logger = logging.getLogger(__name__)
_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class Turn(BaseModel):
    question: str = Field(..., max_length=2000)
    answer: str = Field(..., max_length=8000)


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)

    context: list[Turn] = Field(default_factory=list, max_length=4)

    @field_validator("question")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Question must not be blank.")
        return stripped


class SourceOut(BaseModel):
    """Source passage metadata returned in /ask responses."""

    index: int
    title: str
    section: str
    source: str
    score: float
    text: str


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    answer: str
    sources: list[SourceOut]
    abstained: bool
    best_score: float = 0.0
    disclaimer: str = DISCLAIMER_TEXT


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    index_loaded: bool
    chunks_count: int


def create_app(
    pipeline: InsuranceRAGPipeline | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create a FastAPI application with optional injected pipeline for offline testing."""
    active_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if getattr(application.state, "pipeline", None) is None:
            try:
                retriever = HybridRetriever.load(
                    index_dir=active_settings.index_dir,
                    embedder=GeminiEmbedder(active_settings.embedding_model, active_settings.gemini_api_key),
                    reranker=FlashRankReranker(active_settings.reranker_model),
                    rrf_k=active_settings.rrf_k,
                    candidate_top_k=active_settings.candidate_top_k,
                )
                application.state.pipeline = InsuranceRAGPipeline.from_settings(
                    active_settings, retriever=retriever
                )
            except FileNotFoundError:
                application.state.pipeline = None
        yield

    application = FastAPI(
        title="insurance-rag API",
        version="0.1.0",
        description="Grounded Indian insurance Q&A API with inline citations and strict abstention.",
        lifespan=lifespan,
    )
    application.state.pipeline = pipeline

    limiter = Limiter(key_func=get_remote_address)
    application.state.limiter = limiter
    application.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # Comma-separated list, e.g. "https://my-app.vercel.app"
    origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip().rstrip("/") for o in origins.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    dist = Path(os.getenv("FRONTEND_DIST", str(Path(__file__).resolve().parents[3] / "dist")))

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_ui() -> HTMLResponse:
        built = dist / "index.html"
        if built.exists():
            return HTMLResponse(built.read_text(encoding="utf-8"))
        if not _STATIC_INDEX.exists():
            raise HTTPException(status_code=404, detail="Web UI file not found.")
        return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))

    @application.get("/api/health", response_model=HealthResponse)
    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        current_pipeline: InsuranceRAGPipeline | None = getattr(
            application.state, "pipeline", None
        )
        if current_pipeline is None:
            return HealthResponse(status="ok", index_loaded=False, chunks_count=0)
        return HealthResponse(
            status="ok",
            index_loaded=True,
            chunks_count=len(current_pipeline.retriever.chunks),
        )

    @application.post("/api/ask", response_model=AskResponse)
    @application.post("/ask", response_model=AskResponse)
    @limiter.limit("10/minute")
    # Shared cap across all visitors, since client IP headers can be spoofed.
    @limiter.shared_limit("30/minute", scope="all-users", key_func=lambda: "all")
    def ask(request: Request, payload: AskRequest) -> AskResponse:
        current_pipeline: InsuranceRAGPipeline | None = getattr(
            application.state, "pipeline", None
        )
        if current_pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Search index is not loaded. Run `insurance-rag ingest` first.",
            )

        try:
            history = [
                {"role": role, "content": text}
                for t in payload.context
                for role, text in (("user", t.question[:500]), ("assistant", t.answer[:1200]))
            ]
            result = current_pipeline.ask(payload.question, top_k=payload.top_k, history=history)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("ask failed")
            raise HTTPException(status_code=502, detail="The AI service failed. Please try again shortly.") from exc

        return AskResponse(
            answer=result.answer,
            sources=[SourceOut(**s.to_dict()) for s in result.sources],
            abstained=result.abstained,
            best_score=result.best_score,
            disclaimer=result.disclaimer,
        )

    @application.get("/api/documents")
    def documents() -> dict:
        current = application.state.pipeline
        chunks = current.retriever.chunks if current else []
        found: dict[str, dict] = {}
        for c in chunks:
            doc = found.setdefault(c.source, {"source": c.source, "title": c.title, "sections": [], "chunkCount": 0})
            doc["chunkCount"] += 1
            if c.section not in doc["sections"]:
                doc["sections"].append(c.section)
        return {"files": sorted(found), "documents": list(found.values()), "totalChunks": len(chunks)}

    @application.get("/api/report")
    def report() -> dict:
        path = active_settings.reports_dir / "latest.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if data.get("pipeline") != "gemini+flashrank":  # hide reports from other setups
            raise HTTPException(status_code=404, detail="No evaluation report for this pipeline yet.")
        return data

    # Registered last so API routes take priority; unknown API paths still 404.
    if dist.is_dir():
        application.mount("/", StaticFiles(directory=dist), name="frontend")

    return application


app = create_app()

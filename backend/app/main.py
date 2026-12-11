import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.api import routes_documents, routes_chat, routes_retrieval
from app.services.cleanup_service import cleanup_manager
import logging
from app.config import configure_logging

configure_logging()
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup Lifespan logic
    logger.info(f"[{settings.PROJECT_NAME}] Starting server...")
    routes_documents.rehydrate_documents_from_disk()
    if (
        routes_documents.SAMPLE_DOC_ID not in routes_documents.DOCUMENT_REGISTRY
        and os.getenv("AUTO_LOAD_SAMPLE_DATASET", "true").lower() == "true"
    ):
        try:
            routes_documents.load_sample_dataset()
            logger.info("[Startup] Auto-loaded default University FAQ dataset.")
        except Exception as e:
            logger.info(f"[Startup] Sample dataset auto-load skipped: {e}")
    cleanup_manager.start_worker()
    yield
    # Shutdown Lifespan logic
    cleanup_manager.stop_worker()
    logger.info(f"[{settings.PROJECT_NAME}] Shutdown complete.")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Agentic AI document research assistant: hybrid retrieval (ChromaDB + BM25 + RRF), cross-encoder reranking, a relevance gate and answer verification. Built without LangChain/LangGraph.",
    lifespan=lifespan
)

# Enable CORS for local React/Vite development and production Vercel deployment
cors_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://intellidoc-rag.vercel.app",
    "https://intellidoc-ai.vercel.app",
    "https://intellidoc-demo.vercel.app",
    "https://intellidoc-rag-demo.vercel.app",
]

frontend_url = os.getenv("FRONTEND_URL")
if frontend_url:
    for u in frontend_url.split(","):
        clean_u = u.strip().rstrip("/")
        if clean_u and clean_u not in cors_origins:
            cors_origins.append(clean_u)

allowed_origins_env = os.getenv("ALLOWED_ORIGINS")
if allowed_origins_env:
    for u in allowed_origins_env.split(","):
        clean_u = u.strip().rstrip("/")
        if clean_u and clean_u not in cors_origins:
            cors_origins.append(clean_u)

# Clean and normalize origins
parsed_origins = []
for orig in cors_origins:
    clean = orig.strip().strip("'\"").rstrip("/")
    if clean and clean not in parsed_origins:
        parsed_origins.append(clean)

app.add_middleware(
    CORSMiddleware,
    allow_origins=parsed_origins,
    # Only this project's Vercel deployments (incl. preview URLs), not every *.vercel.app site.
    allow_origin_regex=os.getenv("ALLOWED_ORIGIN_REGEX", r"https://intellidoc[a-z0-9-]*\.vercel\.app"),
    # No cookies or HTTP auth are used; sessions travel in the X-Session-Id header.
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=86400,
)

# Register API Routers
app.include_router(routes_documents.router)
app.include_router(routes_chat.router)
app.include_router(routes_retrieval.router)

@app.get("/")
def read_root():
    return {
        "status": "online",
        "app": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs_url": "/docs"
    }

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "vector_store": "ChromaDB Connected",
        "llm_provider": settings.LLM_PROVIDER,
        "groq_model": settings.GROQ_MODEL,
        "openrouter_model": settings.OPENROUTER_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL
    }

@app.get("/api/llm/models")
def list_llm_models():
    from app.llm import AVAILABLE_LLM_OPTIONS
    return {
        "models": AVAILABLE_LLM_OPTIONS,
        "configured": {
            "groq": bool(settings.GROQ_API_KEY.strip()),
            "openrouter": bool(settings.OPENROUTER_API_KEY.strip()),
            "huggingface": bool(settings.HF_API_KEY.strip()),
            "ollama": True,
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

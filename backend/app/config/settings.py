import os
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

def _get_data_dir() -> Path:
    if (BASE_DIR.parent / "data").exists() and (BASE_DIR.parent / "backend").exists():
        return BASE_DIR.parent / "data"
    d = BASE_DIR / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d

DATA_DIR = _get_data_dir()

class Settings(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # App Information
    PROJECT_NAME: str = "IntelliDoc — Agentic AI Document Research Assistant"
    VERSION: str = "1.0.0"
    
    # LLM Provider & Models
    LLM_PROVIDER: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto"))

    # Groq API (Open-weight models: GPT-OSS, Qwen, Llama)
    GROQ_API_KEY: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    GROQ_MODEL: str = Field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    # Used automatically when GROQ_MODEL is rate-limited or out of daily quota. Empty = no backup.
    GROQ_FALLBACK_MODEL: str = Field(default_factory=lambda: os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"))
    GROQ_BASE_URL: str = Field(default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))

    # Ollama Local Open-Weight Models
    OLLAMA_BASE_URL: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    OLLAMA_MODEL: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2"))

    # Hugging Face Inference API
    HF_API_KEY: str = Field(default_factory=lambda: os.getenv("HF_API_KEY", ""))
    HF_MODEL: str = Field(default_factory=lambda: os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct"))
    HF_BASE_URL: str = Field(default_factory=lambda: os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1"))

    # OpenRouter API
    OPENROUTER_API_KEY: str = Field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    OPENROUTER_MODEL: str = Field(default_factory=lambda: os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"))
    OPENROUTER_BASE_URL: str = Field(default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    EMBEDDING_PROVIDER: str = Field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "sentence-transformers"))
    
    # Data Storage Paths (Configurable for Railway persistent volumes)
    CHROMA_PERSIST_DIR: Path = Field(
        default_factory=lambda: Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma")))
    )
    UPLOAD_DIR: Path = Field(
        default_factory=lambda: Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploads")))
    )
    
    # Chunking & Retrieval Parameters
    CHUNK_SIZE: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "600")))
    CHUNK_OVERLAP: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "100")))
    DEFAULT_TOP_K: int = Field(default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "20")))
    RERANK_TOP_K: int = Field(default_factory=lambda: int(os.getenv("RERANK_TOP_K", "5")))
    HYBRID_ALPHA: float = Field(default_factory=lambda: float(os.getenv("HYBRID_ALPHA", "0.5")))
    MAX_AGENT_ITERATIONS: int = Field(default_factory=lambda: int(os.getenv("MAX_AGENT_ITERATIONS", "3")))
    
    # Document TTL and Inactivity Cleanup Settings
    DOCUMENT_TTL_SECONDS: int = Field(default_factory=lambda: int(os.getenv("DOCUMENT_TTL_SECONDS", "600")))
    DOCUMENT_CLEANUP_INTERVAL_SECONDS: int = Field(default_factory=lambda: int(os.getenv("DOCUMENT_CLEANUP_INTERVAL_SECONDS", "15")))
    
    # Debug & Environment
    # Off by default: debug logging prints user queries and document snippets.
    DEBUG_MODE: bool = Field(default_factory=lambda: os.getenv("DEBUG_MODE", "false").lower() == "true")

    # Relevance gate thresholds (cross-encoder logit / cosine similarity scales).
    # Calibrated on a small hand-labelled set; override per deployment if needed.
    GATE_CE_ACCEPT: float = Field(default_factory=lambda: float(os.getenv("GATE_CE_ACCEPT", "0.0")))
    GATE_CE_SCOPED_MIN: float = Field(default_factory=lambda: float(os.getenv("GATE_CE_SCOPED_MIN", "-8.5")))
    GATE_CE_ENTITY_MIN: float = Field(default_factory=lambda: float(os.getenv("GATE_CE_ENTITY_MIN", "-8.0")))
    GATE_COSINE_STRONG: float = Field(default_factory=lambda: float(os.getenv("GATE_COSINE_STRONG", "0.38")))
    GATE_COSINE_SCOPED: float = Field(default_factory=lambda: float(os.getenv("GATE_COSINE_SCOPED", "0.20")))
    GATE_CONTROL_GAP: float = Field(default_factory=lambda: float(os.getenv("GATE_CONTROL_GAP", "4.7")))

settings = Settings()

# Ensure required directories exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)


def configure_logging() -> None:
    """INFO by default, DEBUG when DEBUG_MODE=true. Safe to call more than once."""
    import logging
    level = logging.DEBUG if settings.DEBUG_MODE else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

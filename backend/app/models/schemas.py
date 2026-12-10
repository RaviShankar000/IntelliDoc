from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator

class RetrievalMode(str, Enum):
    BASIC_RAG = "basic_rag"
    ADVANCED_RAG = "advanced_rag"
    AGENTIC_RAG = "agentic_rag"
    STRUCTURE_AWARE = "structure_aware"
    RLM_MODE = "rlm_mode"

class ChunkingStrategy(str, Enum):
    FIXED_SIZE = "fixed_size"
    SEMANTIC = "semantic"
    STRUCTURE_AWARE = "structure_aware"

class DocumentMetadata(BaseModel):
    id: str
    filename: str
    original_name: str
    file_path: str
    file_size_bytes: int
    total_pages: int
    chunk_count: int
    uploaded_at: Optional[str] = None
    last_used_at: Optional[str] = None
    upload_timestamp: Optional[str] = None
    indexed: bool = True
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE
    sample_document: bool = False
    file_type: str = "pdf"
    cleaning_stats: Optional[Dict[str, int]] = None
    # Owning browser session. None = shared with everyone (bundled sample dataset).
    # Never serialised in API responses.
    session_id: Optional[str] = Field(default=None, exclude=True)

class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    section_heading: Optional[str] = None
    char_count: int
    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    compressed_text: Optional[str] = None
    row_data: Optional[Dict[str, Any]] = None

class Citation(BaseModel):
    citation_id: int
    document_id: str
    document_name: str
    page_number: int
    snippet: str
    confidence: Optional[str] = "High"
    similarity_score: Optional[float] = None
    rerank_score: Optional[float] = None
    row_data: Optional[Dict[str, Any]] = None

class RetrievalTraceStep(BaseModel):
    step_number: int
    title: str
    description: str
    detail: Optional[Dict[str, Any]] = None
    status: str = "completed" # pending, running, completed, warning

class TechnicalDetails(BaseModel):
    user_query: str
    transformed_query: Optional[str] = None
    sub_queries: List[str] = []
    vector_candidates_count: int = 0
    bm25_candidates_count: int = 0
    fused_candidates_count: int = 0
    reranked_top_count: int = 0
    compressed_chunks_count: int = 0
    llm_model: str = ""
    llm_provider: Optional[str] = None
    verification_status: str = "Supported"
    trace_steps: List[RetrievalTraceStep] = []
    execution_time_ms: float = 0.0

MAX_QUERY_CHARS = 2000


class ChatRequest(BaseModel):
    query: str = Field(..., max_length=MAX_QUERY_CHARS)
    retrieval_mode: RetrievalMode = RetrievalMode.ADVANCED_RAG
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE
    document_ids: Optional[List[str]] = None
    user_scoped: bool = False   # True when user explicitly named/selected a specific document
    top_k: int = Field(default=5, ge=1, le=20)
    conversation_id: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    chat_history: Optional[List[Dict[str, str]]] = None

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be empty.")
        return value

class ChatResponse(BaseModel):
    query: str
    answer: str
    retrieval_mode: RetrievalMode
    citations: List[Citation] = []
    retrieved_chunks: List[DocumentChunk] = []
    technical_details: TechnicalDetails
    grounding_status: str = "Grounded in documents"

class StrategyResult(BaseModel):
    mode: RetrievalMode
    mode_label: str
    answer: str
    citations: List[Citation]
    retrieved_chunk_count: int
    latency_ms: float
    grounding_status: str
    technical_details: TechnicalDetails

class StrategyComparisonResponse(BaseModel):
    query: str
    results: List[StrategyResult]

class StructureNode(BaseModel):
    id: str
    title: str
    level: int # 1 for H1, 2 for H2, 3 for H3
    page_number: int
    end_page_number: Optional[int] = None
    summary: Optional[str] = None
    children: List['StructureNode'] = []

StructureNode.model_rebuild()

class DocumentHierarchy(BaseModel):
    document_id: str
    document_name: str
    total_pages: int
    nodes: List[StructureNode] = []

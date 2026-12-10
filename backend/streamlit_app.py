import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _export_streamlit_secrets() -> None:
    """On Streamlit Community Cloud, API keys live in st.secrets. Copy them into
    the environment *before* app.config reads it, accepting both top-level keys
    (GROQ_API_KEY = "...") and keys nested in a section ([groq] / [env])."""
    import os

    try:
        items = dict(st.secrets)
    except Exception:  # no secrets.toml locally — .env is used instead
        return

    def _export(key, value):
        if isinstance(value, (str, int, float, bool)) and str(value).strip():
            os.environ.setdefault(str(key).upper(), str(value).strip())

    for key, value in items.items():
        if hasattr(value, "items"):
            for sub_key, sub_value in value.items():
                _export(sub_key, sub_value)
        else:
            _export(key, value)


_export_streamlit_secrets()

from app.config import settings  # noqa: E402  (must follow the secrets export)
from app.ingestion import parse_dataset, parse_pdf, DocumentChunker
from app.llm import AVAILABLE_LLM_OPTIONS
from app.models.schemas import ChatRequest, ChunkingStrategy, RetrievalMode
from app.retrieval import VectorStore, BM25SearchEngine
from app.rag import RAGPipeline, QueryTransformer
from app.rag.small_talk import small_talk_reply
from app.models.schemas import MAX_QUERY_CHARS, TechnicalDetails, ChatResponse
from app.agents import AgenticRAGGraph

SAMPLE_DATASET = BASE_DIR.parent / "data" / "datasets" / "university_faq.csv"

RAG_PIPELINE_STEPS = [
    ("1", "Query Received", "User question is received and converted to vector embedding."),
    ("2", "Vector Search", "Semantically similar document chunks are retrieved from ChromaDB."),
    ("3", "Relevant Chunks", "Most relevant chunks are filtered and selected as context."),
    ("4", "Context sent to LLM", "Selected context chunks and user question are passed into LLM prompt."),
    ("5", "Answer Generated", "LLM synthesizes response strictly from provided document context."),
    ("6", "Citation", "Document name and page/row numbers are attached to verify evidence."),
]

MODE_CHIP_LABELS = {
    "advanced_rag": "Hybrid RAG",
    "basic_rag": "Basic RAG",
    "agentic_rag": "Agentic RAG",
}

from app.evaluation import BENCHMARK_CASES, score_response, summarize  # noqa: E402

st.set_page_config(
    page_title="IntelliDoc",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Hide default Streamlit header chrome & built-in hover sidebar arrows */
header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
div[data-testid="stStatusWidget"],
div[data-testid="stSidebarCollapseButton"],
div[data-testid="stExpandSidebarButton"],
#MainMenu,
footer {
    display: none !important;
}

.stApp,
section.stMain,
div[data-testid="stMainBlockContainer"] {
    background-color: #0D0D0D !important;
    color: #ECECEC !important;
}

.block-container {
    padding-top: 0.75rem !important;
    padding-bottom: 1rem !important;
    padding-left: 1.75rem !important;
    padding-right: 1.75rem !important;
    max-width: 100% !important;
}

/* Full-height edge-to-edge collapsible left sidebar */
section[data-testid="stSidebar"] {
    background-color: #171717 !important;
    border-right: 1px solid #262626 !important;
    border-radius: 0 !important;
    margin: 0 !important;
    height: 100vh !important;
    top: 0 !important;
    width: 256px !important;
    min-width: 256px !important;
    max-width: 256px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding: 0.65rem 0.65rem 1rem 0.65rem !important;
    height: 100vh !important;
}
section[data-testid="stSidebar"] span[data-testid="stIconMaterial"] {
    font-size: 16px !important;
    width: 16px !important;
    height: 16px !important;
    line-height: 16px !important;
    color: #B4B4B4 !important;
}

.id-sidebar-brand {
    font-size: 14px;
    font-weight: 500;
    color: #ECECEC;
    padding: 6px 8px 10px 8px;
}
.id-sidebar-label {
    font-size: 11px;
    font-weight: 500;
    color: #8E8E8E;
    padding: 12px 8px 4px 8px;
}
.id-doc-pill {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 8px;
    border-radius: 8px;
    background-color: #212121;
    color: #ECECEC;
    font-size: 12px;
    margin-bottom: 4px;
}
.id-doc-badge {
    font-size: 10px;
    color: #8E8E8E;
    background: #171717;
    padding: 2px 6px;
    border-radius: 4px;
}

/* Clean borderless hover buttons */
.stButton > button {
    background-color: transparent !important;
    color: #ECECEC !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    padding: 0.42rem 0.6rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    gap: 8px !important;
    transition: background-color 0.15s ease;
}
.stButton > button:hover {
    background-color: #212121 !important;
    border-color: transparent !important;
}

/* Top-right header badges & Pipeline pill toggle */
.id-live-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background-color: #171717;
    border: 1px solid #262626;
    border-radius: 9999px;
    padding: 6px 12px;
    font-size: 12px;
    line-height: 1.25;
    color: #B4B4B4;
    white-space: nowrap;
}
.id-green-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background-color: #10b981;
    display: inline-block;
}
div[data-testid="stColumn"]:has(.id-pipe-marker) + div[data-testid="stColumn"] .stButton > button {
    background-color: #171717 !important;
    border: 1px solid #262626 !important;
    border-radius: 9999px !important;
    padding: 6px 12px !important;
    min-height: 0 !important;
    line-height: 1.25 !important;
    font-size: 12px !important;
    color: #B4B4B4 !important;
    justify-content: center !important;
    width: auto !important;
    white-space: nowrap !important;
}
div[data-testid="stColumn"]:has(.id-pipe-marker) + div[data-testid="stColumn"] .stButton > button:hover {
    background-color: #212121 !important;
    border-color: #262626 !important;
    color: #ECECEC !important;
}
div[data-testid="stColumn"]:has(.id-pipe-marker) + div[data-testid="stColumn"] span[data-testid="stIconMaterial"] {
    font-size: 15px !important;
    width: 15px !important;
    height: 15px !important;
}

/* Center Hero */
.id-hero {
    text-align: center;
    padding-top: 15vh;
    padding-bottom: 1.6rem;
}
.id-hero h1 {
    font-size: 30px;
    font-weight: 500;
    color: #ECECEC;
    letter-spacing: -0.02em;
    margin: 0;
}

/* Top-left single-row header alignment (toggle + IntelliDoc side-by-side) */
div[data-testid="stElementContainer"]:has(.id-sb-toggle-marker) {
    display: none !important;
}
.id-pipe-marker {
    display: none;
}
div[data-testid="stHorizontalBlock"]:has(.id-sb-toggle-marker):not(:has(div[data-testid="stHorizontalBlock"])) {
    display: flex !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 10px !important;
    height: 56px !important;
}
div[data-testid="stColumn"]:has(.id-sb-toggle-marker) {
    flex: 0 0 36px !important;
    width: 36px !important;
    min-width: 36px !important;
    max-width: 36px !important;
}
div[data-testid="stColumn"]:has(.id-sb-toggle-marker) + div[data-testid="stColumn"] {
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
    display: flex !important;
    align-items: center !important;
}
div[data-testid="stColumn"]:has(.id-sb-toggle-marker) div[data-testid="stElementContainer"],
div[data-testid="stColumn"]:has(.id-pipe-marker) div[data-testid="stElementContainer"] {
    margin-bottom: 0 !important;
}
div[data-testid="stColumn"]:has(.id-sb-toggle-marker) .stButton > button {
    background-color: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    justify-content: center !important;
    color: #8E8E8E !important;
}
div[data-testid="stColumn"]:has(.id-sb-toggle-marker) .stButton > button:hover {
    background-color: #212121 !important;
    color: #ECECEC !important;
}
div[data-testid="stColumn"]:has(.id-sb-toggle-marker) span[data-testid="stIconMaterial"] {
    font-size: 17px !important;
    width: 17px !important;
    height: 17px !important;
}

/* Single Unified ChatGPT Prompt Pill — scoped ONLY to the innermost horizontal block */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) {
    display: flex !important;
    flex-wrap: nowrap !important;
    background-color: #212121 !important;
    border: 1px solid #303030 !important;
    border-radius: 9999px !important;
    padding: 4px 8px 4px 6px !important;
    align-items: center !important;
    gap: 4px !important;
    width: 100% !important;
    max-width: 760px !important;
    margin: 0 auto !important;
    min-height: 48px !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])):focus-within {
    border-color: #424242 !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"] {
    display: flex !important;
    align-items: center !important;
    min-width: 0 !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:first-child {
    flex: 0 0 36px !important;
    width: 36px !important;
    max-width: 36px !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:nth-child(2) {
    flex: 1 1 0% !important;
    width: auto !important;
    min-width: 0 !important;
    max-width: 100% !important;
    overflow: hidden !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:last-child {
    flex: 0 0 auto !important;
    width: auto !important;
    max-width: none !important;
    justify-content: flex-end !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stElementContainer"] {
    margin-bottom: 0 !important;
    width: 100% !important;
    min-width: 0 !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stChatInput"],
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stChatInput"] > div,
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stChatInput"] div[data-baseweb="base-input"],
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stChatInput"] div[data-baseweb="textarea"] {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    width: 100% !important;
    min-width: 0 !important;
    max-width: 100% !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stChatInput"] > div {
    display: flex !important;
    align-items: center !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stChatInput"] div[data-baseweb="textarea"] {
    flex: 1 1 0% !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) div[data-testid="stChatInput"] textarea {
    background-color: transparent !important;
    color: #ECECEC !important;
    font-size: 14px !important;
    padding-top: 8px !important;
    padding-bottom: 8px !important;
    min-width: 0 !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) button[data-testid="stChatInputSubmitButton"] {
    border-radius: 9999px !important;
    width: 32px !important;
    height: 32px !important;
    flex: 0 0 auto !important;
    flex-shrink: 0 !important;
    background-color: #303030 !important;
    color: #ECECEC !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin-right: 2px !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) button[data-testid="stChatInputSubmitButton"]:not(:disabled):hover {
    background-color: #ECECEC !important;
    color: #0D0D0D !important;
}
/* Left + attach icon inside the pill */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:first-child div[data-testid="stPopover"] > button {
    background-color: transparent !important;
    border: none !important;
    border-radius: 9999px !important;
    width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    justify-content: center !important;
    color: #B4B4B4 !important;
    font-size: 20px !important;
    font-weight: 400 !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:first-child div[data-testid="stPopover"] > button:hover {
    background-color: #303030 !important;
    color: #ECECEC !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:first-child div[data-testid="stPopover"] > button svg {
    display: none !important;
}
/* Right mode selector inside the pill — strictly single-line */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:last-child div[data-testid="stPopover"] > button {
    background-color: transparent !important;
    border: none !important;
    border-radius: 9999px !important;
    padding: 4px 10px !important;
    min-height: 32px !important;
    font-size: 12px !important;
    color: #B4B4B4 !important;
    justify-content: center !important;
    white-space: nowrap !important;
    width: auto !important;
    flex-shrink: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 4px !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:last-child div[data-testid="stPopover"] > button p,
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:last-child div[data-testid="stPopover"] > button span {
    white-space: nowrap !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]):not(:has(div[data-testid="stHorizontalBlock"])) > div[data-testid="stColumn"]:last-child div[data-testid="stPopover"] > button:hover {
    background-color: #2E2E2E !important;
    color: #ECECEC !important;
}

.id-status-line {
    text-align: center;
    font-size: 11px;
    color: #8E8E8E;
    max-width: 760px;
    margin: 10px auto 0 auto;
}

/* Right Pipeline Drawer */
.id-pipe-drawer {
    background-color: #171717;
    border: 1px solid #262626;
    border-radius: 12px;
    padding: 14px;
}
.id-pipe-title {
    font-size: 12px;
    font-weight: 500;
    color: #ECECEC;
}
.id-pipe-sub {
    font-size: 11px;
    color: #8E8E8E;
    padding-bottom: 10px;
    margin-bottom: 10px;
    border-bottom: 1px solid #262626;
}
.id-step-card {
    background-color: #0D0D0D;
    border: 1px solid #262626;
    border-radius: 8px;
    padding: 9px 10px;
    margin-bottom: 8px;
}
.id-step-top {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 3px;
}
.id-step-num {
    width: 17px;
    height: 17px;
    border-radius: 9999px;
    background-color: #212121;
    color: #ECECEC;
    font-size: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.id-step-name {
    font-size: 12px;
    color: #ECECEC;
}
.id-step-desc {
    font-size: 11px;
    color: #8E8E8E;
    padding-left: 25px;
    line-height: 1.4;
}

/* Messages */
div[data-testid="stChatMessage"] {
    background-color: transparent !important;
    border: none !important;
}
.id-user-bubble {
    display: flex;
    justify-content: flex-end;
    margin: 8px 0;
}
.id-user-pill {
    background-color: #212121;
    border: 1px solid #303030;
    color: #ECECEC;
    padding: 10px 16px;
    border-radius: 20px;
    font-size: 14px;
    max-width: 78%;
    line-height: 1.5;
}
.id-ground-ok {
    color: #10b981;
    font-size: 11px;
    margin-bottom: 6px;
}
.id-ground-warn {
    color: #f59e0b;
    font-size: 11px;
    margin-bottom: 6px;
}
.id-cite-pill {
    display: inline-block;
    background-color: #171717;
    border: 1px solid #262626;
    color: #ECECEC;
    font-size: 11px;
    padding: 3px 10px;
    border-radius: 9999px;
    margin: 4px 6px 4px 0;
}
.id-cite-sim {
    color: #10b981;
    margin-left: 6px;
    font-size: 10px;
}
</style>
"""


@st.cache_resource
def init_engines():
    chroma_dir = Path(tempfile.mkdtemp(prefix="intellidoc_st_chroma_"))
    settings.CHROMA_PERSIST_DIR = chroma_dir
    vector_store = VectorStore()
    bm25_engine = BM25SearchEngine()
    rag_pipeline = RAGPipeline(vector_store=vector_store, bm25_engine=bm25_engine)
    agentic_graph = AgenticRAGGraph(vector_store=vector_store, bm25_engine=bm25_engine)
    return vector_store, bm25_engine, rag_pipeline, agentic_graph


def index_source_file(
    file_path: Path,
    display_name: str,
    doc_id: str,
    vector_store: VectorStore,
    bm25_engine: BM25SearchEngine,
):
    suffix = file_path.suffix.lower()
    vector_store.clear_all()

    if suffix in {".csv", ".json"}:
        chunks, stats, df = parse_dataset(
            document_id=doc_id,
            file_path=file_path,
            display_name=display_name,
        )
        file_type = suffix.lstrip(".")
    elif suffix == ".pdf":
        parsed = parse_pdf(file_path, max_pages=50)
        chunker = DocumentChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)
        stats = {
            "raw_rows": parsed.total_pages,
            "dropped_missing": 0,
            "dropped_duplicates": 0,
            "clean_rows": parsed.total_pages,
            "columns": 1,
        }
        df = pd.DataFrame(
            [{"page": c.page_number, "section": c.section_heading or "", "text": c.text} for c in chunks]
        )
        file_type = "pdf"
    else:
        raise ValueError("Unsupported file format. Please upload CSV, JSON, or PDF.")

    vector_store.add_chunks(chunks)
    bm25_engine.index_chunks(chunks)
    return chunks, stats, df, file_type


def run_query(
    query: str,
    mode_value: str,
    top_k: int,
    llm_provider: Optional[str],
    llm_model: Optional[str],
    chat_history: Optional[List[Dict[str, str]]],
    rag_pipeline: RAGPipeline,
    agentic_graph: AgenticRAGGraph,
    active_doc_name: Optional[str] = None,
):
    reply = small_talk_reply(query)
    if reply is not None:
        return ChatResponse(
            query=query,
            answer=reply,
            retrieval_mode=RetrievalMode(mode_value),
            technical_details=TechnicalDetails(
                user_query=query,
                llm_model="(none: conversational reply)",
                verification_status="Conversational",
            ),
            grounding_status="Conversational",
        )

    doc_names = [active_doc_name] if active_doc_name else []
    cleaned_query, matched_doc = QueryTransformer.strip_document_references(query, doc_names)

    req = ChatRequest(
        query=cleaned_query or query,
        retrieval_mode=RetrievalMode(mode_value),
        top_k=top_k,
        user_scoped=matched_doc,
        llm_provider=llm_provider,
        llm_model=llm_model,
        chat_history=chat_history,
    )
    if req.retrieval_mode == RetrievalMode.BASIC_RAG:
        return rag_pipeline.run_basic_rag(req)
    if req.retrieval_mode == RetrievalMode.AGENTIC_RAG:
        return agentic_graph.run(req)
    return rag_pipeline.run_advanced_rag(req)


def render_pipeline_drawer(active_trace: Optional[Dict]):
    steps_html = "".join(
        f"""
        <div class="id-step-card">
            <div class="id-step-top">
                <span class="id-step-num">{num}</span>
                <span class="id-step-name">{title}</span>
            </div>
            <div class="id-step-desc">{desc}</div>
        </div>
        """
        for num, title, desc in RAG_PIPELINE_STEPS
    )

    stats_html = ""
    if active_trace:
        stats_html = f"""
        <div style="margin-top:10px;padding-top:10px;border-top:1px solid #262626;font-size:11px;color:#8E8E8E;">
            <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                <span>Chunks:</span><span style="color:#ECECEC;">{active_trace.get('chunks', 0)}</span>
            </div>
            <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                <span>Latency:</span><span style="color:#ECECEC;">{active_trace.get('latency_ms', 0)} ms</span>
            </div>
            <div style="display:flex;justify-content:space-between;">
                <span>Model:</span><span style="color:#ECECEC;">{active_trace.get('model', 'auto')}</span>
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div class="id-pipe-drawer">
            <div class="id-pipe-title">RAG Pipeline</div>
            <div class="id-pipe-sub">Execution Steps</div>
            {steps_html}
            {stats_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_assistant_message(content: str, meta: Optional[Dict]):
    status = (meta or {}).get("grounding_status", "Grounded")
    is_grounded = not any(
        w in status.lower() for w in ("insufficient", "unverified", "hallucinated", "contaminated")
    )
    if status == "Conversational":
        pass
    elif is_grounded:
        st.markdown(f'<div class="id-ground-ok">Grounded Answer ({status})</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="id-ground-warn">Insufficient Evidence</div>', unsafe_allow_html=True)

    st.markdown(content)

    if meta and meta.get("citations"):
        pills = []
        for c in meta["citations"]:
            unit = f"Row {c['page_number']}" if c.get("row_data") else f"Page {c['page_number']}"
            sim = (
                f'<span class="id-cite-sim">Sim {(c["similarity_score"] * 100):.0f}%</span>'
                if c.get("similarity_score") is not None
                else ""
            )
            pills.append(
                f'<span class="id-cite-pill">[{c["citation_id"]}] {c["document_name"]} — {unit}{sim}</span>'
            )
        st.markdown(
            f'<div style="margin-top:6px;"><span style="font-size:11px;color:#8E8E8E;display:block;margin-bottom:2px;">Sources:</span>{"".join(pills)}</div>',
            unsafe_allow_html=True,
        )

    if meta and meta.get("chunks"):
        chunks = meta["chunks"]
        label = "Retrieved Source Rows" if chunks[0].get("row_data") else "Retrieved Chunks"
        with st.expander(f"Inspect {len(chunks)} {label}"):
            for idx, ch in enumerate(chunks, start=1):
                unit = f"Row {ch['page_number']}" if ch.get("row_data") else f"Page {ch['page_number']}"
                sim = f"{ch['vector_score']:.3f}" if ch.get("vector_score") is not None else "n/a"
                rerank = f"{ch['rerank_score']:.2f}" if ch.get("rerank_score") is not None else "n/a"
                st.markdown(
                    f"**#{idx}: {ch['document_name']} — {unit}** | Cosine: `{sim}` | Rerank: `{rerank}`"
                )
                if ch.get("row_data"):
                    st.json(ch["row_data"])
                else:
                    st.code(ch.get("compressed_text") or ch["text"])


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    vector_store, bm25_engine, rag_pipeline, agentic_graph = init_engines()

    if "sidebar_open" not in st.session_state:
        st.session_state.sidebar_open = True
    if "pipeline_open" not in st.session_state:
        st.session_state.pipeline_open = False
    if "active_tab" not in st.session_state:
        st.session_state.active_tab = "chat"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = []
    if "active_trace" not in st.session_state:
        st.session_state.active_trace = None
    if "llm_label" not in st.session_state:
        st.session_state.llm_label = "Auto (Configured Env / Local Fallback)"
    if "mode_val" not in st.session_state:
        st.session_state.mode_val = "advanced_rag"
    if "top_k" not in st.session_state:
        st.session_state.top_k = 5
    if "active_dataset" not in st.session_state:
        if SAMPLE_DATASET.exists():
            chunks, stats, df, ftype = index_source_file(
                SAMPLE_DATASET,
                SAMPLE_DATASET.name,
                "doc_sample_faq",
                vector_store,
                bm25_engine,
            )
            st.session_state.active_dataset = {
                "name": SAMPLE_DATASET.name,
                "file_type": ftype,
                "stats": stats,
                "df": df,
                "chunks": chunks,
                "chunks_count": len(chunks),
            }
        else:
            st.session_state.active_dataset = None

    selected_opt = next((o for o in AVAILABLE_LLM_OPTIONS if o["label"] == st.session_state.llm_label), None)
    llm_provider = selected_opt["provider"] if selected_opt else None
    llm_model = selected_opt["model"] if selected_opt else None

    if not st.session_state.sidebar_open:
        st.markdown(
            "<style>section[data-testid='stSidebar'] { display: none !important; width: 0 !important; min-width: 0 !important; overflow: hidden !important; border: none !important; }</style>",
            unsafe_allow_html=True,
        )

    # ── Native Full-Height Edge-to-Edge Sidebar ──
    with st.sidebar:
        st.markdown('<div class="id-sidebar-brand">IntelliDoc</div>', unsafe_allow_html=True)

        if st.button("New chat", icon=":material/edit_square:", key="nav_new_chat", width="stretch"):
            if st.session_state.messages:
                first_q = next((m["content"] for m in st.session_state.messages if m["role"] == "user"), "Chat")
                st.session_state.chat_sessions.insert(
                    0,
                    {
                        "title": first_q[:38],
                        "messages": list(st.session_state.messages),
                        "trace": st.session_state.active_trace,
                    },
                )
                st.session_state.chat_sessions = st.session_state.chat_sessions[:10]
            st.session_state.messages = []
            st.session_state.active_trace = None
            st.session_state.active_tab = "chat"
            st.rerun()

        if st.button("Documents", icon=":material/folder:", key="nav_docs", width="stretch"):
            st.session_state.active_tab = "documents"
            st.rerun()

        if st.button("Evaluation", icon=":material/bar_chart:", key="nav_eval", width="stretch"):
            st.session_state.active_tab = "evaluate"
            st.rerun()

        st.markdown('<div class="id-sidebar-label">Documents</div>', unsafe_allow_html=True)
        if st.session_state.active_dataset:
            ds = st.session_state.active_dataset
            unit = "r" if ds["file_type"] in {"csv", "json"} else "p"
            st.markdown(
                f"""
                <div class="id-doc-pill">
                    <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{ds['name']}</span>
                    <span class="id-doc-badge">{ds['stats']['clean_rows']}{unit}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption("No files uploaded")

        st.markdown('<div class="id-sidebar-label">Recents</div>', unsafe_allow_html=True)
        if st.session_state.chat_sessions:
            for idx, sess in enumerate(st.session_state.chat_sessions):
                if st.button(sess["title"], key=f"rec_{idx}", width="stretch"):
                    st.session_state.messages = list(sess["messages"])
                    st.session_state.active_trace = sess.get("trace")
                    st.session_state.active_tab = "chat"
                    st.rerun()
        else:
            st.caption("No recent chats")

    # ── Top Header Bar ──
    resolved_prov, resolved_mod = rag_pipeline.llm_client.resolve_provider_and_model(llm_provider, llm_model)
    conn_text = (
        f"Connected • {resolved_prov}: {resolved_mod}"
        if resolved_prov != "fallback"
        else "Connected • Local Grounded"
    )

    hdr_left, hdr_right = st.columns([1.8, 1.9])
    with hdr_left:
        hl_btn, hl_title = st.columns([0.45, 3.0], gap="small")
        with hl_btn:
            st.markdown('<span class="id-sb-toggle-marker"></span>', unsafe_allow_html=True)
            if st.button("", icon=":material/dock_to_left:", key="toggle_sb"):
                st.session_state.sidebar_open = not st.session_state.sidebar_open
                st.rerun()
        with hl_title:
            st.markdown(
                '<div style="font-size:14px;font-weight:500;line-height:1.25;white-space:nowrap;">IntelliDoc</div>',
                unsafe_allow_html=True,
            )

    with hdr_right:
        r_badge, r_pipe = st.columns([2.6, 1.0], gap="small")
        with r_badge:
            st.markdown(
                f'<span class="id-pipe-marker"></span><div style="text-align:right;padding-top:2px;"><span class="id-live-badge"><span class="id-green-dot"></span>{conn_text}</span></div>',
                unsafe_allow_html=True,
            )
        with r_pipe:
            pipe_label = "Hide Pipeline" if st.session_state.pipeline_open else "Pipeline"
            if st.button(pipe_label, icon=":material/dock_to_right:", key="toggle_pipe"):
                st.session_state.pipeline_open = not st.session_state.pipeline_open
                st.rerun()

    # ── Main Content + Optional Right Pipeline Drawer ──
    if st.session_state.pipeline_open:
        work_col, pipe_col = st.columns([2.55, 1.0], gap="medium")
    else:
        work_col = st.container()
        pipe_col = None

    if True:
        with work_col:
            if st.session_state.active_tab == "chat":
                if not st.session_state.messages:
                    st.markdown(
                        '<div class="id-hero"><h1>How can I help you?</h1></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    for msg in st.session_state.messages:
                        if msg["role"] == "user":
                            st.markdown(
                                f'<div class="id-user-bubble"><div class="id-user-pill">{msg["content"]}</div></div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            with st.chat_message("assistant"):
                                render_assistant_message(msg["content"], msg.get("meta"))

                # Single Unified ChatGPT-style Prompt Pill (+ | Ask IntelliDoc + ↑ | Mode v)
                b_plus, b_input, b_mode = st.columns([0.4, 4.85, 1.45], gap="small")
                with b_plus:
                    with st.popover("+", help="Attach CSV, JSON, or PDF"):
                        uploaded = st.file_uploader(
                            "Upload CSV, JSON, or PDF",
                            type=["csv", "json", "pdf"],
                            key="inline_uploader",
                        )
                        if uploaded is not None and (
                            not st.session_state.active_dataset
                            or st.session_state.active_dataset["name"] != uploaded.name
                        ):
                            tmp_dir = Path(tempfile.mkdtemp(prefix="intellidoc_up_"))
                            tmp_path = tmp_dir / uploaded.name
                            tmp_path.write_bytes(uploaded.getvalue())
                            with st.spinner("Cleaning & indexing..."):
                                chunks, stats, df, ftype = index_source_file(
                                    tmp_path,
                                    uploaded.name,
                                    f"doc_{abs(hash(uploaded.name)) % 100000}",
                                    vector_store,
                                    bm25_engine,
                                )
                                st.session_state.active_dataset = {
                                    "name": uploaded.name,
                                    "file_type": ftype,
                                    "stats": stats,
                                    "df": df,
                                    "chunks": chunks,
                                    "chunks_count": len(chunks),
                                }
                                st.session_state.messages = []
                                st.rerun()

                        if SAMPLE_DATASET.exists() and st.button("Reset to university_faq.csv", width="stretch"):
                            chunks, stats, df, ftype = index_source_file(
                                SAMPLE_DATASET,
                                SAMPLE_DATASET.name,
                                "doc_sample_faq",
                                vector_store,
                                bm25_engine,
                            )
                            st.session_state.active_dataset = {
                                "name": SAMPLE_DATASET.name,
                                "file_type": ftype,
                                "stats": stats,
                                "df": df,
                                "chunks": chunks,
                                "chunks_count": len(chunks),
                            }
                            st.session_state.messages = []
                            st.rerun()

                with b_input:
                    prompt = st.chat_input("Ask IntelliDoc", max_chars=MAX_QUERY_CHARS)

                with b_mode:
                    chip_text = MODE_CHIP_LABELS.get(st.session_state.mode_val, "Hybrid RAG")
                    with st.popover(chip_text, help="LLM Model, Pipeline Mode & Top-K"):
                        llm_labels = ["Auto (Configured Env / Local Fallback)"] + [o["label"] for o in AVAILABLE_LLM_OPTIONS]
                        cur_idx = llm_labels.index(st.session_state.llm_label) if st.session_state.llm_label in llm_labels else 0
                        st.session_state.llm_label = st.selectbox("LLM Model", llm_labels, index=cur_idx)

                        sel_opt = next((o for o in AVAILABLE_LLM_OPTIONS if o["label"] == st.session_state.llm_label), None)
                        sel_prov = sel_opt["provider"] if sel_opt else None
                        if sel_prov == "groq":
                            gk = st.text_input(
                                "Groq API Key", value="", type="password",
                                placeholder="Using the server key from .env" if settings.GROQ_API_KEY else "Paste your key",
                            )
                            if gk:
                                settings.GROQ_API_KEY = gk
                        elif sel_prov == "huggingface":
                            hk = st.text_input(
                                "HF Token", value="", type="password",
                                placeholder="Using the server key from .env" if settings.HF_API_KEY else "Paste your key",
                            )
                            if hk:
                                settings.HF_API_KEY = hk
                        elif sel_prov == "openrouter":
                            ok = st.text_input(
                                "OpenRouter Key", value="", type="password",
                                placeholder="Using the server key from .env" if settings.OPENROUTER_API_KEY else "Paste your key",
                            )
                            if ok:
                                settings.OPENROUTER_API_KEY = ok

                        mode_options = ["advanced_rag", "basic_rag", "agentic_rag"]
                        mode_names = {
                            "advanced_rag": "Hybrid RAG (Vector + BM25 + Rerank)",
                            "basic_rag": "Basic Vector RAG",
                            "agentic_rag": "Agentic RAG (7-Node)",
                        }
                        st.session_state.mode_val = st.selectbox(
                            "Pipeline Mode",
                            mode_options,
                            index=mode_options.index(st.session_state.mode_val),
                            format_func=lambda x: mode_names[x],
                        )
                        st.session_state.top_k = st.slider(
                            "Top-K Records",
                            min_value=2,
                            max_value=10,
                            value=st.session_state.top_k,
                        )

                active_name = st.session_state.active_dataset["name"] if st.session_state.active_dataset else "no file"
                st.markdown(
                    f'<div class="id-status-line">Grounded on {active_name} • Top-{st.session_state.top_k} chunks</div>',
                    unsafe_allow_html=True,
                )

                if prompt:
                    if not st.session_state.active_dataset:
                        st.warning("Attach a CSV, JSON, or PDF file using the + button first.")
                    else:
                        history_payload = [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages[-6:]
                        ]
                        st.session_state.messages.append({"role": "user", "content": prompt})
                        with st.spinner("Searching documents & generating grounded answer..."):
                            resp = run_query(
                                query=prompt,
                                mode_value=st.session_state.mode_val,
                                top_k=st.session_state.top_k,
                                llm_provider=llm_provider,
                                llm_model=llm_model,
                                chat_history=history_payload,
                                rag_pipeline=rag_pipeline,
                                agentic_graph=agentic_graph,
                                active_doc_name=st.session_state.active_dataset["name"],
                            )
                        tech = resp.technical_details
                        chunks_dump = [c.model_dump() for c in resp.retrieved_chunks]
                        st.session_state.active_trace = {
                            "chunks": len(chunks_dump),
                            "latency_ms": tech.execution_time_ms,
                            "model": f"{tech.llm_provider or 'fallback'}:{tech.llm_model}",
                        }
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": resp.answer,
                                "meta": {
                                    "grounding_status": resp.grounding_status,
                                    "llm_provider": tech.llm_provider or "fallback",
                                    "llm_model": tech.llm_model,
                                    "latency_ms": tech.execution_time_ms,
                                    "citations": [c.model_dump() for c in resp.citations],
                                    "chunks": chunks_dump,
                                },
                            }
                        )
                        st.rerun()

            elif st.session_state.active_tab == "documents":
                st.subheader("Documents & Dataset Preview")
                if st.session_state.active_dataset:
                    ds = st.session_state.active_dataset
                    s = ds["stats"]
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Raw Rows", s["raw_rows"])
                    c2.metric("Missing Dropped", s["dropped_missing"])
                    c3.metric("Duplicates Dropped", s["dropped_duplicates"])
                    c4.metric("Clean Rows Indexed", s["clean_rows"])
                    st.dataframe(ds["df"], width="stretch")
                else:
                    st.info("No dataset loaded.")

            elif st.session_state.active_tab == "evaluate":
                st.subheader("Evaluation & Strategy Comparison")
                col_q, col_btn = st.columns([4, 1])
                eval_q = col_q.text_input(
                    "Compare strategies on a single question",
                    value="What is the annual tuition fee for B.Tech programs?",
                )
                if col_btn.button("Compare Modes", width="stretch") and eval_q.strip():
                    cols = st.columns(3)
                    for idx, (mode_val, label) in enumerate(
                        [
                            ("basic_rag", "Basic Vector RAG"),
                            ("advanced_rag", "Advanced Hybrid RAG"),
                            ("agentic_rag", "Agentic 7-Node RAG"),
                        ]
                    ):
                        res = run_query(
                            query=eval_q.strip(),
                            mode_value=mode_val,
                            top_k=st.session_state.top_k,
                            llm_provider=llm_provider,
                            llm_model=llm_model,
                            chat_history=None,
                            rag_pipeline=rag_pipeline,
                            agentic_graph=agentic_graph,
                            active_doc_name=st.session_state.active_dataset["name"] if st.session_state.active_dataset else None,
                        )
                        top_sim = res.citations[0].similarity_score if res.citations else None
                        with cols[idx]:
                            st.markdown(f"**{label}**")
                            st.caption(
                                f"Grounding: `{res.grounding_status}` · "
                                f"Latency: `{res.technical_details.execution_time_ms} ms` · "
                                f"Top Sim: `{f'{top_sim:.3f}' if top_sim is not None else 'n/a'}`"
                            )
                            st.write(res.answer)

                st.divider()
                st.markdown(f"**{len(BENCHMARK_CASES)}-Question Labelled Benchmark (University FAQ)**")
                st.caption(
                    "Each question is labelled with the FAQ row that holds the answer and the facts a correct answer must contain. "
                    "Retrieval hit rate = expected row reached the LLM; MRR = mean reciprocal rank of that row; "
                    "answer accuracy = all key facts present; refusal accuracy = out-of-dataset questions refused."
                )
                active_name = st.session_state.active_dataset["name"] if st.session_state.active_dataset else ""
                if active_name != SAMPLE_DATASET.name:
                    st.warning(
                        f"Currently loaded file is `{active_name}`. Reset to `university_faq.csv` via the `+` button in Chat to score the FAQ benchmark."
                    )
                mode_labels = {
                    "basic_rag": "Basic RAG",
                    "advanced_rag": "Advanced RAG",
                    "agentic_rag": "Agentic RAG",
                }
                eval_modes = st.multiselect(
                    "Retrieval modes to evaluate",
                    options=list(mode_labels),
                    default=[st.session_state.mode_val] if st.session_state.mode_val in mode_labels else ["advanced_rag"],
                    format_func=lambda m: mode_labels[m],
                )
                if st.button("Run Benchmark", disabled=not eval_modes):
                    summary_rows = []
                    detail = {}
                    progress = st.progress(0)
                    total = len(eval_modes) * len(BENCHMARK_CASES)
                    done = 0
                    for mode_val in eval_modes:
                        rows = []
                        for case in BENCHMARK_CASES:
                            res = run_query(
                                query=case["question"],
                                mode_value=mode_val,
                                top_k=st.session_state.top_k,
                                llm_provider=llm_provider,
                                llm_model=llm_model,
                                chat_history=None,
                                rag_pipeline=rag_pipeline,
                                agentic_graph=agentic_graph,
                                active_doc_name=active_name or None,
                            )
                            rows.append(score_response(case, res))
                            done += 1
                            progress.progress(done / total)
                        s = summarize(rows)
                        detail[mode_val] = rows
                        summary_rows.append({
                            "Mode": mode_labels[mode_val],
                            "Retrieval Hit Rate": f"{s['retrieval_hit_rate']}%",
                            "MRR": s["mrr"],
                            "Answer Accuracy": f"{s['answer_accuracy']}%",
                            "Refusal Accuracy": f"{s['refusal_accuracy']}%",
                            "Correctly Grounded": f"{s['grounded_correctly']}/{s['questions']}",
                            "Avg Latency (ms)": s["avg_latency_ms"],
                        })

                    first = summarize(detail[eval_modes[0]])
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Retrieval Hit Rate", f"{first['retrieval_hit_rate']}%")
                    m2.metric("Answer Accuracy", f"{first['answer_accuracy']}%")
                    m3.metric("Refusal Accuracy", f"{first['refusal_accuracy']}%")
                    m4.metric("Correctly Grounded", f"{first['grounded_correctly']}/{first['questions']}")
                    if len(eval_modes) > 1:
                        st.markdown("**Mode comparison**")
                    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
                    for mode_val in eval_modes:
                        with st.expander(f"Per-question results — {mode_labels[mode_val]}", expanded=len(eval_modes) == 1):
                            df_rows = pd.DataFrame(detail[mode_val])
                            for col in ("Retrieval Correct", "Answer Correct", "Grounded Correctly"):
                                df_rows[col] = df_rows[col].map(lambda v: "Yes" if v else "No")
                            st.dataframe(df_rows, width="stretch", hide_index=True)

        if pipe_col is not None:
            with pipe_col:
                render_pipeline_drawer(st.session_state.active_trace)


if __name__ == "__main__":
    main()

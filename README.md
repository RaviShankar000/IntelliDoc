# IntelliDoc — Agentic AI Document Research Assistant

[![Python](https://img.shields.io/badge/Python-3.9.6-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.128.8-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19.2.8-61DAFB.svg)](https://reactjs.org/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.9-orange.svg)](https://www.trychroma.com/)
[![sentence-transformers](https://img.shields.io/badge/sentence--transformers-5.1.2-yellow.svg)](https://www.sbert.net/)
[![Deploy: Render](https://img.shields.io/badge/Backend-Render-46E3B7.svg)](https://render.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit_Cloud-FF4B4B.svg)](https://intellidoc-nw7kkgebbtrgtz82kr6sbq.streamlit.app/)
[![Deploy: Vercel](https://img.shields.io/badge/Frontend-Vercel-black.svg)](https://vercel.com/)

> **Streamlit Dataset Chatbot:** [https://intellidoc-nw7kkgebbtrgtz82kr6sbq.streamlit.app](https://intellidoc-nw7kkgebbtrgtz82kr6sbq.streamlit.app/)  
> **React App:** [https://intellidoc-rag.vercel.app](https://intellidoc-rag.vercel.app)  
> **Backend API:** [https://intellidoc-api-pjgu.onrender.com](https://intellidoc-api-pjgu.onrender.com) · **API Docs:** [https://intellidoc-api-pjgu.onrender.com/docs](https://intellidoc-api-pjgu.onrender.com/docs)  
> *Hosted on free tiers: if the app has been idle, the first request can take ~1 minute while the server wakes up.*

---

**IntelliDoc** is a production-deployed, full-stack **Agentic RAG (Retrieval-Augmented Generation)** system for deep research, factual document extraction, and multi-step reasoning over PDF documents. It is built entirely from scratch without LangChain or the LangGraph library — every component (hybrid retrieval, RRF fusion, cross-encoder reranking, relevance gate, agentic orchestration, grounding verifier) is a custom Python implementation.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Technology Stack](#2-technology-stack)
3. [System Architecture](#3-system-architecture)
4. [Retrieval Modes](#4-retrieval-modes)
5. [Document Ingestion Pipeline](#5-document-ingestion-pipeline)
6. [Hybrid Retrieval Pipeline](#6-hybrid-retrieval-pipeline)
7. [Cross-Encoder Reranking](#7-cross-encoder-reranking)
8. [Relevance Gate & Grounding System](#8-relevance-gate--grounding-system)
9. [Agentic RAG Workflow](#9-agentic-rag-workflow)
10. [LLM & Answer Generation](#10-llm--answer-generation)
11. [Citation System](#11-citation-system)
12. [Document Scoping & Filtering](#12-document-scoping--filtering)
13. [Document Lifecycle & Cleanup](#13-document-lifecycle--cleanup)
14. [API Endpoints](#14-api-endpoints)
- [Screenshots & Test Report](#screenshots)
15. [Benchmark Results](#15-benchmark-results)
16. [Project Structure](#16-project-structure)
17. [Installation & Local Setup](#17-installation--local-setup)
18. [Environment Variables](#18-environment-variables)
19. [Running Tests](#19-running-tests)
20. [Deployment](#20-deployment)
21. [Configuration Reference](#21-configuration-reference)
22. [Known Limitations](#22-known-limitations)

---

## 1. Project Overview

IntelliDoc solves a fundamental problem with naive RAG systems: **top-K retrieval ≠ relevant evidence**. Most chatbot systems retrieve the top-K closest vectors and blindly send them to an LLM, causing hallucinations, cross-document contamination, and irrelevant answers.

IntelliDoc addresses this with:

- **Hybrid retrieval** — dense semantic search (ChromaDB) + sparse keyword search (BM25Okapi) fused via Reciprocal Rank Fusion
- **Neural reranking** — cross-encoder model re-scores each (query, chunk) pair jointly
- **Calibrated relevance gate** — cross-encoder competes each candidate against a fixed irrelevant control passage; only chunks that beat the control by a calibrated margin are accepted
- **Two-stage grounding verification** — pre-LLM gate + post-generation claim verifier that checks for cross-document contamination and numeric discrepancies
- **Agentic orchestration** — 7-node custom Python workflow that decomposes complex queries, iteratively retrieves evidence, and verifies answers
- **5 retrieval strategies** — selectable per query: Basic RAG, Advanced RAG, Agentic RAG, Structure-Aware, RLM

---

## 2. Technology Stack

### Backend

| Component | Technology | Version (tested; `requirements.txt` sets minimums) |
|---|---|---|
| Language | Python | 3.9.6 |
| Web Framework | FastAPI | 0.128.8 |
| ASGI Server | uvicorn[standard] | ≥0.22.0 |
| Data Validation | pydantic | 2.13.4 |
| PDF Parsing | PyMuPDF (`fitz`) | 1.26.5 |
| Vector Database | ChromaDB (PersistentClient, HNSW cosine) | 1.5.9 |
| Embedding Library | sentence-transformers | 5.1.2 |
| Embedding Model | `all-MiniLM-L6-v2` (384-dim, CPU) | HuggingFace Hub |
| ML Framework | PyTorch | 2.8.0 |
| BM25 Engine | rank-bm25 (`BM25Okapi`) | 0.2.2 |
| Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | HuggingFace Hub |
| LLM Gateway | OpenRouter API | REST |
| Default LLM | `LLM_PROVIDER=auto`: Groq `openai/gpt-oss-120b` if `GROQ_API_KEY` is set, else OpenRouter `meta-llama/llama-3.3-70b-instruct`, else Hugging Face, else offline extractive fallback | Groq / OpenRouter / HF / Ollama |
| HTTP Client | httpx | 0.28.1 |
| Environment | python-dotenv | ≥1.0.0 |
| Testing | pytest | ≥7.4.0 |

### Frontend

| Component | Technology | Version (tested; `requirements.txt` sets minimums) |
|---|---|---|
| UI Framework | React | 19.2.8 |
| Build Tool | Vite | 8.2.2 |
| Styling | TailwindCSS | 4.3.3 |
| Icons | lucide-react | ^1.35.0 |
| CSS Utilities | clsx, tailwind-merge | ^2.1.1, ^3.6.0 |

### Infrastructure

| Service | Platform |
|---|---|
| Backend hosting | Render free web service (Docker, ONNX Runtime models); Streamlit Community Cloud for the Streamlit UI |
| Frontend hosting | Vercel |
| Vector storage | ChromaDB on local disk (ephemeral on Render's free plan) |

### What is NOT used (clarification)

| Claim | Reality |
|---|---|
| LangGraph (package) | **Not installed.** The agentic workflow is a custom Python implementation using `TypedDict` state and class methods — it follows the LangGraph *pattern* but does not use the `langgraph` library. |
| LangChain | **Not used at all.** Zero `from langchain` or `import langchain` imports anywhere in the codebase. |
| Docker | Root `Dockerfile` for the hosted API (slim, PyTorch-free image) |

---

## 3. System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    UPLOAD TIME (Ingestion)                        │
│                                                                    │
│  PDF File                                                          │
│    │                                                               │
│    ▼ PyMuPDF (fitz.open → get_text("text"))                       │
│  ParsedDocument  [pages: page_number, text, headings]             │
│    │                                                               │
│    ▼ DocumentChunker (section-aware recursive, 600 chars/100 ovlp)│
│  List[DocumentChunk]  [chunk_id, document_id, page_number, text,  │
│                         section_heading, char_count]               │
│    │                                                               │
│    ├──▶ VectorStore.add_chunks()                                   │
│    │      LocalEmbedder: all-MiniLM-L6-v2, CPU, 2 threads         │
│    │      embed_batch=16, upsert_batch=50                          │
│    │      ChromaDB collection "intellidoc_chunks" (cosine HNSW)   │
│    │                                                               │
│    └──▶ BM25SearchEngine.index_chunks()                            │
│           BM25Okapi(rank-bm25) — in-memory, rebuilt per upload    │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                      QUERY TIME (Advanced RAG)                    │
│                                                                    │
│  POST /api/chat                                                    │
│    │                                                               │
│    ▼ resolve_document_filter()  [detect explicit doc names]       │
│    ▼ QueryTransformer.transform_query()  [rewrite short queries]  │
│    │                                                               │
│    ├──▶ VectorStore.search(top_k=20)  [cosine similarity]         │
│    ├──▶ BM25SearchEngine.search(top_k=20)  [BM25Okapi]           │
│    │                                                               │
│    ▼ reciprocal_rank_fusion(k=60, top_k=25)                       │
│      score = 1/(60+rank_vec) + 1/(60+rank_bm25)                   │
│                                                                    │
│    ▼ Reranker.rerank()                                             │
│      CrossEncoder: cross-encoder/ms-marco-MiniLM-L-6-v2          │
│      Pairs: [query, chunk.text]  →  CE score                       │
│      Section heading bonus: +3.5 for matching intent              │
│      Output: top_k=5 (request.top_k)                              │
│                                                                    │
│    ▼ select_relevant_evidence()  [Relevance Gate]                  │
│      Control passage CE baseline                                   │
│      4-rule acceptance: CE≥0.0 | user_scoped | entity_kw | gap≥4.7│
│      Rejected chunks → insufficient_answer() → no LLM call        │
│                                                                    │
│    ▼ ContextCompressor.compress_chunks()                           │
│      Sentence-level keyword filtering                              │
│                                                                    │
│    ▼ OpenRouterLLMClient.generate_answer()                         │
│      Claude 3.5 Sonnet | temp=0.1 | max_tokens=1000               │
│      System: 6-rule strict grounding, [N]-style citations         │
│                                                                    │
│    ▼ AnswerVerifier.verify_answer()                                │
│      Contamination check + insufficient phrase check               │
│      + numeric discrepancy check                                   │
│                                                                    │
│    ▼ ChatResponse (answer, citations, technical_details, trace)   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 4. Retrieval Modes

IntelliDoc supports 5 retrieval strategies selectable per query via `retrieval_mode`:

### Mode 1: Basic RAG (`basic_rag`)
**Pipeline:** Vector search (top-20) → cross-encoder reranking → relevance gate → LLM → verifier

Naive vector similarity search followed by reranking and grounding. No BM25, no RRF. Good baseline for simple factual questions.

---

### Mode 2: Advanced RAG (`advanced_rag`) — Default
**Pipeline:** Query transform → Vector (top-20) + BM25 (top-20) → RRF (k=60, top-25) → cross-encoder reranking → relevance gate → context compression → LLM → grounding verifier

The full 8-stage production pipeline. Combines dense semantic matching with sparse exact-term matching, then reranks, filters, and verifies before generating any answer.

**Key advantage:** BM25 catches exact token matches (error codes like `ERR-404-AUTH`, financial figures like `$150 million`, technical identifiers) that pure vector search can miss.

---

### Mode 3: Agentic RAG (`agentic_rag`)
**Pipeline:** Custom Python workflow with iterative retrieval (up to `MAX_AGENT_ITERATIONS`, default 3). Each retry adds a new query variant (keyword-only form, then individual key terms) and widens the candidate pool.

See [Section 9](#9-agentic-rag-workflow) for full details.

---

### Mode 4: Structure-Aware (`structure_aware`)
**Pipeline:** PDF heading tree construction → section node navigation → targeted chunk retrieval → rerank + relevance gate → LLM → verification

Builds a section tree from the document's headings and navigates to the section whose title shares the most content words with the question. If no heading matches, all chunks of the document are ranked instead. Works on PDFs only — when no PDF is in scope the request is answered with Advanced RAG and the trace says so.

Implemented in: `app/pageindex/structure_retriever.py` (`StructureAwareRetriever`)

---

### Mode 5: RLM Mode (`rlm_mode`)
**Pipeline (experimental):** keyword-driven context exploration → rerank + relevance gate → LLM → verification

A deterministic controller runs `search_context(term)` for each content word of the question, ranks chunks by how many terms they contain, then `slice_pages` pulls the neighbouring page of the best hit (within the same document). The controller is heuristic — the LLM does not choose the tool calls.

Implemented in: `app/rlm/context_explorer.py` (`RLMContextExplorer`)

---

## 5. Document Ingestion Pipeline

### PDF Parsing — `app/ingestion/pdf_parser.py`

```python
from app.ingestion.pdf_parser import parse_pdf
parsed = parse_pdf(Path("document.pdf"), max_pages=50)
```

- Library: **PyMuPDF** (`fitz`) v1.26.5
- Method: `page.get_text("text")` — plain text extraction, page by page
- Page limit: **50 pages maximum** per document (hard limit, raises `ValueError` if exceeded)
- Returns: `ParsedDocument` with a list of `ParsedPage(page_number, text, headings)`
- Rejected with a clear message: empty files, corrupt or password-protected PDFs, and PDFs with no text layer (scanned images; OCR is not supported)

**CSV / JSON datasets** (`app/ingestion/dataset_parser.py`): UTF-8, UTF-8 with BOM and Windows-1252 (Excel) encodings; the CSV delimiter (comma, semicolon, tab, pipe) is detected automatically. JSON must be a list of objects or a wrapper such as `{"data": [...]}`. Empty, malformed or unsupported files are rejected with a readable error shown in the UI.

**Heading detection** (`extract_headings_from_text()`):
- Standard section headings: 40 recognized headings (experience, education, skills, projects, certifications, etc.) matched case-insensitively
- Regex pattern 1: numbered sections — `^\d+(\.\d+)*\s+[A-Za-z0-9\s]+$` (e.g. `1.1 Overview`)
- Regex pattern 2: SECTION/CHAPTER markers — `^(SECTION|CHAPTER|MODULE|PART)\s+\d+.*$`
- Regex pattern 3: ALL CAPS lines 3–80 characters

---

### Chunking — `app/ingestion/chunker.py`

**Class:** `DocumentChunker(chunk_size=600, chunk_overlap=100)`

| Parameter | Production Value | Test Value |
|---|---|---|
| chunk_size | **600 characters** | 300 characters |
| chunk_overlap | **100 characters** | 50 characters |
| Unit | **Characters** (not tokens) | Characters |

**Strategy: `FIXED_SIZE` (default)**

The primary chunking strategy is section-aware and recursive:

1. Groups page text into section blocks using detected headings
2. If a section fits within `chunk_size` → single chunk (preserves coherence)
3. If a section is larger → splits at paragraph boundaries (`\n\n`), then sentence boundaries (`[.!?]\s+`)
4. Each chunk is prefixed with `[SECTION_HEADING]\n` to preserve context
5. Each chunk retains exact `page_number` and `section_heading` metadata

**Strategy: `STRUCTURE_AWARE`**  
Splits strictly on section heading boundaries. Falls back to `FIXED_SIZE` if no chunks are produced.

**Strategy: `SEMANTIC`**  
Implemented as an alias to `STRUCTURE_AWARE` in the current codebase.

**Chunk ID format:** `{document_id}_p{page_number}_c{chunk_index}`

---

## 6. Hybrid Retrieval Pipeline

### Vector Search — `app/retrieval/vector_store.py`

**Class:** `VectorStore` → `LocalEmbedder` + `chromadb.PersistentClient`

| Parameter | Value |
|---|---|
| Collection name | `intellidoc_chunks` |
| Index type | HNSW (ChromaDB default) |
| Distance metric | Cosine |
| Score formula | `score = 1.0 - cosine_distance` |
| Embedding model | `all-MiniLM-L6-v2` |
| Embedding dimension | **384** |
| Device | **CPU** (explicitly `device="cpu"`) |
| PyTorch threads | **2** (`torch.set_num_threads(2)`) |
| Embed batch size | **16** per call |
| Upsert batch size | **50** per ChromaDB transaction |
| Top-K (Advanced RAG) | **20** |
| Top-K (Agentic RAG) | **15 per sub-query** |

Metadata stored per chunk in ChromaDB:
```python
{
    "document_id": str,
    "document_name": str,
    "page_number": int,
    "section_heading": str,
    "char_count": int
}
```

**Fallback embedder:** If `sentence-transformers` fails to load, a deterministic 384-dim hash bag-of-words embedder activates to ensure the server stays online.

**Thread safety:** A module-level `threading.Lock()` (`_INDEX_LOCK`) serializes all index write operations.

---

### BM25 Search — `app/retrieval/bm25_search.py`

**Class:** `BM25SearchEngine` wrapping `rank_bm25.BM25Okapi`

| Parameter | Value |
|---|---|
| Package | rank-bm25 0.2.2 |
| Class | `BM25Okapi` |
| Tokenization | `re.findall(r'[a-zA-Z0-9\-]+', text.lower())` |
| Stopwords filtered | 37 custom domain stopwords |
| Minimum token length | 2 characters (`len(t) > 1`) |
| BM25 parameters (k1, b) | BM25Okapi defaults (not overridden) |
| Storage | **In-memory only** — rebuilt on each server startup |
| Top-K | **20** |

**Document filtering:** Before scoring, only chunks whose `document_id` is in the requested scope are considered.

---

### Reciprocal Rank Fusion — `app/retrieval/hybrid_rrf.py`

**Function:** `reciprocal_rank_fusion(vector_results, bm25_results, k=60, top_k=25)`

```
RRF_score(chunk) = 1/(60 + rank_vector) + 1/(60 + rank_bm25)
```

| Parameter | Value |
|---|---|
| k constant | **60** |
| Vector input | top-20 ranked chunks (1-indexed) |
| BM25 input | top-20 ranked chunks (1-indexed) |
| Output | top-**25** deduplicated chunks sorted by RRF score |

**Deduplication:** Double deduplication by:
1. Stable key: `(document_id, page_number, chunk_id)`
2. Normalized text hash: `f"{document_name}_p{page_number}_{hash(normalized_text)}"`

**Document scope enforcement:** Hard `assert` statements verify no out-of-scope chunks enter or leave RRF — raises `AssertionError` on violation.

---

## 7. Cross-Encoder Reranking

**Class:** `Reranker` in `app/reranking/reranker.py`

| Parameter | Value |
|---|---|
| Model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Library | `sentence_transformers.CrossEncoder` |
| Input | `[query, chunk.text]` pairs |
| Candidates in | Up to **25** (RRF output) |
| Candidates out | `top_k` from request (default **5**) |
| Section heading bonus | **+3.5** added to CE score when section heading matches query intent |

**Section intent categories and boost:**
- `projects`: project, academic project, personal project, system, built
- `technical skills`: skill, language, programming, technology, stack, tools, database, framework
- `education`: education, college, university, degree, qualification, cgpa, b.tech, academic
- `experience`: experience, internship, work, employment, company, role
- `certifications`: certification, certificate, course, training

**Fallback reranker:** If `CrossEncoder` fails to load, a term-density + exact-phrase match scorer activates using the formula:
```
score = rrf_score × 0.3 + term_density × 0.4 + exact_phrase_bonus × 0.1 + heading_bonus
```

**Deduplication inside reranker:** Before scoring, candidates are deduplicated by stable key + normalized text hash.

---

## 8. Relevance Gate & Grounding System

This is IntelliDoc's most distinctive feature — a **two-stage grounding system** implemented entirely from scratch.

### Stage 1: Pre-LLM Relevance Gate — `app/rag/relevance_gate.py`

**Key insight:** Retrieved ≠ Relevant. The top-K vector results are not necessarily related to the query.

**Mechanism:** A fixed irrelevant **control passage** is always scored by the cross-encoder alongside the retrieved candidates:

```
Control: "This unrelated control passage discusses baking sourdough bread,
           tomato gardening, and bicycle repair. It does not answer the user question."
```

Each candidate chunk must satisfy at least one of four acceptance rules:

| Rule | Condition | Purpose |
|---|---|---|
| 1 | `CE_score ≥ 0.0` | CE clearly positive — strongly relevant |
| 2 | `user_scoped = True` and (`CE ≥ -8.5` or the chunk contains the query's key terms) | User selected/named this document — relax gate, but still reject passages unrelated to the question |
| 3 | Single entity keyword match + `CE ≥ -8.0` or `gap ≥ 3.0` | Technical entity queries (LangGraph, FastAPI, etc.) |
| 4 | `CE_control_gap ≥ 4.7` AND `cosine_sim ≥ 0.38` | Beats control by significant margin with strong embedding |

**Calibrated thresholds** (documented with actual measurement examples in source):

| Constant | Value | Source Line |
|---|---|---|
| `CE_ABSOLUTE_ACCEPT` | `0.0` | `relevance_gate.py:L34` |
| `COSINE_STRONG` | `0.38` | `relevance_gate.py:L36` |
| `CE_CONTROL_GAP` | `4.7` | `relevance_gate.py:L38` |
| `COSINE_SCOPED` | `0.20` | `relevance_gate.py:L37` |

If **all** chunks fail the gate → `insufficient_answer(query)` is returned immediately. **No LLM call is made.**

---

### Stage 2: Post-Generation Answer Verifier — `app/rag/answer_verifier.py`

**Class:** `AnswerVerifier.verify_answer()`

Runs after the LLM generates its answer. Checks in order:

| Check | Trigger | Status | grounded |
|---|---|---|---|
| Cross-document chunk contamination | Any retrieved chunk belongs to unrequested document | `"Contaminated Evidence Rejected"` | False |
| Citation contamination | Any citation points to unrequested document | `"Contaminated Citation Rejected"` | False |
| Insufficient evidence phrases | 10 refusal patterns in answer text | `"Insufficient Evidence"` | False |
| No chunks available | `len(retrieved_chunks) == 0` | `"Ungrounded (No Chunks)"` | False |
| Numeric discrepancy | Numbers in answer not found in corpus | `"Partially Supported (Numeric Discrepancy)"` | True |
| All checks pass | — | `"Fully Supported"` | True |

**When `grounded=False` + "Contaminated" status:**  
The generated answer is **replaced** with `insufficient_answer()` and all citations are cleared — the potentially hallucinated response is never shown to the user.

---

### Measured Grounding Performance

From benchmark run (2026-09-17, `benchmark_intellidoc.py`):

| Metric | Result |
|---|---|
| Grounding verifier accuracy | **7/7 = 100%** on programmatic test cases |
| Off-topic query rejection rate | **5/5 = 100%** on tested unsupported queries |

---

## 9. Agentic RAG Workflow

**File:** `app/agents/langgraph_rag.py`  
**Class:** `AgenticRAGGraph`

> **Important:** This is a **custom Python implementation** inspired by LangGraph patterns. The `langgraph` package is not installed or used. State management uses Python's `TypedDict`.

### State Schema (`AgentState`)

```python
class AgentState(TypedDict):
    user_query: str          # Original user question
    transformed_query: str   # Rewritten query
    sub_queries: List[str]   # Decomposed sub-questions
    retrieved_chunks: List[DocumentChunk]
    reranked_chunks: List[DocumentChunk]
    compressed_context: List[DocumentChunk]
    answer: str
    citations: List[Citation]
    verification_status: str
    iteration_count: int
    max_iterations: int      # Fixed at 3
    is_complex: bool
    trace_steps: List[RetrievalTraceStep]
    document_ids: Optional[List[str]]
```

### Workflow Nodes

```
┌─────────────────────────────────────────────────────────────────┐
│                    AgenticRAGGraph.run()                         │
│                                                                   │
│  Initial State                                                    │
│       │                                                           │
│       ▼ Node 1: _node_analyze_query()                            │
│       Detects complexity by keywords: "compare", "difference",   │
│       "between", "reasons for", "multi-year", "q1 and q3"        │
│       or len(query.split()) > 10                                  │
│       Sets is_complex = True/False                               │
│       │                                                           │
│       ├─── [if is_complex] ──▶ Node 2: _node_decompose_query()   │
│       │    Splits on "and/versus/compare" regex                   │
│       │    Produces targeted sub-queries                          │
│       │    Fallback: [query, "Main reasons and background for q"] │
│       │                                                           │
│       ▼ ITERATION LOOP (max 3 iterations)                        │
│       │                                                           │
│       ▼ Node 3: _node_retrieve_and_rerank()                      │
│       For each sub-query:                                         │
│         VectorStore.search(top_k=15)                              │
│         BM25SearchEngine.search(top_k=15)                         │
│         reciprocal_rank_fusion(top_k=15)                          │
│       Combined pool → Reranker.rerank(top_k=6)                   │
│       Threshold: CE < -4.5 → mark irrelevant (if not scoped)     │
│       │                                                           │
│       ▼ Node 4: _node_check_context()                            │
│       sufficient = top_rerank_score > 0.4 OR len(reranked) >= 3  │
│       If not sufficient and iter < max → re-retrieve (next iter)  │
│       If sufficient or max iter reached → exit loop               │
│       │                                                           │
│       ▼ Node 5: _node_compress_context()                         │
│       ContextCompressor.compress_chunks()                         │
│       Sentence-level keyword filtering                            │
│       │                                                           │
│       ▼ Node 6: _node_generate_answer()                          │
│       OpenRouterLLMClient.generate_answer()                       │
│       Agentic system prompt: "integrate evidence across sources"  │
│       │                                                           │
│       ▼ Node 7: _node_verify_answer()                            │
│       AnswerVerifier.verify_answer()                              │
│       Clears citations if contaminated                            │
│       │                                                           │
│       ▼ ChatResponse (retrieval_mode=AGENTIC_RAG)                │
└─────────────────────────────────────────────────────────────────┘
```

| Node | Method | Lines |
|---|---|---|
| 1 | `_node_analyze_query` | L133–145 |
| 2 | `_node_decompose_query` (conditional) | L147–169 |
| 3 | `_node_retrieve_and_rerank` | L171–219 |
| 4 | `_node_check_context` | L221–234 |
| 5 | `_node_compress_context` | L236–248 |
| 6 | `_node_generate_answer` | L250–268 |
| 7 | `_node_verify_answer` | L270–294 |

---

## 10. LLM & Answer Generation

**File:** `app/llm/openrouter_client.py`  
**Class:** `OpenRouterLLMClient`

| Parameter | Value |
|---|---|
| Providers | Groq, OpenRouter, Hugging Face (API or local), Ollama — all OpenAI-compatible `/chat/completions` except Ollama |
| Default model | Chosen by `LLM_PROVIDER=auto` (Groq `openai/gpt-oss-120b` → OpenRouter `meta-llama/llama-3.3-70b-instruct` → HF → offline fallback) |
| API style | OpenAI-compatible `/chat/completions` POST |
| Temperature | **0.1** (near-deterministic) |
| Max tokens | **1000** |
| HTTP timeout | **30 seconds** |
| Configurable via | `OPENROUTER_MODEL` env var |

### System Prompt (6 rules)

1. Answer ONLY from the provided document context
2. If context doesn't contain the answer → respond with exact refusal phrase
3. If context is about a completely different topic → refuse to answer
4. Do NOT invent, extrapolate, infer, or assume any fact not in context
5. Cite every fact with bracketed source notation `[1]`, `[2]`
6. Never answer from memory

### Context Block Format

```
Source [1] AI_NATIVE_MENTOR.pdf — Page 3:
"""
[TECHNICAL SKILLS]
Python, Java, C++, React, FastAPI...
"""

Source [2] Acme_Corp_2025_Annual_Report.pdf — Page 2:
"""
[Q3 FINANCIALS]
Q3 2025 revenue was $150 million...
"""
```

### User Prompt Format

```
USER QUESTION: {query}

RELEVANT DOCUMENT CONTEXT:
{context_blocks}

YOUR ANSWER:
```

### Offline Fallback

When `OPENROUTER_API_KEY` is not set, `_fallback_grounded_synthesis()` activates. It extracts answers directly from retrieved chunks using keyword-pattern matching for common query types (projects, skills, education, revenue, errors). All answers remain strictly grounded in retrieved context.

---

## 11. Citation System

Every answer includes structured source citations:

```python
class Citation(BaseModel):
    citation_id: int          # Sequential: 1, 2, 3...
    document_id: str          # Internal UUID
    document_name: str        # Original filename
    page_number: int          # 1-indexed page from PyMuPDF
    snippet: str              # Up to 250 characters of source text
    confidence: str           # "High" (rerank_score > 0.5) or "Medium"
```

**How page numbers are preserved through the full pipeline:**

```
PDF → PyMuPDF page_idx+1 → ParsedPage.page_number
    → DocumentChunk.page_number
    → ChromaDB metadata["page_number"]
    → VectorStore.search() → DocumentChunk.page_number (int cast)
    → Reranker → ContextCompressor → LLM context block header
    → Citation.page_number
```

**Citation deduplication key:** `(document_id, page_number, normalized_snippet[:120])`  
**Citation validation:** `AnswerVerifier` checks all citation `document_id`s against the requested document scope. Citations from out-of-scope documents are rejected.

---

## 12. Document Scoping & Filtering

**Session isolation.** The frontend sends a random per-browser `X-Session-Id` header on every request. Each session only lists, queries, deletes and inspects its own uploads plus the shared sample dataset. Every chat request is scoped to that visible set before retrieval (`scope_request()` in `routes_chat.py`), so another session's documents — or stale vectors left in Chroma — can never be retrieved.

**Function:** `resolve_document_filter(query, registry)` in `app/api/routes_chat.py`

When a user asks a question, IntelliDoc detects whether the query **explicitly references a document by name** and scopes retrieval to that document.

**Matching rules:**
1. Full normalized document name is a substring of the query
2. All words of the document name appear in the query (with ≥2 content words required)
3. Natural CV/resume references: "cv" or "resume" keyword match

**When a document is explicitly scoped (`user_scoped=True`):**
- The relevance gate relaxes the cosine threshold from `0.38` to `0.20`
- The user deliberately chose this document scope, so tangential chunks are accepted

**Examples:**
- `"Skills in AI_NATIVE_MENTOR.pdf"` → scoped to `AI_NATIVE_MENTOR.pdf` ✓
- `"tell me about the 2024-25 pdf attendance"` → scoped to `2024-25.pdf` ✓
- `"What are the AI skills?"` → NOT scoped (no explicit doc name) ✓

---

## 13. Document Lifecycle & Cleanup

**File:** `app/services/cleanup_service.py`

IntelliDoc tracks document usage and automatically removes inactive documents to manage server memory (512 MB hosting limit).

| Parameter | Value | Config Key |
|---|---|---|
| Document TTL | **600 seconds** (10 minutes) | `DOCUMENT_TTL_SECONDS` |
| Cleanup check interval | **15 seconds** | `DOCUMENT_CLEANUP_INTERVAL_SECONDS` |
| Cleanup mechanism | Async worker (deletion runs in a worker thread) | `cleanup_manager.start_worker()` |
| Exempt | Shared sample dataset | — |

**Lifecycle:**
1. Document is uploaded → added to `DOCUMENT_REGISTRY` + `CHUNK_REGISTRY` → indexed in ChromaDB + BM25
2. Every successful query that uses a document → `last_used_at` is updated
3. Background thread checks every 15s → documents not accessed within 600s are removed from ChromaDB, BM25 re-indexed, `DOCUMENT_REGISTRY` and `CHUNK_REGISTRY` cleared
4. On server startup → `rehydrate_documents_from_disk()` restores previously uploaded files from disk, together with their owner session and `uploaded_at`/`last_used_at` (stored in a hidden `.{doc_id}.meta` file), so restarts do not reset the TTL. Existing vectors are reused instead of re-embedding, and vectors belonging to no restored document are pruned from Chroma.

---

## 14. API Endpoints

### Documents

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/documents/upload` | Upload one PDF, CSV or JSON file (indexed in the background) |
| `GET` | `/api/documents/status/{document_id}` | Poll indexing status |
| `GET` | `/api/documents` | List documents visible to this session |
| `DELETE` | `/api/documents/{document_id}` | Delete one of this session's documents (the shared sample returns 403) |
| `GET` | `/api/documents/{document_id}/chunks` | Get all chunks for a document |

### Chat

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat` | Submit a query (synchronous, returns full JSON) |
| `POST` | `/api/chat/stream` | Submit a query (SSE streaming with progress events) |

**Chat Request Schema:**
```json
{
    "query": "What was Q3 revenue?",
    "retrieval_mode": "advanced_rag",
    "document_ids": ["doc_uuid_1"],
    "user_scoped": false,
    "top_k": 5
}
```

**Retrieval modes:** `"basic_rag"`, `"advanced_rag"`, `"agentic_rag"`, `"structure_aware"`, `"rlm_mode"`

**Validation:** `query` is trimmed and must be 1–2000 characters; `top_k` must be 1–20 (otherwise `422`). Pure greetings, thanks and goodbyes ("hi", "thank you") get a short conversational reply with `grounding_status: "Conversational"` and skip retrieval.

### Retrieval

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/retrieval/compare` | Run all strategies and compare results side-by-side |

### Health

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check (returns connected models) |
| `GET` | `/` | Root status check |

---

## Screenshots

Captured from the Streamlit app running against `university_faq.csv` with Groq `openai/gpt-oss-120b`.

| | |
|---|---|
| **Factual question — grounded answer, citations, similarity scores**<br>![Factual answer](screenshots/02_factual_answer_with_sources.png) | **Retrieved source rows with cosine & rerank scores**<br>![Retrieved rows](screenshots/03_retrieved_source_rows.png) |
| **Paraphrased question**<br>![Paraphrased](screenshots/04_paraphrased_question.png) | **Out-of-dataset question — refused**<br>![Refusal](screenshots/05_out_of_dataset_refusal.png) |
| **Dataset cleaning stats & preview (Pandas)**<br>![Dataset](screenshots/07_dataset_cleaning_preview.png) | **Evaluation page — labelled benchmark**<br>![Evaluation](screenshots/08_evaluation_benchmark.png) |
| **Retrieval pipeline trace**<br>![Pipeline](screenshots/06_pipeline_trace.png) | **Per-question evaluation results**<br>![Per-question](screenshots/09_evaluation_per_question.png) |

### Dataset chatbot test report

[`TEST_REPORT.md`](TEST_REPORT.md) is generated by `backend/run_dataset_test_report.py`: 12 labelled questions (5 factual, 4 paraphrased, 3 out-of-dataset) with expected answer, actual answer, the FAQ row that should be retrieved, and whether the answer was correctly grounded. Latest run (Groq `openai/gpt-oss-120b`):

| Mode | Retrieval hit rate | Answer accuracy | Refusal accuracy | Correctly grounded |
|---|---:|---:|---:|---:|
| Basic RAG | 100% | 100% | 100% | 12/12 |
| Advanced RAG | 100% | 100% | 100% | 12/12 |
| Agentic RAG | 100% | 100% | 100% | 12/12 |

---

## 15. Benchmark Results

Measured with `benchmark_intellidoc.py` on **2026-09-17T14:19 IST**  
Hardware: Apple M-series, 8 cores, 8 GB RAM, **CPU only**, Python 3.9.6, PyTorch 2.8.0

### Latency (each stage of Advanced RAG, no LLM)

| Stage | Mean | Median | Min | Max | Runs |
|---|---|---|---|---|---|
| PDF parsing (10-page) | 8.652 ms | 8.647 ms | 8.593 ms | 8.725 ms | 5 |
| Chunking (10-page) | 0.134 ms | 0.133 ms | 0.128 ms | 0.143 ms | 5 |
| Query embedding (`all-MiniLM-L6-v2`) | 5.742 ms | 5.721 ms | 5.281 ms | 6.372 ms | 25 |
| ChromaDB vector search (top-20) | 0.820 ms | 0.807 ms | 0.748 ms | 1.109 ms | 25 |
| BM25 query (top-20) | 0.075 ms | 0.070 ms | 0.068 ms | 0.146 ms | 25 |
| RRF fusion | 0.228 ms | 0.221 ms | 0.217 ms | 0.268 ms | 25 |
| Cross-encoder reranking (~20 cand) | 126.477 ms | 112.921 ms | 107.719 ms | 326.593 ms | 25 |
| Relevance gate (incl. control score) | 16.648 ms | 8.570 ms | 6.520 ms | 61.477 ms | 15 |
| Context compression | 0.137 ms | 0.104 ms | 0.079 ms | 0.249 ms | 15 |
| **Total retrieval (no LLM)** | **135.141 ms** | **125.924 ms** | **122.9 ms** | **191.2 ms** | **15** |

### Throughput

| Component | Value |
|---|---|
| Embedding throughput | ~84.5 chunks/sec (CPU, 2 threads, batch=20) |
| Cross-encoder reranking | ~158.1 candidates/sec |
| Document ingestion | ~1,138 pages/sec |
| Retrieval pipeline (no LLM) | ~7.4 queries/sec |

### Bottleneck Analysis

| Stage | % of Total Retrieval Latency |
|---|---|
| Cross-encoder reranking | **80.7%** |
| Relevance gate | **12.3%** |
| Query embedding | **5.7%** |
| All other stages | ~1.3% |

### Model Cold Start (one-time)

| Model | Load Time | RAM |
|---|---|---|
| `all-MiniLM-L6-v2` | 4,203 ms | ~51 MB |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 3,813 ms | — |
| Total process RSS (all loaded + 20 chunks) | — | **263.5 MB** |

### Retrieval Quality (7-query synthetic benchmark)

Evaluated on `ACME_TEST.pdf` (4 pages, highly distinct content per page):

| Method | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Vector-only | 1.0 | 1.0 | 1.0 |
| BM25-only | 1.0 | 1.0 | 1.0 |
| Hybrid RRF | 1.0 | 1.0 | 1.0 |
| RRF + Cross-Encoder | 1.0 | 1.0 | 1.0 |

> Note: All methods score 1.0 on this simple synthetic dataset — it is designed to verify correctness, not to differentiate methods. The real value of hybrid+reranking is demonstrated qualitatively (exact keyword recall, off-topic rejection).

---

## 16. Project Structure

```
IntelliDoc/
├── README.md
├── .gitignore
│
├── backend/
│   ├── requirements.txt              # Python dependencies
│   ├── Procfile                      # Generic start command
│   ├── requirements-server.txt       # Slim, PyTorch-free deps for the Docker image
│   ├── .env.example                  # Environment variable template
│   ├── benchmark_intellidoc.py       # Standalone latency + quality benchmark
│   │
│   └── app/
│       ├── main.py                   # FastAPI app, CORS config, lifespan
│       ├── __init__.py
│       │
│       ├── config/
│       │   └── settings.py           # Pydantic Settings model, env var loading
│       │
│       ├── models/
│       │   └── schemas.py            # All Pydantic schemas (DocumentChunk, Citation, etc.)
│       │
│       ├── ingestion/
│       │   ├── pdf_parser.py         # PyMuPDF parsing + heading extraction
│       │   ├── dataset_parser.py     # Pandas CSV/JSON loader, missing/duplicate cleaning, row chunks
│       │   ├── chunker.py            # DocumentChunker (FIXED_SIZE, STRUCTURE_AWARE, SEMANTIC)
│       │   └── sample_generator.py   # Generates demo documents on startup
│       │
│       ├── retrieval/
│       │   ├── vector_store.py       # LocalEmbedder + ChromaDB VectorStore
│       │   ├── bm25_search.py        # BM25SearchEngine (BM25Okapi)
│       │   ├── hybrid_rrf.py         # reciprocal_rank_fusion()
│       │   └── context_compressor.py # ContextCompressor (sentence-level filtering)
│       │
│       ├── reranking/
│       │   └── reranker.py           # Reranker (CrossEncoder + heading bonus + fallback)
│       │
│       ├── rag/
│       │   ├── rag_pipeline.py       # RAGPipeline (run_basic_rag, run_advanced_rag)
│       │   ├── query_transformer.py  # QueryTransformer (short query rewriting)
│       │   ├── relevance_gate.py     # select_relevant_evidence() + _control_score()
│       │   └── answer_verifier.py    # AnswerVerifier (contamination + numeric checks)
│       │
│       ├── agents/
│       │   └── langgraph_rag.py      # AgenticRAGGraph (7-node custom workflow)
│       │
│       ├── llm/
│       │   └── openrouter_client.py  # Multi-provider grounded LLM client (Groq, Ollama, HF, OpenRouter)
│       │
│       ├── pageindex/
│       │   └── structure_retriever.py # StructureAwareRetriever
│       │
│       ├── rlm/
│       │   └── context_explorer.py   # RLMContextExplorer
│       ├── evaluation/
│       │   └── benchmark.py          # Labelled 12-question benchmark + retrieval/answer scoring
│       │
│       ├── api/
│       │   ├── routes_documents.py   # /api/documents endpoints + DOCUMENT_REGISTRY
│       │   ├── routes_chat.py        # /api/chat endpoints + resolve_document_filter()
│       │   └── routes_retrieval.py   # /api/retrieval/compare endpoint
│       │
│       └── services/
│           └── cleanup_service.py    # TTL-based document cleanup background thread
│
│   ├── streamlit_app.py              # Streamlit RAG Dataset Chatbot UI (chat, preview, evaluation)
│   ├── run_dataset_test_report.py    # 12-question dataset evaluation script (generates TEST_REPORT.md)
│   └── tests/
│       ├── test_dataset_rag.py       # Pandas CSV/JSON cleaning, row retrieval, Groq/Ollama, refusal tests
│       ├── test_golden_dataset.py    # 14 tests: page preservation, BM25, vector, citation, contamination
│       ├── test_document_cleanup.py  # TTL cleanup + BM25 re-index tests
│       ├── test_api.py               # Health check + API smoke tests
│       ├── test_ingestion.py         # PDF parse + chunk count tests
│       └── test_retrieval.py         # Basic retrieval smoke tests

├── frontend/
│   ├── package.json                  # React 19, Vite 8, TailwindCSS 4
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       └── ...                       # React components (Chat, Datasets, Evaluation)

├── TEST_REPORT.md                    # 12-question evaluation report (Factual, Paraphrased, Out-of-Dataset)
├── screenshots/                      # Screenshots of the working Streamlit chatbot
└── data/
    ├── datasets/
    │   └── university_faq.csv        # Sample University FAQ CSV dataset (cleaned via Pandas)
    ├── chroma/                       # ChromaDB persistent storage
    └── uploads/                      # Uploaded PDF/CSV/JSON files
```

---

## 17. Installation & Local Setup

### Prerequisites

- Python 3.9+ (tested on 3.9.6)
- Node.js 18+
- ~500 MB disk space (models downloaded on first run)

### 1. Clone Repository

```bash
git clone https://github.com/RaviShankar000/IntelliDoc.git
cd IntelliDoc
```

### 2. Backend Setup

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

First run downloads `all-MiniLM-L6-v2` (~91 MB) and `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB) from HuggingFace Hub.

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` with your values (see [Section 18](#18-environment-variables)).

### 4. Start Streamlit Dataset Chatbot UI (Recommended for Dataset RAG)

```bash
# From backend/ directory
source venv/bin/activate
streamlit run streamlit_app.py
```

The Streamlit UI launches at `http://localhost:8501` with:
- Pre-loaded `data/datasets/university_faq.csv` (cleaned with Pandas) + upload-your-own `.csv` / `.json` / `.pdf`
- Multiple open-weight LLM options (Groq Llama 3.3 / GPT-OSS, Ollama, Hugging Face, OpenRouter)
- Retrieved source rows, cosine similarity scores, source citations, conversation history, and an Evaluation tab
- Evaluation tab: runs the labelled 12-question benchmark (`app/evaluation/benchmark.py`) in one or more retrieval modes and reports retrieval hit rate, MRR, answer accuracy, refusal accuracy and grounding

The dark theme is pinned in `backend/.streamlit/config.toml`, so run `streamlit` from the `backend/` directory.

### Regenerate the test report

```bash
# From backend/ directory — uses the LLM configured in backend/.env (e.g. GROQ_API_KEY)
python run_dataset_test_report.py   # writes ../TEST_REPORT.md
```

LLM calls that hit a rate limit (HTTP 429) or a transient 5xx are retried up to 3 times, waiting as long as the provider asks. If an answer still has to come from the offline fallback, the report says so.

### 5. Start FastAPI Backend + React Frontend (Optional Full-Stack Mode)

```bash
# Terminal 1 — from backend/ directory
source venv/bin/activate
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend starts at `http://localhost:8000`. API docs at `http://localhost:8000/docs`.

```bash
# Terminal 2 — from project root
cd frontend
npm install
npm run dev
```

Frontend starts at `http://localhost:5173`.

---

## 18. Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `LLM_PROVIDER` | No | `auto` | `groq`, `ollama`, `huggingface`, `openrouter`, or `auto` |
| `GROQ_API_KEY` | Recommended (for Groq) | `""` | Groq API key for Llama / GPT-OSS open-weight models |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq model ID (e.g. `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |
| `OLLAMA_BASE_URL` | No | `http://localhost:11434` | Local Ollama server URL |
| `OLLAMA_MODEL` | No | `llama3.2` | Local Ollama model name |
| `HF_API_KEY` | No | `""` | Hugging Face Inference API token |
| `HF_MODEL` | No | `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face model ID |
| `OPENROUTER_API_KEY` | Optional | `""` | OpenRouter API key. Without any API key, offline grounded fallback activates. |
| `OPENROUTER_MODEL` | No | `meta-llama/llama-3.3-70b-instruct` | LLM model string sent to OpenRouter |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | OpenRouter endpoint |
| `EMBEDDING_MODEL` | No | `all-MiniLM-L6-v2` | HuggingFace embedding model name |
| `CHROMA_PERSIST_DIR` | No | `../data/chroma` | Path to ChromaDB storage directory |
| `UPLOAD_DIR` | No | `../data/uploads` | Path to uploaded PDF storage directory |
| `CHUNK_SIZE` | No | `600` | Chunk size in characters |
| `CHUNK_OVERLAP` | No | `100` | Chunk overlap in characters |
| `DEFAULT_TOP_K` | No | `20` | Default top-K for vector/BM25 search |
| `RERANK_TOP_K` | No | `5` | Number of chunks to keep after reranking |
| `DOCUMENT_TTL_SECONDS` | No | `600` | Seconds before an unused document expires |
| `DOCUMENT_CLEANUP_INTERVAL_SECONDS` | No | `15` | Cleanup check frequency |
| `DEBUG_MODE` | No | `false` | Enables detailed console logging (prints queries and document snippets — keep off in production) |
| `MAX_AGENT_ITERATIONS` | No | `3` | Max retrieval passes in Agentic RAG |
| `GATE_CE_ACCEPT`, `GATE_CE_SCOPED_MIN`, `GATE_CE_ENTITY_MIN`, `GATE_COSINE_STRONG`, `GATE_COSINE_SCOPED`, `GATE_CONTROL_GAP` | No | `0.0`, `-8.5`, `-8.0`, `0.38`, `0.20`, `4.7` | Relevance-gate thresholds (see Section 8). Calibrated on a small labelled set — recalibrate for your documents |
| `ALLOWED_ORIGIN_REGEX` | No | `https://intellidoc[a-z0-9-]*\.vercel\.app` | Regex of extra CORS origins (Vercel preview URLs) |
| `AUTO_LOAD_SAMPLE_DATASET` | No | `true` | Load the shared University FAQ dataset at startup |
| `FRONTEND_URL` | No | `""` | Comma-separated additional CORS origins |

---

## 19. Running Tests

```bash
cd backend
source venv/bin/activate
PYTHONPATH=. pytest tests/ -v
```

Tests run against a temporary Chroma/upload directory (`tests/conftest.py`) and the offline extractive LLM fallback, so they never touch `data/` or call a paid API. Set `INTELLIDOC_TEST_LIVE_LLM=1` to use the providers from `.env`.

### Test Coverage

| File | Tests | Coverage |
|---|---|---|
| `test_golden_dataset.py` | 14 functions | PDF parsing + page preservation, BM25 exact keyword lookup, vector semantic matching, hallucination control (unknown year), citation page accuracy, document resolution, cross-document contamination, grounding verifier, scoped retrieval (vector/BM25/RRF/reranking separately) |
| `test_document_cleanup.py` | Multiple | TTL-based document expiry, BM25 re-index after cleanup, chunk registry cleanup |
| `test_api.py` | ~2 | Health endpoint, basic API smoke test |
| `test_ingestion.py` | ~2 | PDF parse, chunk count |
| `test_retrieval.py` | ~2 | Basic retrieval smoke test |
| `test_evaluation.py` | 3 | Benchmark labels match dataset rows, offline benchmark scoring, fact matching tolerant of LLM formatting |
| `test_fixes.py` | 22 | Session isolation, filename sanitising, upload robustness (encodings, delimiters, corrupt/empty/scanned files, readable errors), query validation, greetings, follow-up-only query rewriting, scoped keyword evidence, Structure-Aware CSV fallback and section navigation, RLM keyword exploration, vector pruning, restart rehydration (ownership, TTL, vector reuse), citation numbering, thread-local LLM state, BM25 concurrent re-indexing, agentic re-planning, LLM rate-limit retry |

### Test Dataset

The golden test dataset (`ACME_TEST.pdf`) is generated programmatically inside `test_golden_dataset.py` using PyMuPDF:

| Page | Content |
|---|---|
| 1 | SECTION 1: COMPANY OVERVIEW — ACME founded 2010 |
| 2 | SECTION 2: Q1 FINANCIALS — $100 million |
| 3 | SECTION 3: Q3 FINANCIALS — $150 million |
| 4 | SECTION 4: TECHNICAL SPECIFICATIONS — ERR-404-AUTH |

---

## 20. Deployment

### Backend — Render (Docker)

The API runs on Render's free web service from the root [`Dockerfile`](Dockerfile), described by [`render.yaml`](render.yaml) (one-click: `https://render.com/deploy?repo=https://github.com/RaviShankar000/IntelliDoc`; Render asks for `GROQ_API_KEY`). The image is built from the repository root so the bundled dataset in `data/datasets/` ships with it.

**512 MB RAM.** With PyTorch the API peaked at ~505 MB and was killed on its first chat. The image therefore installs [`backend/requirements-server.txt`](backend/requirements-server.txt) (no PyTorch / sentence-transformers) and runs both models on **ONNX Runtime** ([`app/retrieval/onnx_models.py`](backend/app/retrieval/onnx_models.py)):

| Setting | Value | Why |
|---|---|---|
| `MODEL_BACKEND` | `onnx` | Same published weights (`onnx/` export in each model repo); full-precision ONNX matches sentence-transformers to < 1e-5 (`tests/test_onnx_models.py`) |
| `ONNX_MODEL_FILE` | `onnx/model_quint8_avx2.onnx` | Official 8-bit export: ~85 MB less RAM. On the 12-question benchmark every question keeps its grounding status and expected source row; two questions drop one marginal extra supporting row |
| `ONNX_THREADS` / `MALLOC_ARENA_MAX` | `1` / `2` | Fewer per-thread buffers and glibc arenas |

Measured without PyTorch: ~310 MB after indexing the sample dataset plus a PDF and answering 14 questions. Both models are downloaded at build time. Inference batches are small (8 texts / 4 pairs) because attention buffers grow with batch × tokens².

Local development and the Streamlit app keep the PyTorch path (`requirements.txt`, `MODEL_BACKEND=auto`).

**Health check:** `GET /api/health`. **Storage:** the free plan has no persistent disk, so uploads last until the instance restarts (and `DOCUMENT_TTL_SECONDS`, 1 hour on Render).

The repo also keeps a root `railway.toml` (Nixpacks) for Railway, which needs a paid plan.

### Streamlit — Streamlit Community Cloud

`backend/streamlit_app.py` deployed from this repo (Python 3.11). Root-level `.streamlit/config.toml` pins the dark theme. API keys go in the app's **Secrets** (`GROQ_API_KEY = "..."`); the app copies them into the environment at startup.

### Frontend — Vercel

The React frontend is deployed on Vercel. The backend URL is configured via an environment variable in the Vercel dashboard.

**CORS origins** configured in backend (`app/main.py`):
- `https://intellidoc-rag.vercel.app`
- `https://*.vercel.app` (regex wildcard)
- `http://localhost:5173`, `http://localhost:3000` (local dev)
- Additional origins via `FRONTEND_URL` env var

---

## 21. Configuration Reference

### Advanced RAG Pipeline Parameters

| Parameter | Value | Configured In |
|---|---|---|
| Vector top-K | 20 | `rag_pipeline.py:L164` |
| BM25 top-K | 20 | `rag_pipeline.py:L179` |
| RRF k constant | 60 | `hybrid_rrf.py:L12` |
| RRF output top-K | 25 | `rag_pipeline.py:L196` |
| Reranker output top-K | 5 (from `ChatRequest.top_k`) | `models/schemas.py:L83` |
| Section heading score boost | +3.5 | `reranker.py:L66` |
| CE absolute accept threshold | 0.0 | `relevance_gate.py:L34` |
| CE control gap threshold | 4.7 | `relevance_gate.py:L38` |
| Cosine strong threshold | 0.38 | `relevance_gate.py:L36` |
| Cosine scoped threshold | 0.20 | `relevance_gate.py:L37` |

### LLM Parameters

| Parameter | Value | Configured In |
|---|---|---|
| Temperature | 0.1 | `openrouter_client.py:L85` |
| Max tokens | 1000 | `openrouter_client.py:L86` |
| HTTP timeout | 30s | `openrouter_client.py:L89` |
| Citation snippet length | 250 chars | `openrouter_client.py:L49` |

### Agentic RAG Parameters

| Parameter | Value | Configured In |
|---|---|---|
| Max iterations | 3 | `langgraph_rag.py:L66`, `settings.py:L48` |
| Agentic vector top-K | 15 per sub-query | `langgraph_rag.py:L175` |
| Agentic BM25 top-K | 15 per sub-query | `langgraph_rag.py:L176` |
| Agentic RRF top-K | 15 per sub-query | `langgraph_rag.py:L178` |
| Agentic rerank top-K | 6 | `langgraph_rag.py:L194` |
| Context sufficiency threshold | top CE score ≥ `GATE_CE_ACCEPT` (fallback scorer: > 0.4) OR ≥ 2 accepted chunks | `langgraph_rag.py` (`_node_check_context`) |
| Irrelevance threshold (no scope) | CE < -4.5 | `langgraph_rag.py:L203` |

---

## 22. Known Limitations

| Limitation | Detail |
|---|---|
| **50-page limit** | Documents exceeding 50 pages are rejected at upload time (`pdf_parser.py:L72-74`) |
| **Image-only PDFs** | PyMuPDF `get_text("text")` extracts text only — scanned/image PDFs with no text layer are rejected at upload (no OCR) |
| **BM25 not persistent** | BM25 index is in-memory and is rebuilt from `CHUNK_REGISTRY` on each server startup. Documents not rehydrated from disk will not be in BM25. |
| **LLM latency** | LLM round-trip not measured in the local benchmark — production latency depends on the provider (Groq / OpenRouter / HF) |
| **Per-browser sessions, not accounts** | Each browser gets a random `X-Session-Id` (stored in `localStorage`) and only sees its own uploads plus the shared sample dataset. This is isolation, not authentication: anyone who obtains a session id can use it. Clients without the header share a `public` session |
| **Legacy uploads** | Files in `data/uploads/` without an ownership record (`.{doc_id}.meta`, written since session support) are restored as hidden and expire through the normal TTL |
| **No NDCG / MAP** | Retrieval is evaluated with hit rate and MRR (12 labelled dataset questions, `app/evaluation/benchmark.py`) and Recall@K on a synthetic 4-page PDF — graded relevance metrics are not computed |
| **Concurrent uploads** | A module-level lock serializes embedding writes to prevent RAM spikes, which may cause queuing under concurrent uploads |
| **512 MB RAM (free hosting)** | The hosted API uses ONNX Runtime and 8-bit models (~310 MB measured). Very large documents or many concurrent users may approach the limit. |
| **Embedding model version not pinned** | `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` are loaded from HuggingFace Hub at runtime without version pinning |

---

## License & Author

Built as an enterprise-grade AI/ML portfolio project demonstrating:
- Production RAG system design from scratch
- Custom hybrid retrieval (dense + sparse + fusion)
- Custom neural relevance gate with calibrated CE thresholds
- Custom 7-node agentic orchestration workflow
- Full-stack deployment on Render (Docker) + Vercel, Streamlit UI on Streamlit Community Cloud

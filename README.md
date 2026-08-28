# IntelliDoc — Agentic AI Document Research Assistant

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18+-61DAFB.svg)](https://reactjs.org/)
[![LangChain](https://img.shields.io/badge/LangChain-Enabled-green.svg)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-purple.svg)](https://langchain-ai.github.io/langgraph/)

**IntelliDoc** is a production-grade, full-stack **Agentic RAG (Retrieval-Augmented Generation)** system designed for deep research, factual document extraction, and multi-step reasoning across complex multi-page PDF documents (annual reports, technical manuals, financial statements, research papers).

Unlike naive PDF chatbots that blindly embed text and feed noisy chunks to an LLM, IntelliDoc implements a multi-stage **Advanced RAG** pipeline alongside **LangGraph Agentic Workflows**, **Hybrid RRF Search**, **Cross-Encoder Reranking**, **Contextual Compression**, **PageIndex-Style Structure Navigation**, and safe **RLM-Style Large Context Exploration**.

---

## Technical Highlights & Architecture

```mermaid
flowchart TD
    U[User / Technical Interviewer] --> F[React + Vite Frontend]
    F --> B[FastAPI Backend REST & SSE Streaming]
    
    subgraph Controller [LangGraph State Controller]
        B --> G{Selected Strategy Mode}
        G -->|Basic RAG| BR[Direct Vector Search -> LLM]
        G -->|Advanced RAG| AR[Query Transform -> Hybrid RRF -> Reranker -> Compressor -> LLM -> Verifier]
        G -->|Agentic RAG| LG[LangGraph Loop: Query Analysis -> Sub-Queries -> Tool Loop -> Rerank -> Verify]
        G -->|Structure-Aware| PA[PageIndex TOC/Heading Parser -> Node Navigation -> Targeted Chunk LLM]
        G -->|RLM Mode| RLM[Sandboxed Root LLM -> Context Inspection Tools -> Sub-LLM -> Synthesis]
    end

    subgraph Hybrid Retrieval Pipeline [Dual Engine]
        AR --> V[ChromaDB Vector Store]
        AR --> BM[BM25 Keyword Engine]
        V --> RRF[Reciprocal Rank Fusion RRF]
        BM --> RRF
        RRF --> RERANK[Cross-Encoder Reranker]
        RERANK --> COMPRESS[Sentence Context Compressor]
    end

    COMPRESS --> LLM[OpenRouter API / Grounded Fallback]
    LLM --> VER[Source Grounding Verifier]
    VER --> OUT[Final Answer + Source Citations + Execution Trace]
    OUT --> F
```

---

## 5 Retrieval Strategies Demystified

### 1. Basic RAG (Naive Vector Search)
- **Pipeline**: User Query $\rightarrow$ Dense Vector Similarity Search (ChromaDB) $\rightarrow$ LLM $\rightarrow$ Answer.
- **Use Case**: Simple factual lookup across uniform text paragraphs.

### 2. Advanced RAG (Production Hybrid Search)
- **Pipeline**: Query Transformation $\rightarrow$ Dense Vector + Sparse BM25 Keyword Search $\rightarrow$ Reciprocal Rank Fusion (RRF) $\rightarrow$ Cross-Encoder Reranking $\rightarrow$ Contextual Sentence Compression $\rightarrow$ LLM $\rightarrow$ Claim Verification.
- **Why it wins**: Resolves exact term lookups (e.g. error codes like `ERR-404-AUTH` or financial numbers) using BM25 while retaining semantic meaning via ChromaDB vectors.

### 3. Agentic RAG (LangGraph Stateful Orchestration)

```mermaid
flowchart TD
    START([User Query]) --> AQ[Analyze Query Complexity]
    AQ -->|Complex / Multi-part| DQ[Decompose into Sub-queries]
    AQ -->|Single-part| RR[Retrieve & Rerank Evidence]
    DQ --> RR
    RR --> SC{Sufficient Context?}
    SC -->|No & Iterations < Max| DQ
    SC -->|Yes| CC[Contextual Compression]
    CC --> GA[Synthesize Answer with Citations]
    GA --> VA{Verify Claims}
    VA -->|Passed| END([Return Answer + Citations])
```

- **LangGraph Nodes**:
  - `analyze_query`: Identifies multi-part/comparative questions (e.g. "Compare Q1 and Q3 revenue and reasons").
  - `decompose_query`: Breaks query into targeted sub-questions.
  - `retrieve_and_rerank`: Runs hybrid retrieval per sub-query.
  - `check_sufficiency`: Evaluates if retrieved evidence covers all sub-questions.
  - `generate_answer`: Synthesizes unified response with inline bracketed citations `[1]`, `[2]`.
  - `verify_answer`: Validates claim grounding against source chunks.

### 4. PageIndex-Style Structure-Aware Retrieval

```mermaid
flowchart LR
    PDF[PDF File] --> TOC[Extract Headings / TOC Tree]
    TOC --> NAV[Navigate Hierarchy: Document -> Section -> Page Node]
    NAV --> SCOPE[Targeted Chunk Retrieval]
    SCOPE --> LLM[LLM Response]
```

- Build a hierarchical section tree (`Document` $\rightarrow$ `Executive Summary` $\rightarrow$ `Financial Breakdown`).
- Navigates directly to the target section node before reading chunks, preventing irrelevant page bleed in long structured manuals.

### 5. RLM-Style Large Context Exploration Mode

```mermaid
flowchart TD
    Q[User Question] --> RLLM[Root LLM Controller]
    RLLM --> TOOL1[call search_context]
    RLLM --> TOOL2[call slice_pages]
    TOOL1 --> SANDBOX[Sandboxed Context Inspection Window]
    TOOL2 --> SANDBOX
    SANDBOX --> SLLM[Sub-LLM / Synthesis]
    SLLM --> ANS[Final Response]
```

- **Concept**: Instead of blindly stuffing hundreds of thousands of tokens into a context window, the model actively inspects, slices, and searches an external context sandbox using tool calls (`search_context`, `slice_pages`).

---

## Technology Stack & Core Responsibilities

| Layer | Technology | Role & Key Responsibilities |
| :--- | :--- | :--- |
| **Frontend** | React, Vite, Tailwind CSS, Lucide Icons | Responsive UI with real-time progress, live execution trace right panel, citation modals, and comparative testing lab. |
| **Backend** | Python 3.9+, FastAPI, Uvicorn, Pydantic | REST & SSE Streaming API endpoints, PDF ingestion pipeline, modular RAG & agent orchestration. |
| **AI Framework** | LangChain & LangGraph | Reusable document loaders, text splitters, prompt templates, and stateful agent graph execution (`StateGraph`). |
| **LLM Gateway** | OpenRouter API | Configurable LLM gateway (`anthropic/claude-3.5-sonnet`, `meta-llama/llama-3.3-70b-instruct`) with zero hardcoded keys. Includes offline grounded fallback. |
| **Vector DB** | ChromaDB | Persistent local vector store with HNSW cosine index storing embeddings + document metadata. |
| **Keyword Search**| Rank-BM25 | BM25Okapi sparse retriever for exact term, acronym, and numeric code lookups. |
| **Rank Fusion** | Reciprocal Rank Fusion (RRF) | Merges dense vector ranks and sparse BM25 ranks: $RRF(d) = \sum \frac{1}{60 + rank(d)}$. |
| **Reranking** | Cross-Encoder Scorer | Joint $(Query, Chunk)$ relevance scoring using cross-encoder models. |
| **PDF Processing** | PyMuPDF (`fitz`) | High-speed layout-aware PDF text, page number, and heading hierarchy extraction. |

---

## Installation & Setup Guide

### 1. Clone & Prerequisites
Ensure Python 3.9+ and Node.js v18+ are installed.

```bash
git clone https://github.com/your-username/intellidoc.git
cd intellidoc
```

### 2. Backend Setup
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### Configure Environment Variables (`backend/.env`)
Copy `.env.example` to `.env`:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=anthropic/claude-3.5-sonnet
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=../data/chroma
UPLOAD_DIR=../data/uploads
```

### 3. Running Backend Server
```bash
# From backend/ directory
source venv/bin/activate
PYTHONPATH=. uvicorn app.main:app --port 8000 --reload
```
*Note: On initial boot, backend automatically creates and indexes sample document `Acme_Corp_2025_Annual_Report.pdf`!*

### 4. Frontend Setup & Launch
Open a new terminal tab:
```bash
cd frontend
npm install
npm run dev
```
Navigate to `http://localhost:5173`.

---

## 5-Minute Technical Interview Demonstration Script

### Step 1: Immediate Out-of-the-Box Setup (0:00 - 0:45)
- Open `http://localhost:5173`. Show that `Acme_Corp_2025_Annual_Report.pdf` (4 pages, 20+ chunks) is already indexed.
- Explain: *"IntelliDoc initializes with a realistic sample annual report featuring financial tables, technology roadmaps, and error codes."*

### Step 2: Demonstrating Advanced RAG & Citation Grounding (0:45 - 2:00)
- Select **Advanced RAG** mode.
- Ask: `"What was the company's Q3 revenue and what were the main reasons for the change?"`
- Point out the AI response:
  - Exact financial figures ($126.4M vs $96.8M in 2024).
  - Click citation `[1] Acme_Corp_2025_Annual_Report.pdf — Page 2`.
  - Expand the **Retrieval Trace** right panel: Show the step-by-step transformation, Vector (20) vs BM25 (20) fusion via RRF, top rerank scores, sentence compression, and claim verification status.

### Step 3: Demonstrating LangGraph Agentic RAG for Complex Queries (2:00 - 3:30)
- Select **Agentic RAG** mode.
- Ask a multi-part complex question: `"Compare Q1 and Q3 revenue for 2025 and explain growth drivers for both."`
- Observe in **Retrieval Trace**:
  - LangGraph node `analyze_query` flags `is_complex = True`.
  - `decompose_query` generates sub-queries (`Details on Q1 revenue`, `Details on Q3 revenue`).
  - Multi-step iterative tool retrieval loop aggregates evidence across sub-queries and verifies grounding.

### Step 4: Comparative Strategy Lab (3:30 - 4:30)
- Click **Compare Strategies** in the left sidebar.
- Click **Run Comparative Benchmark**.
- Show side-by-side comparative cards (Basic RAG vs Advanced RAG vs Agentic RAG).
- Highlight how Naive Vector RAG misses exact keyword context, whereas Hybrid RRF + Reranking captures exact terms and verifies facts.

### Step 5: Advanced Modes Overview (4:30 - 5:00)
- Show **Structure-Aware (PageIndex)** mode: Navigate PDF Table of Contents tree.
- Show **RLM Mode**: Explain active context exploration via sandboxed tool calls (`search_context`, `slice_pages`).

---

## Verification & Test Suite

Run the full automated pytest suite:
```bash
cd backend
source venv/bin/activate
PYTHONPATH=. pytest tests/ -v
```

Tests cover PDF parsing, page preservation, ChromaDB vector queries, BM25 keyword matching, RRF rank fusion, cross-encoder reranking, context compression, and FastAPI REST endpoints.

---

## License & Author
Built as an enterprise-grade AI/ML portfolio project by Senior AI/Full-Stack Engineer.

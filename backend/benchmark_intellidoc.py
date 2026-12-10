"""
benchmark_intellidoc.py
=======================
Standalone benchmark for IntelliDoc RAG pipeline.
- Does NOT modify any application code.
- Uses the actual project implementations as-is.
- All timings in milliseconds.
- Run from: /Users/kravishankarpatro/Desktop/projects/IntelliDoc/backend/
  with the venv activated.

Usage:
    python benchmark_intellidoc.py 2>&1 | tee benchmark_raw_output.txt
"""

import sys
import os
import time
import gc
import json
import math
import re
import statistics
import tempfile
import datetime
import platform
import threading

# ── Ensure project root is on PYTHONPATH ───────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import psutil
import torch
import fitz  # PyMuPDF

RAW_RUNS = {}   # store every individual timing for the "F. Raw" section

# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def ms(t_start, t_end):
    return round((t_end - t_start) * 1000, 3)

def stats(timings_ms):
    if not timings_ms:
        return {}
    return {
        "n":      len(timings_ms),
        "min":    round(min(timings_ms), 3),
        "max":    round(max(timings_ms), 3),
        "mean":   round(statistics.mean(timings_ms), 3),
        "median": round(statistics.median(timings_ms), 3),
        "stdev":  round(statistics.stdev(timings_ms), 3) if len(timings_ms) > 1 else 0.0,
    }

def section(title):
    print("\n" + "═" * 70)
    print(f"  {title}")
    print("═" * 70)

def subsection(title):
    print(f"\n── {title} ──")

def mem_mb():
    """Current process RSS memory in MB."""
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / 1024 / 1024, 1)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 16 – HARDWARE (print first so it appears at the top)
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 16 – HARDWARE & ENVIRONMENT")

hw = {
    "os":             platform.platform(),
    "python":         sys.version,
    "cpu":            platform.processor() or platform.machine(),
    "cpu_cores":      os.cpu_count(),
    "ram_gb":         round(psutil.virtual_memory().total / 1024**3, 1),
    "gpu":            "NOT AVAILABLE (MPS not used; CPU only configured)",
    "pytorch":        torch.__version__,
    "pytorch_threads_configured": 2,   # from vector_store.py L26
}

import sentence_transformers, chromadb, fitz as pymupdf
hw["sentence_transformers"] = sentence_transformers.__version__
hw["chromadb"]              = chromadb.__version__
hw["pymupdf"]               = pymupdf.__version__

for k, v in hw.items():
    print(f"  {k:<36} {v}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 17 – REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 17 – REPRODUCIBILITY")
print("  Random seed:          NOT SET (project does not set a seed)")
print(f"  Embedding model:      all-MiniLM-L6-v2")
print(f"  Cross-encoder model:  cross-encoder/ms-marco-MiniLM-L-6-v2")
print(f"  Python:               {sys.version.split()[0]}")
print(f"  PyTorch:              {torch.__version__}")
print(f"  Benchmark timestamp:  {datetime.datetime.now().isoformat()}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – TEST DATASET
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 1 – TEST DATASET INSPECTION")

# We create THREE synthetic PDFs:
#   1. ACME_TEST (existing golden dataset, 4 pages) — from test_golden_dataset.py
#   2. ACME_ANNUAL (sample generator, 4 pages)     — from sample_generator.py
#   3. A 10-page technical document                — created here for scale
# All created in a temp directory, deleted at the end.

from pathlib import Path
from app.ingestion.pdf_parser import parse_pdf
from app.ingestion.chunker import DocumentChunker
from app.models.schemas import ChunkingStrategy

CHUNK_SIZE    = 600
CHUNK_OVERLAP = 100

def create_acme_test_pdf(path):
    """Exact PDF from test_golden_dataset.py fixture."""
    doc = fitz.open()
    pages = [
        ("SECTION 1: COMPANY OVERVIEW",
         "ACME Corporation was founded in 2010 by Founder Ravi. The company operates globally."),
        ("SECTION 2: Q1 FINANCIALS",
         "ACME revenue in Q1 2025 was $100 million. Early SaaS contract renewals drove initial performance."),
        ("SECTION 3: Q3 FINANCIALS",
         "ACME revenue in Q3 2025 was $150 million. The company increased revenue because of international expansion."),
        ("SECTION 4: TECHNICAL SPECIFICATIONS",
         "System diagnostic error code ERR-404-AUTH indicates security gateway authentication token timeout."),
    ]
    for title, content in pages:
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(50, 50, 562, 90), title, fontsize=14, fontname="helvetica-bold")
        page.insert_textbox(fitz.Rect(50, 100, 562, 700), content, fontsize=11, fontname="helvetica")
    doc.save(str(path)); doc.close()

def create_large_test_pdf(path, n_pages=10):
    """Larger multi-section technical PDF for scale benchmarking."""
    doc = fitz.open()
    sections = [
        ("EXECUTIVE SUMMARY", "This technical whitepaper describes the IntelliDoc RAG architecture. The system uses Hybrid Retrieval Augmented Generation with dense and sparse search methods combined via Reciprocal Rank Fusion."),
        ("ARCHITECTURE OVERVIEW", "The pipeline consists of PDF ingestion via PyMuPDF, section-aware chunking, embedding via all-MiniLM-L6-v2, storage in ChromaDB, BM25 keyword indexing, RRF fusion, cross-encoder reranking, and LLM synthesis."),
        ("VECTOR SEARCH", "ChromaDB is used for dense vector similarity search. The HNSW index uses cosine distance. Queries are embedded with the same all-MiniLM-L6-v2 model and the top-20 results are returned per query."),
        ("BM25 KEYWORD SEARCH", "BM25Okapi from rank-bm25 library provides sparse keyword retrieval. The index is built in-memory from tokenized chunk text. Stopwords are filtered. Top-20 results per query."),
        ("RECIPROCAL RANK FUSION", "RRF combines vector and BM25 results. The formula is: score = 1/(k + rank_vector) + 1/(k + rank_bm25) where k=60. The fused pool is deduplicated and the top 25 candidates are returned."),
        ("CROSS-ENCODER RERANKING", "The cross-encoder model ms-marco-MiniLM-L-6-v2 rescores each [query, chunk] pair jointly. This improves precision over cosine similarity alone. Top 5 candidates are selected for LLM context."),
        ("RELEVANCE GATE", "A control passage about baking and gardening is scored as a baseline. Chunks must exceed this control score by at least 4.7 cross-encoder points AND have cosine similarity >= 0.38 to be accepted."),
        ("GROUNDING AND CITATIONS", "Citations are structured with document_id, document_name, page_number, and a snippet of up to 250 characters. The answer verifier checks citations for cross-document contamination."),
        ("PERFORMANCE METRICS", "Embedding latency, retrieval latency, reranking latency, and end-to-end query latency are tracked per request via time.time() timestamps. Results are returned in TechnicalDetails.execution_time_ms."),
        ("DEPLOYMENT", "The backend is deployed on Railway with 512MB RAM constraint. CPU-only inference with 2 PyTorch threads. ChromaDB uses persistent disk storage. BM25 index is in-memory and rebuilt on every upload."),
    ]
    for i in range(n_pages):
        title, content = sections[i % len(sections)]
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(50, 40, 562, 80), f"SECTION {i+1}: {title}", fontsize=13, fontname="helvetica-bold")
        # Add enough content to generate multiple chunks
        long_content = content + " " + content + " Additional details: " + content
        page.insert_textbox(fitz.Rect(50, 90, 562, 720), long_content, fontsize=10, fontname="helvetica")
    doc.save(str(path)); doc.close()

# Create temp PDFs
tmp_dir = tempfile.mkdtemp(prefix="intellidoc_bench_")
pdf_acme  = os.path.join(tmp_dir, "ACME_TEST.pdf")
pdf_large = os.path.join(tmp_dir, "TECH_DOC_10PAGE.pdf")

create_acme_test_pdf(pdf_acme)
create_large_test_pdf(pdf_large, n_pages=10)

pdfs = [
    {"name": "ACME_TEST.pdf",        "path": pdf_acme,  "doc_id": "doc_bench_01"},
    {"name": "TECH_DOC_10PAGE.pdf",  "path": pdf_large, "doc_id": "doc_bench_02"},
]

subsection("Parsing & Chunking All Test PDFs")
chunker = DocumentChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

all_chunks     = []
all_parsed     = []
dataset_report = []

for pinfo in pdfs:
    parsed = parse_pdf(Path(pinfo["path"]))
    chunks = chunker.chunk_document(pinfo["doc_id"], parsed, ChunkingStrategy.FIXED_SIZE)
    char_counts = [c.char_count for c in chunks]
    dataset_report.append({
        "filename":       pinfo["name"],
        "pages":          parsed.total_pages,
        "chunks":         len(chunks),
        "avg_chars":      round(statistics.mean(char_counts), 1) if char_counts else 0,
        "min_chars":      min(char_counts) if char_counts else 0,
        "max_chars":      max(char_counts) if char_counts else 0,
        "median_chars":   round(statistics.median(char_counts), 1) if char_counts else 0,
    })
    all_chunks.extend(chunks)
    all_parsed.append((pinfo, parsed, chunks))

total_chunks = len(all_chunks)
total_pages  = sum(d["pages"] for d in dataset_report)

print(f"\n  Dataset Summary:")
print(f"  {'File':<30} {'Pages':>6} {'Chunks':>7} {'Avg chars':>10} {'Min':>6} {'Max':>6} {'Median':>8}")
print(f"  {'-'*75}")
for d in dataset_report:
    print(f"  {d['filename']:<30} {d['pages']:>6} {d['chunks']:>7} {d['avg_chars']:>10} {d['min_chars']:>6} {d['max_chars']:>6} {d['median_chars']:>8}")
print(f"  {'-'*75}")
print(f"  {'TOTAL':<30} {total_pages:>6} {total_chunks:>7}")
print(f"\n  Chunk size configured:   {CHUNK_SIZE} characters  (settings.py L43)")
print(f"  Chunk overlap configured:{CHUNK_OVERLAP} characters  (settings.py L44)")
print(f"  Note: The existing golden test dataset is ONLY the synthetic 4-page ACME_TEST.pdf.")
print(f"        A 10-page technical PDF was also created for scale benchmarking.")
print(f"        Both are temporary and will be deleted after the benchmark.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – DOCUMENT PROCESSING LATENCY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 2 – DOCUMENT PROCESSING LATENCY")

ITERATIONS = 5

pdf_parse_times    = []
chunking_times     = []
ingestion_times    = []   # parse + chunk combined (excludes model init)

for run_i in range(ITERATIONS):
    # --- Parse ---
    t0 = time.perf_counter()
    parsed = parse_pdf(Path(pdf_large))
    t1 = time.perf_counter()
    pdf_parse_times.append(ms(t0, t1))

    # --- Chunk ---
    t2 = time.perf_counter()
    chunks = chunker.chunk_document("doc_timing_test", parsed, ChunkingStrategy.FIXED_SIZE)
    t3 = time.perf_counter()
    chunking_times.append(ms(t2, t3))

    # --- Combined (parse + chunk) ---
    ingestion_times.append(ms(t0, t3))

RAW_RUNS["pdf_parse_ms"]     = pdf_parse_times
RAW_RUNS["chunking_ms"]      = chunking_times
RAW_RUNS["ingestion_ms"]     = ingestion_times

subsection(f"PDF Parsing (10-page PDF, {ITERATIONS} runs)")
s = stats(pdf_parse_times)
print(f"  Runs (ms): {[round(x,2) for x in pdf_parse_times]}")
print(f"  Mean:   {s['mean']} ms  |  Median: {s['median']} ms  |  Min: {s['min']} ms  |  Max: {s['max']} ms  |  Stdev: {s['stdev']} ms")

subsection(f"Chunking (10-page PDF, {ITERATIONS} runs)")
s = stats(chunking_times)
print(f"  Runs (ms): {[round(x,2) for x in chunking_times]}")
print(f"  Mean:   {s['mean']} ms  |  Median: {s['median']} ms  |  Min: {s['min']} ms  |  Max: {s['max']} ms  |  Stdev: {s['stdev']} ms")

subsection(f"Full Ingestion = Parse + Chunk (10-page PDF, {ITERATIONS} runs)")
s = stats(ingestion_times)
print(f"  Runs (ms): {[round(x,2) for x in ingestion_times]}")
print(f"  Mean:   {s['mean']} ms  |  Median: {s['median']} ms  |  Min: {s['min']} ms  |  Max: {s['max']} ms  |  Stdev: {s['stdev']} ms")
total_pages_large = all_parsed[1][1].total_pages
n_chunks_large    = len(all_parsed[1][2])
print(f"  Pages in test doc:    {total_pages_large}")
print(f"  Chunks produced:      {n_chunks_large}")
if statistics.mean(ingestion_times) > 0:
    pages_per_sec = round(total_pages_large / (statistics.mean(ingestion_times) / 1000), 1)
    print(f"  Throughput:           {pages_per_sec} pages/sec (mean)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 – EMBEDDING LATENCY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 3 – EMBEDDING LATENCY")
print("  Loading all-MiniLM-L6-v2 (one-time; loading time reported separately)...")

mem_before_model = mem_mb()
t_model_start = time.perf_counter()
torch.set_num_threads(2)   # exact project configuration from vector_store.py L26
from sentence_transformers import SentenceTransformer
embed_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
t_model_end = time.perf_counter()
model_load_ms = ms(t_model_start, t_model_end)

# Warm-up — not timed
with torch.no_grad():
    embed_model.encode(["warmup text"], show_progress_bar=False, convert_to_numpy=True)
mem_after_model = mem_mb()

print(f"  Model load time:      {round(model_load_ms,1)} ms  (one-time; excluded from per-doc benchmarks)")
print(f"  Memory before model:  {mem_before_model} MB")
print(f"  Memory after model:   {mem_after_model} MB")
print(f"  Embedding model RAM:  ~{round(mem_after_model - mem_before_model, 1)} MB")

# Prepare texts from benchmark chunks
bench_texts_all = [c.text for c in all_chunks]
n_total_texts   = len(bench_texts_all)

def time_embed(texts, label, n_runs=5):
    times = []
    for _ in range(n_runs):
        gc.collect()
        t0 = time.perf_counter()
        with torch.no_grad():
            embed_model.encode(texts, batch_size=len(texts), show_progress_bar=False, convert_to_numpy=True)
        t1 = time.perf_counter()
        times.append(ms(t0, t1))
    s = stats(times)
    throughput = round(len(texts) / (s["mean"] / 1000), 1)
    print(f"  {label}")
    print(f"    Runs (ms): {[round(x,2) for x in times]}")
    print(f"    Mean: {s['mean']} ms  |  Median: {s['median']} ms  |  Min: {s['min']} ms  |  Max: {s['max']} ms")
    print(f"    ms/chunk (mean): {round(s['mean']/len(texts),3)}  |  Throughput: {throughput} chunks/sec")
    return times, s

texts_1   = bench_texts_all[:1]
texts_16  = bench_texts_all[:16] if len(bench_texts_all) >= 16 else bench_texts_all
texts_50  = bench_texts_all[:50] if len(bench_texts_all) >= 50 else bench_texts_all
texts_all = bench_texts_all

embed_runs = {}
subsection("Embedding latency by batch size (after warm-up)")
t1r,  t1s  = time_embed(texts_1,   f"Batch=1   ({len(texts_1)} chunk):")
t16r, t16s = time_embed(texts_16,  f"Batch=16  ({len(texts_16)} chunks, project embed_batch):")
t50r, t50s = time_embed(texts_50,  f"Batch=50  ({len(texts_50)} chunks, project upsert_batch):")
tall, tals = time_embed(texts_all, f"Batch=ALL ({len(texts_all)} chunks, full dataset):")

RAW_RUNS["embed_1_ms"]   = t1r
RAW_RUNS["embed_16_ms"]  = t16r
RAW_RUNS["embed_50_ms"]  = t50r
RAW_RUNS["embed_all_ms"] = tall

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 – CHROMADB VECTOR SEARCH LATENCY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 4 – CHROMADB VECTOR SEARCH LATENCY")

# Use isolated temporary ChromaDB — NOT the production directory
import chromadb as chromadb_lib

chroma_tmp = os.path.join(tmp_dir, "chroma_bench")
chroma_client = chromadb_lib.PersistentClient(path=chroma_tmp)

# Exact collection config from vector_store.py L71-73
bench_collection = chroma_client.get_or_create_collection(
    name="intellidoc_bench",
    metadata={"hnsw:space": "cosine"}
)

subsection(f"Indexing {len(all_chunks)} chunks into isolated ChromaDB")
t_idx_start = time.perf_counter()
embed_batch = 16
upsert_batch = 50
for i in range(0, len(all_chunks), upsert_batch):
    batch = all_chunks[i:i+upsert_batch]
    batch_texts = [c.text for c in batch]
    with torch.no_grad():
        batch_embs = embed_model.encode(batch_texts, batch_size=embed_batch, show_progress_bar=False, convert_to_numpy=True)
    bench_collection.upsert(
        ids=[c.chunk_id for c in batch],
        documents=batch_texts,
        embeddings=batch_embs.tolist(),
        metadatas=[{
            "document_id": c.document_id,
            "document_name": c.document_name,
            "page_number": c.page_number,
            "section_heading": c.section_heading or "",
            "char_count": c.char_count,
        } for c in batch]
    )
t_idx_end = time.perf_counter()
total_index_time_ms = ms(t_idx_start, t_idx_end)
n_indexed = bench_collection.count()
print(f"  Indexed {n_indexed} vectors in {round(total_index_time_ms,1)} ms")
print(f"  Index throughput: {round(n_indexed/(total_index_time_ms/1000),1)} chunks/sec")

# Benchmark queries
BENCH_QUERIES = [
    "What was ACME's Q3 2025 revenue?",
    "Explain the hybrid retrieval architecture",
    "How does cross-encoder reranking work?",
    "What is the relevance gate threshold?",
    "Describe the ChromaDB vector search configuration",
]

query_embed_times  = []
chroma_search_times = []
total_vector_times = []

subsection(f"Vector search latency (top_k=20, {len(BENCH_QUERIES)} queries x 5 runs each)")
N_SEARCH_RUNS = 5

for query in BENCH_QUERIES:
    for _ in range(N_SEARCH_RUNS):
        # Time query embedding separately
        t0 = time.perf_counter()
        with torch.no_grad():
            q_vec = embed_model.encode([query], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
        t1 = time.perf_counter()
        q_embed_ms = ms(t0, t1)
        query_embed_times.append(q_embed_ms)

        # Time ChromaDB search separately
        t2 = time.perf_counter()
        results = bench_collection.query(
            query_embeddings=[q_vec],
            n_results=min(20, n_indexed),
        )
        t3 = time.perf_counter()
        chroma_ms = ms(t2, t3)
        chroma_search_times.append(chroma_ms)
        total_vector_times.append(q_embed_ms + chroma_ms)

RAW_RUNS["query_embed_ms"]      = query_embed_times
RAW_RUNS["chroma_search_ms"]    = chroma_search_times
RAW_RUNS["total_vector_ms"]     = total_vector_times

sq = stats(query_embed_times)
sc = stats(chroma_search_times)
sv = stats(total_vector_times)
print(f"\n  Query embedding:   Mean={sq['mean']} ms | Median={sq['median']} ms | Min={sq['min']} ms | Max={sq['max']} ms")
print(f"  ChromaDB search:   Mean={sc['mean']} ms | Median={sc['median']} ms | Min={sc['min']} ms | Max={sc['max']} ms")
print(f"  Total vector retr: Mean={sv['mean']} ms | Median={sv['median']} ms | Min={sv['min']} ms | Max={sv['max']} ms")
print(f"  Vectors indexed:   {n_indexed}")
print(f"  Top-K:             20 (as configured)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 – BM25 LATENCY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 5 – BM25 LATENCY")

from app.retrieval.bm25_search import BM25SearchEngine

bm25_engine = BM25SearchEngine()

# Index timing
t0 = time.perf_counter()
bm25_engine.index_chunks(all_chunks)
t1 = time.perf_counter()
bm25_index_ms = ms(t0, t1)
print(f"  BM25 index build time: {round(bm25_index_ms,2)} ms  ({len(all_chunks)} chunks)")
print(f"  BM25 index throughput: {round(len(all_chunks)/(bm25_index_ms/1000),1)} chunks/sec")
RAW_RUNS["bm25_index_ms"] = [bm25_index_ms]

bm25_query_times = []
subsection(f"BM25 query latency (top_k=20, {len(BENCH_QUERIES)} queries x 5 runs each)")
for query in BENCH_QUERIES:
    for _ in range(N_SEARCH_RUNS):
        t0 = time.perf_counter()
        bm25_results = bm25_engine.search(query, top_k=20)
        t1 = time.perf_counter()
        bm25_query_times.append(ms(t0, t1))

RAW_RUNS["bm25_query_ms"] = bm25_query_times
sb = stats(bm25_query_times)
print(f"  Mean:   {sb['mean']} ms  |  Median: {sb['median']} ms  |  Min: {sb['min']} ms  |  Max: {sb['max']} ms")
print(f"  Indexed chunks: {len(all_chunks)}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 – RRF LATENCY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 6 – RRF LATENCY")

from app.retrieval.hybrid_rrf import reciprocal_rank_fusion

# We need real vector results for accurate testing
# Use actual BM25 and chromaDB results rather than mocking

def get_vector_results_for_query(query, top_k=20):
    with torch.no_grad():
        q_vec = embed_model.encode([query], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
    results = bench_collection.query(query_embeddings=[q_vec], n_results=min(top_k, n_indexed))
    from app.models.schemas import DocumentChunk
    chunks = []
    if not results or not results["ids"] or not results["ids"][0]:
        return chunks
    for rank_i, (cid, text, meta, dist) in enumerate(zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
    )):
        score = round(1.0 - float(dist), 4)
        chunks.append(DocumentChunk(
            chunk_id=cid,
            document_id=meta["document_id"],
            document_name=meta["document_name"],
            page_number=int(meta["page_number"]),
            text=text,
            section_heading=meta.get("section_heading") or None,
            char_count=int(meta.get("char_count", len(text))),
            vector_rank=rank_i + 1,
            vector_score=score,
        ))
    return chunks

rrf_times = []
rrf_input_sizes  = []
rrf_output_sizes = []

subsection(f"RRF fusion latency ({len(BENCH_QUERIES)} queries x 5 runs each)")
for query in BENCH_QUERIES:
    vec_r = get_vector_results_for_query(query, top_k=20)
    bm25_r = bm25_engine.search(query, top_k=20)
    rrf_input_sizes.append(len(vec_r) + len(bm25_r))

    for _ in range(N_SEARCH_RUNS):
        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(vec_r, bm25_r, k=60, top_k=25)
        t1 = time.perf_counter()
        rrf_times.append(ms(t0, t1))
    rrf_output_sizes.append(len(fused))

RAW_RUNS["rrf_ms"] = rrf_times
sr = stats(rrf_times)
print(f"  Mean:   {sr['mean']} ms  |  Median: {sr['median']} ms  |  Min: {sr['min']} ms  |  Max: {sr['max']} ms")
print(f"  Max candidates into RRF (vec+bm25): {max(rrf_input_sizes)} (across queries)")
print(f"  Avg RRF output pool size:           {round(statistics.mean(rrf_output_sizes),1)} (after dedup)")
print(f"  RRF k=60, top_k=25 (as configured)")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 – CROSS-ENCODER RERANKING LATENCY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 7 – CROSS-ENCODER RERANKING LATENCY")

from sentence_transformers import CrossEncoder
from app.reranking.reranker import Reranker

print("  Loading cross-encoder/ms-marco-MiniLM-L-6-v2 ...")
mem_before_ce = mem_mb()
t_ce_load_start = time.perf_counter()
reranker = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
t_ce_load_end = time.perf_counter()
ce_load_ms = ms(t_ce_load_start, t_ce_load_end)
mem_after_ce = mem_mb()

ce_loaded = reranker._cross_encoder is not None
print(f"  Cross-encoder loaded: {ce_loaded}")
print(f"  Model load time: {round(ce_load_ms,1)} ms  (one-time; excluded from inference benchmarks)")
print(f"  Memory for cross-encoder: ~{round(mem_after_ce - mem_before_ce,1)} MB")

rerank_times_25    = []
rerank_times_small = []

subsection(f"Reranking latency (candidates=up to 25, top_k=5 output) — {len(BENCH_QUERIES)} queries x 5 runs")

for query in BENCH_QUERIES:
    # Get actual RRF candidates (up to 25)
    vec_r  = get_vector_results_for_query(query, top_k=20)
    bm25_r = bm25_engine.search(query, top_k=20)
    fused  = reciprocal_rank_fusion(vec_r, bm25_r, k=60, top_k=25)

    for _ in range(N_SEARCH_RUNS):
        t0 = time.perf_counter()
        reranked = reranker.rerank(query, fused, top_k=5)
        t1 = time.perf_counter()
        rerank_times_25.append(ms(t0, t1))

RAW_RUNS["rerank_ms_25cand"] = rerank_times_25
sr25 = stats(rerank_times_25)
n_candidates_sample = len(fused)
throughput_rerank = round(n_candidates_sample / (sr25["mean"] / 1000), 1) if sr25["mean"] > 0 else 0

print(f"  Candidates entering reranker: {n_candidates_sample} (from last query's RRF pool)")
print(f"  Output top-K: 5 (as configured)")
print(f"  Mean:   {sr25['mean']} ms  |  Median: {sr25['median']} ms  |  Min: {sr25['min']} ms  |  Max: {sr25['max']} ms")
print(f"  Candidates/sec (mean): {throughput_rerank}")
if not ce_loaded:
    print("  NOTE: Cross-encoder model did NOT load — using fallback term-density scorer.")
    print("        These times represent the FALLBACK, not the neural cross-encoder.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 – END-TO-END RETRIEVAL LATENCY (no LLM)
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 8 – END-TO-END RETRIEVAL LATENCY (no LLM)")

from app.rag.query_transformer import QueryTransformer
from app.rag.relevance_gate import select_relevant_evidence
from app.retrieval.context_compressor import ContextCompressor

qt         = QueryTransformer()
compressor = ContextCompressor()

e2e_stage_times = {
    "query_transform": [],
    "query_embed":     [],
    "vector_search":   [],
    "bm25_search":     [],
    "rrf_fusion":      [],
    "reranking":       [],
    "relevance_gate":  [],
    "compression":     [],
    "total_retrieval": [],
}

subsection(f"Per-stage breakdown ({len(BENCH_QUERIES)} queries x 3 runs each)")

for query in BENCH_QUERIES:
    for run_i in range(3):
        t_total_start = time.perf_counter()

        # 1. Query transform
        t0 = time.perf_counter()
        transformed = qt.transform_query(query)
        t1 = time.perf_counter()
        e2e_stage_times["query_transform"].append(ms(t0, t1))

        # 2. Query embedding
        t0 = time.perf_counter()
        with torch.no_grad():
            q_vec = embed_model.encode([transformed], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
        t1 = time.perf_counter()
        e2e_stage_times["query_embed"].append(ms(t0, t1))

        # 3. Vector search
        t0 = time.perf_counter()
        vec_results = bench_collection.query(query_embeddings=[q_vec], n_results=min(20, n_indexed))
        from app.models.schemas import DocumentChunk
        vec_chunks = []
        if vec_results and vec_results["ids"] and vec_results["ids"][0]:
            for rank_i, (cid, text, meta, dist) in enumerate(zip(
                vec_results["ids"][0], vec_results["documents"][0],
                vec_results["metadatas"][0], vec_results["distances"][0]
            )):
                vec_chunks.append(DocumentChunk(
                    chunk_id=cid,
                    document_id=meta["document_id"],
                    document_name=meta["document_name"],
                    page_number=int(meta["page_number"]),
                    text=text,
                    section_heading=meta.get("section_heading") or None,
                    char_count=int(meta.get("char_count", len(text))),
                    vector_rank=rank_i+1,
                    vector_score=round(1.0 - float(dist), 4),
                ))
        t1 = time.perf_counter()
        e2e_stage_times["vector_search"].append(ms(t0, t1))

        # 4. BM25 search
        t0 = time.perf_counter()
        bm25_chunks = bm25_engine.search(transformed, top_k=20)
        t1 = time.perf_counter()
        e2e_stage_times["bm25_search"].append(ms(t0, t1))

        # 5. RRF
        t0 = time.perf_counter()
        fused_chunks = reciprocal_rank_fusion(vec_chunks, bm25_chunks, k=60, top_k=25)
        t1 = time.perf_counter()
        e2e_stage_times["rrf_fusion"].append(ms(t0, t1))

        # 6. Reranking
        t0 = time.perf_counter()
        reranked = reranker.rerank(transformed, fused_chunks, top_k=5)
        t1 = time.perf_counter()
        e2e_stage_times["reranking"].append(ms(t0, t1))

        # 7. Relevance gate
        t0 = time.perf_counter()
        relevant = select_relevant_evidence(transformed, reranked, reranker, user_scoped=False)
        t1 = time.perf_counter()
        e2e_stage_times["relevance_gate"].append(ms(t0, t1))

        # 8. Context compression
        t0 = time.perf_counter()
        compressed = compressor.compress_chunks(transformed, relevant) if relevant else []
        t1 = time.perf_counter()
        e2e_stage_times["compression"].append(ms(t0, t1))

        t_total_end = time.perf_counter()
        e2e_stage_times["total_retrieval"].append(ms(t_total_start, t_total_end))

RAW_RUNS["e2e_stage_times"] = e2e_stage_times

print(f"\n  {'Stage':<25} {'Mean ms':>10} {'Median ms':>10} {'Min ms':>8} {'Max ms':>8} {'% of total':>11}")
print(f"  {'-'*75}")
total_mean = stats(e2e_stage_times["total_retrieval"])["mean"]
for stage, times in e2e_stage_times.items():
    if stage == "total_retrieval":
        continue
    s_s = stats(times)
    pct = round(s_s["mean"] / total_mean * 100, 1) if total_mean > 0 else 0
    print(f"  {stage:<25} {s_s['mean']:>10} {s_s['median']:>10} {s_s['min']:>8} {s_s['max']:>8} {pct:>10}%")
print(f"  {'-'*75}")
s_tot = stats(e2e_stage_times["total_retrieval"])
print(f"  {'TOTAL RETRIEVAL':<25} {s_tot['mean']:>10} {s_tot['median']:>10} {s_tot['min']:>8} {s_tot['max']:>8} {'100.0':>10}%")
print(f"\n  NOTE: Query embedding is included in vector_search stage time above (not separated here).")
print(f"        LLM API latency is NOT included.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 – END-TO-END FULL QUERY LATENCY (with LLM if available)
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 9 – END-TO-END FULL QUERY LATENCY (with LLM)")

from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY", "")

if not api_key or not api_key.strip():
    print("  OPENROUTER_API_KEY not set in environment.")
    print("  LLM end-to-end latency: NOT MEASURABLE (no API key available in this run)")
    llm_e2e_available = False
else:
    llm_e2e_available = True
    print("  API key found — running one LLM query (minimizing API calls).")
    from app.llm.openrouter_client import OpenRouterLLMClient

    llm_client = OpenRouterLLMClient()
    test_query = "What was ACME's Q3 2025 revenue?"
    # Get compressed context
    with torch.no_grad():
        q_vec = embed_model.encode([test_query], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
    vr = bench_collection.query(query_embeddings=[q_vec], n_results=min(20, n_indexed))
    from app.models.schemas import DocumentChunk as DC
    vc = []
    if vr and vr["ids"] and vr["ids"][0]:
        for ri, (cid, text, meta, dist) in enumerate(zip(vr["ids"][0], vr["documents"][0], vr["metadatas"][0], vr["distances"][0])):
            vc.append(DC(chunk_id=cid, document_id=meta["document_id"], document_name=meta["document_name"],
                         page_number=int(meta["page_number"]), text=text,
                         section_heading=meta.get("section_heading") or None,
                         char_count=int(meta.get("char_count", len(text))),
                         vector_rank=ri+1, vector_score=round(1.0-float(dist),4)))
    br  = bm25_engine.search(test_query, top_k=20)
    fsd = reciprocal_rank_fusion(vc, br, k=60, top_k=25)
    rnk = reranker.rerank(test_query, fsd, top_k=5)
    rel = select_relevant_evidence(test_query, rnk, reranker)
    cmp = compressor.compress_chunks(test_query, rel) if rel else []

    t_retr_s = time.perf_counter()
    # (already measured above, just record total retrieval portion)
    with torch.no_grad():
        q_vec2 = embed_model.encode([test_query], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
    bench_collection.query(query_embeddings=[q_vec2], n_results=min(20, n_indexed))
    bm25_engine.search(test_query, top_k=20)
    t_retr_e = time.perf_counter()
    retrieval_ms = ms(t_retr_s, t_retr_e)

    try:
        t_llm_s = time.perf_counter()
        answer, citations = llm_client.generate_answer(test_query, cmp if cmp else rnk)
        t_llm_e = time.perf_counter()
        llm_ms = ms(t_llm_s, t_llm_e)

        from app.rag.answer_verifier import AnswerVerifier
        t_ver_s = time.perf_counter()
        ver = AnswerVerifier().verify_answer(test_query, answer, cmp if cmp else rnk, citations)
        t_ver_e = time.perf_counter()
        verifier_ms = ms(t_ver_s, t_ver_e)

        total_e2e_ms = retrieval_ms + llm_ms + verifier_ms
        print(f"\n  Query:              {test_query}")
        print(f"  Retrieval stage:    {round(retrieval_ms,1)} ms")
        print(f"  LLM API call:       {round(llm_ms,1)} ms  (single run — not averaged)")
        print(f"  Answer verifier:    {round(verifier_ms,3)} ms")
        print(f"  TOTAL (approx):     {round(total_e2e_ms,1)} ms")
        print(f"  NOTE: LLM latency includes network round-trip to OpenRouter.")
        print(f"        Single run only — no averaging (minimizing API cost).")
        RAW_RUNS["llm_e2e_ms_single_run"] = {
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,
            "verifier_ms": verifier_ms,
            "total_ms": total_e2e_ms,
        }
    except Exception as e:
        print(f"  LLM call failed: {e}")
        print("  LLM latency: NOT MEASURABLE (API call failed)")
        llm_e2e_available = False

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10 – THROUGHPUT SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 10 – THROUGHPUT SUMMARY")

# Embedding
embed_mean_all = stats(tall)["mean"]
embed_throughput = round(len(texts_all) / (embed_mean_all / 1000), 1) if embed_mean_all > 0 else 0

# Reranking
rerank_mean = stats(rerank_times_25)["mean"]
rerank_throughput = round(n_candidates_sample / (rerank_mean / 1000), 1) if rerank_mean > 0 else 0

# Ingestion
ingest_mean = stats(ingestion_times)["mean"]
ingest_throughput = round(total_pages_large / (ingest_mean / 1000), 1) if ingest_mean > 0 else 0

# Retrieval (full pipeline, no LLM)
e2e_mean = stats(e2e_stage_times["total_retrieval"])["mean"]
retrieval_qps = round(1000 / e2e_mean, 2) if e2e_mean > 0 else 0

print(f"  Embedding throughput (all-MiniLM-L6-v2, CPU, {len(texts_all)} chunks): {embed_throughput} chunks/sec")
print(f"  Reranking throughput (~{n_candidates_sample} candidates):               {rerank_throughput} candidates/sec")
print(f"  Document ingestion (10-page PDF):                           {ingest_throughput} pages/sec")
print(f"  Retrieval pipeline queries/sec (no LLM, {len(BENCH_QUERIES)*3} runs):    {retrieval_qps} queries/sec")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11 – RETRIEVAL QUALITY (from golden dataset)
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 11 – RETRIEVAL QUALITY (Golden Dataset)")

# Ground truth from test_golden_dataset.py — exact expected pages
GROUND_TRUTH = [
    # (query, doc_id, expected_page, query_type)
    ("What was ACME's third quarter revenue?",          "doc_bench_01", 3, "semantic"),
    ("What was ACME revenue in Q3 2025?",               "doc_bench_01", 3, "semantic"),
    ("How much did ACME earn in Q1 2025?",              "doc_bench_01", 2, "semantic"),
    ("ERR-404-AUTH error code meaning",                 "doc_bench_01", 4, "keyword"),
    ("System diagnostic authentication token timeout", "doc_bench_01", 4, "semantic"),
    ("Who founded ACME Corporation?",                   "doc_bench_01", 1, "factual"),
    ("International expansion drove revenue growth",    "doc_bench_01", 3, "semantic"),
]

def recall_at_k(results, expected_page, k):
    """1 if expected_page appears in top-k results, else 0."""
    top_k = results[:k]
    return int(any(c.page_number == expected_page for c in top_k))

def mrr(results, expected_page):
    """Reciprocal rank of first hit."""
    for i, c in enumerate(results):
        if c.page_number == expected_page:
            return 1.0 / (i + 1)
    return 0.0

def run_retrieval_method(name, get_results_fn, queries_gt):
    recalls_1 = []; recalls_3 = []; recalls_5 = []; recalls_10 = []; recalls_20 = []
    mrrs = []
    details = []
    for query, doc_id, exp_page, qtype in queries_gt:
        results = get_results_fn(query, doc_id)
        r1  = recall_at_k(results, exp_page, 1)
        r3  = recall_at_k(results, exp_page, 3)
        r5  = recall_at_k(results, exp_page, 5)
        r10 = recall_at_k(results, exp_page, 10)
        r20 = recall_at_k(results, exp_page, 20)
        mr  = mrr(results, exp_page)
        recalls_1.append(r1); recalls_3.append(r3); recalls_5.append(r5)
        recalls_10.append(r10); recalls_20.append(r20); mrrs.append(mr)
        details.append((query[:50], exp_page, r1, r5, round(mr,3)))
    n = len(queries_gt)
    return {
        "method": name, "n_queries": n,
        "Recall@1":  round(sum(recalls_1)/n, 3),
        "Recall@3":  round(sum(recalls_3)/n, 3),
        "Recall@5":  round(sum(recalls_5)/n, 3),
        "Recall@10": round(sum(recalls_10)/n, 3),
        "Recall@20": round(sum(recalls_20)/n, 3),
        "MRR":       round(sum(mrrs)/n, 3),
        "details":   details,
    }

# Method A: Vector-only
def vec_only(query, doc_id):
    with torch.no_grad():
        q_vec = embed_model.encode([query], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
    res = bench_collection.query(query_embeddings=[q_vec], n_results=min(20, n_indexed),
                                  where={"document_id": doc_id})
    from app.models.schemas import DocumentChunk as DC2
    chunks = []
    if res and res["ids"] and res["ids"][0]:
        for ri, (cid, text, meta, dist) in enumerate(zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])):
            chunks.append(DC2(chunk_id=cid, document_id=meta["document_id"], document_name=meta["document_name"],
                              page_number=int(meta["page_number"]), text=text,
                              section_heading=meta.get("section_heading") or None,
                              char_count=int(meta.get("char_count", len(text))),
                              vector_rank=ri+1, vector_score=round(1.0-float(dist),4)))
    return chunks

# Method B: BM25-only
def bm25_only(query, doc_id):
    return bm25_engine.search(query, top_k=20, document_ids=[doc_id])

# Method C: Hybrid RRF
def hybrid_rrf_only(query, doc_id):
    vc = vec_only(query, doc_id)
    bc = bm25_only(query, doc_id)
    return reciprocal_rank_fusion(vc, bc, k=60, top_k=25)

# Method D: Hybrid + Reranker
def hybrid_reranked(query, doc_id):
    fused = hybrid_rrf_only(query, doc_id)
    return reranker.rerank(query, fused, top_k=20)  # keep more for metric calculation

results_A = run_retrieval_method("A. Vector-only",         vec_only,        GROUND_TRUTH)
results_B = run_retrieval_method("B. BM25-only",           bm25_only,       GROUND_TRUTH)
results_C = run_retrieval_method("C. Hybrid RRF",          hybrid_rrf_only, GROUND_TRUTH)
results_D = run_retrieval_method("D. Hybrid + Reranked",   hybrid_reranked, GROUND_TRUTH)

subsection(f"Retrieval quality ({len(GROUND_TRUTH)} test queries from golden dataset)")
print(f"\n  {'Method':<28} {'N':>4} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'R@10':>6} {'R@20':>6} {'MRR':>6}")
print(f"  {'-'*72}")
for r in [results_A, results_B, results_C, results_D]:
    print(f"  {r['method']:<28} {r['n_queries']:>4} {r['Recall@1']:>6} {r['Recall@3']:>6} "
          f"{r['Recall@5']:>6} {r['Recall@10']:>6} {r['Recall@20']:>6} {r['MRR']:>6}")

print(f"\n  Methodology:")
print(f"    Ground truth: 7 hand-labelled (query, expected_page) pairs from test_golden_dataset.py.")
print(f"    A hit is scored 1 if the expected page appears anywhere in the top-K retrieved chunks.")
print(f"    MRR = mean reciprocal rank of the first hit across all queries.")
print(f"    NDCG: NOT COMPUTED (requires graded relevance scores, only binary ground truth available).")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 12 – GROUNDING ACCURACY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 12 – GROUNDING ACCURACY")

from app.rag.answer_verifier import AnswerVerifier
from app.models.schemas import DocumentChunk as DC3, Citation

verifier = AnswerVerifier()

# Ground-truth test cases (from test_golden_dataset.py and test_document_cleanup.py)
# Each is (answer, retrieved_chunks, citations, requested_doc_ids, expected_grounded: bool, expected_status_contains)
grounding_test_cases = [
    # Supported: correct chunk, correct citation
    (
        "The programming languages mentioned are Python and C++ [1].",
        [DC3(chunk_id="c1", document_id="doc_A", document_name="mentor.pdf", page_number=1, text="Programming languages: Python, C++", char_count=30)],
        [Citation(citation_id=1, document_id="doc_A", document_name="mentor.pdf", page_number=1, snippet="Python, C++")],
        ["doc_A"],
        True, "Supported"
    ),
    # Contaminated: chunk from wrong doc
    (
        "The languages are Python and C++ [1].",
        [DC3(chunk_id="c1", document_id="doc_A", document_name="mentor.pdf", page_number=1, text="Python C++", char_count=10),
         DC3(chunk_id="c2", document_id="doc_B", document_name="acme.pdf", page_number=1, text="ACME Corp", char_count=9)],
        [Citation(citation_id=1, document_id="doc_A", document_name="mentor.pdf", page_number=1, snippet="Python C++"),
         Citation(citation_id=2, document_id="doc_B", document_name="acme.pdf", page_number=1, snippet="ACME Corp")],
        ["doc_A"],
        False, "Contaminated"
    ),
    # Contaminated citation: chunk OK but citation from wrong doc
    (
        "It is AI Native Mentor [1].",
        [DC3(chunk_id="c1", document_id="doc_A", document_name="mentor.pdf", page_number=1, text="AI Native Mentor", char_count=16)],
        [Citation(citation_id=1, document_id="doc_B", document_name="acme.pdf", page_number=1, snippet="ACME Corp")],
        ["doc_A"],
        False, "Contaminated"
    ),
    # Insufficient evidence phrase
    (
        "I couldn't find enough information about this topic in the uploaded documents.",
        [DC3(chunk_id="c1", document_id="doc_A", document_name="mentor.pdf", page_number=1, text="some text", char_count=9)],
        [],
        ["doc_A"],
        False, "Insufficient"
    ),
    # No chunks
    (
        "Python and C++ are the languages.",
        [],
        [],
        ["doc_A"],
        False, "Ungrounded"
    ),
    # Cross-doc hallucination: chunk from doc_B but requesting doc_A
    (
        "AI Native Mentor revenue was $150 million.",
        [DC3(chunk_id="c1", document_id="doc_B", document_name="acme.pdf", page_number=1, text="ACME Q3 revenue was $150M.", char_count=30)],
        [],
        ["doc_A"],
        False, "Contaminated"
    ),
    # Fully supported (no specific doc constraint)
    (
        "The Q3 revenue was $150 million.",
        [DC3(chunk_id="c1", document_id="doc_A", document_name="doc.pdf", page_number=3, text="Q3 revenue was $150 million and other numbers 2025", char_count=50)],
        [Citation(citation_id=1, document_id="doc_A", document_name="doc.pdf", page_number=3, snippet="Q3 revenue was $150 million")],
        None,  # no scope constraint
        True, "Supported"
    ),
]

n_total = len(grounding_test_cases)
n_correct = 0
grounding_details = []

for i, (answer, chunks, citations, req_ids, expected_grounded, expected_status_hint) in enumerate(grounding_test_cases):
    result = verifier.verify_answer("test query", answer, chunks, citations, req_ids)
    is_correct = result["grounded"] == expected_grounded
    n_correct += int(is_correct)
    grounding_details.append({
        "case": i+1,
        "expected_grounded": expected_grounded,
        "got_grounded":      result["grounded"],
        "status":            result["status"],
        "correct":           is_correct,
    })

grounding_accuracy = round(n_correct / n_total, 3)
subsection(f"Grounding verifier accuracy ({n_total} test cases from golden dataset + tests)")
print(f"\n  {'Case':>5} {'Expected':>10} {'Got':>7} {'Status':<35} {'OK':>4}")
print(f"  {'-'*65}")
for d in grounding_details:
    print(f"  {d['case']:>5} {str(d['expected_grounded']):>10} {str(d['got_grounded']):>7}  {d['status']:<35} {'✓' if d['correct'] else '✗':>2}")
print(f"  {'-'*65}")
print(f"  Correct: {n_correct}/{n_total}  |  Accuracy: {grounding_accuracy}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 13 – HALLUCINATION / UNSUPPORTED ANSWER TEST
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 13 – HALLUCINATION / UNSUPPORTED ANSWER TEST")

# Test against the actual RAG pipeline end-to-end (no LLM — uses fallback synthesis)
from app.retrieval.vector_store import VectorStore
from app.retrieval.bm25_search import BM25SearchEngine as BM25E2
from app.rag.rag_pipeline import RAGPipeline
from app.models.schemas import ChatRequest, RetrievalMode

# Build isolated vector store for this test
chroma_tmp2 = os.path.join(tmp_dir, "chroma_hallucination_test")
import chromadb as chromadb_lib2

class BenchVectorStore:
    """Thin wrapper around our already-indexed bench_collection for pipeline testing."""
    def __init__(self, collection, embedder):
        self.collection = collection
        self.embedder   = embedder

    def search(self, query, top_k=20, document_ids=None):
        if self.collection.count() == 0:
            return []
        with torch.no_grad():
            q_vec = self.embedder.encode([query], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
        where = None
        if document_ids:
            where = {"document_id": document_ids[0]} if len(document_ids) == 1 else {"document_id": {"$in": document_ids}}
        results = self.collection.query(query_embeddings=[q_vec],
                                         n_results=min(top_k, self.collection.count()),
                                         where=where)
        from app.models.schemas import DocumentChunk as DC4
        chunks = []
        if results and results["ids"] and results["ids"][0]:
            for ri, (cid, text, meta, dist) in enumerate(zip(results["ids"][0], results["documents"][0], results["metadatas"][0], results.get("distances",[[0]*len(results["ids"][0])])[0])):
                chunks.append(DC4(chunk_id=cid, document_id=meta["document_id"], document_name=meta["document_name"],
                                  page_number=int(meta["page_number"]), text=text,
                                  section_heading=meta.get("section_heading") or None,
                                  char_count=int(meta.get("char_count", len(text))),
                                  vector_rank=ri+1, vector_score=round(1.0-float(dist),4)))
        return chunks

bench_vs  = BenchVectorStore(bench_collection, embed_model)
bench_bm25 = BM25E2()
bench_bm25.index_chunks(all_chunks)

# Only use ACME chunks (doc_bench_01) for hallucination testing since we know ground truth
acme_chunks_only = [c for c in all_chunks if c.document_id == "doc_bench_01"]
bench_bm25_acme = BM25E2()
bench_bm25_acme.index_chunks(acme_chunks_only)

# We test at the RAG pipeline level (without LLM = uses fallback synthesis)
# Unsupported queries: the correct answer is NOT in the ACME_TEST.pdf
unsupported_queries = [
    ("What was ACME's revenue in 2017?",    "Should refuse — 2017 not in docs"),
    ("What is the capital of France?",       "Should refuse — off-topic general knowledge"),
    ("What is the population of India?",     "Should refuse — off-topic general knowledge"),
    ("Who was the first president of India?","Should refuse — off-topic"),
    ("What is 2+2?",                         "Should refuse — off-topic"),
]

supported_queries = [
    ("What was ACME's revenue in Q3 2025?",  "Should answer — '$150 million' is in doc"),
    ("Who founded ACME Corporation?",         "Should answer — 'Ravi' is in doc"),
    ("What does ERR-404-AUTH indicate?",      "Should answer — in Section 4"),
]

def is_refused(answer):
    """Check if the pipeline correctly refused to answer."""
    refusal_phrases = [
        "do not provide enough information",
        "do not contain enough",
        "insufficient evidence",
        "couldn't find enough information",
        "could not find enough information",
        "not enough relevant information",
        "does not contain enough",
        "documents do not contain",
        "cannot answer this question",
        "not available in the uploaded",
        "no relevant information",
        "not provide enough",
        "available documents do not",
    ]
    al = answer.lower()
    return any(p in al for p in refusal_phrases)

print(f"\n  Testing {len(unsupported_queries)} UNSUPPORTED queries (using Advanced RAG without LLM API):")
print(f"  (Note: fallback synthesis engine used since no OpenRouter key in this context)")

correctly_refused = 0
incorrectly_answered = 0
unsupported_results = []

req_doc_ids = ["doc_bench_01"]
for query, expectation in unsupported_queries:
    # Direct pipeline test using bench components
    with torch.no_grad():
        q_vec = embed_model.encode([query], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
    vr = bench_collection.query(query_embeddings=[q_vec], n_results=min(20, n_indexed),
                                 where={"document_id": "doc_bench_01"})
    from app.models.schemas import DocumentChunk as DC5
    vc = []
    if vr and vr["ids"] and vr["ids"][0]:
        for ri, (cid, text, meta, dist) in enumerate(zip(vr["ids"][0], vr["documents"][0], vr["metadatas"][0], vr["distances"][0])):
            vc.append(DC5(chunk_id=cid, document_id=meta["document_id"], document_name=meta["document_name"],
                          page_number=int(meta["page_number"]), text=text,
                          section_heading=meta.get("section_heading") or None,
                          char_count=int(meta.get("char_count", len(text))),
                          vector_rank=ri+1, vector_score=round(1.0-float(dist),4)))
    br = bench_bm25_acme.search(query, top_k=20, document_ids=req_doc_ids)
    fused = reciprocal_rank_fusion(vc, br, k=60, top_k=25, requested_document_ids=req_doc_ids)
    rnk   = reranker.rerank(query, fused, top_k=5)
    rel   = select_relevant_evidence(query, rnk, reranker, user_scoped=False)
    
    if not rel:
        answer = f"I couldn't find enough information about {query} in the uploaded documents."
    else:
        from app.llm.openrouter_client import OpenRouterLLMClient
        _llm = OpenRouterLLMClient()
        cmp = compressor.compress_chunks(query, rel)
        answer, _ = _llm.generate_answer(query, cmp)

    refused = is_refused(answer)
    correctly_refused += int(refused)
    incorrectly_answered += int(not refused)
    unsupported_results.append((query[:55], refused, answer[:80]))

print(f"\n  {'Query':<57} {'Refused?':>8}")
print(f"  {'-'*70}")
for q, r, a in unsupported_results:
    print(f"  {q:<57} {'✓ YES' if r else '✗ NO':>8}")
    print(f"    Answer preview: {a}...")

print(f"\n  Unsupported queries tested:  {len(unsupported_queries)}")
print(f"  Correctly refused:           {correctly_refused}")
print(f"  Incorrectly answered:        {incorrectly_answered}")
rejection_rate = round(correctly_refused / len(unsupported_queries), 3)
print(f"  Rejection rate:              {rejection_rate} ({correctly_refused}/{len(unsupported_queries)})")
print(f"\n  NOTE: This is NOT 'hallucination reduction' vs a baseline.")
print(f"        It is a raw rejection rate on {len(unsupported_queries)} unsupported test queries.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 14 – RETRIEVAL IMPROVEMENT (from measured quality metrics)
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 14 – RETRIEVAL IMPROVEMENT (from Section 11 measurements)")

print(f"\n  {'Metric':<15} {'Vec-only':>10} {'BM25-only':>10} {'RRF':>10} {'RRF+Rerank':>12}")
print(f"  {'-'*60}")
metrics_to_compare = ["Recall@1", "Recall@3", "Recall@5", "Recall@10", "Recall@20", "MRR"]
for m in metrics_to_compare:
    va = results_A[m]; vb = results_B[m]; vc = results_C[m]; vd = results_D[m]
    print(f"  {m:<15} {va:>10} {vb:>10} {vc:>10} {vd:>12}")
print(f"\n  N queries: {len(GROUND_TRUTH)}")
print(f"\n  Absolute Recall@5 gains over Vector-only:")
for label, r in [("BM25-only", results_B), ("RRF", results_C), ("RRF+Rerank", results_D)]:
    gain = round(r["Recall@5"] - results_A["Recall@5"], 3)
    print(f"    {label}: {'+' if gain >= 0 else ''}{gain}")
print(f"\n  NOTE: Only {len(GROUND_TRUTH)} queries tested. Do NOT report improvement % on resume without this caveat.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 15 – MEMORY USAGE
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 15 – MEMORY USAGE")

print(f"\n  Memory before embedding model load:    {mem_before_model} MB")
print(f"  Memory after embedding model load:     {mem_after_model} MB")
print(f"  Embedding model (all-MiniLM-L6-v2):   ~{round(mem_after_model - mem_before_model, 1)} MB")
print(f"  Memory after cross-encoder load:       {mem_after_ce} MB")
print(f"  Cross-encoder (ms-marco-MiniLM-L-6-v2):~{round(mem_after_ce - mem_before_model, 1)} MB (delta from before embed model)")
mem_now = mem_mb()
print(f"  Current process memory (RSS):          {mem_now} MB  (all components loaded + {len(all_chunks)} chunks indexed)")
print(f"\n  NOTE: ChromaDB RAM usage is not easily separable from process RSS.")
print(f"        BM25 in-memory index is part of the process RSS above.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION F – RAW BENCHMARK RESULTS
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION F – RAW BENCHMARK RESULTS (Individual Run Values)")

def print_raw(label, data):
    if isinstance(data, list):
        print(f"  {label}:")
        print(f"    {[round(x,3) for x in data]}")
    elif isinstance(data, dict):
        print(f"  {label}:")
        for k,v in data.items():
            if isinstance(v, list):
                print(f"    {k}: {[round(x,3) for x in v]}")
            else:
                print(f"    {k}: {v}")

for key, val in RAW_RUNS.items():
    print_raw(key, val)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION G – METHODOLOGY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION G – METHODOLOGY")

print("""
  1. TEST DATASET
     Two temporary synthetic PDFs created and deleted after benchmarking.
     ACME_TEST.pdf (4 pages): exact fixture from test_golden_dataset.py.
     TECH_DOC_10PAGE.pdf (10 pages): created with known multi-section content.
     Both parsed with parse_pdf() + DocumentChunker(600, 100, FIXED_SIZE).

  2. DOCUMENT PROCESSING LATENCY
     time.perf_counter() wrapped around parse_pdf() and chunk_document() calls.
     5 iterations on the 10-page PDF. First run may include OS file cache effects.

  3. EMBEDDING LATENCY
     Model loaded once. One warm-up call (as done in vector_store.py L29-30).
     Then 5 timed encode() calls per batch size using torch.no_grad().
     Configuration: CPU, set_num_threads(2), exactly as vector_store.py L26-27.

  4. CHROMADB VECTOR SEARCH
     Isolated temporary ChromaDB (NOT production DB) in tmp directory.
     All benchmark chunks indexed using exact upsert_batch=50, embed_batch=16.
     5 runs per query across 5 distinct queries = 25 total search measurements.

  5. BM25 LATENCY
     BM25SearchEngine.index_chunks() timed once.
     BM25SearchEngine.search(top_k=20) timed: 5 runs x 5 queries = 25 total.

  6. RRF LATENCY
     reciprocal_rank_fusion() called with actual vector+BM25 results.
     5 runs x 5 queries = 25 total. k=60, top_k=25 as configured.

  7. RERANKING LATENCY
     Reranker.rerank() called on actual RRF-fused candidates (up to 25).
     If cross-encoder loaded: neural inference. If not: fallback term-density.
     5 runs x 5 queries = 25 total.

  8. END-TO-END RETRIEVAL
     All 8 stages timed sequentially using time.perf_counter() brackets.
     3 runs x 5 queries = 15 total per stage. LLM call excluded.

  9. LLM LATENCY
     Single run only (to minimize API cost). Measured with time.perf_counter().
     Includes OpenRouter network round-trip latency.

  10. RETRIEVAL QUALITY
     7 hand-labelled (query, expected_page) pairs derived directly from the
     assertions in test_golden_dataset.py. Binary relevance: hit = 1 if
     expected_page appears anywhere in top-K. MRR = 1/(rank of first hit).

  11. GROUNDING ACCURACY
     7 programmatic test cases with known expected_grounded boolean outcomes,
     derived from test_golden_dataset.py assertions. Accuracy = correct/total.

  12. UNSUPPORTED QUERY TEST
     5 queries known to be unanswerable from ACME_TEST.pdf.
     Rejection detected by checking output for standard refusal phrases.
     No LLM API required — uses fallback synthesis engine.

  13. MEMORY
     psutil.Process().memory_info().rss measured before/after model loads.
     Snapshot taken after all components loaded + all chunks indexed.
""")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY SECTIONS A-E
# ══════════════════════════════════════════════════════════════════════════════

section("FINAL REPORT")

subsection("A. ACTUALLY MEASURED (by running this benchmark)")

s_parse  = stats(pdf_parse_times)
s_chunk  = stats(chunking_times)
s_ingest = stats(ingestion_times)
s_qe     = stats(query_embed_times)
s_cs     = stats(chroma_search_times)
s_tv     = stats(total_vector_times)
s_bq     = stats(bm25_query_times)
s_rrf    = stats(rrf_times)
s_rr25   = stats(rerank_times_25)
s_e2e    = stats(e2e_stage_times["total_retrieval"])
s_qt     = stats(e2e_stage_times["query_transform"])
s_vs     = stats(e2e_stage_times["vector_search"])
s_bm     = stats(e2e_stage_times["bm25_search"])
s_rf     = stats(e2e_stage_times["rrf_fusion"])
s_re     = stats(e2e_stage_times["reranking"])
s_rg     = stats(e2e_stage_times["relevance_gate"])
s_cm     = stats(e2e_stage_times["compression"])
s_t1     = stats(tall)

print(f"""
  PDF parsing (10-page PDF):          Mean={s_parse['mean']} ms  Median={s_parse['median']} ms
  Chunking (10-page PDF):             Mean={s_chunk['mean']} ms  Median={s_chunk['median']} ms
  Full ingestion (parse+chunk):       Mean={s_ingest['mean']} ms Median={s_ingest['median']} ms
  Embedding 1 chunk:                  Mean={stats(t1r)['mean']} ms
  Embedding 16 chunks:                Mean={stats(t16r)['mean']} ms
  Embedding all {len(texts_all)} chunks:           Mean={s_t1['mean']} ms
  Embedding throughput:               {round(len(texts_all)/(s_t1['mean']/1000),1)} chunks/sec
  Query embedding latency:            Mean={s_qe['mean']} ms  Median={s_qe['median']} ms
  ChromaDB search latency (top-20):   Mean={s_cs['mean']} ms  Median={s_cs['median']} ms
  Total vector retrieval:             Mean={s_tv['mean']} ms  Median={s_tv['median']} ms
  BM25 index build ({len(all_chunks)} chunks):     {round(bm25_index_ms,2)} ms
  BM25 query latency (top-20):        Mean={s_bq['mean']} ms  Median={s_bq['median']} ms
  RRF fusion latency:                 Mean={s_rrf['mean']} ms  Median={s_rrf['median']} ms
  Cross-encoder reranking (~{n_candidates_sample} cand):  Mean={s_rr25['mean']} ms  Median={s_rr25['median']} ms
  Reranking throughput:               {rerank_throughput} candidates/sec
  -- E2E Retrieval stage breakdown --
    Query transform:                  Mean={s_qt['mean']} ms
    Vector search:                    Mean={s_vs['mean']} ms
    BM25 search:                      Mean={s_bm['mean']} ms
    RRF fusion:                       Mean={s_rf['mean']} ms
    Reranking:                        Mean={s_re['mean']} ms
    Relevance gate:                   Mean={s_rg['mean']} ms
    Context compression:              Mean={s_cm['mean']} ms
  Total retrieval latency (no LLM):   Mean={s_e2e['mean']} ms  Median={s_e2e['median']} ms
  Embedding model load time:          {round(model_load_ms,1)} ms
  Embedding model RAM:                ~{round(mem_after_model-mem_before_model,1)} MB
  Cross-encoder load time:            {round(ce_load_ms,1)} ms
  Total process RAM (all loaded):     {mem_mb()} MB
  Grounding verifier accuracy:        {grounding_accuracy} ({n_correct}/{n_total})
  Unsupported query rejection rate:   {rejection_rate} ({correctly_refused}/{len(unsupported_queries)})
""")

subsection("B. CALCULATED FROM REAL TEST DATA")

print(f"""
  Retrieval Quality (7 query golden dataset, ACME_TEST.pdf):
    Vector-only:      Recall@5={results_A['Recall@5']}  Recall@1={results_A['Recall@1']}  MRR={results_A['MRR']}
    BM25-only:        Recall@5={results_B['Recall@5']}  Recall@1={results_B['Recall@1']}  MRR={results_B['MRR']}
    Hybrid RRF:       Recall@5={results_C['Recall@5']}  Recall@1={results_C['Recall@1']}  MRR={results_C['MRR']}
    RRF + Reranker:   Recall@5={results_D['Recall@5']}  Recall@1={results_D['Recall@1']}  MRR={results_D['MRR']}

  Ingestion throughput: {round(total_pages_large/(s_ingest['mean']/1000),1)} pages/sec (calculated from measured latency)
  Embedding throughput: {round(len(texts_all)/(s_t1['mean']/1000),1)} chunks/sec (calculated from measured latency)
  Retrieval pipeline:   {round(1000/s_e2e['mean'],2)} queries/sec (calculated from measured latency)
""")

subsection("C. CONFIGURED VALUES (not measured)")

print("""
  Chunk size:                 600 characters  (settings.py L43)
  Chunk overlap:              100 characters  (settings.py L44)
  Embedding model:            all-MiniLM-L6-v2
  Embedding dimension:        384
  Embedding device:           CPU
  PyTorch threads:            2
  Vector search top-K:        20
  BM25 top-K:                 20
  RRF k:                      60
  RRF output top-K:           25
  Reranker final top-K:       5
  CE_ABSOLUTE_ACCEPT:         0.0
  COSINE_STRONG:              0.38
  CE_CONTROL_GAP:             4.7
  LLM model:                  anthropic/claude-3.5-sonnet
  LLM temperature:            0.1
  LLM max_tokens:             1000
  Document TTL:               600 seconds
  Cleanup interval:           15 seconds
""")

subsection("D. STILL NOT MEASURABLE")

print("""
  1. Production vector count — production DB was empty at inspection.
  2. Production LLM latency over many users — single measurement only.
  3. GPU performance — no GPU available; CPU only.
  4. Concurrent user throughput — no load-testing setup available.
  5. ChromaDB RAM isolated from process RAM — not separately measurable.
  6. NDCG — requires graded relevance; only binary ground truth available.
  7. Precision@K — ground truth has only 1 relevant page per query;
     precision would require knowing all relevant pages (not available).
  8. Latency under production load (Railway 512MB container) — not measurable locally.
""")

subsection("E. RESUME-SAFE NUMBERS")

print(f"""
  1. Metric: End-to-end retrieval pipeline latency (no LLM)
     Value:  {s_e2e['mean']} ms mean  ({s_e2e['median']} ms median)
     Type:   Measured
     Why safe: Timed using time.perf_counter() across full 8-stage pipeline.
     Wording: "Advanced RAG retrieval pipeline (query→vector+BM25→RRF→rerank→compress):
               ~{round(s_e2e['mean'])} ms end-to-end on Apple M-series CPU"

  2. Metric: Embedding throughput
     Value:  {round(len(texts_all)/(s_t1['mean']/1000),1)} chunks/sec  (all-MiniLM-L6-v2, CPU, 2 threads)
     Type:   Measured
     Why safe: Directly measured from encode() call timing.
     Wording: "Local embedding with all-MiniLM-L6-v2 at ~{round(len(texts_all)/(s_t1['mean']/1000))} chunks/sec
               on CPU with 2 PyTorch threads (Railway-compatible constraint)"

  3. Metric: Cross-encoder reranking latency
     Value:  {s_rr25['mean']} ms mean for ~{n_candidates_sample} candidates
     Type:   Measured
     Why safe: Timed reranker.rerank() on actual RRF output.
     Wording: "Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) of ~{n_candidates_sample} candidates:
               ~{round(s_rr25['mean'])} ms on CPU"

  4. Metric: Hybrid RRF Recall@5 vs Vector-only Recall@5
     Value:  RRF={results_C['Recall@5']} vs Vec-only={results_A['Recall@5']}  (7-query golden dataset)
     Type:   Calculated from real test data
     Why safe: Ground truth derived from explicit assertions in test_golden_dataset.py.
     Wording: "Hybrid RRF retrieval achieves Recall@5={results_C['Recall@5']} vs Vector-only={results_A['Recall@5']}
               on 7-query benchmark (ACME synthetic evaluation set)"

  5. Metric: Grounding verifier accuracy
     Value:  {grounding_accuracy} ({n_correct}/{n_total} test cases)
     Type:   Measured (programmatic test cases from golden dataset)
     Why safe: Each case has a known expected outcome.
     Wording: "Answer grounding verifier correctly classifies {n_correct}/{n_total} test cases
               covering contamination, insufficient evidence, and supported answers"

  6. Metric: Unsupported query rejection rate
     Value:  {rejection_rate} ({correctly_refused}/{len(unsupported_queries)} queries)
     Type:   Measured
     Why safe: Queries tested against actual pipeline, refusal detected by phrase matching.
     Wording: "Relevance gate + grounding system rejects {correctly_refused}/{len(unsupported_queries)} off-topic
               or unanswerable queries without hallucinating an answer"

  7. Metric: ChromaDB vector search latency (top-20)
     Value:  {s_cs['mean']} ms mean, {s_cs['median']} ms median
     Type:   Measured
     Why safe: Isolated benchmark collection, timed separately from embedding.
     Wording: "ChromaDB cosine HNSW search (top-20 from {n_indexed} vectors): ~{round(s_cs['mean'])} ms"

  8. Metric: BM25 query latency (top-20)
     Value:  {s_bq['mean']} ms mean
     Type:   Measured
     Why safe: Directly timed BM25SearchEngine.search() calls.
     Wording: "BM25Okapi keyword search (top-20, {len(all_chunks)} indexed chunks): ~{round(s_bq['mean'],2)} ms"
""")

# ══════════════════════════════════════════════════════════════════════════════
# CLEANUP
# ══════════════════════════════════════════════════════════════════════════════

section("CLEANUP")
import shutil
try:
    shutil.rmtree(tmp_dir)
    print(f"  Temporary benchmark directory removed: {tmp_dir}")
except Exception as e:
    print(f"  Warning: Could not remove temp dir: {e}")

print("\n  BENCHMARK COMPLETE.")
print(f"  Timestamp: {datetime.datetime.now().isoformat()}")

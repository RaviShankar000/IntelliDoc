"""
Generates TEST_REPORT.md by running the labelled 12-question benchmark
(factual, paraphrased, out-of-dataset) against data/datasets/university_faq.csv.

Every question is scored for retrieval (was the right FAQ row retrieved?),
answer correctness (does the answer contain the expected facts / refuse?) and
grounding. The detailed table uses Advanced RAG; a summary table compares
Basic, Advanced and Agentic RAG on the same questions.

Usage (uses the LLM configured in backend/.env, e.g. GROQ_API_KEY):
    cd backend && python run_dataset_test_report.py
"""
import sys
import tempfile
import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.ingestion import parse_dataset
from app.models.schemas import ChatRequest, RetrievalMode
from app.rag import RAGPipeline
from app.agents import AgenticRAGGraph
from app.retrieval import BM25SearchEngine, VectorStore
from app.evaluation import BENCHMARK_CASES, score_response, summarize

DATASET_PATH = BASE_DIR.parent / "data" / "datasets" / "university_faq.csv"
REPORT_PATH = BASE_DIR.parent / "TEST_REPORT.md"

MODES = [
    (RetrievalMode.BASIC_RAG, "Basic RAG (vector only)"),
    (RetrievalMode.ADVANCED_RAG, "Advanced RAG (hybrid + rerank + gate)"),
    (RetrievalMode.AGENTIC_RAG, "Agentic RAG (multi-step)"),
]


def _esc(text) -> str:
    return " ".join(str(text if text is not None else "—").split()).replace("|", "\\|")


def _yes(flag: bool) -> str:
    return "Yes" if flag else "No"


def main():
    settings.CHROMA_PERSIST_DIR = Path(tempfile.mkdtemp(prefix="intellidoc_eval_"))

    chunks, stats, _ = parse_dataset("doc_university_faq", DATASET_PATH, display_name=DATASET_PATH.name)
    vs = VectorStore()
    vs.add_chunks(chunks)
    bm25 = BM25SearchEngine()
    bm25.index_chunks(chunks)
    pipeline = RAGPipeline(vs, bm25)
    agent = AgenticRAGGraph(vs, bm25)

    runners = {
        RetrievalMode.BASIC_RAG: pipeline.run_basic_rag,
        RetrievalMode.ADVANCED_RAG: pipeline.run_advanced_rag,
        RetrievalMode.AGENTIC_RAG: agent.run,
    }

    rows_by_mode = {}
    llm_used = None
    for mode, _label in MODES:
        rows = []
        for case in BENCHMARK_CASES:
            resp = runners[mode](ChatRequest(query=case["question"], retrieval_mode=mode, top_k=5))
            if resp.technical_details.llm_provider and llm_used is None:
                llm_used = f"{resp.technical_details.llm_provider}:{resp.technical_details.llm_model}"
            rows.append(score_response(case, resp))
        rows_by_mode[mode] = rows
        s = summarize(rows)
        print(f"{mode.value}: grounded {s['grounded_correctly']}/{s['questions']}, "
              f"retrieval {s['retrieval_hit_rate']}%, answers {s['answer_accuracy']}%")

    adv_rows = rows_by_mode[RetrievalMode.ADVANCED_RAG]
    adv = summarize(adv_rows)

    lines = [
        "# IntelliDoc RAG-Based Dataset Chatbot — Test Report",
        "",
        f"**Generated:** {datetime.date.today().isoformat()} by `backend/run_dataset_test_report.py`  ",
        "**Dataset:** `data/datasets/university_faq.csv`  ",
        f"**Pandas Cleaning Stats:** Raw rows: `{stats['raw_rows']}` | Missing removed: `{stats['dropped_missing']}` | "
        f"Duplicates removed: `{stats['dropped_duplicates']}` | Clean indexed rows: `{stats['clean_rows']}`  ",
        f"**Embedding Model:** `{settings.EMBEDDING_MODEL}` | **Vector Store:** `ChromaDB (cosine HNSW)`  ",
        f"**LLM Used in This Run:** `{llm_used or 'none'}`  ",
        f"**Overall Grounding Score (Advanced RAG):** **{adv['grounded_correctly']}/{adv['questions']} ({adv['grounded_pct']}%)**",
        "",
        "## How answers are scored",
        "",
        "- **Retrieval correct** — the FAQ row that holds the answer is in the evidence sent to the LLM "
        "(out-of-dataset: no evidence passed the relevance gate).",
        "- **Answer correct** — the answer contains every expected key fact (out-of-dataset: it gives the exact refusal).",
        "- **Correctly grounded** — in-dataset questions are answered with citations; out-of-dataset questions are refused "
        "with no citations (no answer from the LLM's general knowledge).",
        "",
        "## Retrieval & answer quality by mode",
        "",
        "| Mode | Retrieval hit rate | MRR | Answer accuracy (in-dataset) | Refusal accuracy (out-of-dataset) | Correctly grounded | Avg latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, label in MODES:
        s = summarize(rows_by_mode[mode])
        lines.append(
            f"| {label} | {s['retrieval_hit_rate']}% | {s['mrr']} | {s['answer_accuracy']}% | "
            f"{s['refusal_accuracy']}% | {s['grounded_correctly']}/{s['questions']} | {s['avg_latency_ms']} ms |"
        )

    lines += [
        "",
        "## Detailed results (Advanced RAG)",
        "",
        "| # | Category | Question | Expected Answer | Actual Answer | Expected Row (rank) | Retrieval Correct | Answer Correct | Grounding Status | Top Cosine Sim | Latency | Correctly Grounded? |",
        "|---:|---|---|---|---|---|:---:|:---:|---|---:|---:|:---:|",
    ]
    for i, r in enumerate(adv_rows, start=1):
        rank = f" (#{r['Expected Row Rank']})" if r["Expected Row Rank"] else ""
        lines.append(
            f"| {i} | {r['Type']} | {_esc(r['Question'])} | {_esc(r['Expected'])} | {_esc(r['Actual Answer'])} | "
            f"{r['Expected Row']}{rank} | {_yes(r['Retrieval Correct'])} | {_yes(r['Answer Correct'])} | "
            f"{_esc(r['Grounding Status'])} | {r['Top Cosine Sim'] if r['Top Cosine Sim'] is not None else 'N/A'} | "
            f"{r['Latency (ms)']} ms | {_yes(r['Grounded Correctly'])} |"
        )

    fallback_rows = [
        (mode, i) for mode, rows in rows_by_mode.items()
        for i, r in enumerate(rows, start=1) if r["LLM"] == "local-grounded-fallback"
    ]
    if fallback_rows:
        lines += [
            "",
            f"> **Note:** {len(fallback_rows)} answer(s) came from the offline extractive fallback because the LLM API "
            "failed even after retries (e.g. rate limit), not from the LLM named above.",
        ]
        print(f"WARNING: {len(fallback_rows)} answers used the offline fallback: {fallback_rows}")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH} — Advanced RAG grounded {adv['grounded_correctly']}/{adv['questions']}")


if __name__ == "__main__":
    main()

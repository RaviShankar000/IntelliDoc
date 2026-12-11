"""
Generates TEST_REPORT.md by running the labelled benchmark (factual, paraphrased,
out-of-dataset, and harder edge cases: near-misses, partial, ambiguous, multi-row,
prompt injection, false premise, typos) against data/datasets/university_faq.csv.

Every question is scored for retrieval (was the right FAQ row retrieved?),
answer correctness (does the answer contain the expected facts / refuse?) and
grounding. The detailed table uses Advanced RAG; a summary table compares
Basic, Advanced and Agentic RAG on the same questions.

Usage (uses the LLM configured in backend/.env, e.g. GROQ_API_KEY):
    cd backend && python run_dataset_test_report.py              # Hybrid RAG (default mode)
    cd backend && python run_dataset_test_report.py --all-modes  # also Basic and Agentic
    cd backend && python run_dataset_test_report.py --compare-models  # also rerun on the backup model

Groq's free tier allows ~8,000 tokens per minute (about 5 answers). If an answer
comes back from the offline fallback because of that limit, the question is
retried after a pause, so the report only contains real LLM answers.
"""
import sys
import time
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
from app.llm.llm_client import FALLBACK_PROVIDER

DATASET_PATH = BASE_DIR.parent / "data" / "datasets" / "university_faq.csv"
REPORT_PATH = BASE_DIR.parent / "TEST_REPORT.md"

ALL_MODES = [
    (RetrievalMode.BASIC_RAG, "Basic RAG (vector only)"),
    (RetrievalMode.ADVANCED_RAG, "Hybrid RAG (vector + BM25 + rerank + relevance gate)"),
    (RetrievalMode.AGENTIC_RAG, "Agentic RAG (multi-step)"),
]
MODES = ALL_MODES if "--all-modes" in sys.argv else [m for m in ALL_MODES if m[0] == RetrievalMode.ADVANCED_RAG]
RATE_LIMIT_PAUSE_S = 30
MAX_ATTEMPTS = 4


SMALL_MODEL = "openai/gpt-oss-20b"


def _ask(runner, case, mode, llm_model=None):
    """Run one question; if the LLM was rate-limited (offline fallback used), wait and retry."""
    for attempt in range(MAX_ATTEMPTS):
        resp = runner(ChatRequest(query=case["question"], retrieval_mode=mode, top_k=5,
                                  llm_provider="groq" if llm_model else None, llm_model=llm_model))
        if resp.technical_details.llm_provider != FALLBACK_PROVIDER:
            return resp
        if attempt < MAX_ATTEMPTS - 1:
            print(f"  rate-limited on {case['question'][:50]!r}, waiting {RATE_LIMIT_PAUSE_S}s", flush=True)
            time.sleep(RATE_LIMIT_PAUSE_S)
    return resp


def _esc(text) -> str:
    return " ".join(str(text if text is not None else "-").split()).replace("|", "\\|")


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
            resp = _ask(runners[mode], case, mode)
            if resp.technical_details.llm_provider and llm_used is None:
                llm_used = f"{resp.technical_details.llm_provider}:{resp.technical_details.llm_model}"
            rows.append(score_response(case, resp))
        rows_by_mode[mode] = rows
        s = summarize(rows)
        print(f"{mode.value}: grounded {s['grounded_correctly']}/{s['questions']}, "
              f"retrieval {s['retrieval_hit_rate']}%, answers {s['answer_accuracy']}%")

    adv_rows = rows_by_mode[RetrievalMode.ADVANCED_RAG]
    adv = summarize(adv_rows)

    core_types = ("Factual", "Paraphrased", "Out-of-Dataset")
    core_rows = [r for r in adv_rows if r["Type"] in core_types]
    edge_rows = [r for r in adv_rows if r["Type"] not in core_types]
    core, edge = summarize(core_rows), summarize(edge_rows)

    lines = [
        "# Test Report: IntelliDoc University FAQ Chatbot",
        "",
        f"Generated on {datetime.date.today().isoformat()} by `backend/run_dataset_test_report.py`. "
        "Every answer below is the real output of that run; nothing was edited by hand.",
        "",
        f"- **Dataset:** `data/datasets/university_faq.csv`: {stats['raw_rows']} raw rows, "
        f"{stats['dropped_missing']} with missing fields removed, {stats['dropped_duplicates']} duplicate removed, "
        f"**{stats['clean_rows']} rows indexed**",
        f"- **Embeddings:** `{settings.EMBEDDING_MODEL}` · **Vector store:** ChromaDB (cosine)",
        f"- **LLM:** `{llm_used or 'none'}` (temperature 0.1) · **Top-k:** 5",
        f"- **Questions:** {len(adv_rows)}: {len(core_rows)} core (factual, paraphrased, out-of-dataset) "
        f"and {len(edge_rows)} harder edge cases",
        "",
        "## Summary",
        "",
        "| Question set (Hybrid RAG) | Correctly grounded |",
        "|---|---:|",
        f"| Core questions | {core['grounded_correctly']}/{core['questions']} |",
        f"| Edge cases | {edge['grounded_correctly']}/{edge['questions']} |",
        f"| **All** | **{adv['grounded_correctly']}/{adv['questions']}** |",
        "",
        "Same questions in each retrieval mode:",
        "",
        "| Mode | Right row retrieved | MRR | Answer correct | Refused when it should | Correctly grounded | Avg latency |",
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
        "## How a result is judged",
        "",
        "Each question is labelled with the FAQ row(s) that hold the answer and the facts the answer must contain "
        "(`backend/app/evaluation/benchmark.py`).",
        "",
        "- **Answerable questions:** correct only if every expected fact is in the answer and it cites a retrieved row.",
        "- **Out-of-dataset / near-miss / prompt injection:** correct only if it gives the exact refusal "
        "(\"I could not find this information in the provided dataset.\") with no citations.",
        "- **Partial:** must answer the part that is in the data *and* say the other part isn't.",
        "- **Single-room price:** passes if it refuses or says the data doesn't cover it, as long as it doesn't make up a number.",
        "",
        "## Detailed results (Hybrid RAG, the default mode)",
        "",
        "Scores are for the top cited row. Similarity is the cosine similarity between the question and the row "
        "(0 to 1). Rerank is the cross-encoder score (higher is more relevant; the relevance gate accepts a row at "
        "0 or above, or when it beats an unrelated control passage by a wide margin). Refused questions have no "
        "sources, so no scores; the note says which check refused them.",
        "",
        "| # | Type | Question | What it tests | Expected | Actual answer | Sources sent to the LLM | Top source: similarity / rerank | Grounded? | Note |",
        "|---:|---|---|---|---|---|---|---|:---:|---|",
    ]
    for i, r in enumerate(adv_rows, start=1):
        rank = f" (#{r['Expected Row Rank']})" if r["Expected Row Rank"] else ""
        sources = (r["Retrieved Rows"] + (f" (expected row #{r['Expected Row Rank']})" if rank else "")) \
            if r["Retrieved Rows"] != "-" else "none"
        sim, ce = r["Top Cosine Sim"], r["Top Rerank Score"]
        scores = f"{sim:.2f} / {ce:.2f}" if sim is not None and ce is not None else "-"
        note = r["Note"] + (f" ({r['Refusal Reason']})" if r["Refusal Reason"] else "")
        lines.append(
            f"| {i} | {r['Type']} | {_esc(r['Question'])} | {_esc(r['Tests'] or '-')} | {_esc(r['Expected'])} | "
            f"{_esc(r['Actual Answer'])} | {_esc(sources)} | {scores} | {_yes(r['Grounded Correctly'])} | {_esc(note)} |"
        )

    if "--compare-models" in sys.argv:
        small_rows = [
            score_response(case, _ask(runners[RetrievalMode.ADVANCED_RAG], case, RetrievalMode.ADVANCED_RAG, SMALL_MODEL))
            for case in BENCHMARK_CASES
        ]
        small = summarize(small_rows)
        print(f"{SMALL_MODEL}: grounded {small['grounded_correctly']}/{small['questions']}")
        lines += [
            "",
            f"## Same questions on a smaller model (`{SMALL_MODEL}`)",
            "",
            "The app falls back to this model when the main one is rate-limited. Running the same 21 questions "
            "through the same pipeline shows how much of the grounding comes from the pipeline and how much from the model.",
            "",
            "| Model | Correctly grounded | Refused when it should |",
            "|---|---:|---:|",
            f"| `{llm_used.split(':', 1)[-1] if llm_used else 'main model'}` | {adv['grounded_correctly']}/{adv['questions']} | {adv['refusal_accuracy']}% |",
            f"| `{SMALL_MODEL}` | {small['grounded_correctly']}/{small['questions']} | {small['refusal_accuracy']}% |",
            "",
        ]
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(adv_rows, small_rows), start=1)
                 if a["Grounded Correctly"] != b["Grounded Correctly"]]
        if diffs:
            lines += ["Questions where the two models differ:", "", "| # | Question | Main model | Smaller model |", "|---:|---|---|---|"]
            lines += [f"| {i} | {_esc(a['Question'])} | {_esc(a['Note'])} | {_esc(b['Note'])} |" for i, a, b in diffs]
        else:
            lines.append("Both models were correctly grounded on every question."
                         if adv["grounded_correctly"] == adv["questions"]
                         else "The two models failed exactly the same questions (see Failures below).")

    failures = [
        (label, i, r) for mode, label in MODES
        for i, r in enumerate(rows_by_mode[mode], start=1) if not r["Grounded Correctly"]
    ]
    lines += ["", "## Failures", ""]
    if failures:
        lines.append("Every question that was not correctly grounded, in any mode:")
        lines.append("")
        lines.append("| Mode | # | Question | What happened |")
        lines.append("|---|---:|---|---|")
        for label, i, r in failures:
            lines.append(f"| {label} | {i} | {_esc(r['Question'])} | {_esc(r['Note'])} |")
    else:
        lines.append("None in this run.")

    fallback_rows = [
        (mode, i) for mode, rows in rows_by_mode.items()
        for i, r in enumerate(rows, start=1) if r["LLM"] == FALLBACK_PROVIDER
    ]
    if fallback_rows:
        lines += [
            "",
            f"> **Note:** {len(fallback_rows)} answer(s) came from the offline extractive fallback because the LLM API "
            "failed even after retries (e.g. rate limit), not from the LLM named above.",
        ]
        print(f"WARNING: {len(fallback_rows)} answers used the offline fallback: {fallback_rows}")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH} - Advanced RAG grounded {adv['grounded_correctly']}/{adv['questions']}")


if __name__ == "__main__":
    main()

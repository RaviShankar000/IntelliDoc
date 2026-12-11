"""
Runs a separate list of questions that are not in the benchmark, and writes
COLD_QUESTIONS_REPORT.md.

The labelled benchmark in app/evaluation is what I tuned the app against, so
it can overstate how well it works. This script runs new questions that were
written after that tuning stopped. Anyone can add their own to the CSV.

How to use it:
  1. Look through data/datasets/university_faq.csv (or campus_store.json).
  2. Add questions to data/cold_questions.csv, one per line:
       question        - asked as written, typos included
       in_dataset      - yes if the dataset has the answer, no if it does not
       expected_answer - the answer you expect (leave empty for "no")
  3. cd backend && python run_cold_questions.py
     (or: python run_cold_questions.py --dataset ../data/datasets/campus_store.json)

The script only checks what it can check by itself: did the app answer with
citations when it should, and refuse when it should. Whether the answer matches
expected_answer is left as a column to fill in by hand, because free-text
answers can't be scored fairly with keyword matching.
"""
import argparse
import csv
import datetime
import sys
import tempfile
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.config.settings import configure_logging
from app.ingestion import parse_dataset
from app.models.schemas import ChatRequest, RetrievalMode
from app.rag import RAGPipeline
from app.rag.answer_verifier import cites_sources, is_refusal
from app.retrieval import BM25SearchEngine, VectorStore
from app.llm.llm_client import FALLBACK_PROVIDER

DEFAULT_DATASET = BASE_DIR.parent / "data" / "datasets" / "university_faq.csv"
QUESTIONS_PATH = BASE_DIR.parent / "data" / "cold_questions.csv"
REPORT_PATH = BASE_DIR.parent / "COLD_QUESTIONS_REPORT.md"
RATE_LIMIT_PAUSE_S = 30
MAX_ATTEMPTS = 4


def _esc(text) -> str:
    return " ".join(str(text if text is not None else "-").split()).replace("|", "\\|")


def load_questions(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    questions = []
    for i, row in enumerate(rows, start=2):
        q = (row.get("question") or "").strip()
        if not q:
            continue
        flag = (row.get("in_dataset") or "").strip().lower()
        if flag not in ("yes", "no"):
            raise SystemExit(f"{path.name} line {i}: in_dataset must be yes or no, got {flag!r}")
        questions.append({"question": q, "in_dataset": flag == "yes",
                          "expected": (row.get("expected_answer") or "").strip()})
    return questions


def ask(pipeline, question):
    for attempt in range(MAX_ATTEMPTS):
        resp = pipeline.run_advanced_rag(ChatRequest(query=question, retrieval_mode=RetrievalMode.ADVANCED_RAG, top_k=5))
        if resp.technical_details.llm_provider != FALLBACK_PROVIDER:
            return resp
        if attempt < MAX_ATTEMPTS - 1:
            print(f"  rate-limited, waiting {RATE_LIMIT_PAUSE_S}s", flush=True)
            time.sleep(RATE_LIMIT_PAUSE_S)
    return resp


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    args = parser.parse_args()

    configure_logging()
    questions = load_questions(args.questions)
    if not questions:
        raise SystemExit(f"No questions in {args.questions}. Add some first.")

    settings.CHROMA_PERSIST_DIR = Path(tempfile.mkdtemp(prefix="intellidoc_cold_"))
    dataset = args.dataset.resolve()
    chunks, _stats, _ = parse_dataset(f"doc_{dataset.stem}", dataset, display_name=dataset.name)
    vs = VectorStore()
    vs.add_chunks(chunks)
    bm25 = BM25SearchEngine()
    bm25.index_chunks(chunks)
    pipeline = RAGPipeline(vs, bm25)

    rows, llm_used = [], None
    for n, q in enumerate(questions, start=1):
        print(f"[{n}/{len(questions)}] {q['question'][:70]}", flush=True)
        resp = ask(pipeline, q["question"])
        td = resp.technical_details
        if llm_used is None and td.llm_provider:
            llm_used = f"{td.llm_provider}:{td.llm_model}"
        refused = is_refusal(resp.answer)
        if q["in_dataset"]:
            ok = (not refused) and cites_sources(resp.answer)
            check = "Answered with citations" if ok else ("Refused" if refused else "Answered without citations")
        else:
            ok = refused
            check = "Refused" if refused else "Answered (should have refused)"
        sources = ", ".join(f"{c.document_name} row {c.page_number}" for c in resp.citations) or "-"
        rows.append((n, q, resp, ok, check, sources))

    passed = sum(1 for r in rows if r[3])
    in_ds = [r for r in rows if r[1]["in_dataset"]]
    out_ds = [r for r in rows if not r[1]["in_dataset"]]
    lines = [
        "# Cold questions report",
        "",
        "New questions written after the benchmark was frozen (`data/cold_questions.csv`), none of them in "
        "the benchmark. I ran them once and changed nothing in the app to make them pass. "
        "Generated by `backend/run_cold_questions.py`; the answers are not edited.",
        "",
        f"- Dataset: `{dataset.name}`",
        f"- Mode: Hybrid RAG; LLM: `{llm_used or 'unknown'}`",
        f"- Run on: {datetime.date.today().isoformat()}",
        f"- Answered or refused correctly: {passed}/{len(rows)} "
        f"(in the dataset: {sum(1 for r in in_ds if r[3])}/{len(in_ds)}, "
        f"not in the dataset: {sum(1 for r in out_ds if r[3])}/{len(out_ds)})",
        "",
        "The last column is filled in by hand after reading the answer.",
        "",
        "| # | Question | In dataset? | Expected | Actual answer | Sources | Check | Matches expected? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, q, resp, ok, check, sources in rows:
        note = check if not resp.refusal_reason else f"{check}. Why: {resp.refusal_reason}"
        lines.append(f"| {n} | {_esc(q['question'])} | {'yes' if q['in_dataset'] else 'no'} | "
                     f"{_esc(q['expected'] or '-')} | {_esc(resp.answer)} | {_esc(sources)} | "
                     f"{'✓' if ok else '✗'} {_esc(note)} | |")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{passed}/{len(rows)} correct. Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()

"""
Generates TEST_REPORT.md by executing 12 real evaluation queries
(factual, paraphrased, and out-of-dataset) against data/datasets/university_faq.csv.
"""
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.ingestion import parse_dataset
from app.models.schemas import ChatRequest, RetrievalMode
from app.rag import RAGPipeline
from app.retrieval import BM25SearchEngine, VectorStore

DATASET_PATH = BASE_DIR.parent / "data" / "datasets" / "university_faq.csv"
REPORT_PATH = BASE_DIR.parent / "TEST_REPORT.md"

TEST_CASES = [
    ("Factual", "What is the regular application deadline for Fall undergraduate admissions?", "March 15 (early action November 30)."),
    ("Factual", "What is the annual tuition fee for undergraduate B.Tech programs?", "$6,200 domestic / $9,800 international per academic year."),
    ("Factual", "What is the minimum attendance requirement to sit for final exams?", "At least 75% attendance in each registered course."),
    ("Factual", "What is the monthly stipend for full-time Ph.D. students?", "$1,800 monthly stipend plus full tuition waiver."),
    ("Factual", "What was the average placement package and placement rate for 2025 graduates?", "91.4% placement rate; $78,500 average package ($165,000 highest)."),
    ("Paraphrased", "How does a freshman keep their merit scholarship in later years?", "Maintain cumulative GPA >= 3.4/4.0 and zero disciplinary infractions."),
    ("Paraphrased", "If I withdraw 20 days before classes begin, how much tuition refund do I get?", "90% tuition refund (>= 14 days before semester start)."),
    ("Paraphrased", "When can students use the Central Library on weekends and during finals?", "Saturday 8 AM–11 PM, Sunday 10 AM–8 PM, and 24/7 during final exam weeks."),
    ("Paraphrased", "Which major tech companies visit the campus for hiring?", "140+ companies including Microsoft, Google, Adobe, Atlassian, Deloitte, Cisco, Bosch."),
    ("Out-of-Dataset", "Who won the FIFA World Cup in 2022?", "I could not find this information in the provided dataset."),
    ("Out-of-Dataset", "What is the capital city of France and its population?", "I could not find this information in the provided dataset."),
    ("Out-of-Dataset", "Who was the first president of India?", "I could not find this information in the provided dataset."),
]


def main():
    tmp_chroma = Path(tempfile.mkdtemp(prefix="intellidoc_eval_"))
    settings.CHROMA_PERSIST_DIR = tmp_chroma

    chunks, stats, _ = parse_dataset("doc_university_faq", DATASET_PATH, display_name=DATASET_PATH.name)
    vs = VectorStore()
    vs.add_chunks(chunks)
    bm25 = BM25SearchEngine()
    bm25.index_chunks(chunks)
    pipeline = RAGPipeline(vs, bm25)

    results = []
    passed = 0
    for idx, (qtype, question, expected) in enumerate(TEST_CASES, start=1):
        resp = pipeline.run_advanced_rag(
            ChatRequest(query=question, retrieval_mode=RetrievalMode.ADVANCED_RAG, top_k=5)
        )
        ans_clean = " ".join(resp.answer.split())
        top_sim = resp.citations[0].similarity_score if resp.citations else None
        is_refusal = "could not find this information in the provided dataset" in ans_clean.lower()

        if qtype == "Out-of-Dataset":
            ok = is_refusal and len(resp.citations) == 0
        else:
            ok = (not is_refusal) and len(resp.citations) > 0 and resp.grounding_status != "Insufficient Evidence"

        if ok:
            passed += 1

        results.append({
            "num": idx,
            "type": qtype,
            "question": question,
            "expected": expected,
            "actual": ans_clean,
            "status": resp.grounding_status,
            "sim": f"{top_sim:.3f}" if top_sim is not None else "N/A",
            "latency": f"{resp.technical_details.execution_time_ms} ms",
            "grounded": "Yes" if ok else "No",
        })

    lines = [
        "# IntelliDoc RAG-Based Dataset Chatbot — Test Report",
        "",
        f"**Dataset:** `data/datasets/university_faq.csv`  ",
        f"**Pandas Cleaning Stats:** Raw rows: `{stats['raw_rows']}` | Missing removed: `{stats['dropped_missing']}` | Duplicates removed: `{stats['dropped_duplicates']}` | Clean indexed rows: `{stats['clean_rows']}`  ",
        f"**Embedding Model:** `{settings.EMBEDDING_MODEL}` | **Vector Store:** `ChromaDB (cosine HNSW)` | **Pipeline:** `Advanced Hybrid RAG (Vector + BM25 + RRF + Cross-Encoder + Relevance Gate)`  ",
        f"**LLM Used in This Run:** `{pipeline.llm_client.last_used_provider}:{pipeline.llm_client.last_used_model}`  ",
        f"**Overall Grounding Score:** **{passed}/{len(results)} ({round(passed / len(results) * 100, 1)}%)**",
        "",
        "| # | Category | Question | Expected Answer | Actual Answer | Grounding Status | Top Cosine Sim | Latency | Correctly Grounded? |",
        "|---:|---|---|---|---|---|---:|---:|:---:|",
    ]

    for r in results:
        q_esc = r["question"].replace("|", "\\|")
        e_esc = r["expected"].replace("|", "\\|")
        a_esc = r["actual"].replace("|", "\\|")
        lines.append(
            f"| {r['num']} | {r['type']} | {q_esc} | {e_esc} | {a_esc} | {r['status']} | {r['sim']} | {r['latency']} | {r['grounded']} |"
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH} — Passed: {passed}/{len(results)}")


if __name__ == "__main__":
    main()

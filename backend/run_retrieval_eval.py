"""Measures retrieval quality on the hard retrieval benchmark (no LLM calls).

    cd backend && python run_retrieval_eval.py      # writes ../RETRIEVAL_REPORT.md
"""
import datetime
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean, median

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.evaluation.retrieval_benchmark import RETRIEVAL_CASES
from app.ingestion import parse_dataset
from app.reranking import get_shared_reranker
from app.retrieval import BM25SearchEngine, VectorStore, reciprocal_rank_fusion

DATASET = BASE_DIR.parent / "data" / "datasets" / "university_faq.csv"
REPORT = BASE_DIR.parent / "RETRIEVAL_REPORT.md"


def main():
    settings.CHROMA_PERSIST_DIR = Path(tempfile.mkdtemp(prefix="intellidoc_reval_"))
    chunks, _, _ = parse_dataset("doc_faq", DATASET, display_name=DATASET.name)
    vs, bm, rr = VectorStore(), BM25SearchEngine(), get_shared_reranker()
    vs.add_chunks(chunks)
    bm.index_chunks(chunks)
    rid = lambda c: (c.row_data or {}).get("id")

    ranked = {"Dense (vector only)": [], "BM25 only": [], "RRF (dense + BM25)": [], "RRF + cross-encoder rerank": []}
    timing = {k: [] for k in ranked}
    misses = []
    for question, row in RETRIEVAL_CASES:
        q = bm.correct_spelling(question)
        t = time.time(); dense = vs.search(q, top_k=20); timing["Dense (vector only)"].append(time.time() - t)
        t = time.time(); sparse = bm.search(q, top_k=20); timing["BM25 only"].append(time.time() - t)
        t = time.time(); fused = reciprocal_rank_fusion(dense, sparse); timing["RRF (dense + BM25)"].append(time.time() - t)
        t = time.time(); reranked = rr.rerank(q, fused, top_k=20); timing["RRF + cross-encoder rerank"].append(time.time() - t)
        for name, lst in (("Dense (vector only)", dense), ("BM25 only", sparse),
                          ("RRF (dense + BM25)", fused), ("RRF + cross-encoder rerank", reranked)):
            ids = [rid(c) for c in lst]
            ranked[name].append((ids, row))
            if name == "RRF + cross-encoder rerank" and row not in ids[:5]:
                misses.append((question, row, ids[:5]))

    def metric(rows, k):
        recall = mean(1.0 if row in ids[:k] else 0.0 for ids, row in rows)
        mrr = mean(next((1 / (i + 1) for i, x in enumerate(ids) if x == row), 0.0) for ids, row in rows)
        return recall, recall / k, mrr  # one relevant row per question: precision@k = recall@k / k

    lines = [
        "# Retrieval Report: hard paraphrase benchmark",
        "",
        f"Generated on {datetime.date.today().isoformat()} by `backend/run_retrieval_eval.py` (no LLM involved).",
        "",
        f"{len(RETRIEVAL_CASES)} questions written to avoid the dataset's wording (synonyms, slang, indirect phrasing), "
        "each labelled with the one FAQ row that answers it (`backend/app/evaluation/retrieval_benchmark.py`). "
        "Each question has exactly one relevant row, so Precision@k = Recall@k / k.",
        "",
        "| Method | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR | Median time |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in ranked.items():
        r1, _, mrr = metric(rows, 1)
        r3, _, _ = metric(rows, 3)
        r5, p5, _ = metric(rows, 5)
        lines.append(f"| {name} | {r1:.2f} | {r3:.2f} | {r5:.2f} | {p5:.2f} | {mrr:.3f} | {median(timing[name]) * 1000:.1f} ms |")
        print(f"{name:28} R@1={r1:.2f} R@3={r3:.2f} R@5={r5:.2f} MRR={mrr:.3f}")
    lines += ["", "## Misses in the final ranking (right row not in the top 5)", ""]
    if misses:
        lines += ["| Question | Expected | Top 5 retrieved |", "|---|---|---|"]
        lines += [f"| {q} | {row} | {', '.join(i for i in ids if i)} |" for q, row, ids in misses]
    else:
        lines.append("None.")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()

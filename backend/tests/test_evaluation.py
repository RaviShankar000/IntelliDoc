"""Scoring logic of the labelled University FAQ benchmark."""
from pathlib import Path

from app.config import settings
from app.evaluation import BENCHMARK_CASES, score_response, summarize
from app.ingestion import parse_dataset
from app.models.schemas import ChatRequest
from app.rag import RAGPipeline
from app.retrieval import BM25SearchEngine, VectorStore

SAMPLE_CSV = Path(__file__).resolve().parents[2] / "data" / "datasets" / "university_faq.csv"


def test_benchmark_rows_exist_in_dataset():
    import pandas as pd
    ids = set(pd.read_csv(SAMPLE_CSV, dtype=str)["id"])
    assert len(BENCHMARK_CASES) >= 10
    for case in BENCHMARK_CASES:
        assert case["expected_row"] is None or case["expected_row"] in ids


def test_benchmark_scores_offline_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHROMA_PERSIST_DIR", tmp_path / "chroma_eval")
    chunks, _, _ = parse_dataset("doc_eval", SAMPLE_CSV, display_name="university_faq.csv")
    vs = VectorStore()
    vs.add_chunks(chunks)
    bm = BM25SearchEngine()
    bm.index_chunks(chunks)
    pipe = RAGPipeline(vs, bm)

    rows = [score_response(c, pipe.run_advanced_rag(ChatRequest(query=c["question"]))) for c in BENCHMARK_CASES]
    s = summarize(rows)
    assert s["refusal_accuracy"] == 100.0
    assert s["retrieval_hit_rate"] >= 80.0
    assert s["grounded_correctly"] >= 10


def test_fact_matching_tolerates_llm_formatting():
    from types import SimpleNamespace as NS
    case = BENCHMARK_CASES[1]  # $6,200 / $9,800
    resp = NS(
        answer="Tuition is **$6,200** (domestic) and $9 800 (international) [1]",
        retrieved_chunks=[NS(row_data={"id": "FAQ-006"})],
        citations=[NS(similarity_score=0.8)],
        grounding_status="Fully Supported",
        technical_details=NS(execution_time_ms=10.0),
    )
    r = score_response(case, resp)
    assert r["Answer Correct"] and r["Retrieval Correct"] and r["Expected Row Rank"] == 1

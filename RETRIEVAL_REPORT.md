# Retrieval Report: hard paraphrase benchmark

Generated on 2026-12-11 by `backend/run_retrieval_eval.py` (no LLM involved).

29 questions written to avoid the dataset's wording (synonyms, slang, indirect phrasing), each labelled with the one FAQ row that answers it (`backend/app/evaluation/retrieval_benchmark.py`). Each question has exactly one relevant row, so Precision@k = Recall@k / k.

| Method | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR | Median time |
|---|---:|---:|---:|---:|---:|---:|
| Dense (vector only) | 0.90 | 0.93 | 1.00 | 0.20 | 0.931 | 10.4 ms |
| BM25 only | 0.52 | 0.72 | 0.76 | 0.15 | 0.629 | 0.2 ms |
| RRF (dense + BM25) | 0.69 | 0.79 | 0.83 | 0.17 | 0.764 | 0.4 ms |
| RRF + cross-encoder rerank | 0.83 | 1.00 | 1.00 | 0.20 | 0.908 | 116.5 ms |

## Misses in the final ranking (right row not in the top 5)

None.

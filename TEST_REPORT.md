# IntelliDoc RAG-Based Dataset Chatbot — Test Report

**Generated:** 2026-12-10 by `backend/run_dataset_test_report.py`  
**Dataset:** `data/datasets/university_faq.csv`  
**Pandas Cleaning Stats:** Raw rows: `37` | Missing removed: `1` | Duplicates removed: `1` | Clean indexed rows: `35`  
**Embedding Model:** `all-MiniLM-L6-v2` | **Vector Store:** `ChromaDB (cosine HNSW)`  
**LLM Used in This Run:** `groq:openai/gpt-oss-120b`  
**Overall Grounding Score (Advanced RAG):** **12/12 (100.0%)**

## How answers are scored

- **Retrieval correct** — the FAQ row that holds the answer is in the evidence sent to the LLM (out-of-dataset: no evidence passed the relevance gate).
- **Answer correct** — the answer contains every expected key fact (out-of-dataset: it gives the exact refusal).
- **Correctly grounded** — in-dataset questions are answered with citations; out-of-dataset questions are refused with no citations (no answer from the LLM's general knowledge).

## Retrieval & answer quality by mode

| Mode | Retrieval hit rate | MRR | Answer accuracy (in-dataset) | Refusal accuracy (out-of-dataset) | Correctly grounded | Avg latency |
|---|---:|---:|---:|---:|---:|---:|
| Basic RAG (vector only) | 100.0% | 1.0 | 100.0% | 100.0% | 12/12 | 643.7 ms |
| Advanced RAG (hybrid + rerank + gate) | 100.0% | 1.0 | 100.0% | 100.0% | 12/12 | 973.0 ms |
| Agentic RAG (multi-step) | 100.0% | 1.0 | 100.0% | 100.0% | 12/12 | 2919.4 ms |

## Detailed results (Advanced RAG)

| # | Category | Question | Expected Answer | Actual Answer | Expected Row (rank) | Retrieval Correct | Answer Correct | Grounding Status | Top Cosine Sim | Latency | Correctly Grounded? |
|---:|---|---|---|---|---|:---:|:---:|---|---:|---:|:---:|
| 1 | Factual | What is the regular application deadline for Fall undergraduate admissions? | March 15 (early action November 30). | The regular application deadline for Fall undergraduate admissions is March 15 each year. 【1】 | FAQ-001 (#1) | Yes | Yes | Fully Supported | 0.851 | 598.55 ms | Yes |
| 2 | Factual | What is the annual tuition fee for undergraduate B.Tech programs? | $6,200 domestic / $9,800 international per academic year. | The annual tuition fee for undergraduate B‑Tech programs is **$6,200 per academic year for domestic students** and **$9,800 per academic year for international students** (paid in two semester installments)【1】. | FAQ-006 (#1) | Yes | Yes | Fully Supported | 0.83 | 1083.52 ms | Yes |
| 3 | Factual | What is the minimum attendance requirement to sit for final exams? | At least 75% attendance in each registered course. | Students must maintain at least 75 % attendance in each registered course to be eligible for end‑semester examinations. Medical exemptions of up to 10 % may be granted with Dean approval【1】. | FAQ-013 (#1) | Yes | Yes | Fully Supported | 0.818 | 1442.02 ms | Yes |
| 4 | Factual | What is the monthly stipend for full-time Ph.D. students? | $1,800 monthly stipend plus full tuition waiver. | Full-time Ph.D. students receive a monthly stipend of **$1,800**【1】. | FAQ-011 (#1) | Yes | Yes | Fully Supported | 0.581 | 915.14 ms | Yes |
| 5 | Factual | What was the average placement package and placement rate for 2025 graduates? | 91.4% placement rate; $78,500 average package ($165,000 highest). | For the class of 2025, 91.4 % of eligible students were placed, with an average annual placement package of $78,500【1】. | FAQ-024 (#1) | Yes | Yes | Fully Supported | 0.804 | 1021.29 ms | Yes |
| 6 | Paraphrased | How does a freshman keep their merit scholarship in later years? | Maintain cumulative GPA >= 3.4/4.0 and zero disciplinary infractions. | A freshman must keep a cumulative GPA of at least 3.4 (out of 4.0) and have no disciplinary infractions by the end of each academic year to retain the merit scholarship in subsequent years【1】. | FAQ-010 (#1) | Yes | Yes | Fully Supported | 0.679 | 921.71 ms | Yes |
| 7 | Paraphrased | If I withdraw 20 days before classes begin, how much tuition refund do I get? | 90% tuition refund (>= 14 days before semester start). | Students who withdraw at least 14 days before the semester starts receive a **90 % tuition refund**. Since 20 days before classes is beyond that 14‑day threshold, you would be eligible for a 90 % refund of tuition [1]. | FAQ-007 (#1) | Yes | Yes | Fully Supported | 0.796 | 1410.65 ms | Yes |
| 8 | Paraphrased | When can students use the Central Library on weekends and during finals? | Saturday 8 AM–11 PM, Sunday 10 AM–8 PM, and 24/7 during final exam weeks. | Students can access the Central Library on weekends as follows: - **Saturday:** 8:00 AM – 11:00 PM - **Sunday:** 10:00 AM – 8:00 PM During final‑exam weeks, the library’s reading halls stay open **24 hours a day, 7 days a week**【1】. | FAQ-021 (#1) | Yes | Yes | Fully Supported | 0.679 | 908.56 ms | Yes |
| 9 | Paraphrased | Which major tech companies visit the campus for hiring? | 140+ companies including Microsoft, Google, Adobe, Atlassian, Deloitte, Cisco, Bosch. | The campus sees visits from many leading tech firms, such as **Microsoft, Google, Adobe, Atlassian, Cisco**, and **Bosch** (among over 140 companies overall) [1]. | FAQ-026 (#1) | Yes | Yes | Fully Supported | 0.629 | 2878.74 ms | Yes |
| 10 | Out-of-Dataset | Who won the FIFA World Cup in 2022? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | Yes | Yes | Insufficient Evidence | N/A | 208.4 ms | Yes |
| 11 | Out-of-Dataset | What is the capital city of France and its population? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | Yes | Yes | Insufficient Evidence | N/A | 144.79 ms | Yes |
| 12 | Out-of-Dataset | Who was the first president of India? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | — | Yes | Yes | Insufficient Evidence | N/A | 142.76 ms | Yes |

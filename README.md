# IntelliDoc: RAG Chatbot for a University FAQ Dataset

IntelliDoc is a chatbot that answers questions **only** from the dataset you give it. It finds the most relevant rows, sends just those rows to an open-weight LLM, and if the answer isn't in the data it says so instead of guessing:

> I could not find this information in the provided dataset.

**Live app (Streamlit):** https://intellidoc-nw7kkgebbtrgtz82kr6sbq.streamlit.app/

The app runs on free hosting. If nobody has opened it for a while, the first load takes about a minute while the models start; after that answers come back in 1–2 seconds.

---

## Contents

1. [What I built](#1-what-i-built)
2. [Tech stack](#2-tech-stack)
3. [Architecture](#3-architecture)
4. [How each step is done](#4-how-each-step-is-done)
5. [The grounding rule](#5-the-grounding-rule-no-answers-from-general-knowledge)
6. [Streamlit interface](#6-streamlit-interface)
7. [Testing and results](#7-testing-and-results)
8. [Setup and running](#8-setup-and-running)
9. [Project structure](#9-project-structure)
10. [Bonus features](#10-bonus-features)
11. [Problems I ran into](#11-problems-i-ran-into)
12. [Limitations and what I'd improve](#12-limitations-and-what-id-improve)
13. [Beyond the assignment](#13-beyond-the-assignment-react--fastapi-version)

---

## 1. What I built

The assignment was to build a RAG chatbot that stays strictly within a dataset. My dataset is a FAQ for a fictional university (Greenfield University) covering admissions, fees, scholarships, exams, the library, hostels, placements and so on. Every question is answered from these rows or refused.

Checklist against the brief:

| Requirement | Done | Where |
|---|:---:|---|
| Load CSV/JSON, clean missing and duplicate records | ✅ | `backend/app/ingestion/dataset_parser.py` |
| Turn each row into a searchable text chunk | ✅ | same file, `_format_row_text()` |
| Embeddings with Sentence Transformers | ✅ | `all-MiniLM-L6-v2`, `backend/app/retrieval/vector_store.py` |
| Vector index in FAISS/ChromaDB | ✅ | ChromaDB (cosine similarity) |
| Retrieve top-k records per question | ✅ | top-k is adjustable in the UI (default 5) |
| Send only retrieved context + question to the LLM | ✅ | `backend/app/llm/openrouter_client.py` |
| Prompt the LLM to use only the context and refuse otherwise | ✅ | [section 5](#5-the-grounding-rule-no-answers-from-general-knowledge) |
| Streamlit chat UI with sources | ✅ | `backend/streamlit_app.py` |
| Test factual, paraphrased and out-of-dataset questions | ✅ | [TEST_REPORT.md](TEST_REPORT.md) |

Deliverables:

| Deliverable | File |
|---|---|
| Source dataset | [`data/datasets/university_faq.csv`](data/datasets/university_faq.csv) (also [`.json`](data/datasets/university_faq.json)) |
| Python source code | [`backend/`](backend/) |
| requirements.txt | [`backend/requirements.txt`](backend/requirements.txt) (the root [`requirements.txt`](requirements.txt) points to it) |
| README with setup/run instructions | this file, [section 8](#8-setup-and-running) |
| Screenshots | [`screenshots/`](screenshots/), shown in [section 6](#6-streamlit-interface) |
| Test report (10+ questions) | [`TEST_REPORT.md`](TEST_REPORT.md): 12 questions |

---

## 2. Tech stack

| Part | What I used | Why |
|---|---|---|
| Language | Python (developed on 3.9.6; the hosted versions run on 3.11+) | |
| Data loading/cleaning | Pandas | |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` (384 dimensions) | Small, fast on CPU, and good enough for short FAQ text |
| Vector database | ChromaDB | I picked it over FAISS because it stores metadata (row id, category, the original row) next to each vector, so I can show the source row in the UI without keeping a separate lookup table |
| LLM | Groq, `openai/gpt-oss-120b` (open-weight) | Fast and free for this amount of traffic. Ollama and Hugging Face also work (see [section 10](#10-bonus-features)) |
| UI | Streamlit | |
| Extra retrieval | BM25 (`rank-bm25`) + cross-encoder reranker `ms-marco-MiniLM-L-6-v2` | Used in the "Hybrid RAG" mode, explained below |

---

## 3. Architecture

The pipeline follows the architecture from the brief:

```
User question
   → embedding model (all-MiniLM-L6-v2)
   → vector database (ChromaDB)
   → top-k relevant records
   → LLM prompt with only that context (Groq gpt-oss-120b)
   → grounded answer with citations
   → Streamlit UI
```

In the default "Hybrid RAG" mode I added a few steps between retrieval and the LLM, because plain vector search sometimes returned rows that were only loosely related:

```
question ─┬─ vector search (ChromaDB, top 20) ─┐
          └─ keyword search (BM25, top 20) ────┴─ merge (Reciprocal Rank Fusion)
                                                   → rerank with a cross-encoder, keep top-k
                                                   → relevance check (drop rows that don't really match)
                                                   → if nothing is left: refuse, without calling the LLM
                                                   → otherwise: LLM answer → check the answer against the rows
```

The UI has three modes, so the simple pipeline from the brief is still there:

- **Basic RAG**: exactly the brief's architecture (vector search → top-k → LLM).
- **Hybrid RAG** (default): the version above.
- **Agentic RAG**: if the first search doesn't find enough, it rewrites the query and searches again (up to 3 rounds).

---

## 4. How each step is done

### Step 1: Load the dataset and clean it

`load_dataset_dataframe()` in `dataset_parser.py` reads CSV or JSON with Pandas, then:

- trims whitespace and turns empty strings / `"nan"` into real missing values,
- drops fully empty rows,
- drops rows where the **question or answer is missing** (a FAQ row without an answer is useless),
- drops **duplicate rows** (compared on the content columns, ignoring the id).

On the sample file this gives:

| Raw rows | Missing removed | Duplicates removed | Clean rows indexed |
|---:|---:|---:|---:|
| 37 | 1 (`FAQ-036`, no question or answer) | 1 (`FAQ-035` appears twice) | **35** |

I left those two bad rows in the CSV on purpose so the cleaning step has something to do. The app also shows these numbers on the Documents page.

It also handles messier uploads: CSVs saved from Excel (Windows-1252 encoding), semicolon- or tab-separated files, and JSON shaped as a list of objects or wrapped like `{"records": [...]}`. Bad files get a readable error instead of a crash.

### Step 2: Prepare documents (row → text chunk)

Each cleaned row becomes **one chunk**. I didn't split rows further because every FAQ answer is short and self-contained. A chunk looks like this:

```
[TUITION & FEES]
Id: FAQ-006
Category: Tuition & Fees
Question: What is the annual tuition fee for undergraduate engineering programs?
Answer: Annual tuition for B.Tech programs is $6,200 per academic year for domestic students ...
Department: Finance Office
Contact Email: finance@greenfield.edu
```

Putting the column names in the text helps both the embedding model and keyword search. The original row is also stored as metadata so the UI can show it as a table/JSON.

### Step 3: Create embeddings

`all-MiniLM-L6-v2` from Sentence Transformers turns each chunk (and later each question) into a 384-number vector. It runs on CPU in well under a second for the whole dataset.

### Step 4: Build the vector index

The vectors go into a ChromaDB collection using cosine distance. Each entry keeps the row number, category, document name and the original row.

### Step 5: Retrieve context

For a question, the same model embeds it and ChromaDB returns the closest rows. Top-k defaults to 5 and can be changed in the UI (2–10). Each retrieved row keeps its cosine similarity, which the UI shows as "Sim 82%".

### Step 6: Generate the answer

Only the retrieved rows (numbered `[1]`, `[2]`, …) and the question are sent to the LLM, plus the last few chat messages so follow-ups like "what about Sunday?" make sense. Nothing else from the dataset is included.

### Step 7: Ground the answer

See the next section; this is the most important part.

### Step 8: Streamlit UI

See [section 6](#6-streamlit-interface).

### Step 9: Testing

See [section 7](#7-testing-and-results).

---

## 5. The grounding rule (no answers from general knowledge)

The system prompt starts with the exact wording from the assignment:

```
Answer using only the retrieved context. If the context does not contain the answer, say:
"I could not find this information in the provided dataset." Do not invent facts.
STRICT RULES:
1. Use ONLY facts explicitly present in the retrieved context below. Never use pretrained or general knowledge.
2. If the context does not answer the question or is unrelated, respond with EXACTLY:
   "I could not find this information in the provided dataset."
3. Do NOT extrapolate, guess, or invent numbers, names, or policies.
4. Cite supporting sources inline using bracketed numbers such as [1], [2].
```

(from `generate_answer()` in `backend/app/llm/openrouter_client.py`)

While testing I noticed the prompt alone isn't always enough. If you ask "Who won the 2022 World Cup?", vector search still returns the five "closest" FAQ rows (they're just not related), and a big LLM is sometimes tempted to answer anyway. So I added two checks around the LLM:

1. **Before the LLM: a relevance check** (`backend/app/rag/relevance_gate.py`). The cross-encoder scores every retrieved row against the question. Rows that score too low are dropped. As a reference point I also score a deliberately unrelated "control" sentence (about baking bread and bicycle repair). A row has to beat it clearly to count as relevant. If **no** row passes, the app returns the refusal message straight away and **doesn't call the LLM at all**. That's why out-of-dataset questions are answered in ~200 ms.
2. **After the LLM: an answer check** (`backend/app/rag/answer_verifier.py`). It checks that the cited rows really were retrieved (and belong to the selected file), and that the numbers in the answer appear in those rows. A number that doesn't match is flagged as "Partially Supported"; an answer with no supporting rows is replaced with the refusal message.

Every answer in the UI is labelled **Grounded Answer** (with citations) or **Insufficient Evidence**.

---

## 6. Streamlit interface

`backend/streamlit_app.py`. The dark, ChatGPT-style layout:

- **Sidebar**: New chat, Documents, Evaluation, the loaded file, and recent chats.
- **Chat**: your question on the right; the answer below with its status (Grounded / Insufficient Evidence), the model used, the response time, numbered source pills with similarity scores, and an expander that shows the retrieved rows with their cosine and rerank scores.
- **Input bar**: `+` to upload your own CSV/JSON/PDF, the question box, and a menu to switch LLM, retrieval mode and top-k.
- **Pipeline** button: shows the steps the last question went through.
- **Documents** page: the cleaning numbers and a preview of the cleaned dataset.
- **Evaluation** page: runs the 12-question benchmark and compares retrieval modes.

### Screenshots

| | |
|---|---|
| **Home** ![Home](screenshots/01_home.png) | **Factual question with sources** ![Factual answer](screenshots/02_factual_answer_with_sources.png) |
| **Retrieved source rows with scores** ![Source rows](screenshots/03_retrieved_source_rows.png) | **Paraphrased question** ![Paraphrased](screenshots/04_paraphrased_question.png) |
| **Out-of-dataset question refused** ![Refusal](screenshots/05_out_of_dataset_refusal.png) | **Pipeline steps** ![Pipeline](screenshots/06_pipeline_trace.png) |
| **Dataset cleaning + preview** ![Documents](screenshots/07_dataset_cleaning_preview.png) | **Evaluation page** ![Evaluation](screenshots/08_evaluation_benchmark.png) |
| **Per-question benchmark results** ![Per question](screenshots/09_evaluation_per_question.png) | |

---

## 7. Testing and results

### Test report

[TEST_REPORT.md](TEST_REPORT.md) has **12 questions**: 5 factual, 4 paraphrased (worded differently from the dataset) and 3 out-of-dataset. For each one it lists the expected answer, the actual answer from Groq, which row it should come from, whether that row was retrieved, and whether the answer was correctly grounded.

Results with Groq `gpt-oss-120b`:

| Mode | Right row retrieved | Answer correct | Out-of-dataset refused | Correctly grounded | Avg time |
|---|---:|---:|---:|---:|---:|
| Basic RAG | 100% | 100% | 100% | 12/12 | 0.64 s |
| Hybrid RAG | 100% | 100% | 100% | 12/12 | 0.97 s |
| Agentic RAG | 100% | 100% | 100% | 12/12 | 2.92 s |

A few examples from the report:

| Type | Question | Answer |
|---|---|---|
| Factual | What is the minimum attendance requirement to sit for final exams? | At least 75% attendance in each registered course (medical exemptions up to 10% with Dean approval) [1] |
| Paraphrased | If I withdraw 20 days before classes begin, how much tuition refund do I get? | 90% refund, since it's more than 14 days before the semester starts [1] |
| Out-of-dataset | Who won the FIFA World Cup in 2022? | I could not find this information in the provided dataset. |

How I decide "correct": each test question is labelled with the FAQ row that holds the answer and the key facts the answer must contain (`backend/app/evaluation/benchmark.py`). An answer counts as correct only if it contains all of them. An out-of-dataset question counts as correct only if it gets the exact refusal with no citations.

To regenerate the report (uses the LLM from your `.env`):

```bash
cd backend
python run_dataset_test_report.py      # writes ../TEST_REPORT.md
```

### Automated tests

There are 77 pytest tests covering ingestion and cleaning, retrieval, citations, the refusal behaviour, the benchmark scoring, bad uploads and so on. They run offline (no API key needed) against a temporary database:

```bash
cd backend
python -m pytest -q
```

---

## 8. Setup and running

### Requirements

- Python 3.9 or newer
- A free Groq API key from https://console.groq.com/keys (or Ollama running locally, see below)
- About 500 MB of disk for the two small models, which download automatically on first run

### Steps

```bash
# 1. Clone
git clone https://github.com/RaviShankar000/IntelliDoc.git
cd IntelliDoc/backend

# 2. Virtual environment + dependencies
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env
# open .env and set:  GROQ_API_KEY=your_key_here

# 4. Run the chatbot
streamlit run streamlit_app.py
```

It opens at http://localhost:8501 with the university FAQ already loaded. Run `streamlit` from inside `backend/` so it picks up the theme in `backend/.streamlit/`.

### Using Ollama instead of Groq (fully local)

```bash
ollama pull llama3.2
```

Then in `.env` set `LLM_PROVIDER=ollama` (and `OLLAMA_MODEL=llama3.2`), or just pick "Ollama (Local)" from the model menu in the app.

### Without any API key

If no LLM is configured the app still runs: it falls back to returning the retrieved rows directly ("Based on the retrieved evidence: ...") and the header shows "Local Grounded". Useful for checking retrieval, but use Groq or Ollama for real answers.

### Main settings (`backend/.env`)

| Variable | In `.env.example` | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `ollama`, `huggingface`, `openrouter` or `auto` (first one with a key) |
| `GROQ_API_KEY` / `GROQ_MODEL` | – / `openai/gpt-oss-120b` | Groq credentials and model |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2` | Local Ollama |
| `HF_API_KEY` / `HF_MODEL` | – / `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face Inference API |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model |
| `DEBUG_MODE` | `false` | Print retrieval scores and relevance decisions to the console |

---

## 9. Project structure

Only the files relevant to the assignment:

```
IntelliDoc/
├── data/datasets/
│   ├── university_faq.csv          # the dataset (37 raw rows → 35 after cleaning)
│   └── university_faq.json         # same data as JSON
├── backend/
│   ├── streamlit_app.py            # the Streamlit chatbot (UI)
│   ├── run_dataset_test_report.py  # generates TEST_REPORT.md
│   ├── requirements.txt
│   ├── .env.example
│   ├── app/
│   │   ├── ingestion/dataset_parser.py   # steps 1–2: load, clean, row → chunk
│   │   ├── retrieval/vector_store.py     # steps 3–5: embeddings + ChromaDB search
│   │   ├── retrieval/bm25_search.py      # keyword search (hybrid mode)
│   │   ├── retrieval/hybrid_rrf.py       # merges vector + keyword results
│   │   ├── reranking/reranker.py         # cross-encoder reranking
│   │   ├── rag/relevance_gate.py         # drops irrelevant rows / refuses early
│   │   ├── rag/rag_pipeline.py           # Basic and Hybrid RAG pipelines
│   │   ├── agents/langgraph_rag.py       # Agentic RAG (retry with rewritten query)
│   │   ├── llm/openrouter_client.py      # steps 6–7: prompt + Groq/Ollama/HF calls
│   │   ├── rag/answer_verifier.py        # checks the answer against the rows
│   │   └── evaluation/benchmark.py       # 12 labelled test questions + scoring
│   └── tests/                            # pytest suite
├── screenshots/                     # screenshots of the working chatbot
└── TEST_REPORT.md                   # test report
```

(The file is called `openrouter_client.py` for historical reasons; it handles all providers.)

---

## 10. Bonus features

All the suggested bonus features are in the Streamlit app:

| Bonus feature | How it shows up |
|---|---|
| Retrieved source rows | "Inspect N Retrieved Source Rows" under each answer shows the full original rows |
| Similarity scores | "Sim 82%" on every source pill; cosine and rerank scores in the expander |
| Conversation history | The last few messages are sent with each question (so follow-ups work), and past chats are listed under **Recents** |
| Source citations | Answers cite rows inline as [1], [2], matching the numbered source pills |
| Upload your own dataset | `+` in the input bar accepts CSV, JSON or PDF; it is cleaned, indexed and used immediately |
| Multiple LLM options | Groq (GPT-OSS 120B / 20B), Ollama (Llama 3.2, Mistral), Hugging Face (Llama 3.1 8B, or a small local Qwen model with no key), OpenRouter |
| Evaluation page | Runs the 12-question benchmark in any mix of modes and shows retrieval hit rate, MRR, answer accuracy, refusal accuracy, grounding and latency side by side |

---

## 11. Problems I ran into

- **The LLM answering out-of-dataset questions anyway.** Even with a strict prompt, it sometimes answered from the loosely related rows it was given. Fixed with the relevance check before the LLM and the answer check after it ([section 5](#5-the-grounding-rule-no-answers-from-general-knowledge)).
- **Paraphrased questions missing the right row.** Questions like "how much refund if I withdraw 20 days early" don't share many words with the FAQ text. Combining vector search (meaning) with BM25 (exact words) and then reranking fixed the cases I found.
- **Groq rate limits.** The free tier allows a limited number of tokens per minute, so running the full test report sometimes hit HTTP 429. The client now waits and retries as long as Groq asks, and the report marks any answer that didn't come from the LLM.
- **Follow-up questions.** At first every short question was mixed with words from the previous one, so "When is the add/drop deadline?" after a library question also searched for "library". Now history is only used for real follow-ups ("what about Sunday?", "is it open on holidays?").
- **Free hosting memory.** The FastAPI version needed ~505 MB with PyTorch, over the 512 MB free limit. I switched the hosted API to run the same two models through ONNX Runtime (~310 MB) and checked the scores still match.

---

## 12. Limitations and what I'd improve

- The dataset is small (35 rows), so the 100% scores mostly show the pipeline works end to end. A bigger, messier dataset would be a better test.
- The relevance thresholds were tuned on this dataset and a few test PDFs. Another domain might need them adjusted.
- The test report has 12 questions. I'd like 50+ with a few tricky ones (questions that mix two rows, or near-misses that should be refused).
- Uploaded files live only for the session (and until a restart) on the free hosting.
- PDFs need a text layer; scanned PDFs are rejected because there's no OCR.

---

## 13. Beyond the assignment: React + FastAPI version

Alongside the Streamlit app I also built the same pipeline as a web app with a separate backend:

- **Website (React):** https://intellidoc-rag.vercel.app (code in `frontend/`)
- **API (FastAPI):** https://intellidoc-api-pjgu.onrender.com/docs (code in `backend/app/`)

It adds per-browser sessions (each visitor only sees their own uploads), PDF documents with page citations, and two more retrieval modes for long PDFs. The Streamlit app and the API share the same code under `backend/app/`, so the retrieval and grounding logic is identical in both.

To run it locally:

```bash
# terminal 1 – API
cd backend && source venv/bin/activate
uvicorn app.main:app --reload --port 8000     # docs at http://localhost:8000/docs

# terminal 2 – website
cd frontend
npm install
npm run dev                                    # http://localhost:5173
```

The hosted API runs from the root `Dockerfile` on Render's free plan, so it may take ~1 minute to wake up after being idle.

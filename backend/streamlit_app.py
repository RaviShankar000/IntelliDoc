import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

# Ensure backend/ is on PYTHONPATH
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.ingestion import parse_dataset, parse_pdf, DocumentChunker
from app.llm import AVAILABLE_LLM_OPTIONS
from app.models.schemas import ChatRequest, ChunkingStrategy, DocumentChunk, RetrievalMode
from app.rag import RAGPipeline, QueryTransformer
from app.retrieval import VectorStore, BM25SearchEngine
from app.agents import AgenticRAGGraph

SAMPLE_DATASET = BASE_DIR.parent / "data" / "datasets" / "university_faq.csv"

EVAL_BENCHMARK_QUESTIONS = [
    {"type": "Factual", "question": "What is the regular application deadline for Fall undergraduate admissions?", "expected": "March 15 (early action November 30)"},
    {"type": "Factual", "question": "What is the annual tuition fee for B.Tech programs for domestic and international students?", "expected": "$6,200 domestic / $9,800 international"},
    {"type": "Factual", "question": "What percentage of attendance is mandatory to sit for final exams?", "expected": "At least 75% attendance"},
    {"type": "Factual", "question": "What is the monthly stipend for full-time Ph.D. students?", "expected": "$1,800 monthly stipend plus full tuition waiver"},
    {"type": "Paraphrased", "question": "How can a student keep their merit scholarship active next year?", "expected": "Maintain cumulative GPA >= 3.4/4.0 and zero disciplinary infractions"},
    {"type": "Paraphrased", "question": "If I drop out 20 days before classes begin, how much tuition do I get back?", "expected": "90% tuition refund (>= 14 days before semester start)"},
    {"type": "Paraphrased", "question": "When is the campus library open on Sundays and during finals?", "expected": "Sundays 10:00 AM to 8:00 PM; 24/7 during final exam weeks"},
    {"type": "Paraphrased", "question": "Which tech companies hire graduates from the university?", "expected": "Microsoft, Google, Adobe, Atlassian, Deloitte, Cisco, Bosch (140+ companies)"},
    {"type": "Out-of-Dataset", "question": "Who won the FIFA World Cup in 2022?", "expected": "I could not find this information in the provided dataset."},
    {"type": "Out-of-Dataset", "question": "What is the capital city of France and its population?", "expected": "I could not find this information in the provided dataset."},
]

st.set_page_config(
    page_title="IntelliDoc — RAG Dataset Chatbot",
    layout="wide",
)


@st.cache_resource
def init_engines():
    chroma_dir = Path(tempfile.mkdtemp(prefix="intellidoc_st_chroma_"))
    settings.CHROMA_PERSIST_DIR = chroma_dir
    vector_store = VectorStore()
    bm25_engine = BM25SearchEngine()
    rag_pipeline = RAGPipeline(vector_store=vector_store, bm25_engine=bm25_engine)
    agentic_graph = AgenticRAGGraph(vector_store=vector_store, bm25_engine=bm25_engine)
    return vector_store, bm25_engine, rag_pipeline, agentic_graph


def index_source_file(
    file_path: Path,
    display_name: str,
    doc_id: str,
    vector_store: VectorStore,
    bm25_engine: BM25SearchEngine,
):
    suffix = file_path.suffix.lower()
    vector_store.clear_all()

    if suffix in {".csv", ".json"}:
        chunks, stats, df = parse_dataset(
            document_id=doc_id,
            file_path=file_path,
            display_name=display_name,
        )
    elif suffix == ".pdf":
        parsed = parse_pdf(file_path, max_pages=50)
        chunker = DocumentChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        chunks = chunker.chunk_document(doc_id, parsed, ChunkingStrategy.FIXED_SIZE)
        stats = {
            "raw_rows": parsed.total_pages,
            "dropped_missing": 0,
            "dropped_duplicates": 0,
            "clean_rows": parsed.total_pages,
            "columns": 1,
        }
        df = pd.DataFrame(
            [{"page": c.page_number, "section": c.section_heading or "", "text": c.text} for c in chunks]
        )
    else:
        raise ValueError("Unsupported file format. Please upload CSV, JSON, or PDF.")

    vector_store.add_chunks(chunks)
    bm25_engine.index_chunks(chunks)
    return chunks, stats, df


def run_query(
    query: str,
    mode_value: str,
    top_k: int,
    llm_provider: Optional[str],
    llm_model: Optional[str],
    chat_history: Optional[List[Dict[str, str]]],
    rag_pipeline: RAGPipeline,
    agentic_graph: AgenticRAGGraph,
    active_doc_name: Optional[str] = None,
):
    doc_names = [active_doc_name] if active_doc_name else []
    cleaned_query, matched_doc = QueryTransformer.strip_document_references(query, doc_names)

    req = ChatRequest(
        query=cleaned_query or query,
        retrieval_mode=RetrievalMode(mode_value),
        top_k=top_k,
        user_scoped=matched_doc,
        llm_provider=llm_provider,
        llm_model=llm_model,
        chat_history=chat_history,
    )
    if req.retrieval_mode == RetrievalMode.BASIC_RAG:
        return rag_pipeline.run_basic_rag(req)
    if req.retrieval_mode == RetrievalMode.AGENTIC_RAG:
        return agentic_graph.run(req)
    return rag_pipeline.run_advanced_rag(req)


def main():
    vector_store, bm25_engine, rag_pipeline, agentic_graph = init_engines()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_dataset" not in st.session_state:
        if SAMPLE_DATASET.exists():
            chunks, stats, df = index_source_file(
                SAMPLE_DATASET,
                SAMPLE_DATASET.name,
                "doc_sample_faq",
                vector_store,
                bm25_engine,
            )
            st.session_state.active_dataset = {
                "name": SAMPLE_DATASET.name,
                "stats": stats,
                "df": df,
                "chunks_count": len(chunks),
            }
        else:
            st.session_state.active_dataset = None

    # ── Sidebar Controls ──
    with st.sidebar:
        st.title("IntelliDoc RAG")
        st.caption("Grounded Dataset & Document Q&A")

        st.subheader("1. Dataset / Document")
        uploaded = st.file_uploader(
            "Upload your own dataset (.csv, .json, .pdf)",
            type=["csv", "json", "pdf"],
        )
        if uploaded is not None and (
            not st.session_state.active_dataset
            or st.session_state.active_dataset["name"] != uploaded.name
        ):
            tmp_dir = Path(tempfile.mkdtemp(prefix="intellidoc_up_"))
            tmp_path = tmp_dir / uploaded.name
            tmp_path.write_bytes(uploaded.getvalue())
            with st.spinner("Cleaning dataset with Pandas & indexing vectors..."):
                try:
                    chunks, stats, df = index_source_file(
                        tmp_path,
                        uploaded.name,
                        f"doc_{abs(hash(uploaded.name)) % 100000}",
                        vector_store,
                        bm25_engine,
                    )
                    st.session_state.active_dataset = {
                        "name": uploaded.name,
                        "stats": stats,
                        "df": df,
                        "chunks_count": len(chunks),
                    }
                    st.session_state.messages = []
                    st.success(f"Loaded {uploaded.name} ({stats['clean_rows']} clean records)")
                except Exception as e:
                    st.error(f"Failed to load dataset: {e}")

        if st.session_state.active_dataset:
            ds = st.session_state.active_dataset
            s = ds["stats"]
            st.info(
                f"**Active:** `{ds['name']}`\n\n"
                f"- Raw records: **{s['raw_rows']}**\n"
                f"- Missing removed: **{s['dropped_missing']}**\n"
                f"- Duplicates removed: **{s['dropped_duplicates']}**\n"
                f"- Indexed chunks: **{ds['chunks_count']}**"
            )
            if ds["name"] != SAMPLE_DATASET.name and SAMPLE_DATASET.exists():
                if st.button("Reset to University FAQ Dataset", width="stretch"):
                    chunks, stats, df = index_source_file(
                        SAMPLE_DATASET,
                        SAMPLE_DATASET.name,
                        "doc_sample_faq",
                        vector_store,
                        bm25_engine,
                    )
                    st.session_state.active_dataset = {
                        "name": SAMPLE_DATASET.name,
                        "stats": stats,
                        "df": df,
                        "chunks_count": len(chunks),
                    }
                    st.session_state.messages = []
                    st.rerun()

        st.subheader("2. LLM Provider & Model")
        llm_labels = ["Auto (Configured Env / Local Fallback)"] + [o["label"] for o in AVAILABLE_LLM_OPTIONS]
        selected_label = st.selectbox("Select LLM", llm_labels, index=0)
        selected_opt = next((o for o in AVAILABLE_LLM_OPTIONS if o["label"] == selected_label), None)
        llm_provider = selected_opt["provider"] if selected_opt else None
        llm_model = selected_opt["model"] if selected_opt else None

        if llm_provider == "groq":
            groq_key = st.text_input(
                "Groq API Key (free at console.groq.com/keys)",
                value=settings.GROQ_API_KEY,
                type="password",
            )
            if groq_key:
                settings.GROQ_API_KEY = groq_key
            if not settings.GROQ_API_KEY.strip():
                st.caption("Paste your Groq API key above or set `GROQ_API_KEY` in `backend/.env`.")
            else:
                st.caption("Groq API key configured.")
        elif llm_provider == "huggingface":
            hf_key = st.text_input("Hugging Face Token", value=settings.HF_API_KEY, type="password")
            if hf_key:
                settings.HF_API_KEY = hf_key
        elif llm_provider == "openrouter":
            or_key = st.text_input("OpenRouter API Key", value=settings.OPENROUTER_API_KEY, type="password")
            if or_key:
                settings.OPENROUTER_API_KEY = or_key
        elif not llm_provider and not (
            settings.GROQ_API_KEY.strip() or settings.OPENROUTER_API_KEY.strip() or settings.HF_API_KEY.strip()
        ):
            st.caption("No cloud API key in `.env` — select **Groq** above to paste a key, or use **Ollama** / **Hugging Face Local**.")

        st.subheader("3. Retrieval Settings")
        mode_choice = st.selectbox(
            "Pipeline Mode",
            [
                ("advanced_rag", "Advanced RAG (Hybrid + Rerank)"),
                ("basic_rag", "Basic Vector RAG"),
                ("agentic_rag", "Agentic RAG (7-Node)"),
            ],
            format_func=lambda x: x[1],
        )
        top_k = st.slider("Top-K Retrieved Records", min_value=2, max_value=10, value=5)

        if st.button("Clear Chat History", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    # ── Main Tabs ──
    tab_chat, tab_data, tab_eval = st.tabs(
        ["Dataset Chatbot", "Dataset Preview", "Evaluation & Strategy Comparison"]
    )

    with tab_chat:
        st.header("RAG-Based Dataset Chatbot")
        st.caption(
            "Answers strictly from the provided dataset using SentenceTransformers (`all-MiniLM-L6-v2`) + ChromaDB + Hybrid Reranking."
        )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("meta"):
                    meta = msg["meta"]
                    st.caption(
                        f"Status: **{meta['grounding_status']}** · "
                        f"Model: `{meta['llm_provider']}:{meta['llm_model']}` · "
                        f"Latency: `{meta['latency_ms']} ms`"
                    )
                    if meta.get("citations"):
                        with st.expander(f"Source Citations & Retrieved Rows ({len(meta['chunks'])})"):
                            for idx, ch in enumerate(meta["chunks"], start=1):
                                sim = f"{ch['vector_score']:.4f}" if ch.get("vector_score") is not None else "n/a"
                                rerank = f"{ch['rerank_score']:.3f}" if ch.get("rerank_score") is not None else "n/a"
                                st.markdown(
                                    f"**[{idx}] {ch['document_name']} — Row {ch['page_number']}** "
                                    f"(Cosine Similarity: `{sim}` | Rerank: `{rerank}`)"
                                )
                                if ch.get("row_data"):
                                    st.json(ch["row_data"])
                                else:
                                    st.code(ch["text"])

        prompt = st.chat_input("Ask a question about the dataset...")
        if prompt:
            if not st.session_state.active_dataset:
                st.warning("Please upload a CSV, JSON, or PDF dataset first.")
                return

            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1][-6:]
            ]

            with st.chat_message("assistant"):
                with st.spinner("Retrieving top-k records & generating grounded answer..."):
                    resp = run_query(
                        query=prompt,
                        mode_value=mode_choice[0],
                        top_k=top_k,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        chat_history=history_payload,
                        rag_pipeline=rag_pipeline,
                        agentic_graph=agentic_graph,
                        active_doc_name=st.session_state.active_dataset["name"],
                    )

                st.markdown(resp.answer)
                active_client = agentic_graph.llm_client if mode_choice[0] == "agentic_rag" else rag_pipeline.llm_client
                if active_client.last_error:
                    st.warning(f"Fell back to local grounded extraction ({active_client.last_error})")
                tech = resp.technical_details
                st.caption(
                    f"Status: **{resp.grounding_status}** · "
                    f"Model: `{tech.llm_provider or 'fallback'}:{tech.llm_model}` · "
                    f"Latency: `{tech.execution_time_ms} ms`"
                )

                chunks_dump = [c.model_dump() for c in resp.retrieved_chunks]
                if chunks_dump:
                    with st.expander(f"Source Citations & Retrieved Rows ({len(chunks_dump)})"):
                        for idx, ch in enumerate(chunks_dump, start=1):
                            sim = f"{ch['vector_score']:.4f}" if ch.get("vector_score") is not None else "n/a"
                            rerank = f"{ch['rerank_score']:.3f}" if ch.get("rerank_score") is not None else "n/a"
                            st.markdown(
                                f"**[{idx}] {ch['document_name']} — Row {ch['page_number']}** "
                                f"(Cosine Similarity: `{sim}` | Rerank: `{rerank}`)"
                            )
                            if ch.get("row_data"):
                                st.json(ch["row_data"])
                            else:
                                st.code(ch["text"])

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": resp.answer,
                        "meta": {
                            "grounding_status": resp.grounding_status,
                            "llm_provider": tech.llm_provider or "fallback",
                            "llm_model": tech.llm_model,
                            "latency_ms": tech.execution_time_ms,
                            "citations": [c.model_dump() for c in resp.citations],
                            "chunks": chunks_dump,
                        },
                    }
                )

    with tab_data:
        st.header("Cleaned Dataset Preview")
        if st.session_state.active_dataset:
            ds = st.session_state.active_dataset
            s = ds["stats"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Raw Rows", s["raw_rows"])
            c2.metric("Missing Dropped", s["dropped_missing"])
            c3.metric("Duplicates Dropped", s["dropped_duplicates"])
            c4.metric("Clean Rows Indexed", s["clean_rows"])
            st.dataframe(ds["df"], width="stretch")
        else:
            st.info("No dataset loaded.")

    with tab_eval:
        st.header("Retrieval Evaluation & Strategy Comparison")
        col_q, col_btn = st.columns([4, 1])
        eval_q = col_q.text_input(
            "Compare strategies on a single question",
            value="What is the annual tuition fee for B.Tech programs?",
        )
        if col_btn.button("Compare Modes", width="stretch") and eval_q.strip():
            cols = st.columns(3)
            for idx, (mode_val, label) in enumerate(
                [
                    ("basic_rag", "Basic Vector RAG"),
                    ("advanced_rag", "Advanced Hybrid RAG"),
                    ("agentic_rag", "Agentic 7-Node RAG"),
                ]
            ):
                res = run_query(
                    query=eval_q.strip(),
                    mode_value=mode_val,
                    top_k=top_k,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    chat_history=None,
                    rag_pipeline=rag_pipeline,
                    agentic_graph=agentic_graph,
                    active_doc_name=st.session_state.active_dataset["name"] if st.session_state.active_dataset else None,
                )
                top_sim = res.citations[0].similarity_score if res.citations else None
                with cols[idx]:
                    st.subheader(label)
                    st.caption(
                        f"Grounding: `{res.grounding_status}` · "
                        f"Latency: `{res.technical_details.execution_time_ms} ms` · "
                        f"Top Sim: `{f'{top_sim:.3f}' if top_sim is not None else 'n/a'}`"
                    )
                    st.write(res.answer)

        st.divider()
        st.subheader("10-Question Dataset Evaluation Benchmark (University FAQ)")
        active_name = st.session_state.active_dataset["name"] if st.session_state.active_dataset else ""
        if active_name != SAMPLE_DATASET.name:
            st.warning(
                f"Currently loaded file is `{active_name}`. This 10-question benchmark tests `university_faq.csv` — "
                "click **Reset to University FAQ Dataset** in the sidebar before running to evaluate the FAQ dataset."
            )
        if st.button("Run 10-Question Evaluation Suite"):
            rows = []
            progress = st.progress(0)
            for i, item in enumerate(EVAL_BENCHMARK_QUESTIONS):
                res = run_query(
                    query=item["question"],
                    mode_value=mode_choice[0],
                    top_k=top_k,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    chat_history=None,
                    rag_pipeline=rag_pipeline,
                    agentic_graph=agentic_graph,
                    active_doc_name=st.session_state.active_dataset["name"] if st.session_state.active_dataset else None,
                )
                top_sim = res.citations[0].similarity_score if res.citations else None
                is_refusal = "could not find this information" in res.answer.lower()
                correct_grounding = is_refusal if item["type"] == "Out-of-Dataset" else (not is_refusal and len(res.citations) > 0)
                rows.append(
                    {
                        "Type": item["type"],
                        "Question": item["question"],
                        "Expected": item["expected"],
                        "Actual Answer": res.answer[:220] + ("..." if len(res.answer) > 220 else ""),
                        "Grounding Status": res.grounding_status,
                        "Top Cosine Sim": round(top_sim, 3) if top_sim is not None else None,
                        "Latency (ms)": res.technical_details.execution_time_ms,
                        "Grounded Correctly?": "Yes" if correct_grounding else "No",
                    }
                )
                progress.progress((i + 1) / len(EVAL_BENCHMARK_QUESTIONS))
            eval_df = pd.DataFrame(rows)
            pass_count = sum(1 for r in rows if r["Grounded Correctly?"] == "Yes")
            st.success(f"Evaluation complete: {pass_count}/{len(rows)} questions grounded accurately.")
            st.dataframe(eval_df, width="stretch")


if __name__ == "__main__":
    main()

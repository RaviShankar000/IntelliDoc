import re
import time
import threading
import httpx
from typing import List, Tuple, Dict, Any, Optional
from app.config import settings
from app.models.schemas import DocumentChunk, Citation
import logging
logger = logging.getLogger(__name__)

EXACT_REFUSAL_MESSAGE = "I could not find this information in the provided dataset."
FALLBACK_PROVIDER = "local-grounded-fallback"
FALLBACK_STATUS = "Unverified (LLM unavailable)"
FALLBACK_NOTICE = (
    "The AI model is not available right now (no API key, or the provider is rate-limited), "
    "so I can't write a checked answer. These are the closest rows in the dataset; "
    "they may not answer your question:\n\n"
)

# Rate limits (429) and transient server errors are retried before falling back
# to the offline extractive answer. Groq's free tier, for example, has a
# tokens-per-minute cap and says how long to wait.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 3
MAX_RETRY_WAIT_SECONDS = 20.0


def _is_daily_limit(resp) -> bool:
    """429 because a per-day quota (tokens or requests) is used up: waiting seconds won't help."""
    text = (getattr(resp, "text", "") or "").lower()
    return resp.status_code == 429 and ("per day" in text or "(tpd)" in text or "(rpd)" in text)


def _retry_delay(resp, attempt: int) -> float:
    """Seconds to wait: Retry-After header, then "try again in 1.5s" in the body, then exponential backoff."""
    header = resp.headers.get("retry-after") if hasattr(resp, "headers") else None
    try:
        if header:
            return min(float(header), MAX_RETRY_WAIT_SECONDS)
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", getattr(resp, "text", "") or "")
    if m:
        secs = (int(m.group(1) or 0) * 60) + float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
        return min(secs + 0.25, MAX_RETRY_WAIT_SECONDS)
    return min(2.0 * (2 ** attempt), MAX_RETRY_WAIT_SECONDS)

AVAILABLE_LLM_OPTIONS: List[Dict[str, str]] = [
    {"provider": "groq", "model": "openai/gpt-oss-120b", "label": "Groq — GPT-OSS 120B"},
    {"provider": "groq", "model": "openai/gpt-oss-20b", "label": "Groq — GPT-OSS 20B"},
    {"provider": "groq", "model": "qwen/qwen3.8-27b", "label": "Groq — Qwen 3.8 27B"},
    {"provider": "ollama", "model": "llama3.2", "label": "Ollama (Local) — Llama 3.2"},
    {"provider": "ollama", "model": "mistral", "label": "Ollama (Local) — Mistral"},
    {"provider": "huggingface", "model": "meta-llama/Llama-3.1-8B-Instruct", "label": "Hugging Face API — Llama 3.1 8B Instruct"},
    {"provider": "huggingface_local", "model": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Hugging Face Local (No Key) — Qwen 2.5 0.5B"},
    {"provider": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct", "label": "OpenRouter — Llama 3.3 70B Instruct"},
    {"provider": "openrouter", "model": "anthropic/claude-3.5-sonnet", "label": "OpenRouter — Claude 3.5 Sonnet"},
]


SKIPPED_LLM_MODEL = "(skipped: no relevant evidence)"


class LLMClient:
    """
    Multi-provider grounded LLM client supporting Groq, Ollama, Hugging Face Inference,
    OpenRouter, and an offline deterministic grounded fallback.
    """

    def __init__(self):
        self.api_key = settings.OPENROUTER_API_KEY
        self.model = settings.OPENROUTER_MODEL
        self.base_url = settings.OPENROUTER_BASE_URL.rstrip("/")
        self._local_hf_pipes: Dict[str, Any] = {}
        # One client instance serves concurrent requests (FastAPI runs sync handlers
        # in a thread pool), so per-call bookkeeping lives in thread-local storage.
        self._tls = threading.local()

    @property
    def last_used_provider(self) -> str:
        return getattr(self._tls, "provider", "fallback")

    @last_used_provider.setter
    def last_used_provider(self, value: str) -> None:
        self._tls.provider = value

    @property
    def last_used_model(self) -> str:
        return getattr(self._tls, "model", self.model)

    @last_used_model.setter
    def last_used_model(self, value: str) -> None:
        self._tls.model = value

    def reset_usage(self) -> None:
        """Start a new request: until an LLM is actually called, report it as skipped
        (otherwise a refusal shows a stale/default model such as the OpenRouter one)."""
        self._tls.provider = None
        self._tls.model = SKIPPED_LLM_MODEL
        self._tls.error = None

    @property
    def last_error(self) -> Optional[str]:
        return getattr(self._tls, "error", None)

    @last_error.setter
    def last_error(self, value: Optional[str]) -> None:
        self._tls.error = value

    def resolve_provider_and_model(
        self,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
    ) -> Tuple[str, str]:
        provider = (llm_provider or settings.LLM_PROVIDER or "auto").strip().lower()

        if provider == "auto":
            if settings.GROQ_API_KEY.strip():
                provider = "groq"
            elif settings.OPENROUTER_API_KEY.strip():
                provider = "openrouter"
            elif settings.HF_API_KEY.strip():
                provider = "huggingface"
            else:
                provider = "fallback"

        # A hosted provider without its API key can't answer; say so instead of
        # showing its name in the UI while the offline fallback replies.
        missing_key = {
            "groq": not settings.GROQ_API_KEY.strip(),
            "openrouter": not settings.OPENROUTER_API_KEY.strip(),
            "huggingface": not settings.HF_API_KEY.strip(),
        }
        if missing_key.get(provider):
            return "fallback", "local-extractive-fallback"

        if provider == "groq":
            return "groq", llm_model or settings.GROQ_MODEL
        if provider == "ollama":
            return "ollama", llm_model or settings.OLLAMA_MODEL
        if provider == "huggingface":
            return "huggingface", llm_model or settings.HF_MODEL
        if provider == "huggingface_local":
            return "huggingface_local", llm_model or "Qwen/Qwen2.5-0.5B-Instruct"
        if provider == "openrouter":
            return "openrouter", llm_model or settings.OPENROUTER_MODEL
        return "fallback", llm_model or "local-extractive-fallback"

    def generate_answer(
        self,
        query: str,
        context_chunks: List[DocumentChunk],
        system_instruction: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, List[Citation]]:
        """
        Generates a strictly grounded response with explicit source citations and similarity scores.
        Supports Groq, Ollama, Hugging Face, OpenRouter, and deterministic local fallback.
        """
        if not context_chunks:
            return EXACT_REFUSAL_MESSAGE, []

        # De-duplicate first, then number: source label [n] in the prompt and
        # citation_id n always refer to the same chunk.
        unique_chunks: List[DocumentChunk] = []
        seen_citation_keys = set()
        for chunk in context_chunks:
            snippet_text = chunk.compressed_text or chunk.text
            norm_snip = " ".join(snippet_text[:120].lower().split())
            cite_key = (chunk.document_id, chunk.page_number, norm_snip)
            if cite_key in seen_citation_keys:
                continue
            seen_citation_keys.add(cite_key)
            unique_chunks.append(chunk)
        context_chunks = unique_chunks

        context_blocks = []
        citations: List[Citation] = []
        for idx, chunk in enumerate(context_chunks, start=1):
            unit_label = f"Row {chunk.page_number}" if chunk.row_data else f"Page {chunk.page_number}"
            citation_label = f"[{idx}] {chunk.document_name} — {unit_label}"
            snippet_text = chunk.compressed_text or chunk.text
            context_blocks.append(f"Source {citation_label}:\n\"\"\"\n{snippet_text}\n\"\"\"")
            citations.append(
                Citation(
                    citation_id=idx,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    snippet=snippet_text[:250] + ("..." if len(snippet_text) > 250 else ""),
                    confidence="High" if (chunk.rerank_score or 0) > 0.5 or (chunk.vector_score or 0) >= 0.45 else "Medium",
                    similarity_score=chunk.vector_score,
                    rerank_score=chunk.rerank_score,
                    row_data=chunk.row_data,
                )
            )

        joined_context = "\n\n".join(context_blocks)

        system_prompt = system_instruction or (
            "You are IntelliDoc, an AI RAG Dataset & Document Assistant.\n"
            "Answer using only the retrieved context. If the context does not contain the answer, say: "
            f'"{EXACT_REFUSAL_MESSAGE}" Do not invent facts.\n'
            "STRICT RULES:\n"
            "1. Use ONLY facts explicitly present in the retrieved context below. Never use pretrained or general knowledge.\n"
            f'2. If the context contains none of the information asked for, or is unrelated, respond with EXACTLY: "{EXACT_REFUSAL_MESSAGE}"\n'
            "3. If the context answers only part of the question, answer that part and say plainly which part "
            "is not in the provided dataset. Do not guess the missing part.\n"
            "4. If the question assumes something the context contradicts (for example a wrong time or amount), "
            "do NOT refuse: say that the assumption is not correct and state what the context says instead.\n"
            "5. Do NOT extrapolate, guess, or invent numbers, names, or policies.\n"
            "6. Cite supporting sources inline using bracketed numbers such as [1], [2]."
        )

        user_prompt = f"USER QUESTION: {query}\n\nRETRIEVED CONTEXT:\n{joined_context}\n\nYOUR ANSWER:"

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            for msg in chat_history[-6:]:
                role = msg.get("role", "")
                content = (msg.get("content") or "").strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content[:800]})
        messages.append({"role": "user", "content": user_prompt})

        provider, model_name = self.resolve_provider_and_model(llm_provider, llm_model)
        self.last_used_provider = provider
        self.last_used_model = model_name
        self.last_error = None

        if provider == "groq":
            if not settings.GROQ_API_KEY.strip():
                self.last_error = "GROQ_API_KEY is not set."
            else:
                backup = (settings.GROQ_FALLBACK_MODEL or "").strip()
                has_backup = bool(backup) and backup != model_name
                ans = self._call_openai_compatible(
                    base_url=settings.GROQ_BASE_URL,
                    api_key=settings.GROQ_API_KEY,
                    model=model_name,
                    messages=messages,
                    provider_label="Groq",
                    # With a backup model available, don't keep the user waiting on retries.
                    max_retries=1 if has_backup else MAX_RETRIES,
                )
                if ans:
                    return ans, citations
                if has_backup:
                    # Groq limits each model separately, so the smaller model usually still has quota.
                    logger.warning(f"[Groq] {model_name} unavailable ({self.last_error}); trying backup {backup}")
                    ans = self._call_openai_compatible(
                        base_url=settings.GROQ_BASE_URL,
                        api_key=settings.GROQ_API_KEY,
                        model=backup,
                        messages=messages,
                        provider_label="Groq",
                    )
                    if ans:
                        self.last_used_model = backup
                        return ans, citations

        elif provider == "huggingface":
            if not settings.HF_API_KEY.strip():
                self.last_error = "HF_API_KEY is not set."
            else:
                ans = self._call_openai_compatible(
                    base_url=settings.HF_BASE_URL,
                    api_key=settings.HF_API_KEY,
                    model=model_name,
                    messages=messages,
                    provider_label="HuggingFace",
                )
                if ans:
                    return ans, citations

        elif provider == "huggingface_local":
            ans = self._call_huggingface_local(model=model_name, messages=messages)
            if ans:
                return ans, citations

        elif provider == "openrouter":
            if not settings.OPENROUTER_API_KEY.strip():
                self.last_error = "OPENROUTER_API_KEY is not set."
            else:
                ans = self._call_openai_compatible(
                    base_url=self.base_url,
                    api_key=settings.OPENROUTER_API_KEY,
                    model=model_name,
                    messages=messages,
                    provider_label="OpenRouter",
                    extra_headers={
                        "HTTP-Referer": "https://github.com/RaviShankar000/IntelliDoc",
                        "X-Title": "IntelliDoc RAG Assistant",
                    },
                )
                if ans:
                    return ans, citations

        elif provider == "ollama":
            ans = self._call_ollama(model=model_name, messages=messages)
            if ans:
                return ans, citations

        # Deterministic grounded local synthesis fallback when no API key is configured
        self.last_used_provider = "local-grounded-fallback"
        self.last_used_model = "extractive-grounded"
        answer_text = self._fallback_grounded_synthesis(query, context_chunks, citations)
        if answer_text.strip() != EXACT_REFUSAL_MESSAGE:
            # Without an LLM nothing checks whether these rows actually answer the question
            # (e.g. "MBA fee" retrieves the B.Tech fee row), so say so instead of presenting
            # them as an answer.
            answer_text = FALLBACK_NOTICE + answer_text.replace("Based on the retrieved evidence:\n\n", "", 1)
        return answer_text, citations

    def _call_openai_compatible(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
        provider_label: str,
        extra_headers: Optional[Dict[str, str]] = None,
        max_retries: int = MAX_RETRIES,
    ) -> Optional[str]:
        try:
            headers = {
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
            }
            if extra_headers:
                headers.update(extra_headers)

            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": 1000,
            }
            url = f"{base_url.rstrip('/')}/chat/completions"
            with httpx.Client(timeout=30.0) as client:
                for attempt in range(max_retries + 1):
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        return data["choices"][0]["message"]["content"].strip()
                    err = f"{provider_label} API HTTP {resp.status_code}: {resp.text[:200]}"
                    self.last_error = err
                    logger.info(f"[{provider_label}] {err}")
                    if resp.status_code not in RETRYABLE_STATUS or attempt == max_retries or _is_daily_limit(resp):
                        break
                    wait = _retry_delay(resp, attempt)
                    logger.info(f"[{provider_label}] retrying in {wait:.1f}s (attempt {attempt + 2}/{max_retries + 1})")
                    time.sleep(wait)
        except Exception as e:
            self.last_error = f"{provider_label} request failed: {e}"
            logger.warning(f"[{provider_label}] Request exception: {e}")
        return None

    def _call_huggingface_local(self, model: str, messages: List[Dict[str, str]]) -> Optional[str]:
        try:
            import torch
            from transformers import pipeline

            if model not in self._local_hf_pipes:
                device = "mps" if torch.backends.mps.is_available() else "cpu"
                self._local_hf_pipes[model] = pipeline(
                    "text-generation",
                    model=model,
                    device=device,
                )
            pipe = self._local_hf_pipes[model]
            out = pipe(
                messages,
                max_new_tokens=300,
                do_sample=False,
                return_full_text=False,
            )
            if out and isinstance(out, list):
                text = out[0].get("generated_text", "")
                if isinstance(text, str) and text.strip():
                    return text.strip()
        except Exception as e:
            self.last_error = f"Local Hugging Face error: {e}"
            logger.warning(f"[HuggingFaceLocal] Exception: {e}")
        return None

    def _call_ollama(self, model: str, messages: List[Dict[str, str]]) -> Optional[str]:
        try:
            url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.1},
            }
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    msg = data.get("message", {})
                    if msg.get("content"):
                        return msg["content"].strip()
                logger.warning(f"[Ollama] API error HTTP {resp.status_code}: {resp.text}")
        except Exception as e:
            logger.warning(f"[Ollama] Request exception: {e}")
        return None

    def _fallback_grounded_synthesis(
        self,
        query: str,
        context_chunks: List[DocumentChunk],
        citations: List[Citation],
    ) -> str:
        """
        Deterministic local grounded answer extraction when no external LLM API key is configured.
        Extracts facts strictly from context chunks with [N] citations and strict refusal safeguards.
        """
        q_lower = query.lower()
        full_corpus = " ".join([c.compressed_text or c.text for c in context_chunks]).lower()

        # Check for specific 4-digit years in the query (e.g. 2017, 2023)
        query_years = re.findall(r"\b(19\d{2}|20\d{2})\b", query)
        if query_years:
            filtered_years = []
            for y in query_years:
                if not any(y in c.document_name for c in context_chunks):
                    filtered_years.append(y)
            missing_years = [y for y in filtered_years if y not in full_corpus]
            if missing_years:
                return EXACT_REFUSAL_MESSAGE

        top_chunk = context_chunks[0]

        # Structured dataset rows: answer with the row's answer field
        if top_chunk.row_data:
            lines = []
            for idx, ch in enumerate(context_chunks[:2], start=1):
                rd = ch.row_data or {}
                if "answer" in rd and rd["answer"]:
                    dept = f" ({rd['department']})" if rd.get("department") else ""
                    lines.append(f"{rd['answer']}{dept} [{idx}]")
                else:
                    summary = "; ".join(f"{k}: {v}" for k, v in rd.items() if v)
                    lines.append(f"{summary} [{idx}]")
            return "\n\n".join(lines)

        # Generic extractive answer: prefer chunks whose section heading matches a
        # query term (e.g. "projects" -> PROJECTS section), otherwise the top
        # relevance-gated chunks. Citation numbers follow context order.
        q_terms = {t.rstrip("s") for t in re.findall(r"[a-z0-9]+", q_lower) if len(t) > 3}
        numbered = list(enumerate(context_chunks, start=1))
        heading_hits = [
            (i, c) for i, c in numbered
            if q_terms and any(t in (c.section_heading or "").lower() for t in q_terms)
        ]
        selected = (heading_hits or numbered)[:3]

        parts = []
        for idx, c in selected:
            text = (c.text or c.compressed_text or "").strip()
            text = re.sub(r"^\[[^\]\n]*\]\n", "", text).strip()  # drop "[HEADING]" prefix line
            parts.append(f"{text} [{idx}]")
        return "Based on the retrieved evidence:\n\n" + "\n\n".join(parts)


MultiProviderLLMClient = LLMClient  # backwards-compatible alias

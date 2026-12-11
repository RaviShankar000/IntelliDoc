"""LLM client: citations, per-thread state, retries and the Groq backup model."""
import threading
import time
from app.config import settings
from app.models.schemas import DocumentChunk
from app.llm import LLMClient
from helpers import make_chunk, FakeResponse, fake_groq_client


def test_citation_ids_match_prompt_source_numbers_after_dedup(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "k")
    captured = {}

    def fake_post(self, url, headers=None, json=None):
        captured["prompt"] = json["messages"][-1]["content"]
        from unittest.mock import MagicMock
        m = MagicMock(status_code=200)
        m.json.return_value = {"choices": [{"message": {"content": "Answer [2]."}}]}
        return m

    import httpx
    monkeypatch.setattr(httpx.Client, "post", fake_post)
    mk = lambda cid, page, text: DocumentChunk(chunk_id=cid, document_id="d", document_name="r.pdf", page_number=page, text=text, char_count=len(text))
    chunks = [mk("a", 1, "Alpha fact."), mk("a2", 1, "Alpha fact."), mk("b", 2, "Beta fact.")]
    _, cits = LLMClient().generate_answer("q", chunks, llm_provider="groq")
    assert [c.citation_id for c in cits] == [1, 2]
    assert cits[1].page_number == 2
    assert "[2] r.pdf — Page 2" in captured["prompt"]
    assert "[3]" not in captured["prompt"]


def test_last_used_provider_is_per_thread():
    llm = LLMClient()
    results = {}

    def worker(name, delay):
        llm.last_used_provider = name
        time.sleep(delay)
        results[name] = llm.last_used_provider

    threads = [threading.Thread(target=worker, args=("groq", 0.05)), threading.Thread(target=worker, args=("ollama", 0.0))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == {"groq": "groq", "ollama": "ollama"}


def test_llm_retries_rate_limit_then_succeeds(monkeypatch):
    from unittest.mock import MagicMock
    import httpx
    import app.llm.llm_client as oc

    monkeypatch.setattr(settings, "GROQ_API_KEY", "k")
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    calls = []

    def fake_post(self, url, headers=None, json=None):
        calls.append(1)
        if len(calls) < 3:
            return MagicMock(status_code=429, headers={}, text="Rate limit reached. Please try again in 1.2s.")
        m = MagicMock(status_code=200)
        m.json.return_value = {"choices": [{"message": {"content": "Answer from Groq [1]."}}]}
        return m

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    chunk = DocumentChunk(chunk_id="c", document_id="d", document_name="x.csv", page_number=1, text="fact", char_count=4)
    llm = LLMClient()
    ans, _ = llm.generate_answer("q", [chunk], llm_provider="groq")
    assert ans == "Answer from Groq [1]."
    assert len(calls) == 3
    assert llm.last_used_provider == "groq"


def test_llm_badge_reports_skipped_when_no_llm_call_is_made():
    from app.llm.llm_client import LLMClient, SKIPPED_LLM_MODEL

    client = LLMClient()
    client.reset_usage()
    assert client.last_used_provider is None
    assert client.last_used_model == SKIPPED_LLM_MODEL


def test_groq_switches_to_backup_model_immediately_on_daily_limit(monkeypatch):
    calls, sleeps = [], []
    daily = FakeResponse(429, "Rate limit reached ... on tokens per day (TPD): Limit 200000. Please try again in 7m28s")
    client = fake_groq_client(monkeypatch, {
        "openai/gpt-oss-120b": [daily],
        "openai/gpt-oss-20b": [FakeResponse(200, content="Tuition is $6,200 [1].")],
    }, calls, sleeps)
    chunk = make_chunk("doc_a", "Annual tuition for B.Tech programs is $6,200.")
    answer, _ = client.generate_answer("tuition?", [chunk], llm_provider="groq")
    assert answer == "Tuition is $6,200 [1]."
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # no retries on a daily limit
    assert sleeps == []
    assert client.last_used_provider == "groq" and client.last_used_model == "openai/gpt-oss-20b"


def test_groq_retries_once_on_per_minute_limit_then_uses_backup(monkeypatch):
    calls, sleeps = [], []
    minute = FakeResponse(429, "Rate limit reached on tokens per minute (TPM). Please try again in 1.5s")
    client = fake_groq_client(monkeypatch, {
        "openai/gpt-oss-120b": [minute],
        "openai/gpt-oss-20b": [FakeResponse(200, content="ok [1]")],
    }, calls, sleeps)
    answer, _ = client.generate_answer("q", [make_chunk("doc_a", "text")], llm_provider="groq")
    assert answer == "ok [1]"
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert len(sleeps) == 1 and sleeps[0] < 5


def test_groq_main_model_used_when_available(monkeypatch):
    calls, sleeps = [], []
    client = fake_groq_client(monkeypatch, {"openai/gpt-oss-120b": [FakeResponse(200, content="fine [1]")],
                                      "openai/gpt-oss-20b": [FakeResponse(200, content="backup")]}, calls, sleeps)
    answer, _ = client.generate_answer("q", [make_chunk("doc_a", "text")], llm_provider="groq")
    assert answer == "fine [1]" and calls == ["openai/gpt-oss-120b"]
    assert client.last_used_model == "openai/gpt-oss-120b"


def test_provider_without_api_key_is_reported_as_fallback(monkeypatch):
    """Following .env.example (LLM_PROVIDER=groq) without a key must not make the
    UI claim Groq is answering while the offline fallback replies."""
    from app.llm import llm_client as lc

    monkeypatch.setattr(lc.settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(lc.settings, "GROQ_API_KEY", "")
    assert lc.LLMClient().resolve_provider_and_model(None, None)[0] == "fallback"
    monkeypatch.setattr(lc.settings, "GROQ_API_KEY", "test-key")
    assert lc.LLMClient().resolve_provider_and_model(None, None)[0] == "groq"

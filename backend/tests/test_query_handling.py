"""What happens to a question before retrieval: validation, greetings, follow-ups, typos."""
import pytest
from app.models.schemas import ChatRequest
from app.api.routes_chat import handle_chat_request
from helpers import SAMPLE_CSV


def test_chat_request_rejects_blank_and_oversized_queries():
    from pydantic import ValidationError
    from app.models.schemas import MAX_QUERY_CHARS

    assert ChatRequest(query="  library hours  ").query == "library hours"
    for bad in ["", "   ", "x" * (MAX_QUERY_CHARS + 1)]:
        with pytest.raises(ValidationError):
            ChatRequest(query=bad)
    with pytest.raises(ValidationError):
        ChatRequest(query="ok", top_k=500)


def test_small_talk_gets_a_conversational_reply_without_retrieval():
    from app.models.schemas import ChatRequest
    from app.rag.small_talk import small_talk_reply

    assert small_talk_reply("Hi!") and small_talk_reply("thank you") and small_talk_reply("  BYE ")
    assert small_talk_reply("hi, what are the library hours?") is None

    # Works even when the session has no documents at all (no 400 from scoping).
    response = handle_chat_request(ChatRequest(query="hello"), "empty-session-123")
    assert response.grounding_status == "Conversational"
    assert "could not find" not in response.answer.lower()


def test_history_is_only_added_to_genuine_follow_ups():
    from app.rag.query_transformer import QueryTransformer

    qt = QueryTransformer()
    history = ["What are the library hours?"]
    # Self-contained question: the previous topic must not leak in.
    assert qt.transform_query("When is the add/drop deadline?", history) == "When is the add/drop deadline?"
    # Real follow-ups get context from the previous turn.
    assert "library" in qt.transform_query("What about Sunday?", history)
    assert "library" in qt.transform_query("Is it open on holidays?", history)
    assert "library" in qt.transform_query("timings?", history)


def test_spelling_correction_fixes_typos_but_not_out_of_dataset_words():
    from app.ingestion import parse_dataset
    from app.retrieval import BM25SearchEngine

    chunks, _, _ = parse_dataset("d", SAMPLE_CSV, display_name="university_faq.csv")
    bm = BM25SearchEngine()
    bm.index_chunks(chunks)
    assert bm.correct_spelling("wat is the attendnce requirment") == "wat is the attendance requirement"
    for q in ["how much is the parking fee", "Who won the FIFA World Cup?", "Who is the CEO of Google?"]:
        assert bm.correct_spelling(q) == q


def test_spelling_correction_leaves_other_word_forms_alone():
    from app.retrieval import BM25SearchEngine
    from app.models.schemas import DocumentChunk

    text = "USB-C charger for the laptop. Books and notebooks on sale."
    bm = BM25SearchEngine()
    bm.index_chunks([DocumentChunk(chunk_id="c", document_id="d", document_name="f", page_number=1, text=text, char_count=len(text))])
    # "charge" and "book" are real words that differ from "charger"/"books" only by their ending.
    assert bm.correct_spelling("battery life on one charge") == "battery life on one charge"
    assert bm.correct_spelling("is this book on sale") == "is this book on sale"
    assert bm.correct_spelling("chargr for the laptop") == "charger for the laptop"

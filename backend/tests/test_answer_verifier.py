"""Answer checker: refusals vs partial answers, fake citations, fake numbers."""
import pytest

from app.models.schemas import Citation, DocumentChunk
from app.rag.answer_verifier import AnswerVerifier
from helpers import make_chunk


TEXT = ("Annual tuition for B.Tech programs is $6,200 per academic year for domestic students "
        "and $9,800 for international students. Attendance must be at least 75 %.")
CHUNK = DocumentChunk(chunk_id="c1", document_id="d", document_name="faq.csv", page_number=6, text=TEXT, char_count=len(TEXT))
CITES = [Citation(citation_id=1, document_id="d", document_name="faq.csv", page_number=6, snippet=TEXT)]


@pytest.mark.parametrize("answer,grounded,status", [
    ("Tuition is $6,200 per year [1].", True, "Fully Supported"),
    ("Tuition is $6,200 per year【1†L1-L3】.", True, "Fully Supported"),
    ("You need at least 75% attendance [1].", True, "Fully Supported"),
    ("Tuition is $6,200 per year [7].", False, "Rejected (Invalid Citation)"),
    ("Tuition is $6,200 per year.", False, "Rejected (No Citation)"),
    ("Tuition is $2,200 per year [1].", True, "Partially Supported (Numeric Discrepancy)"),
    ("Over 4 years that is $24,800 [1].", True, "Partially Supported (Numeric Discrepancy)"),
])
def test_verifier_catches_fake_citations_and_numbers(answer, grounded, status):
    result = AnswerVerifier().verify_answer("tuition?", answer, [CHUNK], CITES)
    assert result["grounded"] is grounded
    assert result["status"] == status


def test_verifier_compares_whole_numbers():
    # "$2,200" used to pass because "2" and "200" each appeared somewhere in the evidence.
    text = "Late fee is $50 within 2 days; the application fee is 200 rupees."
    chunk = DocumentChunk(chunk_id="c", document_id="d", document_name="f", page_number=1, text=text, char_count=len(text))
    cite = [Citation(citation_id=1, document_id="d", document_name="f", page_number=1, snippet=text)]
    result = AnswerVerifier().verify_answer("fee?", "The fee is $2,200 [1].", [chunk], cite)
    assert result["status"].startswith("Partially Supported") and "2200" in result["unsupported_elements"]


def test_partial_answer_with_citations_is_not_treated_as_a_refusal():
    from app.models.schemas import Citation
    from app.rag.answer_verifier import AnswerVerifier
    from app.rag.answer_verifier import is_refusal

    chunk = make_chunk("doc_a", "Annual tuition for B.Tech programs is $6,200 per academic year.")
    cit = Citation(citation_id=1, document_id="doc_a", document_name="faq.csv", page_number=1,
                   snippet=chunk.text, similarity_score=0.7)
    partial = "Tuition is $6,200 per year [1]. The parking fee is not available in the provided dataset."
    result = AnswerVerifier().verify_answer("fee and parking", partial, [chunk], [cit])
    assert result["grounded"] and result["status"] != "Insufficient Evidence"

    refusal = "I could not find this information in the provided dataset."
    assert is_refusal(refusal) and not is_refusal(partial)
    assert AnswerVerifier().verify_answer("q", refusal, [chunk], [])["status"] == "Insufficient Evidence"


def test_refusals_explain_which_check_refused():
    from app.models.schemas import ChatRequest
    from app.rag import grounded_answer as ga

    class FakeLLM:
        def __init__(self, answer):
            self.answer, self.last_used_provider, self.last_used_model = answer, "groq", "test-model"

        def generate_answer(self, query, context_chunks, **_):
            return self.answer, CITES

    req = ChatRequest(query="tuition?")
    no_rows = ga.generate_grounded_answer("tuition?", [], req, FakeLLM("unused"))
    assert no_rows.refusal_reason == ga.REASON_NO_MATCH

    llm_refused = ga.generate_grounded_answer(
        "tuition?", [CHUNK], req, FakeLLM("I could not find this information in the provided dataset."))
    assert llm_refused.refusal_reason == ga.REASON_NOT_IN_ROWS

    fake_citation = ga.generate_grounded_answer("tuition?", [CHUNK], req, FakeLLM("Tuition is $6,200 [7]."))
    assert fake_citation.refusal_reason == ga.REASON_UNTRACEABLE
    assert fake_citation.answer.startswith("I could not find")

    answered = ga.generate_grounded_answer("tuition?", [CHUNK], req, FakeLLM("Tuition is $6,200 [1]."))
    assert answered.refusal_reason is None and answered.status == "Fully Supported"


@pytest.mark.xfail(strict=True, reason=(
    "Known limitation: a made-up claim with no numbers in it passes the answer check. "
    "Catching it needs a second model to judge each sentence against its cited row."
))
def test_known_gap_made_up_claim_without_numbers():
    result = AnswerVerifier().verify_answer("tuition?", "Tuition includes a free laptop [1].", [CHUNK], CITES)
    assert result["grounded"] is False

"""The hosted backend runs the models on ONNX Runtime instead of PyTorch
(Dockerfile, MODEL_BACKEND=onnx). Its scores must match sentence-transformers,
or the relevance-gate thresholds would silently mean something else."""
import numpy as np
import pytest

st = pytest.importorskip("sentence_transformers")
from app.retrieval.onnx_models import OnnxCrossEncoder, OnnxSentenceEmbedder  # noqa: E402

TEXTS = [
    "What are the library hours?",
    "The Central Library is open Monday through Saturday from 8:00 AM to 11:00 PM.",
    "Stipend & Benefits: Probation Period (3 months): 15,000 (Fixed) + incentives. " * 8,
]


def test_onnx_embeddings_match_sentence_transformers():
    expected = st.SentenceTransformer("all-MiniLM-L6-v2", device="cpu").encode(TEXTS, convert_to_numpy=True)
    actual = OnnxSentenceEmbedder().encode(TEXTS)
    assert np.abs(expected - actual).max() < 1e-4


def test_onnx_cross_encoder_matches_sentence_transformers():
    pairs = [
        ("tell the stipend mentioned", TEXTS[2]),
        ("What are the library hours?", TEXTS[1]),
        ("What are the library hours?", "Baking sourdough bread and bicycle repair."),
        ("long query " * 200, TEXTS[2] * 6),  # exercises truncation to 512 tokens
    ]
    expected = st.CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2").predict(pairs)
    actual = OnnxCrossEncoder().predict(pairs)
    assert np.abs(np.asarray(expected) - actual).max() < 1e-3

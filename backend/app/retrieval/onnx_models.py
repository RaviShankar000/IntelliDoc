"""
PyTorch-free inference for the two models IntelliDoc uses, via ONNX Runtime.

Importing torch alone costs ~170 MB of RAM; with both models loaded the API
peaks around 500 MB, which crashes 512 MB hosts (e.g. Render's free plan).
ONNX Runtime + `tokenizers` (both already installed by chromadb) run the *same*
published weights — the official `onnx/model.onnx` exports in each model repo —
so embeddings and cross-encoder logits match the sentence-transformers path
(see tests/test_onnx_models.py), and the relevance-gate thresholds still hold.

Select with MODEL_BACKEND=onnx (or leave "auto": ONNX is used when
sentence-transformers is not installed).
"""
import os
from typing import List, Sequence, Tuple

import numpy as np


def _hub_repo(model_name: str) -> str:
    # sentence-transformers accepts the short name "all-MiniLM-L6-v2".
    return model_name if "/" in model_name else f"sentence-transformers/{model_name}"


def _load(model_name: str, max_length: int):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    repo = _hub_repo(model_name)
    # ONNX_MODEL_FILE=onnx/model_quint8_avx2.onnx selects the official 8-bit export
    # (about 4x less memory); default is the full-precision export.
    model_path = hf_hub_download(repo, os.getenv("ONNX_MODEL_FILE", "onnx/model.onnx"))
    tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.getenv("ONNX_THREADS", "2"))
    options.inter_op_num_threads = 1
    # Memory over speed: the default arena keeps the largest batch's buffers
    # allocated forever, and full graph optimisation holds extra model copies.
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
    input_names = {i.name for i in session.get_inputs()}
    return session, tokenizer, input_names


def _feeds(encodings, input_names) -> dict:
    feeds = {
        "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
    }
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
    return feeds


class OnnxSentenceEmbedder:
    """all-MiniLM-L6-v2: mean pooling over tokens, then L2 normalisation
    (the model's sentence-transformers pipeline), max 256 tokens."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", max_length: int = 256):
        self.session, self.tokenizer, self.input_names = _load(model_name, max_length)

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        # Attention buffers grow with batch x tokens^2; small batches keep the
        # peak low on 512 MB hosts at a negligible speed cost.
        batch_size = min(batch_size, 8)
        out: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            encodings = self.tokenizer.encode_batch(list(texts[start:start + batch_size]))
            feeds = _feeds(encodings, self.input_names)
            token_embeddings = self.session.run(None, feeds)[0]  # (batch, tokens, dim)
            mask = feeds["attention_mask"][..., None].astype(np.float32)
            pooled = (token_embeddings * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            out.append(pooled / np.clip(norms, 1e-12, None))
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


class OnnxCrossEncoder:
    """ms-marco-MiniLM-L-6-v2: raw relevance logits (identity activation,
    as sentence-transformers' CrossEncoder returns for this model), max 512 tokens."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length: int = 512):
        self.session, self.tokenizer, self.input_names = _load(model_name, max_length)

    def predict(self, pairs: Sequence[Tuple[str, str]], batch_size: int = 4) -> np.ndarray:
        # A 512-token pair needs ~12 MB of attention buffers; batches of 32
        # spiked ~400 MB. Scores are identical regardless of batch size.
        scores: List[np.ndarray] = []
        for start in range(0, len(pairs), batch_size):
            batch = [(q, d) for q, d in pairs[start:start + batch_size]]
            encodings = self.tokenizer.encode_batch(batch)
            logits = self.session.run(None, _feeds(encodings, self.input_names))[0]
            scores.append(logits.reshape(len(batch), -1)[:, 0])
        return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)


def use_onnx_backend() -> bool:
    backend = os.getenv("MODEL_BACKEND", "auto").strip().lower()
    if backend == "onnx":
        return True
    if backend == "torch":
        return False
    try:  # auto
        import sentence_transformers  # noqa: F401
        return False
    except ImportError:
        return True

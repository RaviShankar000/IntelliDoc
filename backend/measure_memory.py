"""Peak memory of the retrieval stack with each model backend (no LLM calls).

Each backend runs in a fresh Python process that indexes the sample dataset and
answers a few questions with the offline fallback, then reports its peak RSS.
This is the measurement behind moving the hosted API to ONNX Runtime.

    cd backend && python measure_memory.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BACKENDS = {
    "PyTorch (sentence-transformers)": {"MODEL_BACKEND": "torch"},
    "ONNX Runtime, 8-bit models (hosted API)": {
        "MODEL_BACKEND": "onnx",
        "ONNX_MODEL_FILE": "onnx/model_quint8_avx2.onnx",
        "ONNX_THREADS": "1",
    },
}
QUESTIONS = [
    "What are the library hours?",
    "What is the annual tuition fee for B.Tech?",
    "How do I keep my merit scholarship?",
    "Who won the FIFA World Cup in 2022?",
    "wat is the attendnce requirment for exams",
]

WORKER = r"""
import json, resource, sys
from pathlib import Path
from app.ingestion import parse_dataset
from app.models.schemas import ChatRequest
from app.rag import RAGPipeline
from app.retrieval import BM25SearchEngine, VectorStore

chunks, _, _ = parse_dataset("doc_faq", Path("../data/datasets/university_faq.csv"), display_name="university_faq.csv")
vs, bm = VectorStore(), BM25SearchEngine()
vs.add_chunks(chunks)
bm.index_chunks(chunks)
pipeline = RAGPipeline(vs, bm)
for q in json.loads(sys.argv[1]):
    pipeline.run_advanced_rag(ChatRequest(query=q))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_mb = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024  # macOS: bytes, Linux: KB
print(json.dumps({"peak_mb": round(peak_mb), "torch_loaded": "torch" in sys.modules}))
"""


def main():
    print(f"{'Backend':42} {'Peak RAM':>9}  PyTorch loaded")
    for name, extra_env in BACKENDS.items():
        env = {**os.environ, **extra_env, "LLM_PROVIDER": "fallback", "DEBUG_MODE": "false",
               "CHROMA_PERSIST_DIR": tempfile.mkdtemp(prefix="intellidoc_mem_")}
        out = subprocess.run([sys.executable, "-c", WORKER, json.dumps(QUESTIONS)], env=env,
                             cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
        if out.returncode != 0:
            print(f"{name:42} failed: {out.stderr.strip().splitlines()[-1]}")
            continue
        result = json.loads(out.stdout.strip().splitlines()[-1])
        print(f"{name:42} {result['peak_mb']:>6} MB  {result['torch_loaded']}")


if __name__ == "__main__":
    main()

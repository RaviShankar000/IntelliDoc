# IntelliDoc FastAPI backend — Render (render.yaml), Fly.io or any Docker host.
# Built from the repo root so data/datasets/ ships too. Runs the embedding and
# reranking models on ONNX Runtime (no PyTorch) to fit a 512 MB instance.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    MODEL_BACKEND=onnx \
    ONNX_MODEL_FILE=onnx/model_quint8_avx2.onnx \
    ONNX_THREADS=1 \
    MALLOC_ARENA_MAX=2
WORKDIR /home/user/app

COPY backend/requirements-server.txt backend/
RUN pip install -r backend/requirements-server.txt

COPY --chown=user . .
USER user

# Fetch both models at build time so cold starts don't download them.
RUN python -c "import os; from huggingface_hub import hf_hub_download as d; \
[d(r, f) for r in ('sentence-transformers/all-MiniLM-L6-v2', 'cross-encoder/ms-marco-MiniLM-L-6-v2') \
 for f in (os.environ['ONNX_MODEL_FILE'], 'tokenizer.json')]"

EXPOSE 7860
WORKDIR /home/user/app/backend
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --timeout-keep-alive 120"]

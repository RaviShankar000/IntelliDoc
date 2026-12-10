# IntelliDoc FastAPI backend — works on Hugging Face Spaces (Docker SDK), Render,
# Fly.io or any Docker host. Built from the repo root so data/datasets/ ships too.
FROM python:3.11-slim

# Spaces run the container as uid 1000; give it a home and writable app dir.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY requirements.txt ./
COPY backend/requirements.txt backend/
# CPU-only PyTorch: the default Linux wheel bundles several GB of CUDA libraries.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY --chown=user . .
USER user

# Download the embedding + reranker models at build time so cold starts are fast.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 7860
WORKDIR /home/user/app/backend
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --timeout-keep-alive 120"]

# IntelliDoc: React + FastAPI version

This is extra work beyond the assignment. The assignment's Streamlit chatbot and everything about it is in the main [README](README.md).

Alongside the Streamlit app I also built the same pipeline as a web app with a separate backend: a React front end in `frontend/` and a FastAPI backend in `backend/app/`. It isn't part of the assignment, so I run it locally rather than linking a live copy.

It adds per-browser sessions (each visitor only sees their own uploads), PDF documents with page citations, and two more retrieval modes for long PDFs. The Streamlit app and the API share the same code under `backend/app/`, so the retrieval and grounding logic is identical in both.

To run it locally:

```bash
# terminal 1 – API
cd backend && source venv/bin/activate
uvicorn app.main:app --reload --port 8000     # docs at http://localhost:8000/docs

# terminal 2 – website
cd frontend
npm install
npm run dev                                    # http://localhost:5173
```

The root `Dockerfile` and `render.yaml` build the API for hosting (it runs the models on ONNX Runtime so it fits a 512 MB instance).

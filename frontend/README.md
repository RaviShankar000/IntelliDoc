# IntelliDoc web app (React)

The browser front end for the IntelliDoc FastAPI backend: chat with citations,
document uploads, the retrieval trace and the evaluation page. The main project
README (one folder up) explains the RAG pipeline itself.

```bash
npm install
cp .env.example .env      # VITE_API_URL=http://localhost:8000 for a local backend
npm run dev               # http://localhost:5173
npm run build             # production build in dist/
```

Each browser gets a random session id (stored in localStorage and sent as the
`X-Session-Id` header), so visitors only see their own uploads.

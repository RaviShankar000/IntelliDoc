const RAW_URL = import.meta.env.VITE_API_URL || (import.meta.env.PROD ? 'https://intellidoc-backend-production.up.railway.app' : 'http://localhost:8000');
const API_BASE_URL = `${RAW_URL.replace(/\/$/, '')}/api`;

// Each browser gets its own random session id. The backend only shows a session
// its own uploads (plus the shared sample dataset).
const SESSION_STORAGE_KEY = 'intellidoc_session_id';

function generateSessionId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `s-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

function loadSessionId() {
  try {
    const existing = localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && /^[A-Za-z0-9_-]{8,64}$/.test(existing)) return existing;
    const fresh = generateSessionId();
    localStorage.setItem(SESSION_STORAGE_KEY, fresh);
    return fresh;
  } catch (_) {
    return generateSessionId(); // storage blocked: session lasts for this page load
  }
}

const SESSION_ID = loadSessionId();

function apiFetch(path, options = {}) {
  return fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: { ...(options.headers || {}), 'X-Session-Id': SESSION_ID },
  });
}

async function parseError(res, fallback) {
  try {
    const data = await res.json();
    return data.detail || fallback;
  } catch (_) {
    return `${fallback} (${res.status})`;
  }
}

export async function fetchDocuments() {
  const res = await apiFetch(`/documents`);
  if (!res.ok) throw new Error(await parseError(res, 'Failed to fetch documents'));
  return res.json();
}

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append('file', file);

  // Allow up to 30 seconds just to save the file (no timeout issues)
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);

  let meta;
  try {
    const res = await apiFetch(`/documents/upload`, {
      method: 'POST',
      body: formData,
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!res.ok) {
      throw new Error(await parseError(res, 'Upload failed'));
    }
    meta = await res.json();
  } catch (e) {
    clearTimeout(timer);
    if (e.name === 'AbortError') {
      throw new Error('Upload timed out. Please try a smaller file or try again.');
    }
    throw e;
  }

  // If the document is already indexed (small files), return immediately.
  if (meta.indexed) return meta;

  // Otherwise, poll /status/{id} until indexing finishes (max 120 seconds)
  const deadline = Date.now() + 120_000;
  while (Date.now() < deadline) {
    await new Promise(r => setTimeout(r, 2000));  // wait 2s between polls
    let statusRes;
    try {
      statusRes = await apiFetch(`/documents/status/${meta.id}`);
    } catch {
      continue;  // network error during polling — keep trying
    }
    if (statusRes.status === 422) {
      // The server rejected the file (corrupt, empty, unsupported structure...).
      // Surface its message right away instead of polling until the timeout.
      throw new Error(await parseError(statusRes, 'Indexing failed on the server.'));
    }
    if (!statusRes.ok) continue;  // transient error, keep polling
    const status = await statusRes.json().catch(() => null);
    if (status?.indexed) {
      meta.indexed = true;
      meta.chunk_count = status.chunk_count;
      return meta;
    }
  }
  throw new Error('Indexing timed out. The document may be too complex. Please try a shorter PDF.');
}

export async function loadSampleDataset() {
  const res = await apiFetch(`/documents/load-sample`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error(await parseError(res, 'Failed to load sample dataset'));
  return res.json();
}

export async function fetchLLMModels() {
  const res = await apiFetch(`/llm/models`);
  if (!res.ok) throw new Error(await parseError(res, 'Failed to fetch LLM models'));
  return res.json();
}

export async function deleteDocument(docId) {
  const res = await apiFetch(`/documents/${docId}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(await parseError(res, 'Failed to delete document'));
  return res.json();
}

export async function fetchDocumentChunks(docId) {
  const res = await apiFetch(`/documents/${docId}/chunks`);
  if (!res.ok) throw new Error(await parseError(res, 'Failed to fetch chunks'));
  return res.json();
}

export async function fetchDocumentHierarchy(docId) {
  const res = await apiFetch(`/documents/${docId}/hierarchy`);
  if (!res.ok) throw new Error(await parseError(res, 'Failed to fetch document structure hierarchy'));
  return res.json();
}

export async function sendChatMessage(
  query,
  retrievalMode = 'advanced_rag',
  documentIds = null,
  options = {}
) {
  const payload = {
    query,
    retrieval_mode: retrievalMode,
    document_ids: documentIds,
    top_k: options.topK || 5,
    llm_provider: options.llmProvider || null,
    llm_model: options.llmModel || null,
    chat_history: options.chatHistory || null,
  };

  const res = await apiFetch(`/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) {
    throw new Error(await parseError(res, 'Chat query failed'));
  }
  return res.json();
}

export async function compareRetrievalStrategies(query, documentIds = null, options = {}) {
  const payload = {
    query,
    retrieval_mode: 'advanced_rag',
    document_ids: documentIds,
    llm_provider: options.llmProvider || null,
    llm_model: options.llmModel || null,
  };

  const res = await apiFetch(`/retrieval/compare`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error(await parseError(res, 'Failed to compare retrieval strategies'));
  return res.json();
}

export async function fetchBackendHealth() {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    const res = await apiFetch(`/health`, { signal: controller.signal });
    clearTimeout(timer);
    if (!res.ok) return null;
    const data = await res.json();
    return data.status === 'healthy' ? data : null;
  } catch (e) {
    return null;
  }
}

export async function checkBackendHealth() {
  const data = await fetchBackendHealth();
  return Boolean(data);
}

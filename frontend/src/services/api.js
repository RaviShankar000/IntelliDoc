const RAW_URL = import.meta.env.VITE_API_URL || (import.meta.env.PROD ? 'https://intellidoc-backend-production.up.railway.app' : 'http://localhost:8000');
const API_BASE_URL = `${RAW_URL.replace(/\/$/, '')}/api`;

async function parseError(res, fallback) {
  try {
    const data = await res.json();
    return data.detail || fallback;
  } catch (_) {
    return `${fallback} (${res.status})`;
  }
}

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE_URL}/documents`);
  if (!res.ok) throw new Error(await parseError(res, 'Failed to fetch documents'));
  return res.json();
}

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append('file', file);

  // Allow up to 120 seconds for large PDFs — the server embeds & indexes on upload
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 120000);

  try {
    const res = await fetch(`${API_BASE_URL}/documents/upload`, {
      method: 'POST',
      body: formData,
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!res.ok) {
      throw new Error(await parseError(res, 'Upload failed'));
    }
    return res.json();
  } catch (e) {
    clearTimeout(timer);
    if (e.name === 'AbortError') {
      throw new Error('Upload timed out. The file may be too large or the server is busy. Please try again.');
    }
    throw e;
  }
}

export async function deleteDocument(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(await parseError(res, 'Failed to delete document'));
  return res.json();
}

export async function fetchDocumentChunks(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}/chunks`);
  if (!res.ok) throw new Error(await parseError(res, 'Failed to fetch chunks'));
  return res.json();
}

export async function fetchDocumentHierarchy(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}/hierarchy`);
  if (!res.ok) throw new Error(await parseError(res, 'Failed to fetch document structure hierarchy'));
  return res.json();
}

export async function sendChatMessage(query, retrievalMode = 'advanced_rag', documentIds = null) {
  const payload = {
    query,
    retrieval_mode: retrievalMode,
    document_ids: documentIds,
    top_k: 5
  };

  const res = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) {
    throw new Error(await parseError(res, 'Chat query failed'));
  }
  return res.json();
}

export async function compareRetrievalStrategies(query, documentIds = null) {
  const payload = {
    query,
    retrieval_mode: 'advanced_rag',
    document_ids: documentIds
  };

  const res = await fetch(`${API_BASE_URL}/retrieval/compare`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error(await parseError(res, 'Failed to compare retrieval strategies'));
  return res.json();
}

export async function checkBackendHealth() {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    const res = await fetch(`${API_BASE_URL}/health`, { signal: controller.signal });
    clearTimeout(timer);
    if (!res.ok) return false;
    const data = await res.json();
    return data.status === 'healthy';
  } catch (e) {
    return false;
  }
}

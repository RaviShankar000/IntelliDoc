const RAW_URL = import.meta.env.VITE_API_URL || (import.meta.env.PROD ? 'https://intellidoc-backend-production.up.railway.app' : 'http://localhost:8000');
const API_BASE_URL = `${RAW_URL.replace(/\/$/, '')}/api`;

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE_URL}/documents`);
  if (!res.ok) throw new Error('Failed to fetch documents');
  return res.json();
}

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append('file', file);
  
  const res = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Upload failed');
  }
  return res.json();
}

export async function deleteDocument(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error('Failed to delete document');
  return res.json();
}

export async function fetchDocumentChunks(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}/chunks`);
  if (!res.ok) throw new Error('Failed to fetch chunks');
  return res.json();
}

export async function fetchDocumentHierarchy(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}/hierarchy`);
  if (!res.ok) throw new Error('Failed to fetch document structure hierarchy');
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
    const err = await res.json();
    throw new Error(err.detail || 'Chat query failed');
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
  if (!res.ok) throw new Error('Failed to compare retrieval strategies');
  return res.json();
}

export async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    if (!res.ok) return false;
    const data = await res.json();
    return data.status === 'healthy';
  } catch (e) {
    return false;
  }
}

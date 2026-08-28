import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { uploadDocument, deleteDocument, fetchDocumentChunks, fetchDocumentHierarchy } from '../services/api';
import { Upload, FileText, Trash2, CheckCircle, Eye, Layers, Loader2 } from 'lucide-react';

export default function DocumentsPage() {
  const { documents, reloadDocuments } = useApp();
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);

  const [inspectDoc, setInspectDoc] = useState(null);
  const [chunksModal, setChunksModal] = useState([]);
  const [hierarchyModal, setHierarchyModal] = useState(null);
  const [loadingInspect, setLoadingInspect] = useState(false);

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setIsUploading(true);
    setUploadError(null);

    try {
      await uploadDocument(file);
      await reloadDocuments();
    } catch (err) {
      setUploadError(err.message || 'Failed to upload document');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDelete = async (docId) => {
    if (!window.confirm('Are you sure you want to delete this document?')) return;
    try {
      await deleteDocument(docId);
      await reloadDocuments();
      if (inspectDoc?.id === docId) {
        setInspectDoc(null);
      }
    } catch (err) {
      alert('Failed to delete document: ' + err.message);
    }
  };

  const handleViewChunks = async (doc) => {
    setInspectDoc(doc);
    setHierarchyModal(null);
    setLoadingInspect(true);
    try {
      const chunks = await fetchDocumentChunks(doc.id);
      setChunksModal(chunks);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingInspect(false);
    }
  };

  const handleViewHierarchy = async (doc) => {
    setInspectDoc(doc);
    setChunksModal([]);
    setLoadingInspect(true);
    try {
      const hierarchy = await fetchDocumentHierarchy(doc.id);
      setHierarchyModal(hierarchy);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingInspect(false);
    }
  };

  return (
    <div className="flex-1 p-6 bg-dark-bg overflow-y-auto max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-slate-100">Document Library</h1>
        <p className="text-xs text-slate-400 mt-1">
          Upload PDF documents — they are automatically parsed, chunked, embedded, and indexed into ChromaDB for vector search.
        </p>
      </div>

      {/* Upload Drag & Drop Area */}
      <div className="p-8 border-2 border-dashed border-dark-border hover:border-blue-500/50 rounded-2xl bg-dark-card/40 text-center transition">
        <Upload className="w-10 h-10 text-blue-400 mx-auto mb-3 animate-bounce" />
        <h3 className="font-semibold text-slate-200 text-sm mb-1">Upload a PDF</h3>
        <p className="text-xs text-slate-400 mb-4 max-w-md mx-auto">
          The PDF will be parsed, split into chunks, converted to embeddings, and stored in ChromaDB.
          Page metadata is preserved so answers include exact page citations.
        </p>

        <label className="cursor-pointer inline-flex items-center gap-2 px-5 py-2.5 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white font-medium text-xs rounded-xl shadow-lg transition">
          {isUploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
          <span>{isUploading ? 'Ingesting PDF...' : 'Select PDF File'}</span>
          <input type="file" accept=".pdf" onChange={handleFileUpload} disabled={isUploading} className="hidden" />
        </label>

        {uploadError && (
          <p className="text-xs text-rose-400 mt-3 font-medium">{uploadError}</p>
        )}
      </div>

      {/* Documents Table */}
      <div className="bg-dark-card border border-dark-border rounded-xl overflow-hidden shadow-xl">
        <div className="p-4 border-b border-dark-border flex items-center justify-between">
          <h2 className="font-bold text-slate-200 text-sm">Uploaded Documents ({documents.length})</h2>
          <span className="text-xs text-slate-400 flex items-center gap-1"><CheckCircle className="w-3 h-3 text-emerald-400" /> Indexed in ChromaDB</span>
        </div>

        <div className="divide-y divide-dark-border">
          {documents.map((doc) => (
            <div key={doc.id} className="p-4 flex items-center justify-between hover:bg-dark-hover/40 transition">
              <div className="flex items-center gap-3">
                <div className="p-2.5 bg-blue-950/60 border border-blue-800/50 rounded-lg text-blue-400">
                  <FileText className="w-5 h-5" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <h3 className="font-semibold text-slate-200 text-sm">{doc.original_name}</h3>
                    {doc.indexed && (
                      <span className="text-[10px] font-medium px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800/50 flex items-center gap-1">
                        <CheckCircle className="w-2.5 h-2.5" />Indexed
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-4 text-xs text-slate-400 mt-1">
                    <span>{doc.total_pages} Pages</span>
                    <span>{doc.chunk_count} Chunks</span>
                    <span>{(doc.file_size_bytes / 1024).toFixed(1)} KB</span>
                    <span>Uploaded: {doc.upload_timestamp}</span>
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={() => handleViewChunks(doc)}
                  className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium rounded-lg flex items-center gap-1.5 transition"
                >
                  <Eye className="w-3.5 h-3.5" />
                  <span>Chunks ({doc.chunk_count})</span>
                </button>

                <button
                  onClick={() => handleViewHierarchy(doc)}
                  className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 text-xs font-medium rounded-lg flex items-center gap-1.5 transition"
                >
                  <Layers className="w-3.5 h-3.5" />
                  <span>Structure</span>
                </button>

                <button
                  onClick={() => handleDelete(doc.id)}
                  className="p-1.5 text-slate-400 hover:text-rose-400 hover:bg-slate-800 rounded-lg transition"
                  title="Delete Document"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Inspector Modal for Chunks or PageIndex Tree */}
      {inspectDoc && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-dark-card border border-dark-border rounded-xl max-w-3xl w-full p-6 max-h-[80vh] flex flex-col shadow-2xl">
            <div className="flex items-center justify-between border-b border-dark-border pb-3 mb-4">
              <h3 className="font-bold text-slate-100 text-base">
                {chunksModal.length > 0 ? `Extracted Chunks: ${inspectDoc.original_name}` : `PageIndex Document Tree: ${inspectDoc.original_name}`}
              </h3>
              <button
                onClick={() => setInspectDoc(null)}
                className="text-slate-400 hover:text-slate-200 text-sm font-semibold"
              >
                Close
              </button>
            </div>

            {loadingInspect ? (
              <div className="p-8 text-center text-slate-400">
                <Loader2 className="w-6 h-6 animate-spin mx-auto mb-2 text-blue-400" />
                <span>Loading Document Structure...</span>
              </div>
            ) : chunksModal.length > 0 ? (
              <div className="flex-1 overflow-y-auto space-y-3 pr-2">
                {chunksModal.map((c, i) => (
                  <div key={i} className="p-3 bg-dark-bg rounded-lg border border-dark-border text-xs space-y-1">
                    <div className="flex items-center justify-between font-mono text-[10px] text-cyan-400">
                      <span>Chunk #{i+1} — {c.chunk_id}</span>
                      <span>Page {c.page_number}</span>
                    </div>
                    {c.section_heading && (
                      <span className="font-semibold text-slate-300 block text-[11px]">Heading: {c.section_heading}</span>
                    )}
                    <p className="text-slate-300 font-mono leading-relaxed">"{c.text}"</p>
                  </div>
                ))}
              </div>
            ) : hierarchyModal ? (
              <div className="flex-1 overflow-y-auto space-y-2 pr-2">
                <div className="text-xs text-slate-400 mb-2">Total Pages: {hierarchyModal.total_pages}</div>
                {hierarchyModal.nodes.map((node, i) => (
                  <div key={i} className="p-3 bg-dark-bg rounded-lg border border-dark-border text-xs flex items-center justify-between">
                    <div>
                      <span className="font-bold text-amber-300 text-sm block">{node.title}</span>
                      <span className="text-slate-400 text-[11px]">{node.summary}</span>
                    </div>
                    <span className="px-2 py-1 rounded bg-amber-950 text-amber-400 font-mono text-[10px] border border-amber-800">
                      Page {node.page_number}
                    </span>
                  </div>
                ))}
              </div>
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}

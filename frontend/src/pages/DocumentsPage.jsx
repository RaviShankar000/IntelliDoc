import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { uploadDocument, deleteDocument, fetchDocumentChunks } from '../services/api';
import { Loader2, Trash2, Eye } from 'lucide-react';

export default function DocumentsPage() {
  const { documents, reloadDocuments } = useApp();
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);

  const [inspectDoc, setInspectDoc] = useState(null);
  const [chunksModal, setChunksModal] = useState([]);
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

  return (
    <div className="flex-1 p-6 bg-white overflow-y-auto max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-gray-900">Document Library</h1>
        <p className="text-xs text-gray-500 mt-0.5">
          Upload PDF documents and ask questions about them.
        </p>
      </div>

      {/* Upload Box */}
      <div className="p-6 border border-dashed border-gray-300 rounded-lg bg-gray-50 text-center">
        <h3 className="font-semibold text-gray-800 text-sm mb-1">Upload a PDF</h3>
        <p className="text-xs text-gray-500 mb-4 max-w-md mx-auto">
          Documents are parsed into chunks, embedded, and indexed for vector search.
        </p>

        <label className="cursor-pointer inline-flex items-center gap-2 px-4 py-2 bg-gray-900 hover:bg-gray-800 text-white font-medium text-xs rounded-md transition">
          {isUploading ? <Loader2 className="w-4 h-4 animate-spin" /> : null}
          <span>{isUploading ? 'Uploading...' : 'Choose PDF'}</span>
          <input type="file" accept=".pdf" onChange={handleFileUpload} disabled={isUploading} className="hidden" />
        </label>

        {uploadError && (
          <p className="text-xs text-red-600 mt-2">{uploadError}</p>
        )}
      </div>

      {/* Documents List */}
      <div>
        <h2 className="font-semibold text-gray-900 text-sm mb-3">
          Documents ({documents.length})
        </h2>

        <div className="border border-gray-200 rounded-lg divide-y divide-gray-200">
          {documents.map((doc) => (
            <div key={doc.id} className="p-4 flex items-center justify-between hover:bg-gray-50 transition">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-base">📄</span>
                  <span className="font-medium text-gray-900 text-sm">{doc.original_name}</span>
                </div>
                <div className="flex items-center gap-3 text-xs text-gray-500 mt-1 pl-6">
                  <span>{doc.total_pages} page{doc.total_pages > 1 ? 's' : ''}</span>
                  <span>·</span>
                  <span>{doc.chunk_count} chunks</span>
                  <span>·</span>
                  <span>{(doc.file_size_bytes / 1024).toFixed(1)} KB</span>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={() => handleViewChunks(doc)}
                  className="px-3 py-1.5 border border-gray-300 hover:bg-gray-100 text-gray-700 text-xs font-medium rounded-md flex items-center gap-1 transition"
                >
                  <Eye className="w-3.5 h-3.5 text-gray-500" />
                  <span>View Chunks</span>
                </button>

                <button
                  onClick={() => handleDelete(doc.id)}
                  className="px-3 py-1.5 border border-gray-300 hover:border-red-300 hover:bg-red-50 text-red-600 text-xs font-medium rounded-md flex items-center gap-1 transition"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Delete</span>
                </button>
              </div>
            </div>
          ))}

          {documents.length === 0 && (
            <div className="p-8 text-center text-xs text-gray-400">
              No documents in the library. Upload a PDF above to begin.
            </div>
          )}
        </div>
      </div>

      {/* Chunks Inspector Modal */}
      {inspectDoc && (
        <div className="fixed inset-0 bg-black/40 z-50 flex items-center justify-center p-4">
          <div className="bg-white border border-gray-300 rounded-lg max-w-2xl w-full p-6 max-h-[80vh] flex flex-col shadow-lg">
            <div className="flex items-center justify-between border-b border-gray-200 pb-3 mb-4">
              <div>
                <h3 className="font-semibold text-gray-900 text-sm">
                  Document: {inspectDoc.original_name}
                </h3>
                <span className="text-xs text-gray-500">{chunksModal.length} indexed chunks</span>
              </div>
              <button
                onClick={() => setInspectDoc(null)}
                className="text-gray-500 hover:text-gray-900 text-xs font-medium px-2 py-1 border border-gray-200 rounded"
              >
                Close
              </button>
            </div>

            {loadingInspect ? (
              <div className="p-8 text-center text-gray-500">
                <Loader2 className="w-5 h-5 animate-spin mx-auto mb-2 text-gray-600" />
                <span className="text-xs">Loading chunks...</span>
              </div>
            ) : (
              <div className="flex-1 overflow-y-auto space-y-3 pr-1">
                {chunksModal.map((c, i) => (
                  <div key={i} className="p-3 bg-gray-50 rounded border border-gray-200 text-xs space-y-1">
                    <div className="flex items-center justify-between font-medium text-gray-700 text-[11px]">
                      <span>Chunk {i + 1}</span>
                      <span>Page {c.page_number}</span>
                    </div>
                    {c.section_heading && (
                      <span className="font-semibold text-gray-600 block text-[11px]">Heading: {c.section_heading}</span>
                    )}
                    <p className="text-gray-700 font-mono text-[11px] leading-relaxed">
                      "{c.text}"
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

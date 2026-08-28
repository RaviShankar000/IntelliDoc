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
    <div className="flex-1 p-6 bg-[#FFFFFF] overflow-y-auto max-w-4xl mx-auto space-y-6 text-[#171717]">
      {/* Header */}
      <div>
        <h1 className="text-xl font-semibold text-[#171717]">Documents</h1>
        <p className="text-xs text-[#8A8A8A] mt-0.5">
          Upload PDF documents and ask questions about them.
        </p>
      </div>

      {/* Upload Box */}
      <div className="p-6 border border-dashed border-[#E5E5E5] rounded-xl bg-[#FFFFFF] text-center">
        <h3 className="font-medium text-[#171717] text-xs mb-1">Upload PDF</h3>
        <p className="text-[11px] text-[#8A8A8A] mb-4 max-w-md mx-auto">
          Documents are parsed into chunks, embedded, and indexed for vector search.
        </p>

        <label className="cursor-pointer inline-flex items-center gap-2 px-3.5 py-2 bg-[#202020] hover:bg-[#333333] text-[#FFFFFF] font-medium text-xs rounded-md transition-colors">
          {isUploading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
          <span>{isUploading ? 'Uploading...' : 'Upload PDF'}</span>
          <input type="file" accept=".pdf" onChange={handleFileUpload} disabled={isUploading} className="hidden" />
        </label>

        {uploadError && (
          <p className="text-xs text-[#ef4444] mt-2">{uploadError}</p>
        )}
      </div>

      {/* Documents List */}
      <div>
        <h2 className="font-medium text-[#171717] text-xs mb-3">
          Documents ({documents.length})
        </h2>

        <div className="border border-[#E5E5E5] rounded-xl divide-y divide-[#E5E5E5] bg-[#FFFFFF]">
          {documents.map((doc) => (
            <div key={doc.id} className="p-4 flex items-center justify-between hover:bg-[#F9F9F9] transition-colors">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm">📄</span>
                  <span className="font-medium text-[#171717] text-xs">{doc.original_name}</span>
                </div>
                <div className="flex items-center gap-3 text-[11px] text-[#8A8A8A] mt-1 pl-6">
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
                  className="px-2.5 py-1.5 border border-[#E5E5E5] hover:bg-[#F5F5F5] text-[#171717] text-xs font-medium rounded-md flex items-center gap-1 transition-colors"
                >
                  <Eye className="w-3.5 h-3.5 text-[#8A8A8A]" />
                  <span>View Chunks</span>
                </button>

                <button
                  onClick={() => handleDelete(doc.id)}
                  className="px-2.5 py-1.5 border border-[#E5E5E5] hover:border-[#ef4444] hover:bg-[#FEF2F2] text-[#ef4444] text-xs font-medium rounded-md flex items-center gap-1 transition-colors"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Delete</span>
                </button>
              </div>
            </div>
          ))}

          {documents.length === 0 && (
            <div className="p-8 text-center text-xs text-[#8A8A8A]">
              No documents in the library. Upload a PDF above to begin.
            </div>
          )}
        </div>
      </div>

      {/* Chunks Inspector Modal */}
      {inspectDoc && (
        <div className="fixed inset-0 bg-black/30 z-50 flex items-center justify-center p-4">
          <div className="bg-[#FFFFFF] border border-[#E5E5E5] rounded-xl max-w-2xl w-full p-6 max-h-[80vh] flex flex-col shadow-sm">
            <div className="flex items-center justify-between border-b border-[#E5E5E5] pb-3 mb-4">
              <div>
                <h3 className="font-semibold text-[#171717] text-xs">
                  Document: {inspectDoc.original_name}
                </h3>
                <span className="text-[11px] text-[#8A8A8A]">{chunksModal.length} indexed chunks</span>
              </div>
              <button
                onClick={() => setInspectDoc(null)}
                className="text-[#666666] hover:text-[#171717] text-xs font-medium px-2 py-1 border border-[#E5E5E5] rounded"
              >
                Close
              </button>
            </div>

            {loadingInspect ? (
              <div className="p-8 text-center text-[#8A8A8A]">
                <Loader2 className="w-4 h-4 animate-spin mx-auto mb-2 text-[#171717]" />
                <span className="text-xs">Loading chunks...</span>
              </div>
            ) : (
              <div className="flex-1 overflow-y-auto space-y-2 pr-1">
                {chunksModal.map((c, i) => (
                  <div key={i} className="p-3 bg-[#F9F9F9] rounded-lg border border-[#E5E5E5] text-xs space-y-1">
                    <div className="flex items-center justify-between font-medium text-[#171717] text-[11px]">
                      <span>Chunk {i + 1}</span>
                      <span className="text-[#8A8A8A]">Page {c.page_number}</span>
                    </div>
                    {c.section_heading && (
                      <span className="font-medium text-[#666666] block text-[11px]">Heading: {c.section_heading}</span>
                    )}
                    <p className="text-[#444444] font-mono text-[11px] leading-relaxed">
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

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
      if (e.target) {
        e.target.value = '';
      }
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
    <div className="flex-1 p-6 bg-[#212121] overflow-y-auto max-w-4xl mx-auto space-y-6 text-[#ECECEC]">
      {/* Header */}
      <div>
        <h1 className="text-lg font-medium text-[#ECECEC]">Documents</h1>
        <p className="text-xs text-[#8E8E8E] mt-0.5">
          Upload PDF documents and ask questions about them.
        </p>
      </div>

      {/* Upload Box */}
      <div className="p-6 border border-dashed border-[#424242] rounded-xl bg-[#171717] text-center">
        <h3 className="font-medium text-[#ECECEC] text-xs mb-1">Upload PDF</h3>
        <p className="text-[11px] text-[#8E8E8E] mb-4 max-w-md mx-auto">
          Documents are parsed into chunks, embedded, and indexed for vector search.
        </p>

        <label className="cursor-pointer inline-flex items-center gap-2 px-3.5 py-2 bg-[#FFFFFF] hover:bg-[#E5E5E5] text-[#171717] font-medium text-xs rounded-md transition-colors">
          {isUploading ? <Loader2 className="w-3.5 h-3.5 animate-spin text-[#171717]" /> : null}
          <span>{isUploading ? 'Parsing & Indexing PDF...' : 'Upload PDF'}</span>
          <input type="file" accept=".pdf" onChange={handleFileUpload} disabled={isUploading} className="hidden" />
        </label>

        {uploadError && (
          <p className="text-xs text-[#ef4444] mt-2">{uploadError}</p>
        )}
      </div>

      {/* Documents List */}
      <div>
        <h2 className="font-medium text-[#ECECEC] text-xs mb-3">
          Documents ({documents.length})
        </h2>

        <div className="border border-[#424242] rounded-xl divide-y divide-[#303030] bg-[#171717]">
          {documents.map((doc) => (
            <div key={doc.id} className="p-4 flex items-center justify-between hover:bg-[#212121] transition-colors">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm">📄</span>
                  <span className="font-medium text-[#ECECEC] text-xs">{doc.original_name}</span>
                </div>
                <div className="flex items-center gap-3 text-[11px] text-[#8E8E8E] mt-1 pl-6">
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
                  className="px-2.5 py-1.5 bg-[#212121] border border-[#424242] hover:bg-[#2A2A2A] text-[#ECECEC] text-xs font-normal rounded-md flex items-center gap-1 transition-colors"
                >
                  <Eye className="w-3.5 h-3.5 text-[#8E8E8E]" />
                  <span>View Chunks</span>
                </button>

                <button
                  onClick={() => handleDelete(doc.id)}
                  className="px-2.5 py-1.5 bg-[#212121] border border-[#424242] hover:border-[#ef4444] text-[#ef4444] text-xs font-normal rounded-md flex items-center gap-1 transition-colors"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Delete</span>
                </button>
              </div>
            </div>
          ))}

          {documents.length === 0 && (
            <div className="p-8 text-center text-xs text-[#8E8E8E]">
              No documents in the library. Upload a PDF above to begin.
            </div>
          )}
        </div>
      </div>

      {/* Chunks Inspector Modal */}
      {inspectDoc && (
        <div className="fixed inset-0 bg-black/60 z-50 flex items-center justify-center p-4">
          <div className="bg-[#171717] border border-[#424242] rounded-xl max-w-2xl w-full p-6 max-h-[80vh] flex flex-col shadow-lg text-[#ECECEC]">
            <div className="flex items-center justify-between border-b border-[#303030] pb-3 mb-4">
              <div>
                <h3 className="font-medium text-[#ECECEC] text-xs">
                  Document: {inspectDoc.original_name}
                </h3>
                <span className="text-[11px] text-[#8E8E8E]">{chunksModal.length} indexed chunks</span>
              </div>
              <button
                onClick={() => setInspectDoc(null)}
                className="text-[#B4B4B4] hover:text-[#ECECEC] text-xs font-normal px-2 py-1 border border-[#424242] rounded"
              >
                Close
              </button>
            </div>

            {loadingInspect ? (
              <div className="p-8 text-center text-[#8E8E8E]">
                <Loader2 className="w-4 h-4 animate-spin mx-auto mb-2 text-[#ECECEC]" />
                <span className="text-xs">Loading chunks...</span>
              </div>
            ) : (
              <div className="flex-1 overflow-y-auto space-y-2 pr-1">
                {chunksModal.map((c, i) => (
                  <div key={i} className="p-3 bg-[#212121] rounded-lg border border-[#383838] text-xs space-y-1">
                    <div className="flex items-center justify-between font-normal text-[#ECECEC] text-[11px]">
                      <span>Chunk #{i + 1}</span>
                      <span className="text-[#8E8E8E]">Page {c.page_number}</span>
                    </div>
                    {c.section_heading && (
                      <span className="font-normal text-[#8E8E8E] block text-[11px]">Heading: {c.section_heading}</span>
                    )}
                    <p className="text-[#B4B4B4] font-mono text-[11px] leading-relaxed">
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

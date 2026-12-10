import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { uploadDocument, deleteDocument, fetchDocumentChunks, loadSampleDataset } from '../services/api';
import { Loader2, Trash2, Eye, Database, FileText } from 'lucide-react';

export default function DocumentsPage() {
  const { documents, reloadDocuments } = useApp();
  const [isUploading, setIsUploading] = useState(false);
  const [isLoadingSample, setIsLoadingSample] = useState(false);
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
      setUploadError(err.message || 'Failed to upload file');
    } finally {
      setIsUploading(false);
      if (e.target) {
        e.target.value = '';
      }
    }
  };

  const handleLoadSample = async () => {
    setIsLoadingSample(true);
    setUploadError(null);
    try {
      await loadSampleDataset();
      await reloadDocuments();
    } catch (err) {
      setUploadError(err.message || 'Failed to load sample dataset');
    } finally {
      setIsLoadingSample(false);
    }
  };

  const handleDelete = async (docId) => {
    if (!window.confirm('Are you sure you want to delete this item?')) return;
    try {
      await deleteDocument(docId);
      await reloadDocuments();
      if (inspectDoc?.id === docId) {
        setInspectDoc(null);
      }
    } catch (err) {
      alert('Failed to delete: ' + err.message);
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
    <div className="flex-1 p-6 bg-[#0D0D0D] overflow-y-auto w-full text-[#ECECEC]">
      <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h1 className="text-lg font-medium text-[#ECECEC]">Datasets & Documents</h1>
        <p className="text-xs text-[#8E8E8E] mt-0.5">
          Upload CSV/JSON datasets (cleaned with Pandas) or PDF documents for grounded RAG search.
        </p>
      </div>

      {/* Upload Box */}
      <div className="p-6 border border-dashed border-[#303030] rounded-2xl bg-[#171717] text-center">
        <h3 className="font-medium text-[#ECECEC] text-xs mb-1">Upload Dataset or Document</h3>
        <p className="text-[11px] text-[#8E8E8E] mb-4 max-w-md mx-auto">
          Supports <strong>.csv</strong>, <strong>.json</strong> (missing & duplicate rows cleaned automatically with Pandas), and <strong>.pdf</strong> files.
        </p>

        <div className="flex items-center justify-center gap-3 flex-wrap">
          <label className="cursor-pointer inline-flex items-center gap-2 px-3.5 py-2 bg-[#FFFFFF] hover:bg-[#E5E5E5] text-[#171717] font-medium text-xs rounded-md transition-colors">
            {isUploading ? <Loader2 className="w-3.5 h-3.5 animate-spin text-[#171717]" /> : null}
            <span>{isUploading ? 'Cleaning & Indexing...' : 'Upload CSV / JSON / PDF'}</span>
            <input
              type="file"
              accept=".csv,.json,.pdf"
              onChange={handleFileUpload}
              disabled={isUploading}
              className="hidden"
            />
          </label>

          <button
            onClick={handleLoadSample}
            disabled={isLoadingSample}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 bg-[#212121] hover:bg-[#2A2A2A] border border-[#424242] text-[#ECECEC] text-xs rounded-md transition-colors"
          >
            {isLoadingSample ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Database className="w-3.5 h-3.5 text-[#10b981]" />}
            <span>Load Sample University FAQ Dataset</span>
          </button>
        </div>

        {uploadError && (
          <p className="text-xs text-[#ef4444] mt-3">{uploadError}</p>
        )}
      </div>

      {/* Documents List */}
      <div>
        <h2 className="font-medium text-[#ECECEC] text-xs mb-3">
          Indexed Sources ({documents.length})
        </h2>

        <div className="border border-[#424242] rounded-xl divide-y divide-[#303030] bg-[#171717]">
          {documents.map((doc) => {
            const isDataset = doc.file_type === 'csv' || doc.file_type === 'json';
            return (
              <div key={doc.id} className="p-4 flex items-center justify-between hover:bg-[#212121] transition-colors gap-4">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    {isDataset ? (
                      <Database className="w-3.5 h-3.5 text-[#10b981] shrink-0" />
                    ) : (
                      <FileText className="w-3.5 h-3.5 text-[#8E8E8E] shrink-0" />
                    )}
                    <span className="font-medium text-[#ECECEC] text-xs truncate">{doc.original_name}</span>
                    <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-[#2A2A2A] text-[#B4B4B4] border border-[#383838]">
                      {doc.file_type || 'pdf'}
                    </span>
                  </div>
                  <div className="flex items-center flex-wrap gap-3 text-[11px] text-[#8E8E8E] mt-1 pl-6">
                    <span>{doc.total_pages} {isDataset ? 'clean rows' : `page${doc.total_pages > 1 ? 's' : ''}`}</span>
                    <span>·</span>
                    <span>{doc.chunk_count} chunks</span>
                    <span>·</span>
                    <span>{(doc.file_size_bytes / 1024).toFixed(1)} KB</span>
                    {doc.cleaning_stats && (
                      <>
                        <span>·</span>
                        <span className="text-[#10b981]">
                          Pandas cleaned: {doc.cleaning_stats.raw_rows} raw → {doc.cleaning_stats.clean_rows} kept ({doc.cleaning_stats.dropped_missing} missing, {doc.cleaning_stats.dropped_duplicates} duplicates removed)
                        </span>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    onClick={() => handleViewChunks(doc)}
                    className="px-2.5 py-1.5 bg-[#212121] border border-[#424242] hover:bg-[#2A2A2A] text-[#ECECEC] text-xs font-normal rounded-md flex items-center gap-1 transition-colors"
                  >
                    <Eye className="w-3.5 h-3.5 text-[#8E8E8E]" />
                    <span>{isDataset ? 'View Rows' : 'View Chunks'}</span>
                  </button>

                  {!doc.sample_document && (
                    <button
                      onClick={() => handleDelete(doc.id)}
                      className="px-2.5 py-1.5 bg-[#212121] border border-[#424242] hover:border-[#ef4444] text-[#ef4444] text-xs font-normal rounded-md flex items-center gap-1 transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      <span>Delete</span>
                    </button>
                  )}
                </div>
              </div>
            );
          })}

          {documents.length === 0 && (
            <div className="p-8 text-center text-xs text-[#8E8E8E]">
              No datasets or documents indexed yet. Upload a CSV/JSON/PDF or click "Load Sample University FAQ Dataset".
            </div>
          )}
        </div>
      </div>

      {/* Chunks / Rows Inspector Modal */}
      {inspectDoc && (
        <div className="fixed inset-0 bg-black/60 z-50 flex items-center justify-center p-4">
          <div className="bg-[#171717] border border-[#424242] rounded-xl max-w-2xl w-full p-6 max-h-[80vh] flex flex-col shadow-lg text-[#ECECEC]">
            <div className="flex items-center justify-between border-b border-[#303030] pb-3 mb-4">
              <div>
                <h3 className="font-medium text-[#ECECEC] text-xs">
                  Source: {inspectDoc.original_name}
                </h3>
                <span className="text-[11px] text-[#8E8E8E]">{chunksModal.length} indexed records</span>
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
                <span className="text-xs">Loading records...</span>
              </div>
            ) : (
              <div className="flex-1 overflow-y-auto space-y-2 pr-1">
                {chunksModal.map((c, i) => (
                  <div key={i} className="p-3 bg-[#212121] rounded-lg border border-[#383838] text-xs space-y-1">
                    <div className="flex items-center justify-between font-normal text-[#ECECEC] text-[11px]">
                      <span>{c.row_data ? `Row #${c.page_number}` : `Chunk #${i + 1}`}</span>
                      <span className="text-[#8E8E8E]">{c.section_heading || `Page ${c.page_number}`}</span>
                    </div>
                    <p className="text-[#B4B4B4] font-mono text-[11px] leading-relaxed whitespace-pre-wrap">
                      {c.text}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
      </div>
    </div>
  );
}

import React from 'react';
import { useApp } from '../context/AppContext';
import { X } from 'lucide-react';

export default function CitationCard() {
  const { selectedCitation, setSelectedCitation } = useApp();

  if (!selectedCitation) return null;

  const isRow = Boolean(selectedCitation.row_data);

  return (
    <div className="fixed inset-0 bg-black/60 z-50 flex items-center justify-center p-4">
      <div className="bg-[#171717] border border-[#424242] rounded-xl max-w-lg w-full p-5 shadow-lg relative text-[#ECECEC]">
        <button
          onClick={() => setSelectedCitation(null)}
          className="absolute top-4 right-4 text-[#8E8E8E] hover:text-[#ECECEC] p-1 rounded"
        >
          <X className="w-4 h-4" />
        </button>

        <div className="mb-4">
          <h3 className="font-medium text-[#ECECEC] text-xs">Citation Source</h3>
          <p className="text-[11px] text-[#8E8E8E]">Source evidence & similarity verification</p>
        </div>

        <div className="space-y-3">
          <div className="bg-[#212121] p-3 rounded-lg border border-[#383838] space-y-1 text-xs">
            <div className="flex justify-between">
              <span className="text-[#8E8E8E]">Source File:</span>
              <span className="font-medium text-[#ECECEC]">{selectedCitation.document_name}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#8E8E8E]">{isRow ? 'Dataset Row:' : 'Page:'}</span>
              <span className="font-medium text-[#ECECEC]">{isRow ? `Row ${selectedCitation.page_number}` : `Page ${selectedCitation.page_number}`}</span>
            </div>
            {selectedCitation.similarity_score !== null && selectedCitation.similarity_score !== undefined && (
              <div className="flex justify-between">
                <span className="text-[#8E8E8E]">Cosine Similarity:</span>
                <span className="font-medium text-[#10b981]">{selectedCitation.similarity_score.toFixed(4)}</span>
              </div>
            )}
            {selectedCitation.rerank_score !== null && selectedCitation.rerank_score !== undefined && (
              <div className="flex justify-between">
                <span className="text-[#8E8E8E]">Cross-Encoder Score:</span>
                <span className="font-medium text-[#60a5fa]">{selectedCitation.rerank_score.toFixed(4)}</span>
              </div>
            )}
          </div>

          {isRow ? (
            <div>
              <label className="text-[11px] font-medium text-[#8E8E8E] block mb-1">Retrieved Row Fields:</label>
              <div className="p-3 bg-[#212121] border border-[#383838] rounded-lg space-y-1.5 max-h-56 overflow-y-auto">
                {Object.entries(selectedCitation.row_data).map(([k, v]) => (
                  <div key={k} className="text-xs">
                    <span className="text-[#8E8E8E] font-medium">{k}: </span>
                    <span className="text-[#ECECEC]">{v || '—'}</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div>
              <label className="text-[11px] font-medium text-[#8E8E8E] block mb-1">Source Snippet:</label>
              <div className="p-3 bg-[#212121] border border-[#383838] rounded-lg text-xs text-[#B4B4B4] font-mono leading-relaxed max-h-48 overflow-y-auto">
                "{selectedCitation.snippet}"
              </div>
            </div>
          )}
        </div>

        <div className="mt-4 flex justify-end">
          <button
            onClick={() => setSelectedCitation(null)}
            className="px-3 py-1.5 bg-[#212121] hover:bg-[#2A2A2A] border border-[#424242] text-[#ECECEC] text-xs font-normal rounded-md transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

import React from 'react';
import { useApp } from '../context/AppContext';
import { X } from 'lucide-react';

export default function CitationCard() {
  const { selectedCitation, setSelectedCitation } = useApp();

  if (!selectedCitation) return null;

  return (
    <div className="fixed inset-0 bg-black/30 z-50 flex items-center justify-center p-4">
      <div className="bg-[#FFFFFF] border border-[#E5E5E5] rounded-xl max-w-lg w-full p-5 shadow-sm relative text-[#171717]">
        <button
          onClick={() => setSelectedCitation(null)}
          className="absolute top-4 right-4 text-[#8A8A8A] hover:text-[#171717] p-1 rounded"
        >
          <X className="w-4 h-4" />
        </button>

        <div className="mb-4">
          <h3 className="font-semibold text-[#171717] text-xs">Citation Source</h3>
          <p className="text-[11px] text-[#8A8A8A]">Source evidence verification</p>
        </div>

        <div className="space-y-3">
          <div className="bg-[#F7F7F7] p-3 rounded-lg border border-[#E5E5E5] space-y-1 text-xs">
            <div className="flex justify-between">
              <span className="text-[#8A8A8A]">Document:</span>
              <span className="font-medium text-[#171717]">{selectedCitation.document_name}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[#8A8A8A]">Page:</span>
              <span className="font-medium text-[#171717]">Page {selectedCitation.page_number}</span>
            </div>
          </div>

          <div>
            <label className="text-[11px] font-semibold text-[#8A8A8A] block mb-1">Source Snippet:</label>
            <div className="p-3 bg-[#F9F9F9] border border-[#E5E5E5] rounded-lg text-xs text-[#444444] font-mono leading-relaxed max-h-48 overflow-y-auto">
              "{selectedCitation.snippet}"
            </div>
          </div>
        </div>

        <div className="mt-4 flex justify-end">
          <button
            onClick={() => setSelectedCitation(null)}
            className="px-3 py-1.5 bg-[#202020] hover:bg-[#333333] text-[#FFFFFF] text-xs font-medium rounded-md transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

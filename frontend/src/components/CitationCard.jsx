import React from 'react';
import { useApp } from '../context/AppContext';
import { X } from 'lucide-react';

export default function CitationCard() {
  const { selectedCitation, setSelectedCitation } = useApp();

  if (!selectedCitation) return null;

  return (
    <div className="fixed inset-0 bg-black/40 z-50 flex items-center justify-center p-4">
      <div className="bg-white border border-gray-300 rounded-lg max-w-lg w-full p-5 shadow-lg relative">
        <button
          onClick={() => setSelectedCitation(null)}
          className="absolute top-4 right-4 text-gray-400 hover:text-gray-700 p-1 rounded"
        >
          <X className="w-4 h-4" />
        </button>

        <div className="mb-4">
          <h3 className="font-semibold text-gray-900 text-sm">Citation Source</h3>
          <p className="text-xs text-gray-500">Source verification from document</p>
        </div>

        <div className="space-y-3">
          <div className="bg-gray-50 p-3 rounded border border-gray-200 space-y-1 text-xs">
            <div className="flex justify-between">
              <span className="text-gray-500">Document:</span>
              <span className="font-medium text-gray-900">{selectedCitation.document_name}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-500">Page:</span>
              <span className="font-medium text-gray-900">Page {selectedCitation.page_number}</span>
            </div>
          </div>

          <div>
            <label className="text-xs font-semibold text-gray-700 block mb-1">Source Snippet:</label>
            <div className="p-3 bg-gray-50 border border-gray-200 rounded text-xs text-gray-800 font-mono leading-relaxed max-h-48 overflow-y-auto">
              "{selectedCitation.snippet}"
            </div>
          </div>
        </div>

        <div className="mt-5 flex justify-end">
          <button
            onClick={() => setSelectedCitation(null)}
            className="px-3 py-1.5 bg-gray-900 hover:bg-gray-800 text-white text-xs font-medium rounded-md transition"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

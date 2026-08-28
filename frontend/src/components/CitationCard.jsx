import React from 'react';
import { useApp } from '../context/AppContext';
import { FileText, X, CheckCircle, ExternalLink } from 'lucide-react';

export default function CitationCard() {
  const { selectedCitation, setSelectedCitation } = useApp();

  if (!selectedCitation) return null;

  return (
    <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4 animate-fade-in">
      <div className="bg-dark-card border border-dark-border rounded-xl max-w-lg w-full p-5 shadow-2xl relative">
        <button
          onClick={() => setSelectedCitation(null)}
          className="absolute top-4 right-4 text-slate-400 hover:text-slate-200 p-1 rounded-lg hover:bg-slate-800"
        >
          <X className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2.5 mb-4">
          <div className="p-2 bg-blue-950/60 border border-blue-800/50 rounded-lg text-blue-400">
            <FileText className="w-5 h-5" />
          </div>
          <div>
            <h3 className="font-bold text-slate-100 text-sm">Source Evidence Verification</h3>
            <p className="text-xs text-slate-400">Inline Citation #{selectedCitation.citation_id}</p>
          </div>
        </div>

        <div className="space-y-3">
          <div className="bg-dark-bg p-3 rounded-lg border border-dark-border space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Document:</span>
              <span className="font-semibold text-slate-200">{selectedCitation.document_name}</span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Page Number:</span>
              <span className="font-semibold text-cyan-400">Page {selectedCitation.page_number}</span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Grounding Confidence:</span>
              <span className="flex items-center gap-1 font-semibold text-emerald-400">
                <CheckCircle className="w-3.5 h-3.5" />
                {selectedCitation.confidence || 'High'}
              </span>
            </div>
          </div>

          <div>
            <label className="text-xs font-semibold text-slate-400 block mb-1">Extracted Source Text Snippet:</label>
            <div className="p-3 bg-dark-bg/80 border border-dark-border rounded-lg text-xs text-slate-300 font-mono leading-relaxed max-h-48 overflow-y-auto">
              "{selectedCitation.snippet}"
            </div>
          </div>
        </div>

        <div className="mt-5 flex justify-end">
          <button
            onClick={() => setSelectedCitation(null)}
            className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium rounded-lg transition"
          >
            Close Source Inspector
          </button>
        </div>
      </div>
    </div>
  );
}

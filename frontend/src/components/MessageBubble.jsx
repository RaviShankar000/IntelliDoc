import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { ChevronDown, ChevronUp } from 'lucide-react';

export default function MessageBubble({ message }) {
  const { setSelectedCitation } = useApp();
  const [showChunks, setShowChunks] = useState(false);

  // ── User message ──
  if (message.sender === 'user') {
    return (
      <div className="flex justify-end mb-4">
        <div className="bg-gray-900 text-white px-4 py-2.5 rounded-lg text-sm max-w-2xl">
          {message.text}
        </div>
      </div>
    );
  }

  // ── AI Assistant message ──
  const { response } = message;
  const answer = response?.answer || message.text;
  const citations = response?.citations || [];
  const chunks = response?.retrieved_chunks || [];

  return (
    <div className="flex justify-start mb-6">
      <div className="bg-white border border-gray-200 rounded-lg p-4 text-sm text-gray-900 leading-relaxed max-w-3xl w-full">

        {/* Answer Header */}
        <div className="text-xs font-bold text-gray-700 uppercase tracking-wider mb-2">
          Answer
        </div>

        {/* Answer Content */}
        <div className="text-gray-900 text-sm whitespace-pre-wrap leading-relaxed">
          {answer}
        </div>

        {/* Citations / Sources */}
        {citations.length > 0 && (
          <div className="mt-4 pt-3 border-t border-gray-100">
            <span className="text-xs font-semibold text-gray-500 block mb-1.5">
              Source{citations.length > 1 ? 's' : ''}:
            </span>
            <div className="flex flex-wrap gap-2">
              {citations.map((c) => (
                <button
                  key={c.citation_id}
                  onClick={() => setSelectedCitation(c)}
                  className="text-xs text-blue-600 hover:text-blue-800 hover:underline font-medium flex items-center gap-1"
                >
                  [{c.citation_id}] {c.document_name} — Page {c.page_number}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Collapsible Retrieved Chunks */}
        {chunks.length > 0 && (
          <div className="mt-3 pt-2">
            <button
              onClick={() => setShowChunks(!showChunks)}
              className="flex items-center gap-1 text-xs text-gray-500 hover:text-gray-800 font-medium"
            >
              {showChunks ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              <span>{showChunks ? 'Hide' : 'Inspect'} {chunks.length} Retrieved Chunks</span>
            </button>

            {showChunks && (
              <div className="mt-2 space-y-2">
                {chunks.map((ch, idx) => (
                  <div key={idx} className="p-2.5 bg-gray-50 rounded border border-gray-200 text-xs space-y-1">
                    <div className="flex items-center justify-between text-gray-500 text-[11px] font-medium">
                      <span>Chunk #{idx + 1}: {ch.document_name} — Page {ch.page_number}</span>
                      {ch.section_heading && <span className="text-gray-600 font-semibold">{ch.section_heading}</span>}
                    </div>
                    <p className="text-gray-700 text-xs font-mono leading-relaxed">
                      "{ch.compressed_text || ch.text}"
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

      </div>
    </div>
  );
}

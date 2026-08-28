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
        <div className="bg-[#F4F4F4] text-[#171717] px-4 py-2.5 rounded-2xl text-xs max-w-2xl leading-relaxed">
          {message.text}
        </div>
      </div>
    );
  }

  // ── Assistant message ──
  const { response } = message;
  const answer = response?.answer || message.text;
  const citations = response?.citations || [];
  const chunks = response?.retrieved_chunks || [];

  return (
    <div className="flex justify-start mb-6">
      <div className="bg-[#FFFFFF] text-[#171717] text-xs leading-relaxed max-w-3xl w-full">

        {/* Answer Content */}
        <div className="text-[#171717] text-xs whitespace-pre-wrap leading-relaxed">
          {answer}
        </div>

        {/* Citations / Sources */}
        {citations.length > 0 && (
          <div className="mt-3 pt-2">
            <span className="text-[11px] font-semibold text-[#8A8A8A] block mb-1">
              Source{citations.length > 1 ? 's' : ''}:
            </span>
            <div className="flex flex-wrap gap-2">
              {citations.map((c) => (
                <button
                  key={c.citation_id}
                  onClick={() => setSelectedCitation(c)}
                  className="text-xs text-[#202020] hover:underline font-medium flex items-center gap-1 bg-[#F7F7F7] border border-[#E5E5E5] px-2 py-1 rounded"
                >
                  [{c.citation_id}] {c.document_name} — Page {c.page_number}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Collapsible Retrieved Chunks */}
        {chunks.length > 0 && (
          <div className="mt-3 pt-1">
            <button
              onClick={() => setShowChunks(!showChunks)}
              className="flex items-center gap-1 text-[11px] text-[#8A8A8A] hover:text-[#171717] font-medium"
            >
              {showChunks ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
              <span>{showChunks ? 'Hide' : 'Inspect'} {chunks.length} Retrieved Chunks</span>
            </button>

            {showChunks && (
              <div className="mt-2 space-y-1.5">
                {chunks.map((ch, idx) => (
                  <div key={idx} className="p-2.5 bg-[#F9F9F9] rounded border border-[#E5E5E5] text-[11px] space-y-1">
                    <div className="flex items-center justify-between text-[#8A8A8A] font-medium">
                      <span>Chunk #{idx + 1}: {ch.document_name} — Page {ch.page_number}</span>
                      {ch.section_heading && <span className="text-[#171717] font-medium">{ch.section_heading}</span>}
                    </div>
                    <p className="text-[#444444] font-mono leading-relaxed">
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

import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { ChevronDown, ChevronUp, Check, AlertCircle } from 'lucide-react';

export default function MessageBubble({ message, isLastUser, userRef }) {
  const { setSelectedCitation } = useApp();
  const [showChunks, setShowChunks] = useState(false);

  // ── User message ──
  if (message.sender === 'user') {
    return (
      <div
        ref={isLastUser ? userRef : null}
        className="flex justify-end mb-6 pt-2 scroll-mt-6"
      >
        <div className="bg-[#2F2F2F] text-[#ECECEC] border border-[#424242] px-4 py-3 rounded-2xl text-xs max-w-2xl leading-relaxed shadow-sm">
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
  const groundingStatus = response?.grounding_status || 'Grounded';
  const isGrounded = !groundingStatus.toLowerCase().includes('insufficient') &&
                     !groundingStatus.toLowerCase().includes('unverified') &&
                     !groundingStatus.toLowerCase().includes('hallucinated');

  return (
    <div className="flex justify-start mb-6">
      <div className="bg-transparent text-[#ECECEC] text-xs leading-relaxed max-w-3xl w-full">

        {/* Subtle Grounding Indicator */}
        <div className="flex items-center gap-1.5 mb-2 text-[11px]">
          {isGrounded ? (
            <span className="text-[#10b981] flex items-center gap-1">
              <Check className="w-3 h-3" /> Grounded Answer
            </span>
          ) : (
            <span className="text-[#f59e0b] flex items-center gap-1">
              <AlertCircle className="w-3 h-3" /> Insufficient Evidence
            </span>
          )}
        </div>

        {/* Answer Content */}
        <div className="text-[#ECECEC] text-xs whitespace-pre-wrap leading-relaxed">
          {answer}
        </div>

        {/* Citations / Sources */}
        {citations.length > 0 && (
          <div className="mt-3 pt-2">
            <span className="text-[11px] font-medium text-[#8E8E8E] block mb-1">
              Sources:
            </span>
            <div className="flex flex-wrap gap-2">
              {citations.map((c) => (
                <button
                  key={c.citation_id}
                  onClick={() => setSelectedCitation(c)}
                  className="text-xs text-[#ECECEC] hover:bg-[#383838] font-normal flex items-center gap-1 bg-[#2F2F2F] border border-[#424242] px-2.5 py-1 rounded transition-colors"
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
              className="flex items-center gap-1 text-[11px] text-[#8E8E8E] hover:text-[#ECECEC] font-normal"
            >
              {showChunks ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
              <span>{showChunks ? 'Hide' : 'Inspect'} {chunks.length} Retrieved Chunks</span>
            </button>

            {showChunks && (
              <div className="mt-2 space-y-1.5">
                {chunks.map((ch, idx) => (
                  <div key={idx} className="p-2.5 bg-[#171717] rounded border border-[#424242] text-[11px] space-y-1">
                    <div className="flex items-center justify-between text-[#8E8E8E] font-medium">
                      <span>Chunk #{idx + 1}: {ch.document_name} — Page {ch.page_number}</span>
                      {ch.section_heading && <span className="text-[#ECECEC] font-normal">{ch.section_heading}</span>}
                    </div>
                    <p className="text-[#B4B4B4] font-mono leading-relaxed">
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

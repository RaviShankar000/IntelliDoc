import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { ChevronDown, ChevronUp, Check, AlertCircle } from 'lucide-react';

export default function MessageBubble({ message, isLastUser, userRef }) {
  const { setSelectedCitation } = useApp();
  const [showChunks, setShowChunks] = useState(false);

  if (message.sender === 'user') {
    return (
      <div
        ref={isLastUser ? userRef : null}
        className="flex justify-end mb-6 pt-2 scroll-mt-6"
      >
        <div className="bg-[#212121] text-[#ECECEC] border border-[#303030] px-4 py-2.5 rounded-3xl text-sm max-w-2xl leading-relaxed">
          {message.text}
        </div>
      </div>
    );
  }

  const { response } = message;
  const answer = response?.answer || message.text;
  const citations = response?.citations || [];
  const chunks = response?.retrieved_chunks || [];
  const tech = response?.technical_details;
  const groundingStatus = response?.grounding_status || 'Grounded';
  const isConversational = groundingStatus === 'Conversational';
  const isGrounded = !groundingStatus.toLowerCase().includes('insufficient') &&
                     !groundingStatus.toLowerCase().includes('unverified') &&
                     !groundingStatus.toLowerCase().includes('hallucinated') &&
                     !groundingStatus.toLowerCase().includes('contaminated') &&
                     !groundingStatus.toLowerCase().includes('partially') &&
                     !groundingStatus.toLowerCase().includes('rejected');

  return (
    <div className="flex justify-start mb-6">
      <div className="bg-transparent text-[#ECECEC] text-xs leading-relaxed max-w-3xl w-full">

        {/* Grounding & Model Indicator */}
        <div className="flex items-center flex-wrap gap-2 mb-2 text-[11px]">
          {isConversational ? null : isGrounded ? (
            <span className="text-[#10b981] flex items-center gap-1">
              <Check className="w-3 h-3" /> Grounded Answer ({groundingStatus})
            </span>
          ) : (
            <span className="text-[#f59e0b] flex items-center gap-1">
              <AlertCircle className="w-3 h-3" />{' '}
              {groundingStatus.toLowerCase().includes('insufficient') ? 'Insufficient Evidence' : groundingStatus}
            </span>
          )}
          {tech?.llm_model && !isConversational && (
            <span className="text-[#8E8E8E] bg-[#171717] border border-[#303030] px-2 py-0.5 rounded">
              {tech.llm_provider ? `${tech.llm_provider}: ` : ''}{tech.llm_model}
            </span>
          )}
          {tech?.execution_time_ms > 0 && (
            <span className="text-[#8E8E8E]">· {tech.execution_time_ms} ms</span>
          )}
        </div>

        {response?.refusal_reason && (
          <div className="text-[11px] text-[#8E8E8E] -mt-1 mb-2">Why: {response.refusal_reason}</div>
        )}

        {/* Answer Content */}
        <div className="text-[#ECECEC] text-sm whitespace-pre-wrap leading-relaxed">
          {answer}
        </div>

        {/* Citations / Sources with Similarity Scores */}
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
                  className="text-xs text-[#ECECEC] hover:bg-[#2A2A2A] font-normal flex items-center gap-1.5 bg-[#171717] border border-[#262626] px-2.5 py-1 rounded-full transition-colors"
                >
                  <span>
                    [{c.citation_id}] {c.document_name} — {c.row_data ? `Row ${c.page_number}` : `Page ${c.page_number}`}
                  </span>
                  {c.similarity_score !== null && c.similarity_score !== undefined && (
                    <span className="text-[10px] text-[#10b981] bg-[#171717] px-1.5 py-0.5 rounded">
                      similarity {c.similarity_score.toFixed(2)}
                    </span>
                  )}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Collapsible Retrieved Source Rows / Chunks with Similarity & Rerank Scores */}
        {chunks.length > 0 && (
          <div className="mt-3 pt-1">
            <button
              onClick={() => setShowChunks(!showChunks)}
              className="flex items-center gap-1 text-[11px] text-[#8E8E8E] hover:text-[#ECECEC] font-normal"
            >
              {showChunks ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
              <span>{showChunks ? 'Hide' : 'Inspect'} {chunks.length} Retrieved {chunks[0]?.row_data ? 'Source Rows' : 'Chunks'}</span>
            </button>

            {showChunks && (
              <div className="mt-2 space-y-2">
                {chunks.map((ch, idx) => (
                  <div key={idx} className="p-2.5 bg-[#171717] rounded border border-[#424242] text-[11px] space-y-1.5">
                    <div className="flex items-center justify-between flex-wrap gap-2 text-[#8E8E8E] font-medium">
                      <span>
                        #{idx + 1}: {ch.document_name} — {ch.row_data ? `Row ${ch.page_number}` : `Page ${ch.page_number}`}
                      </span>
                      <div className="flex items-center gap-1.5">
                        {ch.vector_score !== null && ch.vector_score !== undefined && (
                          <span className="text-[10px] text-[#10b981] bg-[#212121] border border-[#303030] px-1.5 py-0.5 rounded">
                            Cosine: {ch.vector_score.toFixed(3)}
                          </span>
                        )}
                        {ch.rerank_score !== null && ch.rerank_score !== undefined && (
                          <span className="text-[10px] text-[#60a5fa] bg-[#212121] border border-[#303030] px-1.5 py-0.5 rounded">
                            Rerank: {ch.rerank_score.toFixed(2)}
                          </span>
                        )}
                        {ch.section_heading && (
                          <span className="text-[#ECECEC] font-normal">{ch.section_heading}</span>
                        )}
                      </div>
                    </div>

                    {ch.row_data ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 pt-1">
                        {Object.entries(ch.row_data).map(([k, v]) =>
                          v ? (
                            <div key={k} className="bg-[#212121] border border-[#303030] rounded px-2 py-1">
                              <span className="text-[10px] text-[#8E8E8E] uppercase block">{k}</span>
                              <span className="text-[#ECECEC] text-[11px]">{v}</span>
                            </div>
                          ) : null
                        )}
                      </div>
                    ) : (
                      <p className="text-[#B4B4B4] font-mono leading-relaxed">
                        "{ch.compressed_text || ch.text}"
                      </p>
                    )}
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

import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { Bot, User, FileText, CheckCircle, AlertTriangle, ChevronDown, ChevronUp, ExternalLink } from 'lucide-react';

export default function MessageBubble({ message }) {
  const { setSelectedCitation, setActiveTrace } = useApp();
  const [showChunks, setShowChunks] = useState(false);

  // ── User message ──
  if (message.sender === 'user') {
    return (
      <div className="flex justify-end mb-4 animate-fade-in">
        <div className="flex items-start gap-2.5 max-w-2xl">
          <div className="bg-blue-600 text-white p-3.5 rounded-2xl rounded-tr-none text-sm shadow-md">
            {message.text}
          </div>
          <div className="w-8 h-8 rounded-full bg-blue-600/30 border border-blue-500/50 flex items-center justify-center text-blue-400 shrink-0 mt-0.5">
            <User className="w-4 h-4" />
          </div>
        </div>
      </div>
    );
  }

  // ── AI message ──
  const { response } = message;
  const answer = response?.answer || message.text;
  const citations = response?.citations || [];
  const chunks = response?.retrieved_chunks || [];
  const groundingStatus = response?.grounding_status || 'Grounded';
  const isGrounded = !groundingStatus.toLowerCase().includes('insufficient') &&
                     !groundingStatus.toLowerCase().includes('unverified') &&
                     !groundingStatus.toLowerCase().includes('hallucinated');

  return (
    <div className="flex justify-start mb-6 animate-fade-in">
      <div className="flex items-start gap-3 max-w-3xl w-full">

        {/* Bot avatar */}
        <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-indigo-600 to-cyan-400 flex items-center justify-center text-white shrink-0 mt-0.5 shadow-md shadow-indigo-500/20">
          <Bot className="w-4 h-4" />
        </div>

        <div className="flex-1 space-y-3">
          <div className="bg-dark-card border border-dark-border rounded-2xl rounded-tl-none p-4 text-sm text-slate-200 leading-relaxed shadow-lg">

            {/* ── Top bar: grounding + trace ── */}
            <div className="flex items-center justify-between border-b border-dark-border pb-2.5 mb-3">
              <span className={`text-[11px] font-medium flex items-center gap-1.5 ${isGrounded ? 'text-emerald-400' : 'text-amber-400'}`}>
                {isGrounded
                  ? <CheckCircle className="w-3.5 h-3.5" />
                  : <AlertTriangle className="w-3.5 h-3.5" />
                }
                {isGrounded ? 'Grounded Answer' : 'Insufficient Evidence'}
              </span>

              {response?.technical_details && (
                <button
                  onClick={() => setActiveTrace(response.technical_details)}
                  className="text-[11px] text-indigo-400 hover:text-indigo-300 underline font-medium"
                >
                  View RAG Pipeline
                </button>
              )}
            </div>

            {/* ── Answer text ── */}
            <div className="prose prose-invert max-w-none text-slate-200 text-sm whitespace-pre-wrap">
              {answer}
            </div>

            {/* ── Citations ── */}
            {citations.length > 0 && (
              <div className="mt-4 pt-3 border-t border-dark-border">
                <span className="text-xs font-semibold text-slate-400 block mb-2">
                  Sources ({citations.length}):
                </span>
                <div className="flex flex-wrap gap-2">
                  {citations.map((c) => (
                    <button
                      key={c.citation_id}
                      onClick={() => setSelectedCitation(c)}
                      className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-dark-bg hover:bg-dark-hover border border-dark-border text-xs text-blue-400 hover:text-blue-300 font-medium transition"
                    >
                      <FileText className="w-3.5 h-3.5 shrink-0" />
                      <span>[{c.citation_id}] {c.document_name} — Page {c.page_number}</span>
                      <ExternalLink className="w-3 h-3 opacity-50" />
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* ── Retrieved Chunks (collapsible) ── */}
            {chunks.length > 0 && (
              <div className="mt-3 pt-2">
                <button
                  onClick={() => setShowChunks(!showChunks)}
                  className="flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200 font-medium"
                >
                  {showChunks ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                  <span>{showChunks ? 'Hide' : 'Inspect'} {chunks.length} Retrieved Chunks</span>
                </button>

                {showChunks && (
                  <div className="mt-2 space-y-2">
                    {chunks.map((ch, idx) => (
                      <div key={idx} className="p-2.5 bg-dark-bg rounded-lg border border-dark-border text-xs space-y-1">
                        <div className="flex items-center justify-between text-slate-400 font-mono text-[10px]">
                          <span>{ch.document_name} — Page {ch.page_number}</span>
                        </div>
                        <p className="text-slate-300 font-mono text-[11px] leading-relaxed">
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
      </div>
    </div>
  );
}

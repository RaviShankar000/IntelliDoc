import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { Activity, CheckCircle, AlertTriangle, Clock, ChevronDown, ChevronRight } from 'lucide-react';

// Map the 6 real RAG steps — these correspond to real backend operations
// but are presented without advanced implementation jargon.
const RAG_STEP_LABELS = [
  {
    key: 'query',
    title: 'Query Received',
    description: 'User question received and converted into a vector embedding.',
  },
  {
    key: 'vector_search',
    title: 'Vector Search',
    description: 'Semantically similar document chunks are retrieved from ChromaDB using cosine similarity.',
  },
  {
    key: 'chunks',
    title: 'Relevant Chunks Retrieved',
    description: 'The most relevant parts of the uploaded document are selected as context.',
  },
  {
    key: 'context',
    title: 'Context Sent to LLM',
    description: 'The retrieved document chunks are passed to the LLM along with the user question.',
  },
  {
    key: 'answer',
    title: 'Answer Generated',
    description: 'The LLM generates a grounded answer using only the provided document context.',
  },
  {
    key: 'citation',
    title: 'Source Citation',
    description: 'The original document name and page number are attached to the answer.',
  },
];

export default function RetrievalTrace() {
  const { activeTrace } = useApp();
  const [expandedStep, setExpandedStep] = useState(null);

  // ── Empty state ──
  if (!activeTrace) {
    return (
      <aside className="w-72 border-l border-dark-border bg-dark-sidebar p-5 flex flex-col items-center justify-center text-center select-none shrink-0">
        <Activity className="w-8 h-8 text-slate-600 mb-3 animate-pulse" />
        <h3 className="text-sm font-bold text-slate-300">RAG Pipeline</h3>
        <p className="text-xs text-slate-500 mt-2 max-w-[200px] leading-relaxed">
          Ask a question to see the live step-by-step RAG pipeline trace.
        </p>

        {/* Static architecture preview */}
        <div className="mt-6 text-left w-full text-[11px] text-slate-600 space-y-1 font-mono">
          {['Query', '↓', 'Vector Search', '↓', 'Relevant Chunks', '↓', 'LLM + Context', '↓', 'Answer + Citation'].map((s, i) => (
            <div key={i} className={`${i % 2 === 1 ? 'text-slate-700 pl-4' : 'text-slate-500'}`}>{s}</div>
          ))}
        </div>
      </aside>
    );
  }

  const {
    vector_candidates_count,
    reranked_top_count,
    llm_model,
    verification_status,
    execution_time_ms,
    user_query,
  } = activeTrace;

  const isGrounded = !String(verification_status || '').toLowerCase().includes('insufficient') &&
                     !String(verification_status || '').toLowerCase().includes('unverified');

  // Build step detail data from trace fields
  const stepDetails = {
    query: { question: user_query },
    vector_search: { chunks_found: vector_candidates_count ?? '—' },
    chunks: { context_chunks: reranked_top_count ?? vector_candidates_count ?? '—' },
    context: { llm_model: llm_model ?? 'OpenRouter' },
    answer: { grounding: verification_status ?? 'Grounded' },
    citation: { source: 'document_name + page_number' },
  };

  return (
    <aside className="w-72 border-l border-dark-border bg-dark-sidebar flex flex-col h-screen overflow-hidden shrink-0 select-none">

      {/* ── Header ── */}
      <div className="p-4 border-b border-dark-border flex items-center justify-between bg-dark-card/50">
        <div className="flex items-center gap-2">
          <Activity className="w-4 h-4 text-cyan-400" />
          <h2 className="font-bold text-slate-200 text-sm">RAG Pipeline</h2>
        </div>
        <div className="flex items-center gap-1 text-[11px] text-cyan-400 font-mono bg-cyan-950/60 px-2 py-0.5 rounded border border-cyan-800/40">
          <Clock className="w-3 h-3" />
          <span>{execution_time_ms} ms</span>
        </div>
      </div>

      {/* ── Summary metrics ── */}
      <div className="px-4 py-3 border-b border-dark-border bg-dark-bg/40">
        <div className="grid grid-cols-2 gap-2 text-xs">
          <div className="bg-dark-card p-2 rounded border border-dark-border">
            <span className="text-[10px] text-slate-500 block">Chunks Found</span>
            <span className="font-semibold text-slate-200">{vector_candidates_count ?? '—'}</span>
          </div>
          <div className="bg-dark-card p-2 rounded border border-dark-border">
            <span className="text-[10px] text-slate-500 block">Used as Context</span>
            <span className="font-semibold text-cyan-400">{reranked_top_count ?? '—'}</span>
          </div>
        </div>
      </div>

      {/* ── Step-by-step trace ── */}
      <div className="flex-1 overflow-y-auto p-3 space-y-1.5">
        <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-3">
          Pipeline Steps
        </div>

        {RAG_STEP_LABELS.map((step, idx) => {
          const isExpanded = expandedStep === idx;
          const detail = stepDetails[step.key];

          return (
            <div key={step.key}>
              {/* Step card */}
              <div className="bg-dark-card/70 border border-dark-border rounded-lg p-2.5 transition-all">
                <button
                  onClick={() => setExpandedStep(isExpanded ? null : idx)}
                  className="w-full flex items-center justify-between text-left"
                >
                  <div className="flex items-center gap-2">
                    {/* Step number */}
                    <span className="w-5 h-5 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800 text-[10px] font-bold flex items-center justify-center shrink-0">
                      {idx + 1}
                    </span>
                    <span className="text-xs font-semibold text-slate-200">{step.title}</span>
                  </div>
                  {isExpanded
                    ? <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
                    : <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
                  }
                </button>

                <p className="text-[11px] text-slate-400 mt-1 pl-7 leading-relaxed">
                  {step.description}
                </p>

                {isExpanded && detail && (
                  <div className="mt-2 pl-7 pt-2 border-t border-dark-border text-[11px] space-y-1 font-mono text-slate-300">
                    {Object.entries(detail).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-2">
                        <span className="text-slate-500">{k}:</span>
                        <span className="text-cyan-300 truncate max-w-[130px]">
                          {typeof v === 'object' ? JSON.stringify(v) : String(v)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Connector arrow (not after last step) */}
              {idx < RAG_STEP_LABELS.length - 1 && (
                <div className="flex justify-center py-0.5">
                  <span className="text-slate-600 text-xs">↓</span>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* ── Grounding Status footer ── */}
      <div className="p-3 border-t border-dark-border bg-dark-card/60">
        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-400">Grounding:</span>
          <span className={`flex items-center gap-1 font-bold px-2 py-0.5 rounded border ${
            isGrounded
              ? 'text-emerald-400 bg-emerald-950/60 border-emerald-800/40'
              : 'text-amber-400 bg-amber-950/60 border-amber-800/40'
          }`}>
            {isGrounded
              ? <CheckCircle className="w-3.5 h-3.5" />
              : <AlertTriangle className="w-3.5 h-3.5" />
            }
            {isGrounded ? 'Supported' : 'Insufficient Evidence'}
          </span>
        </div>
      </div>
    </aside>
  );
}

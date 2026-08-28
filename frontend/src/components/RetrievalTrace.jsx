import React from 'react';
import { useApp } from '../context/AppContext';

const RAG_STEPS = [
  {
    number: 1,
    title: 'Query Received',
    desc: 'User question is received and converted to vector embedding.',
  },
  {
    number: 2,
    title: 'Vector Search',
    desc: 'Semantically similar document chunks are retrieved from ChromaDB.',
  },
  {
    number: 3,
    title: 'Relevant Chunks',
    desc: 'Most relevant chunks are filtered and selected as context.',
  },
  {
    number: 4,
    title: 'Context sent to LLM',
    desc: 'Selected context chunks and user question are passed into LLM prompt.',
  },
  {
    number: 5,
    title: 'Answer Generated',
    desc: 'LLM synthesizes response strictly from provided document context.',
  },
  {
    number: 6,
    title: 'Citation',
    desc: 'Document name and page numbers are attached to verify evidence.',
  },
];

export default function RetrievalTrace() {
  const { activeTrace } = useApp();

  return (
    <aside className="w-72 border-l border-gray-200 bg-gray-50 flex flex-col h-screen overflow-hidden shrink-0 select-none">
      {/* Header */}
      <div className="p-4 border-b border-gray-200 bg-white">
        <h2 className="font-semibold text-gray-900 text-sm">RAG Pipeline</h2>
        <p className="text-xs text-gray-500 mt-0.5">Execution Steps</p>
      </div>

      {/* Steps List */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        {RAG_STEPS.map((step, idx) => (
          <div key={step.number} className="bg-white border border-gray-200 rounded-md p-3 text-xs">
            <div className="flex items-center gap-2 mb-1">
              <span className="w-5 h-5 rounded-full bg-gray-900 text-white text-[11px] font-semibold flex items-center justify-center shrink-0">
                {step.number}
              </span>
              <span className="font-semibold text-gray-900">{step.title}</span>
            </div>
            <p className="text-gray-600 pl-7 text-[11px] leading-relaxed">
              {step.desc}
            </p>
          </div>
        ))}
      </div>

      {/* Active Run Status */}
      {activeTrace && (
        <div className="p-3 border-t border-gray-200 bg-white text-xs space-y-1">
          <div className="flex justify-between text-gray-600">
            <span>Chunks Used:</span>
            <span className="font-medium text-gray-900">
              {activeTrace.reranked_top_count ?? activeTrace.vector_candidates_count ?? 0}
            </span>
          </div>
          <div className="flex justify-between text-gray-600">
            <span>Latency:</span>
            <span className="font-medium text-gray-900">{activeTrace.execution_time_ms} ms</span>
          </div>
        </div>
      )}
    </aside>
  );
}

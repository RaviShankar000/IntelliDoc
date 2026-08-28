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
    <aside className="w-72 border-l border-[#E5E5E5] bg-[#FFFFFF] flex flex-col h-screen overflow-hidden shrink-0 select-none">
      {/* Header */}
      <div className="p-4 border-b border-[#E5E5E5]">
        <h2 className="font-semibold text-[#171717] text-xs">RAG Pipeline</h2>
        <p className="text-[11px] text-[#8A8A8A] mt-0.5">Execution Steps</p>
      </div>

      {/* Steps List */}
      <div className="flex-1 overflow-y-auto p-4 space-y-2.5">
        {RAG_STEPS.map((step) => (
          <div key={step.number} className="bg-[#FFFFFF] border border-[#E5E5E5] rounded-md p-2.5 text-xs">
            <div className="flex items-center gap-2 mb-1">
              <span className="w-4 h-4 rounded-full bg-[#202020] text-[#FFFFFF] text-[10px] font-medium flex items-center justify-center shrink-0">
                {step.number}
              </span>
              <span className="font-medium text-[#171717] text-xs">{step.title}</span>
            </div>
            <p className="text-[#666666] pl-6 text-[11px] leading-relaxed">
              {step.desc}
            </p>
          </div>
        ))}
      </div>

      {/* Active Run Status */}
      {activeTrace && (
        <div className="p-3 border-t border-[#E5E5E5] bg-[#F7F7F7] text-xs space-y-1">
          <div className="flex justify-between text-[#666666]">
            <span>Chunks:</span>
            <span className="font-medium text-[#171717]">
              {activeTrace.reranked_top_count ?? activeTrace.vector_candidates_count ?? 0}
            </span>
          </div>
          <div className="flex justify-between text-[#666666]">
            <span>Latency:</span>
            <span className="font-medium text-[#171717]">{activeTrace.execution_time_ms} ms</span>
          </div>
        </div>
      )}
    </aside>
  );
}

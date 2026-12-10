import React from 'react';
import { useApp } from '../context/AppContext';
import { X } from 'lucide-react';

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
    desc: 'Document name and page/row numbers are attached to verify evidence.',
  },
];

export default function RetrievalTrace() {
  const { activeTrace, pipelineOpen, setPipelineOpen } = useApp();

  return (
    <aside
      className={`bg-[#171717] flex flex-col h-full overflow-hidden shrink-0 select-none text-[#ECECEC] transition-all duration-200 ease-in-out ${
        pipelineOpen ? 'w-72 border-l border-[#262626]' : 'w-0 border-l-0'
      }`}
    >
      <div className="w-72 flex flex-col h-full">
        {/* Header */}
        <div className="px-4 py-3 border-b border-[#262626] flex items-center justify-between">
          <div>
            <h2 className="font-medium text-[#ECECEC] text-xs">RAG Pipeline</h2>
            <p className="text-[11px] text-[#8E8E8E] mt-0.5">Execution Steps</p>
          </div>
          <button
            onClick={() => setPipelineOpen(false)}
            title="Close Pipeline"
            aria-label="Close Pipeline"
            className="p-1 rounded-lg text-[#8E8E8E] hover:text-[#ECECEC] hover:bg-[#212121] transition-colors"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Steps List */}
        <div className="flex-1 overflow-y-auto p-3 space-y-2">
          {RAG_STEPS.map((step) => (
            <div
              key={step.number}
              className="bg-[#0D0D0D] border border-[#262626] rounded-lg p-2.5 text-xs"
            >
              <div className="flex items-center gap-2 mb-1">
                <span className="w-4 h-4 rounded-full bg-[#212121] text-[#ECECEC] text-[10px] font-medium flex items-center justify-center shrink-0">
                  {step.number}
                </span>
                <span className="font-normal text-[#ECECEC] text-xs">{step.title}</span>
              </div>
              <p className="text-[#8E8E8E] pl-6 text-[11px] leading-relaxed">
                {step.desc}
              </p>
            </div>
          ))}
        </div>

        {/* Active Run Status */}
        {activeTrace && (
          <div className="p-3 border-t border-[#262626] bg-[#171717] text-xs space-y-1">
            <div className="flex justify-between text-[#8E8E8E]">
              <span>Chunks:</span>
              <span className="font-medium text-[#ECECEC]">
                {activeTrace.reranked_top_count ?? activeTrace.vector_candidates_count ?? 0}
              </span>
            </div>
            <div className="flex justify-between text-[#8E8E8E]">
              <span>Latency:</span>
              <span className="font-medium text-[#ECECEC]">{activeTrace.execution_time_ms} ms</span>
            </div>
            {activeTrace.llm_model && (
              <div className="flex justify-between text-[#8E8E8E]">
                <span>Model:</span>
                <span className="font-medium text-[#ECECEC] truncate max-w-[150px]">
                  {activeTrace.llm_provider ? `${activeTrace.llm_provider}: ` : ''}
                  {activeTrace.llm_model}
                </span>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}

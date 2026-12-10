import React from 'react';
import { useApp } from '../context/AppContext';

const PAGE_TITLES = {
  chat: 'RAG Chat',
  documents: 'Datasets & Documents',
  evaluate: 'Evaluation & Comparison',
};

export default function Header() {
  const {
    activeTab,
    backendHealthy,
    retrievalMode,
    setRetrievalMode,
    llmOptions,
    selectedLlm,
    setSelectedLlm,
  } = useApp();

  return (
    <header className="h-12 border-b border-[#303030] bg-[#212121] px-5 flex items-center justify-between z-10 shrink-0 select-none gap-4">
      <div className="flex items-center gap-3 min-w-0">
        <span className="font-medium text-xs text-[#ECECEC] truncate">
          {PAGE_TITLES[activeTab] || 'IntelliDoc'}
        </span>

        {activeTab === 'chat' && (
          <span className="text-[11px] text-[#8E8E8E] font-normal hidden md:inline">
            Embedding → Hybrid Retrieval → Rerank → Grounded LLM
          </span>
        )}
      </div>

      <div className="flex items-center gap-2.5">
        {(activeTab === 'chat' || activeTab === 'evaluate') && (
          <>
            {activeTab === 'chat' && (
              <select
                value={retrievalMode}
                onChange={(e) => setRetrievalMode(e.target.value)}
                aria-label="Retrieval Mode"
                className="bg-[#171717] border border-[#383838] text-[#ECECEC] text-[11px] rounded-md px-2 py-1 focus:outline-none"
              >
                <option value="advanced_rag">Advanced RAG (Hybrid + Rerank)</option>
                <option value="basic_rag">Basic Vector RAG</option>
                <option value="agentic_rag">Agentic RAG (7-Node)</option>
              </select>
            )}

            <select
              value={selectedLlm}
              onChange={(e) => setSelectedLlm(e.target.value)}
              aria-label="LLM Model"
              className="bg-[#171717] border border-[#383838] text-[#ECECEC] text-[11px] rounded-md px-2 py-1 focus:outline-none max-w-[210px]"
            >
              <option value="auto|">LLM: Auto (Configured Provider)</option>
              {llmOptions.map((opt) => (
                <option key={`${opt.provider}|${opt.model}`} value={`${opt.provider}|${opt.model}`}>
                  {opt.label}
                </option>
              ))}
            </select>
          </>
        )}

        <div className="flex items-center gap-1.5 text-xs text-[#8E8E8E] pl-1">
          <span className={`w-1.5 h-1.5 rounded-full ${backendHealthy ? 'bg-[#10b981]' : 'bg-[#ef4444]'}`} />
          <span className="text-[11px]">{backendHealthy ? 'Connected' : 'Offline'}</span>
        </div>
      </div>
    </header>
  );
}

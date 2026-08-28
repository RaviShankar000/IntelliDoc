import React from 'react';
import { useApp } from '../context/AppContext';

const PAGE_TITLES = {
  chat: 'RAG Chat',
  documents: 'Documents',
};

export default function Header() {
  const { activeTab, backendHealthy } = useApp();

  return (
    <header className="h-12 border-b border-[#E5E5E5] bg-[#FFFFFF] px-5 flex items-center justify-between z-10 shrink-0 select-none">
      {/* Title & Subtext */}
      <div className="flex items-center gap-3">
        <span className="font-semibold text-xs text-[#171717]">{PAGE_TITLES[activeTab] || 'IntelliDoc'}</span>

        {activeTab === 'chat' && (
          <span className="text-[11px] text-[#8A8A8A] font-normal">
            Vector Search → LLM → Citation
          </span>
        )}
      </div>

      {/* Backend Status */}
      <div className="flex items-center gap-1.5 text-xs text-[#666666]">
        <span className={`w-1.5 h-1.5 rounded-full ${backendHealthy ? 'bg-[#10b981]' : 'bg-[#ef4444]'}`} />
        <span className="text-[11px]">{backendHealthy ? 'Backend Connected' : 'Offline'}</span>
      </div>
    </header>
  );
}

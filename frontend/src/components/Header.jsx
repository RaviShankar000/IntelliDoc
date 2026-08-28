import React from 'react';
import { useApp } from '../context/AppContext';

const PAGE_TITLES = {
  chat: 'RAG Chat',
  documents: 'Document Library',
};

export default function Header() {
  const { activeTab, backendHealthy } = useApp();

  return (
    <header className="h-12 border-b border-gray-200 bg-white px-5 flex items-center justify-between z-10 shrink-0">
      {/* Title & Architecture Subtext */}
      <div className="flex items-center gap-3 text-gray-900">
        <span className="font-semibold text-sm">{PAGE_TITLES[activeTab] || 'IntelliDoc'}</span>

        {activeTab === 'chat' && (
          <span className="text-xs text-gray-400 font-normal">
            Vector Search → LLM → Citation
          </span>
        )}
      </div>

      {/* Backend Status Indicator */}
      <div className="flex items-center gap-1.5 text-xs text-gray-500">
        <span className={`w-2 h-2 rounded-full ${backendHealthy ? 'bg-emerald-500' : 'bg-rose-500'}`} />
        <span>{backendHealthy ? 'Backend Connected' : 'Offline / Reconnecting'}</span>
      </div>
    </header>
  );
}

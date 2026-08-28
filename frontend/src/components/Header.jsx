import React from 'react';
import { useApp } from '../context/AppContext';
import { BookOpen, Folder, MessageSquare } from 'lucide-react';

const PAGE_TITLES = {
  chat: 'RAG Chat',
  documents: 'Document Library',
};

export default function Header() {
  const { activeTab, backendHealthy } = useApp();

  return (
    <header className="h-14 border-b border-dark-border bg-dark-card/40 backdrop-blur-md px-5 flex items-center justify-between z-10 shrink-0">
      {/* Page Title */}
      <div className="flex items-center gap-2 text-slate-200">
        {activeTab === 'chat'
          ? <MessageSquare className="w-4 h-4 text-blue-400" />
          : <Folder className="w-4 h-4 text-blue-400" />
        }
        <span className="font-semibold text-sm">{PAGE_TITLES[activeTab] || 'IntelliDoc'}</span>

        {activeTab === 'chat' && (
          <span className="ml-2 text-[11px] text-slate-500 font-mono bg-dark-bg px-2 py-0.5 rounded border border-dark-border">
            Vector Search → LLM → Citation
          </span>
        )}
      </div>

      {/* Backend Status */}
      <div className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
        backendHealthy
          ? 'bg-emerald-950/40 text-emerald-400 border-emerald-800/40'
          : 'bg-rose-950/40 text-rose-400 border-rose-800/40'
      }`}>
        <span className={`w-2 h-2 rounded-full ${backendHealthy ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'}`} />
        <span>{backendHealthy ? 'Backend Connected' : 'Offline / Reconnecting'}</span>
      </div>
    </header>
  );
}

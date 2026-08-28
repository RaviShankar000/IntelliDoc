import React from 'react';
import { useApp } from '../context/AppContext';
import { MessageSquare, Folder, Sparkles, Plus, FileText, Database, BookOpen } from 'lucide-react';

export default function Sidebar() {
  const {
    activeTab,
    setActiveTab,
    documents,
    selectedDocId,
    setSelectedDocId,
    setMessages,
    setActiveTrace,
  } = useApp();

  const navItems = [
    { id: 'chat', label: 'RAG Chat', icon: MessageSquare },
    { id: 'documents', label: 'Document Library', icon: Folder, count: documents.length },
  ];

  const handleNewChat = () => {
    setMessages([]);
    setActiveTrace(null);
    setActiveTab('chat');
  };

  return (
    <aside className="w-64 bg-dark-sidebar border-r border-dark-border flex flex-col h-screen select-none">
      {/* Brand Header */}
      <div className="p-4 border-b border-dark-border flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-tr from-blue-600 via-indigo-600 to-cyan-400 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <BookOpen className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="font-bold text-slate-100 tracking-tight text-base leading-none">IntelliDoc</h1>
            <span className="text-[10px] font-medium text-cyan-400 tracking-wider uppercase">RAG Document Assistant</span>
          </div>
        </div>
      </div>

      {/* New Chat Button */}
      <div className="p-3">
        <button
          onClick={handleNewChat}
          className="w-full flex items-center justify-center gap-2 py-2.5 px-4 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white rounded-lg font-medium text-sm transition-all duration-150 shadow-md shadow-blue-500/10 active:scale-[0.98]"
        >
          <Plus className="w-4 h-4" />
          <span>New Chat</span>
        </button>
      </div>

      {/* Main Navigation */}
      <nav className="px-3 py-2 space-y-1">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-150 ${
                isActive
                  ? 'bg-blue-600/15 text-blue-400 border border-blue-500/30'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-dark-hover/60'
              }`}
            >
              <div className="flex items-center gap-2.5">
                <Icon className={`w-4 h-4 ${isActive ? 'text-blue-400' : 'text-slate-400'}`} />
                <span>{item.label}</span>
              </div>
              {item.count !== undefined && (
                <span className="px-2 py-0.5 text-xs font-semibold rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                  {item.count}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Uploaded Documents Quick List */}
      <div className="flex-1 overflow-y-auto px-3 py-3 border-t border-dark-border mt-2">
        <div className="flex items-center justify-between mb-2 px-1">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Uploaded Documents</span>
          <Database className="w-3.5 h-3.5 text-slate-500" />
        </div>

        <div className="space-y-1">
          {documents.map((doc) => (
            <button
              key={doc.id}
              onClick={() => setSelectedDocId(doc.id)}
              className={`w-full flex items-center justify-between text-left p-2 rounded-md text-xs transition-all ${
                selectedDocId === doc.id
                  ? 'bg-indigo-950/40 text-indigo-300 border border-indigo-500/30 font-medium'
                  : 'text-slate-400 hover:bg-dark-hover/50 hover:text-slate-300'
              }`}
            >
              <div className="flex items-center gap-2 truncate">
                <FileText className="w-3.5 h-3.5 shrink-0 text-slate-400" />
                <span className="truncate">{doc.original_name}</span>
              </div>
              <span className="text-[10px] text-slate-500 shrink-0 ml-1">{doc.total_pages}p</span>
            </button>
          ))}

          {documents.length === 0 && (
            <p className="text-xs text-slate-500 italic p-2">No documents uploaded yet</p>
          )}
        </div>
      </div>

      {/* RAG Pipeline Info Footer */}
      <div className="p-3 border-t border-dark-border bg-dark-bg/60">
        <div className="text-xs text-slate-500 space-y-0.5">
          <div className="flex items-center gap-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-cyan-400"></span>
            <span>Embeddings → ChromaDB → LLM</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
            <span>OpenRouter · Grounded Answers</span>
          </div>
        </div>
      </div>
    </aside>
  );
}

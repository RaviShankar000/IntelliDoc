import React from 'react';
import { useApp } from '../context/AppContext';
import {
  PanelLeft,
  SquarePen,
  Folder,
  BarChart3,
  FileText,
  Database,
  MessageSquare,
} from 'lucide-react';

export default function Sidebar() {
  const {
    sidebarOpen,
    setSidebarOpen,
    activeTab,
    setActiveTab,
    documents,
    selectedDocId,
    setSelectedDocId,
    chatSessions,
    activeSessionId,
    startNewChat,
    loadSession,
  } = useApp();

  return (
    <aside
      className={`m-0 rounded-none bg-[#171717] flex flex-col h-screen select-none shrink-0 text-[#ECECEC] transition-all duration-200 ease-in-out overflow-hidden ${
        sidebarOpen ? 'w-64 border-r border-[#262626]' : 'w-0 overflow-hidden border-none'
      }`}
    >
      <div className="w-64 flex flex-col h-full">
        {/* Top Row: Brand Header */}
        <div className="h-14 px-3 flex items-center justify-between shrink-0">
          <button
            onClick={() => setActiveTab('chat')}
            className="px-2 py-1 rounded-lg hover:bg-[#212121] text-sm font-medium text-[#ECECEC] tracking-tight transition-colors"
          >
            IntelliDoc
          </button>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            aria-label="Collapse sidebar"
            className="p-1.5 rounded-lg text-[#8E8E8E] hover:text-[#ECECEC] hover:bg-[#212121] transition-colors"
          >
            <PanelLeft className="w-4 h-4" strokeWidth={1.75} />
          </button>
        </div>

        {/* Primary Borderless Action Rows */}
        <nav className="px-2 py-1 space-y-0.5 shrink-0">
          <button
            onClick={startNewChat}
            className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-xs font-normal text-[#ECECEC] hover:bg-[#212121] transition-colors"
          >
            <SquarePen className="w-4 h-4 text-[#B4B4B4] shrink-0" strokeWidth={1.75} />
            <span>New chat</span>
          </button>

          <button
            onClick={() => setActiveTab('documents')}
            className={`w-full flex items-center justify-between px-2.5 py-2 rounded-lg text-xs font-normal transition-colors ${
              activeTab === 'documents'
                ? 'bg-[#212121] text-[#FFFFFF]'
                : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
            }`}
          >
            <div className="flex items-center gap-2.5">
              <Folder className="w-4 h-4 text-[#B4B4B4] shrink-0" strokeWidth={1.75} />
              <span>Documents</span>
            </div>
            {documents.length > 0 && (
              <span className="text-[11px] text-[#8E8E8E]">{documents.length}</span>
            )}
          </button>

          <button
            onClick={() => setActiveTab('evaluate')}
            className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-xs font-normal transition-colors ${
              activeTab === 'evaluate'
                ? 'bg-[#212121] text-[#FFFFFF]'
                : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
            }`}
          >
            <BarChart3 className="w-4 h-4 text-[#B4B4B4] shrink-0" strokeWidth={1.75} />
            <span>Evaluation</span>
          </button>
        </nav>

        {/* Scrollable Documents + Recents */}
        <div className="flex-1 overflow-y-auto px-2 py-3 space-y-5">
          {/* Documents List */}
          <div>
            <div className="text-[11px] font-medium text-[#8E8E8E] px-2.5 mb-1.5">
              Documents
            </div>
            <div className="space-y-0.5">
              {documents.map((doc) => {
                const isSelected = selectedDocId === doc.id;
                const isDataset = doc.file_type === 'csv' || doc.file_type === 'json';
                const unit = isDataset ? 'r' : 'p';
                return (
                  <button
                    key={doc.id}
                    onClick={() => {
                      setSelectedDocId(isSelected ? null : doc.id);
                      setActiveTab('chat');
                    }}
                    className={`w-full flex items-center justify-between text-left px-2.5 py-1.5 rounded-lg text-xs transition-colors ${
                      isSelected
                        ? 'bg-[#212121] text-[#FFFFFF]'
                        : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
                    }`}
                    title={isSelected ? 'Click to search all documents' : `Scope to ${doc.original_name}`}
                  >
                    <div className="flex items-center gap-2 truncate">
                      {isDataset ? (
                        <Database className="w-3.5 h-3.5 text-[#10b981] shrink-0" />
                      ) : (
                        <FileText className="w-3.5 h-3.5 text-[#8E8E8E] shrink-0" />
                      )}
                      <span className="truncate">{doc.original_name}</span>
                    </div>
                    <span className="text-[10px] text-[#8E8E8E] bg-[#212121] px-1.5 py-0.5 rounded shrink-0 ml-1.5">
                      {doc.total_pages}{unit}
                    </span>
                  </button>
                );
              })}

              {documents.length === 0 && (
                <p className="text-xs text-[#8E8E8E] px-2.5 py-1">No files uploaded</p>
              )}
            </div>
          </div>

          {/* Recents List */}
          <div>
            <div className="text-[11px] font-medium text-[#8E8E8E] px-2.5 mb-1.5">
              Recents
            </div>
            <div className="space-y-0.5">
              {chatSessions.map((session) => {
                const isActive = activeSessionId === session.id && activeTab === 'chat';
                return (
                  <button
                    key={session.id}
                    onClick={() => loadSession(session.id)}
                    className={`w-full flex items-center gap-2 text-left px-2.5 py-1.5 rounded-lg text-xs transition-colors ${
                      isActive
                        ? 'bg-[#212121] text-[#FFFFFF]'
                        : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
                    }`}
                    title={session.title}
                  >
                    <MessageSquare className="w-3.5 h-3.5 text-[#8E8E8E] shrink-0" />
                    <span className="truncate">{session.title}</span>
                  </button>
                );
              })}

              {chatSessions.length === 0 && (
                <p className="text-xs text-[#8E8E8E] px-2.5 py-1">No recent chats</p>
              )}
            </div>
          </div>
        </div>

        {/* Minimal Footer */}
        <div className="px-4 py-3 border-t border-[#262626] text-[11px] text-[#8E8E8E]">
          RAG Assistant • ChromaDB
        </div>
      </div>
    </aside>
  );
}

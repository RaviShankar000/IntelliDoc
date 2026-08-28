import React from 'react';
import { useApp } from '../context/AppContext';
import { MessageSquare, Folder, Plus } from 'lucide-react';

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

  const handleNewChat = () => {
    setMessages([]);
    setActiveTrace(null);
    setActiveTab('chat');
  };

  return (
    <aside className="w-64 bg-[#F7F7F7] border-r border-[#E5E5E5] flex flex-col h-screen select-none shrink-0 text-[#171717]">
      {/* Brand Header */}
      <div className="p-4 border-b border-[#E5E5E5]">
        <h1 className="font-semibold text-[#171717] text-base tracking-tight leading-tight">IntelliDoc</h1>
        <p className="text-xs text-[#8A8A8A] mt-0.5">RAG Document Assistant</p>
      </div>

      {/* New Chat Button */}
      <div className="p-3">
        <button
          onClick={handleNewChat}
          className="w-full flex items-center justify-center gap-2 py-2 px-3 bg-[#202020] hover:bg-[#333333] text-[#FFFFFF] rounded-md font-medium text-xs transition-colors"
        >
          <Plus className="w-4 h-4" />
          <span>New Chat</span>
        </button>
      </div>

      {/* Navigation */}
      <nav className="px-3 py-1 space-y-1">
        <button
          onClick={() => setActiveTab('chat')}
          className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-medium transition-colors ${
            activeTab === 'chat'
              ? 'bg-[#EDEDED] text-[#171717] font-semibold'
              : 'text-[#666666] hover:bg-[#EEEEEE] hover:text-[#171717]'
          }`}
        >
          <MessageSquare className="w-4 h-4 text-[#666666]" />
          <span>RAG Chat</span>
        </button>

        <button
          onClick={() => setActiveTab('documents')}
          className={`w-full flex items-center justify-between px-3 py-2 rounded-md text-xs font-medium transition-colors ${
            activeTab === 'documents'
              ? 'bg-[#EDEDED] text-[#171717] font-semibold'
              : 'text-[#666666] hover:bg-[#EEEEEE] hover:text-[#171717]'
          }`}
        >
          <div className="flex items-center gap-2.5">
            <Folder className="w-4 h-4 text-[#666666]" />
            <span>Documents</span>
          </div>
          {documents.length > 0 && (
            <span className="text-[11px] text-[#8A8A8A] font-normal">
              {documents.length}
            </span>
          )}
        </button>
      </nav>

      {/* Uploaded Documents List */}
      <div className="flex-1 overflow-y-auto px-3 py-3 border-t border-[#E5E5E5] mt-2">
        <div className="text-[11px] font-semibold text-[#8A8A8A] uppercase tracking-wider px-2 mb-2">
          Uploaded Documents
        </div>

        <div className="space-y-0.5">
          {documents.map((doc) => {
            const isSelected = selectedDocId === doc.id;
            return (
              <button
                key={doc.id}
                onClick={() => setSelectedDocId(isSelected ? null : doc.id)}
                className={`w-full flex items-center justify-between text-left px-2.5 py-1.5 rounded-md text-xs transition-colors ${
                  isSelected
                    ? 'bg-[#EDEDED] text-[#171717] font-medium'
                    : 'text-[#666666] hover:bg-[#EEEEEE] hover:text-[#171717]'
                }`}
                title={doc.original_name}
              >
                <div className="flex items-center gap-2 truncate">
                  <span className="text-xs">📄</span>
                  <span className="truncate">{doc.original_name}</span>
                </div>
                <span className="text-[10px] text-[#8A8A8A] shrink-0 ml-1.5">{doc.total_pages}p</span>
              </button>
            );
          })}

          {documents.length === 0 && (
            <p className="text-xs text-[#8A8A8A] px-2 py-1.5 italic">No documents uploaded</p>
          )}
        </div>
      </div>

      {/* Footer Info */}
      <div className="p-3 border-t border-[#E5E5E5] bg-[#F7F7F7] text-[11px] text-[#8A8A8A] space-y-0.5">
        <div>Vector Search · ChromaDB · LLM</div>
        <div className="text-[#8A8A8A]">Grounded with Page Citations</div>
      </div>
    </aside>
  );
}

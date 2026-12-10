import React from 'react';
import { useApp } from '../context/AppContext';
import { MessageSquare, Folder, Plus, BarChart3, FileText } from 'lucide-react';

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
    <aside className="w-64 bg-[#171717] border-r border-[#303030] flex flex-col h-screen select-none shrink-0 text-[#ECECEC]">
      {/* Brand Header */}
      <div className="p-4 border-b border-[#303030]">
        <h1 className="font-medium text-[#ECECEC] text-sm tracking-tight leading-tight">IntelliDoc</h1>
        <p className="text-[11px] text-[#8E8E8E] mt-0.5">RAG Document Assistant</p>
      </div>

      {/* New Chat Button */}
      <div className="p-3">
        <button
          onClick={handleNewChat}
          className="w-full flex items-center justify-center gap-2 py-2 px-3 bg-[#212121] hover:bg-[#2A2A2A] border border-[#383838] text-[#ECECEC] rounded-md font-normal text-xs transition-colors"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>New Chat</span>
        </button>
      </div>

      {/* Navigation */}
      <nav className="px-3 py-1 space-y-0.5">
        <button
          onClick={() => setActiveTab('chat')}
          className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-normal transition-colors ${
            activeTab === 'chat'
              ? 'bg-[#2A2A2A] text-[#FFFFFF]'
              : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
          }`}
        >
          <MessageSquare className="w-3.5 h-3.5 text-[#B4B4B4]" />
          <span>RAG Chat</span>
        </button>

        <button
          onClick={() => setActiveTab('documents')}
          className={`w-full flex items-center justify-between px-3 py-2 rounded-md text-xs font-normal transition-colors ${
            activeTab === 'documents'
              ? 'bg-[#2A2A2A] text-[#FFFFFF]'
              : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
          }`}
        >
          <div className="flex items-center gap-2.5">
            <Folder className="w-3.5 h-3.5 text-[#B4B4B4]" />
            <span>Documents</span>
          </div>
          {documents.length > 0 && (
            <span className="text-[10px] text-[#8E8E8E]">
              {documents.length}
            </span>
          )}
        </button>

        <button
          onClick={() => setActiveTab('evaluate')}
          className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-normal transition-colors ${
            activeTab === 'evaluate'
              ? 'bg-[#2A2A2A] text-[#FFFFFF]'
              : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
          }`}
        >
          <BarChart3 className="w-3.5 h-3.5 text-[#B4B4B4]" />
          <span>Evaluation</span>
        </button>
      </nav>

      {/* Uploaded Documents List */}
      <div className="flex-1 overflow-y-auto px-3 py-3 border-t border-[#303030] mt-2">
        <div className="text-[11px] font-medium text-[#8E8E8E] uppercase tracking-wider px-2 mb-2">
          UPLOADED DOCUMENTS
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
                    ? 'bg-[#2A2A2A] text-[#FFFFFF]'
                    : 'text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
                }`}
                title={doc.original_name}
              >
                <div className="flex items-center gap-2 truncate">
                  <FileText className="w-3.5 h-3.5 text-[#8E8E8E] shrink-0" />
                  <span className="truncate">{doc.original_name}</span>
                </div>
                <span className="text-[10px] text-[#8E8E8E] shrink-0 ml-1.5">{doc.total_pages}p</span>
              </button>
            );
          })}

          {documents.length === 0 && (
            <p className="text-xs text-[#8E8E8E] px-2 py-1.5 italic">No documents uploaded</p>
          )}
        </div>
      </div>

      {/* Footer Info */}
      <div className="p-3 border-t border-[#303030] bg-[#171717] text-[11px] text-[#8E8E8E] space-y-0.5">
        <div>Vector Search · ChromaDB · LLM</div>
        <div className="text-[#8E8E8E]">Grounded with Page Citations</div>
      </div>
    </aside>
  );
}

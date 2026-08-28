import React from 'react';
import { useApp } from '../context/AppContext';
import { MessageSquare, Folder, Plus, FileText } from 'lucide-react';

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
    <aside className="w-64 bg-white border-r border-gray-200 flex flex-col h-screen select-none shrink-0">
      {/* Brand Header */}
      <div className="p-4 border-b border-gray-200">
        <h1 className="font-semibold text-gray-900 text-lg tracking-tight leading-tight">IntelliDoc</h1>
        <p className="text-xs text-gray-500 mt-0.5">RAG Document Assistant</p>
      </div>

      {/* New Chat Button */}
      <div className="p-3">
        <button
          onClick={handleNewChat}
          className="w-full flex items-center justify-center gap-2 py-2 px-3 bg-gray-900 hover:bg-gray-800 text-white rounded-md font-medium text-sm transition-colors"
        >
          <Plus className="w-4 h-4" />
          <span>New Chat</span>
        </button>
      </div>

      {/* Navigation */}
      <nav className="px-3 py-1 space-y-1">
        <button
          onClick={() => setActiveTab('chat')}
          className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-sm font-medium transition-colors ${
            activeTab === 'chat'
              ? 'bg-gray-100 text-gray-900 font-semibold'
              : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
          }`}
        >
          <MessageSquare className="w-4 h-4 text-gray-500" />
          <span>RAG Chat</span>
        </button>

        <button
          onClick={() => setActiveTab('documents')}
          className={`w-full flex items-center justify-between px-3 py-2 rounded-md text-sm font-medium transition-colors ${
            activeTab === 'documents'
              ? 'bg-gray-100 text-gray-900 font-semibold'
              : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900'
          }`}
        >
          <div className="flex items-center gap-2.5">
            <Folder className="w-4 h-4 text-gray-500" />
            <span>Document Library</span>
          </div>
          {documents.length > 0 && (
            <span className="text-xs text-gray-500 font-normal">
              {documents.length}
            </span>
          )}
        </button>
      </nav>

      {/* Uploaded Documents List */}
      <div className="flex-1 overflow-y-auto px-3 py-3 border-t border-gray-200 mt-2">
        <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider px-2 mb-2">
          Uploaded Documents
        </div>

        <div className="space-y-1">
          {documents.map((doc) => {
            const isSelected = selectedDocId === doc.id;
            return (
              <button
                key={doc.id}
                onClick={() => setSelectedDocId(isSelected ? null : doc.id)}
                className={`w-full flex items-center justify-between text-left px-2.5 py-1.5 rounded-md text-xs transition-colors ${
                  isSelected
                    ? 'bg-blue-50 text-blue-700 font-medium border border-blue-200'
                    : 'text-gray-700 hover:bg-gray-100'
                }`}
                title={doc.original_name}
              >
                <div className="flex items-center gap-2 truncate">
                  <span className="text-sm">📄</span>
                  <span className="truncate">{doc.original_name}</span>
                </div>
                <span className="text-[11px] text-gray-400 shrink-0 ml-1.5">{doc.total_pages}p</span>
              </button>
            );
          })}

          {documents.length === 0 && (
            <p className="text-xs text-gray-400 px-2 py-1.5 italic">No documents uploaded</p>
          )}
        </div>
      </div>

      {/* Footer Info */}
      <div className="p-3 border-t border-gray-200 bg-gray-50 text-[11px] text-gray-500 space-y-1">
        <div>Vector Search · ChromaDB · LLM</div>
        <div className="text-gray-400">Grounded with Page Citations</div>
      </div>
    </aside>
  );
}

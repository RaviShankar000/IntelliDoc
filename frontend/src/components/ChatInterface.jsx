import React, { useState, useRef, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import MessageBubble from './MessageBubble';
import { sendChatMessage, uploadDocument } from '../services/api';
import { ArrowUp, Loader2, Plus, ChevronDown, Check } from 'lucide-react';

const MODE_CHIP_LABELS = {
  advanced_rag: 'Hybrid RAG',
  basic_rag: 'Basic RAG',
  agentic_rag: 'Agentic RAG',
};

export default function ChatInterface() {
  const {
    messages,
    setMessages,
    documents,
    reloadDocuments,
    selectedDocId,
    setSelectedDocId,
    retrievalMode,
    setRetrievalMode,
    topK,
    setTopK,
    llmOptions,
    selectedLlm,
    setSelectedLlm,
    setActiveTrace,
    isLoading,
    setIsLoading,
    activeSessionId,
    setActiveSessionId,
    setChatSessions,
  } = useApp();

  const [inputQuery, setInputQuery] = useState('');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState(null);

  const lastUserRef = useRef(null);
  const fileInputRef = useRef(null);
  const popoverRef = useRef(null);

  const lastUserIndex = messages.reduce(
    (lastIdx, msg, idx) => (msg.sender === 'user' ? idx : lastIdx),
    -1
  );

  useEffect(() => {
    if (messages.length === 0) return;
    if (lastUserRef.current) {
      lastUserRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [messages.length, isLoading]);

  // Close settings popover on outside click
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target)) {
        setSettingsOpen(false);
      }
    };
    if (settingsOpen) {
      document.addEventListener('mousedown', handleClickOutside);
    }
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [settingsOpen]);

  const handleAttachFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setIsUploading(true);
    setUploadNotice(null);
    try {
      const meta = await uploadDocument(file);
      await reloadDocuments();
      setSelectedDocId(meta.id);
      setUploadNotice(`Indexed ${meta.original_name}`);
      setTimeout(() => setUploadNotice(null), 4000);
    } catch (err) {
      setUploadNotice(`Upload failed: ${err.message}`);
    } finally {
      setIsUploading(false);
      if (e.target) e.target.value = '';
    }
  };

  const handleSend = async (queryToSend) => {
    const q = (queryToSend || inputQuery).trim();
    if (!q || isLoading) return;

    const sessionId = activeSessionId || `chat_${Date.now()}`;
    if (!activeSessionId) {
      setActiveSessionId(sessionId);
    }

    const userMsg = { id: Date.now(), sender: 'user', text: q };
    const nextWithUser = [...messages, userMsg];
    setMessages(nextWithUser);
    setInputQuery('');
    setSettingsOpen(false);
    setIsLoading(true);

    const historyPayload = messages.slice(-6).map((m) => ({
      role: m.sender === 'user' ? 'user' : 'assistant',
      content: m.text,
    }));
    const [llmProvider, llmModel] = (selectedLlm || 'auto|').split('|');

    try {
      const response = await sendChatMessage(
        q,
        retrievalMode,
        selectedDocId ? [selectedDocId] : null,
        {
          topK,
          llmProvider: llmProvider && llmProvider !== 'auto' ? llmProvider : null,
          llmModel: llmModel || null,
          chatHistory: historyPayload.length ? historyPayload : null,
        }
      );

      const aiMsg = {
        id: Date.now() + 1,
        sender: 'ai',
        text: response.answer,
        response,
      };

      const finalMessages = [...nextWithUser, aiMsg];
      setMessages(finalMessages);
      if (response.technical_details) {
        setActiveTrace(response.technical_details);
      }

      const firstUser = finalMessages.find((m) => m.sender === 'user');
      const title = (firstUser?.text || q).slice(0, 42);
      setChatSessions((prev) => {
        const filtered = prev.filter((s) => s.id !== sessionId);
        return [
          { id: sessionId, title, messages: finalMessages, trace: response.technical_details || null },
          ...filtered,
        ].slice(0, 15);
      });
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          sender: 'ai',
          text: `Error: ${err.message || 'Could not reach the backend. Please check the server.'}`,
          response: null,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const activeDoc = documents.find((d) => d.id === selectedDocId);
  const statusLine = activeDoc
    ? `Grounded on ${activeDoc.original_name} • Top-${topK} chunks`
    : documents.length === 1
      ? `Grounded on ${documents[0].original_name} • Top-${topK} chunks`
      : documents.length > 1
        ? `Grounded across ${documents.length} sources • Top-${topK} chunks`
        : `Attach a CSV, JSON, or PDF to get started • Top-${topK} chunks`;

  const hasText = Boolean(inputQuery.trim());

  const renderPromptBar = () => (
    <div className="w-full max-w-3xl mx-auto">
      <div className="relative" ref={popoverRef}>
        {/* Clean Settings Popover */}
        {settingsOpen && (
          <div className="absolute bottom-full right-0 mb-2 w-72 bg-[#212121] border border-[#303030] rounded-2xl p-4 shadow-2xl z-30 space-y-3 text-xs">
            <div className="font-medium text-[#ECECEC] text-xs pb-1 border-b border-[#303030]">
              Retrieval & LLM Settings
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[#8E8E8E] block">LLM Model</label>
              <select
                value={selectedLlm}
                onChange={(e) => setSelectedLlm(e.target.value)}
                aria-label="LLM Model"
                className="w-full bg-[#171717] border border-[#303030] text-[#ECECEC] text-xs rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-[#424242]"
              >
                <option value="auto|">Auto (Configured Provider)</option>
                {llmOptions.map((opt) => (
                  <option key={`${opt.provider}|${opt.model}`} value={`${opt.provider}|${opt.model}`}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[#8E8E8E] block">Pipeline Mode</label>
              <select
                value={retrievalMode}
                onChange={(e) => setRetrievalMode(e.target.value)}
                aria-label="Pipeline Mode"
                className="w-full bg-[#171717] border border-[#303030] text-[#ECECEC] text-xs rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-[#424242]"
              >
                <option value="advanced_rag">Hybrid RAG (Vector + BM25 + Rerank)</option>
                <option value="basic_rag">Basic Vector RAG</option>
                <option value="agentic_rag">Agentic RAG (multi-step)</option>
              </select>
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[#8E8E8E]">Top-K Records</span>
                <span className="text-[#ECECEC] font-medium">{topK}</span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-[#ECECEC] cursor-pointer"
              />
            </div>
          </div>
        )}

        {/* Hidden File Input for + Attach */}
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.json,.pdf"
          onChange={handleAttachFile}
          className="hidden"
        />

        {/* Floating Pill Input Box */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="flex items-center gap-2 bg-[#212121] border border-[#303030] focus-within:border-[#424242] rounded-full px-3 py-1.5 shadow-lg transition-colors"
        >
          {/* Left + Attach Button */}
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            title="Upload CSV, JSON, or PDF"
            aria-label="Upload dataset or document"
            className="w-8 h-8 rounded-full flex items-center justify-center text-[#B4B4B4] hover:text-[#ECECEC] hover:bg-[#303030] transition-colors shrink-0"
          >
            {isUploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
          </button>

          {/* Prompt Text Input */}
          <input
            type="text"
            value={inputQuery}
            onChange={(e) => setInputQuery(e.target.value)}
            placeholder="Ask IntelliDoc"
            disabled={isLoading}
            className="flex-1 min-w-0 bg-transparent text-sm text-[#ECECEC] placeholder-[#8E8E8E] focus:outline-none py-1.5 px-1"
          />

          {/* Right Mode Chip */}
          <button
            type="button"
            onClick={() => setSettingsOpen((prev) => !prev)}
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-full bg-transparent hover:bg-[#2A2A2A] text-xs text-[#B4B4B4] hover:text-[#ECECEC] transition-colors shrink-0 whitespace-nowrap"
            title="Configure LLM, Pipeline Mode & Top-K"
          >
            <span>{MODE_CHIP_LABELS[retrievalMode] || 'Hybrid RAG'}</span>
            <ChevronDown className="w-3.5 h-3.5 text-[#8E8E8E]" />
          </button>

          {/* Circular Submit Button */}
          <button
            type="submit"
            disabled={!hasText || isLoading}
            aria-label="Send message"
            className={`w-8 h-8 rounded-full flex items-center justify-center transition-colors shrink-0 ${
              hasText && !isLoading
                ? 'bg-[#ECECEC] hover:bg-[#FFFFFF] text-[#0D0D0D]'
                : 'bg-[#303030] text-[#8E8E8E] cursor-not-allowed'
            }`}
          >
            {isLoading ? (
              <Loader2 className="w-4 h-4 animate-spin text-[#0D0D0D]" />
            ) : (
              <ArrowUp className="w-4 h-4" />
            )}
          </button>
        </form>
      </div>

      {/* Subtle Grounding Status Line */}
      <div className="mt-2.5 flex items-center justify-center gap-2 text-[11px] text-[#8E8E8E]">
        {uploadNotice ? (
          <span className="text-[#10b981] flex items-center gap-1">
            <Check className="w-3 h-3" /> {uploadNotice}
          </span>
        ) : (
          <span>{statusLine}</span>
        )}
      </div>
    </div>
  );

  return (
    <div className="flex-1 min-w-0 flex flex-col h-full bg-[#0D0D0D] overflow-hidden relative text-[#ECECEC]">
      {messages.length === 0 ? (
        /* Centered ChatGPT-Style Empty Hero */
        <div className="flex-1 flex flex-col justify-center items-center px-6 pb-10">
          <h1 className="text-[30px] font-medium text-[#ECECEC] tracking-tight mb-7 text-center">
            How can I help you?
          </h1>
          {renderPromptBar()}
        </div>
      ) : (
        <>
          {/* Active Conversation Scroll Area */}
          <div className="flex-1 overflow-y-auto px-6 py-6 space-y-6 max-w-3xl w-full mx-auto">
            {messages.map((msg, idx) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                isLastUser={idx === lastUserIndex}
                userRef={lastUserRef}
              />
            ))}

            {isLoading && (
              <div className="flex items-center gap-2.5 px-3.5 py-2.5 bg-[#171717] border border-[#262626] rounded-2xl max-w-xs text-xs text-[#B4B4B4]">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#ECECEC] shrink-0" />
                <span>Searching documents...</span>
              </div>
            )}
          </div>

          {/* Bottom Floating Prompt Bar */}
          <div className="px-6 pb-5 pt-2 bg-[#0D0D0D]">
            {renderPromptBar()}
          </div>
        </>
      )}
    </div>
  );
}

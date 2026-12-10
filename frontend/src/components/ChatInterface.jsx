import React, { useState, useRef, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import MessageBubble from './MessageBubble';
import { sendChatMessage } from '../services/api';
import { ArrowUp, Loader2 } from 'lucide-react';

export default function ChatInterface() {
  const {
    messages,
    setMessages,
    retrievalMode,
    selectedLlm,
    setActiveTrace,
    isLoading,
    setIsLoading,
  } = useApp();

  const [inputQuery, setInputQuery] = useState('');
  const lastUserRef = useRef(null);
  const messagesContainerRef = useRef(null);

  const lastUserIndex = messages.reduce(
    (lastIdx, msg, idx) => (msg.sender === 'user' ? idx : lastIdx),
    -1
  );

  useEffect(() => {
    if (messages.length === 0) return;

    // Smoothly scroll the latest question into view at the top without clipping it
    if (lastUserRef.current) {
      lastUserRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [messages.length, isLoading]);

  const handleSend = async (queryToSend) => {
    const q = (queryToSend || inputQuery).trim();
    if (!q || isLoading) return;

    const userMsg = { id: Date.now(), sender: 'user', text: q };
    setMessages((prev) => [...prev, userMsg]);
    setInputQuery('');
    setIsLoading(true);

    const historyPayload = messages.slice(-6).map((m) => ({
      role: m.sender === 'user' ? 'user' : 'assistant',
      content: m.text,
    }));
    const [llmProvider, llmModel] = (selectedLlm || 'auto|').split('|');

    try {
      const response = await sendChatMessage(q, retrievalMode, null, {
        llmProvider: llmProvider && llmProvider !== 'auto' ? llmProvider : null,
        llmModel: llmModel || null,
        chatHistory: historyPayload.length ? historyPayload : null,
      });

      const aiMsg = {
        id: Date.now() + 1,
        sender: 'ai',
        text: response.answer,
        response,
      };

      setMessages((prev) => [...prev, aiMsg]);
      if (response.technical_details) {
        setActiveTrace(response.technical_details);
      }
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

  return (
    <div className="flex-1 flex flex-col h-full bg-[#212121] overflow-hidden relative text-[#ECECEC]">
      {/* Messages Area */}
      <div
        ref={messagesContainerRef}
        className="flex-1 overflow-y-auto p-6 space-y-6 max-w-3xl w-full mx-auto"
      >

        {messages.length === 0 ? (
          /* ── Welcome / Landing Screen ── */
          <div className="h-full flex flex-col justify-center items-center text-center max-w-xl mx-auto py-12">
            <h2 className="text-2xl font-medium text-[#ECECEC] mb-2">IntelliDoc</h2>
            <p className="text-sm text-[#8E8E8E] max-w-md">
              Upload PDF documents and ask questions to get grounded answers with source citations.
            </p>
          </div>
        ) : (
          messages.map((msg, idx) => (
            <MessageBubble
              key={msg.id}
              message={msg}
              isLastUser={idx === lastUserIndex}
              userRef={lastUserRef}
            />
          ))
        )}

        {/* Loading Indicator */}
        {isLoading && (
          <div className="flex items-center gap-2.5 p-3 bg-[#2F2F2F] border border-[#424242] rounded-md max-w-xs text-xs text-[#B4B4B4]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#ECECEC] shrink-0" />
            <span>Searching documents...</span>
          </div>
        )}
      </div>

      {/* Input Bar */}
      <div className="p-4 bg-[#212121]">
        <form
          onSubmit={(e) => { e.preventDefault(); handleSend(); }}
          className="max-w-3xl mx-auto relative flex items-center"
        >
          <input
            type="text"
            value={inputQuery}
            onChange={(e) => setInputQuery(e.target.value)}
            placeholder="Ask a question about your documents..."
            className="w-full bg-[#2F2F2F] border border-[#424242] focus:border-[#666666] rounded-2xl pl-4 pr-12 py-3 text-xs text-[#ECECEC] placeholder-[#8E8E8E] focus:outline-none transition-colors"
            disabled={isLoading}
          />
          <button
            type="submit"
            disabled={!inputQuery.trim() || isLoading}
            className="absolute right-2 p-1.5 bg-[#FFFFFF] hover:bg-[#E5E5E5] disabled:bg-[#424242] text-[#171717] disabled:text-[#8E8E8E] rounded-full transition-colors"
          >
            {isLoading ? <Loader2 className="w-4 h-4 animate-spin text-[#171717]" /> : <ArrowUp className="w-4 h-4" />}
          </button>
        </form>
      </div>
    </div>
  );
}

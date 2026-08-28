import React, { useState, useRef, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import MessageBubble from './MessageBubble';
import { sendChatMessage } from '../services/api';
import { ArrowUp, Loader2 } from 'lucide-react';

const DEMO_QUESTIONS = [
  'What is the minimum attendance requirement?',
  'What is mentioned about AI Native development?',
  'What projects are mentioned in the CV?',
  'What are the key points from the document?',
];

export default function ChatInterface() {
  const {
    messages,
    setMessages,
    retrievalMode,
    setActiveTrace,
    isLoading,
    setIsLoading,
  } = useApp();

  const [inputQuery, setInputQuery] = useState('');
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSend = async (queryToSend) => {
    const q = (queryToSend || inputQuery).trim();
    if (!q || isLoading) return;

    const userMsg = { id: Date.now(), sender: 'user', text: q };
    setMessages((prev) => [...prev, userMsg]);
    setInputQuery('');
    setIsLoading(true);

    try {
      const response = await sendChatMessage(q, retrievalMode, null);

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
      <div className="flex-1 overflow-y-auto p-6 space-y-6 max-w-3xl w-full mx-auto">

        {messages.length === 0 ? (
          /* ── Welcome / Landing Screen ── */
          <div className="h-full flex flex-col justify-center items-start max-w-xl mx-auto py-12">
            <h2 className="text-2xl font-medium text-[#ECECEC] mb-1">IntelliDoc</h2>
            <p className="text-sm text-[#B4B4B4] mb-8">
              Ask questions about your uploaded PDF documents.
            </p>

            <div className="w-full space-y-2">
              <span className="text-[11px] font-medium text-[#8E8E8E] uppercase tracking-wider block mb-2">
                TRY ASKING
              </span>
              {DEMO_QUESTIONS.map((q, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSend(q)}
                  className="w-full text-left px-4 py-3 rounded-lg border border-[#424242] hover:border-[#606060] bg-[#212121] hover:bg-[#2A2A2A] text-xs text-[#ECECEC] transition-colors block"
                >
                  "{q}"
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => <MessageBubble key={msg.id} message={msg} />)
        )}

        {/* Loading Indicator */}
        {isLoading && (
          <div className="flex items-center gap-2.5 p-3 bg-[#2F2F2F] border border-[#424242] rounded-md max-w-xs text-xs text-[#B4B4B4]">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#ECECEC] shrink-0" />
            <span>Searching documents...</span>
          </div>
        )}

        <div ref={messagesEndRef} />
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

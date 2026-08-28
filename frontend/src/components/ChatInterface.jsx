import React, { useState, useRef, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import MessageBubble from './MessageBubble';
import { sendChatMessage } from '../services/api';
import { Send, Loader2 } from 'lucide-react';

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
    <div className="flex-1 flex flex-col h-full bg-white overflow-hidden relative">
      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto p-6 space-y-4 max-w-3xl w-full mx-auto">

        {messages.length === 0 ? (
          /* ── Welcome Screen ── */
          <div className="h-full flex flex-col justify-center items-start max-w-xl mx-auto py-12">
            <h2 className="text-2xl font-bold text-gray-900 mb-1">IntelliDoc</h2>
            <p className="text-sm text-gray-600 mb-8">
              Ask questions about your uploaded PDF documents.
            </p>

            <div className="w-full space-y-2">
              <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider block mb-1">
                Try asking:
              </span>
              {DEMO_QUESTIONS.map((q, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSend(q)}
                  className="w-full text-left px-3.5 py-2.5 rounded-md border border-gray-200 hover:border-gray-400 bg-gray-50 hover:bg-gray-100 text-xs text-gray-700 font-medium transition-colors block"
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
          <div className="flex items-center gap-2.5 p-3.5 bg-gray-50 border border-gray-200 rounded-md max-w-xs">
            <Loader2 className="w-4 h-4 text-gray-600 animate-spin shrink-0" />
            <span className="text-xs text-gray-600">Searching documents and generating answer...</span>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Bar */}
      <div className="p-4 border-t border-gray-200 bg-white">
        <form
          onSubmit={(e) => { e.preventDefault(); handleSend(); }}
          className="max-w-3xl mx-auto flex items-center gap-2"
        >
          <input
            type="text"
            value={inputQuery}
            onChange={(e) => setInputQuery(e.target.value)}
            placeholder="Ask a question about your documents..."
            className="flex-1 bg-white border border-gray-300 rounded-md px-3.5 py-2 text-sm text-gray-900 placeholder-gray-400 focus:outline-none focus:border-gray-600 transition"
            disabled={isLoading}
          />
          <button
            type="submit"
            disabled={!inputQuery.trim() || isLoading}
            className="px-4 py-2 bg-gray-900 hover:bg-gray-800 text-white rounded-md font-medium text-sm transition-colors disabled:opacity-50 flex items-center gap-1.5"
          >
            {isLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
            <span>Ask</span>
          </button>
        </form>
      </div>
    </div>
  );
}

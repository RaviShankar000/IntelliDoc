import React, { useState, useRef, useEffect } from 'react';
import { useApp } from '../context/AppContext';
import MessageBubble from './MessageBubble';
import { sendChatMessage } from '../services/api';
import { Send, BookOpen, Loader2 } from 'lucide-react';

// Demo questions relevant to real uploaded documents
const DEMO_QUESTIONS = [
  'What is the minimum attendance requirement?',
  'What is the attendance policy from the 2024-25 PDF?',
  'What skills are mentioned in the AI Native Mentor PDF?',
  'What projects are mentioned in the CV template?',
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
      // Never use the sidebar's selected document as a retrieval filter.
      // selectedDocId is a UI-only concept (highlights a doc, shows metadata).
      // Retrieval scope is determined ONLY by explicit document names in the query text
      // (handled by the backend's resolve_document_filter in routes_chat.py).
      const docIds = null;
      const response = await sendChatMessage(q, retrievalMode, docIds);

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
    <div className="flex-1 flex flex-col h-full bg-dark-bg overflow-hidden relative">
      {/* Messages Scroll View */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 max-w-4xl w-full mx-auto">

        {messages.length === 0 ? (
          /* ── Welcome / Empty State ── */
          <div className="h-full flex flex-col items-center justify-center text-center p-6 my-auto max-w-xl mx-auto animate-fade-in">
            {/* Icon */}
            <div className="w-14 h-14 rounded-2xl bg-gradient-to-tr from-blue-600 to-cyan-400 flex items-center justify-center text-white shadow-xl shadow-blue-500/20 mb-5">
              <BookOpen className="w-7 h-7" />
            </div>

            <h2 className="text-2xl font-bold text-slate-100 mb-2">IntelliDoc RAG Assistant</h2>
            <p className="text-sm text-slate-400 mb-2 leading-relaxed">
              Ask questions about your uploaded PDF documents.
            </p>
            <p className="text-xs text-slate-500 mb-7 leading-relaxed">
              Your question is converted into a vector, searched against the indexed document chunks in ChromaDB,
              and the retrieved context is sent to the LLM to generate a grounded answer with source citations.
            </p>

            {/* RAG Pipeline mini-diagram */}
            <div className="w-full max-w-xs mb-8 flex flex-col items-center gap-0.5 text-xs text-slate-500">
              {[
                'PDF → Parse → Chunk → Embed → ChromaDB',
                '↓',
                'Question → Vector Search → Relevant Chunks',
                '↓',
                'LLM + Context → Answer + Page Citation',
              ].map((step, i) => (
                <span key={i} className={i % 2 === 1 ? 'text-blue-500' : 'text-slate-500 font-mono'}>{step}</span>
              ))}
            </div>

            {/* Demo Questions */}
            <div className="w-full space-y-2 text-left">
              <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider block mb-2">
                Try a demo question:
              </span>
              {DEMO_QUESTIONS.map((q, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSend(q)}
                  className="w-full p-3 rounded-xl bg-dark-card/80 hover:bg-dark-hover border border-dark-border text-xs text-slate-300 hover:text-white transition-all text-left flex items-center justify-between group"
                >
                  <span>"{q}"</span>
                  <Send className="w-3.5 h-3.5 text-slate-500 group-hover:text-cyan-400 shrink-0 ml-2" />
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => <MessageBubble key={msg.id} message={msg} />)
        )}

        {/* Loading indicator */}
        {isLoading && (
          <div className="flex items-center gap-3 p-4 bg-dark-card border border-dark-border rounded-2xl max-w-sm animate-pulse">
            <Loader2 className="w-4 h-4 text-cyan-400 animate-spin shrink-0" />
            <div className="text-xs text-slate-300">
              <span className="font-semibold text-cyan-400 block">Searching documents...</span>
              <span className="text-slate-500">Retrieving relevant chunks and generating answer</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* ── Input Bar ── */}
      <div className="p-4 border-t border-dark-border bg-dark-card/40 backdrop-blur-md">
        <form
          onSubmit={(e) => { e.preventDefault(); handleSend(); }}
          className="max-w-4xl mx-auto flex items-center gap-2"
        >
          <input
            type="text"
            value={inputQuery}
            onChange={(e) => setInputQuery(e.target.value)}
            placeholder="Ask a question about your uploaded documents..."
            className="flex-1 bg-dark-bg border border-dark-border rounded-xl px-4 py-3 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-blue-500/80 transition"
            disabled={isLoading}
          />
          <button
            type="submit"
            disabled={!inputQuery.trim() || isLoading}
            className="px-5 py-3 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white rounded-xl font-medium text-sm transition shadow-lg shadow-blue-500/10 disabled:opacity-50 flex items-center gap-2"
          >
            {isLoading
              ? <Loader2 className="w-4 h-4 animate-spin" />
              : <Send className="w-4 h-4" />
            }
            <span>Ask</span>
          </button>
        </form>
      </div>
    </div>
  );
}

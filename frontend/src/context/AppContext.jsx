import React, { createContext, useContext, useState, useEffect, useRef } from 'react';
import { fetchDocuments, fetchBackendHealth, fetchLLMModels } from '../services/api';

const AppContext = createContext();

export function AppProvider({ children }) {
  const [activeTab, setActiveTab] = useState('chat');
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [pipelineOpen, setPipelineOpen] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [retrievalMode, setRetrievalMode] = useState('advanced_rag');
  const [topK, setTopK] = useState(5);

  const [llmOptions, setLlmOptions] = useState([]);
  const [configuredProviders, setConfiguredProviders] = useState({});
  const [selectedLlm, setSelectedLlm] = useState('auto|');

  const [messages, setMessages] = useState([]);
  const [chatSessions, setChatSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);

  const [activeTrace, setActiveTrace] = useState(null);
  const [selectedCitation, setSelectedCitation] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [backendHealthy, setBackendHealthy] = useState(true);
  const [healthInfo, setHealthInfo] = useState(null);

  const reloadDocuments = async () => {
    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
      setBackendHealthy(true);

      const docExists = docs.some(d => d.id === selectedDocId);
      if (docs.length > 0 && selectedDocId && !docExists) {
        setSelectedDocId(null);
      } else if (docs.length === 0) {
        setSelectedDocId(null);
      }
    } catch (err) {
      console.error('Failed to load documents:', err);
    }
  };

  const startNewChat = () => {
    if (messages.length > 0) {
      const firstUser = messages.find(m => m.sender === 'user');
      const title = (firstUser?.text || 'Chat session').slice(0, 42);
      const id = activeSessionId || `chat_${Date.now()}`;
      setChatSessions((prev) => {
        const filtered = prev.filter(s => s.id !== id);
        return [{ id, title, messages, trace: activeTrace }, ...filtered].slice(0, 15);
      });
    }
    setMessages([]);
    setActiveTrace(null);
    setActiveSessionId(null);
    setActiveTab('chat');
  };

  const loadSession = (sessionId) => {
    const target = chatSessions.find(s => s.id === sessionId);
    if (!target) return;
    if (messages.length > 0 && activeSessionId !== sessionId) {
      const firstUser = messages.find(m => m.sender === 'user');
      const curTitle = (firstUser?.text || 'Chat session').slice(0, 42);
      const curId = activeSessionId || `chat_${Date.now()}`;
      setChatSessions((prev) => {
        const filtered = prev.filter(s => s.id !== curId);
        return [{ id: curId, title: curTitle, messages, trace: activeTrace }, ...filtered].slice(0, 15);
      });
    }
    setMessages(target.messages);
    setActiveTrace(target.trace || null);
    setActiveSessionId(target.id);
    setActiveTab('chat');
  };

  // The mount effect below runs once, but its 15 s health check must call the
  // latest reloadDocuments (it reads the current selectedDocId), not the copy
  // from the first render.
  const reloadDocumentsRef = useRef(reloadDocuments);
  useEffect(() => {
    reloadDocumentsRef.current = reloadDocuments;
  });

  useEffect(() => {
    const reloadDocuments = () => reloadDocumentsRef.current();
    reloadDocuments();
    fetchLLMModels()
      .then((data) => {
        if (data?.models) setLlmOptions(data.models);
        if (data?.configured) setConfiguredProviders(data.configured);
      })
      .catch(() => {});

    const verifyHealth = async () => {
      const data = await fetchBackendHealth();
      if (data) {
        setBackendHealthy(true);
        setHealthInfo(data);
        reloadDocuments();
      } else {
        const retryData = await fetchBackendHealth();
        setBackendHealthy(Boolean(retryData));
        if (retryData) {
          setHealthInfo(retryData);
          reloadDocuments();
        }
      }
    };

    verifyHealth();
    const interval = setInterval(verifyHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  return (
    <AppContext.Provider value={{
      activeTab,
      setActiveTab,
      sidebarOpen,
      setSidebarOpen,
      pipelineOpen,
      setPipelineOpen,
      documents,
      setDocuments,
      reloadDocuments,
      selectedDocId,
      setSelectedDocId,
      retrievalMode,
      setRetrievalMode,
      topK,
      setTopK,
      llmOptions,
      configuredProviders,
      selectedLlm,
      setSelectedLlm,
      messages,
      setMessages,
      chatSessions,
      setChatSessions,
      activeSessionId,
      setActiveSessionId,
      startNewChat,
      loadSession,
      activeTrace,
      setActiveTrace,
      selectedCitation,
      setSelectedCitation,
      isLoading,
      setIsLoading,
      backendHealthy,
      healthInfo
    }}>
      {children}
    </AppContext.Provider>
  );
}

export function useApp() {
  return useContext(AppContext);
}

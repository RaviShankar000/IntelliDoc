import React, { createContext, useContext, useState, useEffect } from 'react';
import { fetchDocuments, checkBackendHealth } from '../services/api';

const AppContext = createContext();

export function AppProvider({ children }) {
  // Only two tabs: chat and documents
  const [activeTab, setActiveTab] = useState('chat');
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  // Always use the best pipeline — labelled simply as "RAG" in the UI
  const retrievalMode = 'advanced_rag';
  const [messages, setMessages] = useState([]);
  const [activeTrace, setActiveTrace] = useState(null);
  const [selectedCitation, setSelectedCitation] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [backendHealthy, setBackendHealthy] = useState(false);

  const reloadDocuments = async () => {
    try {
      const docs = await fetchDocuments();
      setDocuments(docs);

      const docExists = docs.some(d => d.id === selectedDocId);
      if (docs.length > 0 && (!selectedDocId || !docExists)) {
        setSelectedDocId(docs[0].id);
      } else if (docs.length === 0) {
        setSelectedDocId(null);
      }
    } catch (err) {
      console.error('Failed to load documents:', err);
    }
  };

  useEffect(() => {
    reloadDocuments();
    checkBackendHealth().then(setBackendHealthy);
    const interval = setInterval(() => {
      checkBackendHealth().then(setBackendHealthy);
    }, 15000);
    return () => clearInterval(interval);
  }, []);

  return (
    <AppContext.Provider value={{
      activeTab,
      setActiveTab,
      documents,
      setDocuments,
      reloadDocuments,
      selectedDocId,
      setSelectedDocId,
      retrievalMode,
      messages,
      setMessages,
      activeTrace,
      setActiveTrace,
      selectedCitation,
      setSelectedCitation,
      isLoading,
      setIsLoading,
      backendHealthy
    }}>
      {children}
    </AppContext.Provider>
  );
}

export function useApp() {
  return useContext(AppContext);
}

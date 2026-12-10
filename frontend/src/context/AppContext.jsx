import React, { createContext, useContext, useState, useEffect } from 'react';
import { fetchDocuments, checkBackendHealth, fetchLLMModels } from '../services/api';

const AppContext = createContext();

export function AppProvider({ children }) {
  const [activeTab, setActiveTab] = useState('chat');
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [retrievalMode, setRetrievalMode] = useState('advanced_rag');
  const [llmOptions, setLlmOptions] = useState([]);
  const [selectedLlm, setSelectedLlm] = useState('auto|');
  const [messages, setMessages] = useState([]);
  const [activeTrace, setActiveTrace] = useState(null);
  const [selectedCitation, setSelectedCitation] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [backendHealthy, setBackendHealthy] = useState(true);

  const reloadDocuments = async () => {
    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
      setBackendHealthy(true);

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
    fetchLLMModels()
      .then((data) => {
        if (data?.models) setLlmOptions(data.models);
      })
      .catch(() => {});

    const verifyHealth = async () => {
      const isHealthy = await checkBackendHealth();
      if (isHealthy) {
        setBackendHealthy(true);
        reloadDocuments();
      } else {
        const retryHealthy = await checkBackendHealth();
        setBackendHealthy(retryHealthy);
        if (retryHealthy) {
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
      documents,
      setDocuments,
      reloadDocuments,
      selectedDocId,
      setSelectedDocId,
      retrievalMode,
      setRetrievalMode,
      llmOptions,
      selectedLlm,
      setSelectedLlm,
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

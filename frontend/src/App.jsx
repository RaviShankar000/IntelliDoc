import React from 'react';
import { AppProvider, useApp } from './context/AppContext';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import ChatInterface from './components/ChatInterface';
import RetrievalTrace from './components/RetrievalTrace';
import CitationCard from './components/CitationCard';
import DocumentsPage from './pages/DocumentsPage';
import EvaluationPage from './pages/EvaluationPage';

function MainLayout() {
  const { activeTab } = useApp();

  return (
    <div className="flex h-screen bg-[#212121] text-[#ECECEC] overflow-hidden font-sans">
      {/* Left Sidebar */}
      <Sidebar />

      {/* Main Content Workspace */}
      <div className="flex-1 flex flex-col h-screen overflow-hidden min-w-0 bg-[#212121]">
        <Header />

        <main className="flex-1 flex overflow-hidden min-h-0 bg-[#212121]">
          {activeTab === 'chat' && <ChatInterface />}
          {activeTab === 'documents' && <DocumentsPage />}
          {activeTab === 'evaluate' && <EvaluationPage />}

          {/* Right RAG Pipeline Trace Panel */}
          {activeTab === 'chat' && <RetrievalTrace />}
        </main>
      </div>

      {/* Global Citation Inspector Modal */}
      <CitationCard />
    </div>
  );
}

export default function App() {
  return (
    <AppProvider>
      <MainLayout />
    </AppProvider>
  );
}

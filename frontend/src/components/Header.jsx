import React from 'react';
import { useApp } from '../context/AppContext';
import { PanelLeft, PanelRight } from 'lucide-react';

const TAB_LABELS = {
  chat: 'IntelliDoc',
  documents: 'Documents',
  evaluate: 'Evaluation',
};

export default function Header() {
  const {
    activeTab,
    sidebarOpen,
    setSidebarOpen,
    pipelineOpen,
    setPipelineOpen,
    backendHealthy,
    healthInfo,
    configuredProviders,
    selectedLlm,
  } = useApp();

  const resolveLlmLabel = () => {
    if (!backendHealthy) return 'Offline';
    const [selProv, selModel] = (selectedLlm || 'auto|').split('|');
    if (selProv && selProv !== 'auto' && selModel) {
      return `Connected • ${selProv}: ${selModel}`;
    }
    if (configuredProviders?.groq && healthInfo?.groq_model) {
      return `Connected • groq: ${healthInfo.groq_model}`;
    }
    if (configuredProviders?.openrouter && healthInfo?.openrouter_model) {
      return `Connected • openrouter: ${healthInfo.openrouter_model}`;
    }
    return 'Connected • Local Grounded';
  };

  return (
    <header className="h-14 bg-[#0D0D0D] px-4 flex items-center justify-between z-10 shrink-0 select-none">
      {/* Top-Left: Single-Row Toggle + Brand Label */}
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          type="button"
          onClick={() => setSidebarOpen(!sidebarOpen)}
          aria-label={sidebarOpen ? 'Close sidebar' : 'Open sidebar'}
          className="p-1.5 rounded-lg text-[#8E8E8E] hover:text-[#ECECEC] hover:bg-[#212121] transition-colors shrink-0 inline-flex items-center justify-center"
        >
          <PanelLeft className="w-4 h-4" strokeWidth={1.75} />
        </button>
        <span className="font-medium text-sm text-[#ECECEC] truncate whitespace-nowrap">
          {TAB_LABELS[activeTab] || 'IntelliDoc'}
        </span>
      </div>

      {/* Top-Right: Live LLM Badge + Collapsible Pipeline Toggle */}
      <div className="flex items-center gap-2.5">
        <div className="flex items-center gap-2 px-2.5 py-1 rounded-full bg-[#171717] border border-[#262626] text-[11px] text-[#B4B4B4]">
          <span
            className={`w-1.5 h-1.5 rounded-full shrink-0 ${
              backendHealthy ? 'bg-[#10b981]' : 'bg-[#ef4444]'
            }`}
          />
          <span className="truncate max-w-[230px]">{resolveLlmLabel()}</span>
        </div>

        <button
          onClick={() => setPipelineOpen(!pipelineOpen)}
          title="Toggle RAG Pipeline Drawer"
          aria-label="Toggle RAG Pipeline Drawer"
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs border border-[#262626] transition-colors ${
            pipelineOpen
              ? 'bg-[#212121] text-[#ECECEC]'
              : 'bg-[#171717] text-[#B4B4B4] hover:bg-[#212121] hover:text-[#ECECEC]'
          }`}
        >
          <PanelRight className="w-3.5 h-3.5" />
          <span>Pipeline</span>
        </button>
      </div>
    </header>
  );
}

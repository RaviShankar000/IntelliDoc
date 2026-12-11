import React, { useState } from 'react';
import { useApp } from '../context/AppContext';
import { compareRetrievalStrategies } from '../services/api';
import { Loader2, Play, CheckCircle2, AlertTriangle } from 'lucide-react';

const SAMPLE_EVAL_QUERIES = [
  { query: 'What is the annual B.Tech tuition fee for domestic and international students?', type: 'Factual' },
  { query: 'What percentage of attendance do I need to take final exams?', type: 'Paraphrased' },
  { query: 'Who won the FIFA World Cup in 2022?', type: 'Out-of-Dataset' },
];

export default function EvaluationPage() {
  const { selectedLlm } = useApp();
  const [query, setQuery] = useState(SAMPLE_EVAL_QUERIES[0].query);
  const [loading, setLoading] = useState(false);
  const [comparison, setComparison] = useState(null);
  const [error, setError] = useState(null);

  const runComparison = async (qToRun) => {
    const targetQ = (qToRun || query).trim();
    if (!targetQ || loading) return;

    setLoading(true);
    setError(null);
    const [llmProvider, llmModel] = (selectedLlm || 'auto|').split('|');

    try {
      const res = await compareRetrievalStrategies(targetQ, null, {
        llmProvider: llmProvider && llmProvider !== 'auto' ? llmProvider : null,
        llmModel: llmModel || null,
      });
      setComparison(res);
    } catch (err) {
      setError(err.message || 'Evaluation request failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex-1 p-6 bg-[#0D0D0D] overflow-y-auto w-full text-[#ECECEC]">
      <div className="max-w-5xl mx-auto space-y-6">
      <div>
        <h1 className="text-lg font-medium text-[#ECECEC]">Retrieval & Answer Quality Evaluation</h1>
        <p className="text-xs text-[#8E8E8E] mt-0.5">
          Compare Basic Vector RAG, Advanced Hybrid RAG (Vector + BM25 + Rerank), and multi-step Agentic RAG side-by-side.
        </p>
      </div>

      {/* Query Runner */}
      <div className="p-4 bg-[#171717] border border-[#424242] rounded-xl space-y-3">
        <div className="flex flex-wrap gap-2">
          {SAMPLE_EVAL_QUERIES.map((item) => (
            <button
              key={item.query}
              onClick={() => {
                setQuery(item.query);
                runComparison(item.query);
              }}
              className="text-[11px] px-2.5 py-1 rounded bg-[#212121] hover:bg-[#2A2A2A] border border-[#383838] text-[#B4B4B4] hover:text-[#ECECEC] transition-colors"
            >
              [{item.type}] {item.query}
            </button>
          ))}
        </div>

        <form
          onSubmit={(e) => { e.preventDefault(); runComparison(); }}
          className="flex gap-2"
        >
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter a factual, paraphrased, or out-of-dataset test question..."
            className="flex-1 bg-[#212121] border border-[#424242] rounded-lg px-3 py-2 text-xs text-[#ECECEC] focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="px-4 py-2 bg-[#FFFFFF] hover:bg-[#E5E5E5] disabled:bg-[#424242] text-[#171717] disabled:text-[#8E8E8E] rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors"
          >
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            <span>{loading ? 'Comparing...' : 'Compare Strategies'}</span>
          </button>
        </form>

        {error && <p className="text-xs text-[#ef4444]">{error}</p>}
      </div>

      {/* Results Grid */}
      {comparison && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {comparison.results.map((r) => {
            const topSim = r.citations?.[0]?.similarity_score;
            const isInsufficient = r.grounding_status.toLowerCase().includes('insufficient');
            return (
              <div
                key={r.mode}
                className="bg-[#171717] border border-[#424242] rounded-xl p-4 flex flex-col justify-between space-y-3"
              >
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-xs font-medium text-[#ECECEC]">{r.mode_label}</h3>
                    <span className="text-[11px] text-[#8E8E8E] shrink-0">{r.latency_ms} ms</span>
                  </div>

                  <div className="flex flex-wrap gap-1.5 text-[10px]">
                    <span className={`px-2 py-0.5 rounded flex items-center gap-1 ${
                      isInsufficient
                        ? 'bg-[#f59e0b]/15 text-[#f59e0b]'
                        : 'bg-[#10b981]/15 text-[#10b981]'
                    }`}>
                      {isInsufficient ? <AlertTriangle className="w-3 h-3" /> : <CheckCircle2 className="w-3 h-3" />}
                      {r.grounding_status}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-[#212121] border border-[#383838] text-[#B4B4B4]">
                      Chunks: {r.retrieved_chunk_count}
                    </span>
                    {topSim !== null && topSim !== undefined && (
                      <span className="px-2 py-0.5 rounded bg-[#212121] border border-[#383838] text-[#10b981]">
                        Top Sim: {(topSim * 100).toFixed(1)}%
                      </span>
                    )}
                  </div>

                  <div className="p-3 bg-[#212121] border border-[#303030] rounded-lg text-xs text-[#ECECEC] whitespace-pre-wrap leading-relaxed max-h-56 overflow-y-auto">
                    {r.answer}
                  </div>
                </div>

                {r.citations?.length > 0 && (
                  <div className="text-[11px] text-[#8E8E8E] border-t border-[#303030] pt-2">
                    Citations: {r.citations.map((c) => `[${c.citation_id}] ${c.document_name} (${c.row_data ? `Row ${c.page_number}` : `p.${c.page_number}`})`).join(', ')}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
      </div>
    </div>
  );
}

import React, { useState, useEffect } from 'react';
import { X, Sparkles, TrendingUp, Compass, ArrowRight, ShieldCheck, Zap, Layers, RefreshCw } from 'lucide-react';

export default function RecommenderModal({
  isOpen,
  onClose,
  activeSymbol,
  onSelectAsset,
  symbols = []
}) {
  const [targetSymbol, setTargetSymbol] = useState(activeSymbol || 'XAUUSD');
  const [recommendData, setRecommendData] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (activeSymbol) setTargetSymbol(activeSymbol);
  }, [activeSymbol]);

  useEffect(() => {
    if (!isOpen) return;
    fetchRecommendations(targetSymbol);
  }, [isOpen, targetSymbol]);

  const fetchRecommendations = async (symbol) => {
    setLoading(true);
    try {
      const res = await fetch(`/api/recommend?target=${symbol}`);
      if (res.ok) {
        const json = await res.json();
        setRecommendData(json);
      }
    } catch (err) {
      console.error('Failed to fetch recommendations:', err);
    } finally {
      setLoading(false);
    }
  };

  if (!isOpen) return null;

  const topRecs = recommendData?.recommendations?.top_recommendations || [];
  const marketOpps = recommendData?.market_wide_opportunities || [];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-md p-4">
      <div className="relative w-full max-w-4xl max-h-[85vh] glass-panel-glow rounded-2xl border border-cyan-500/30 overflow-hidden flex flex-col shadow-2xl">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/60">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center shadow-md shadow-cyan-500/40">
              <Sparkles className="w-5 h-5 text-white" />
            </div>
            <div>
              <h2 className="font-orbitron font-bold text-base text-white flex items-center gap-2">
                AI QUANT ASSET RECOMMENDER & PAIRING RADAR
              </h2>
              <p className="text-xs text-slate-400 font-mono">Cross-Asset Cointegration, Lead-Lag Flow & Opportunity Scanner</p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={() => fetchRecommendations(targetSymbol)}
              disabled={loading}
              title="Refresh Scanner"
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-all border border-slate-700"
            >
              <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin text-cyan-400' : ''}`} />
            </button>
            <button
              onClick={onClose}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white transition-all border border-slate-700"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Content Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {/* Target Asset Selector Toolbar */}
          <div className="flex items-center justify-between bg-slate-900/80 p-3.5 rounded-xl border border-slate-800">
            <div className="flex items-center gap-2 font-mono text-xs text-slate-300">
              <span>SCAN TARGET ASSET:</span>
              <div className="flex items-center gap-1.5">
                {symbols.map((sym) => (
                  <button
                    key={sym}
                    onClick={() => {
                      setTargetSymbol(sym);
                      onSelectAsset && onSelectAsset(sym);
                    }}
                    className={`px-3 py-1.5 rounded-lg font-bold transition-all ${
                      targetSymbol === sym
                        ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/30'
                        : 'bg-slate-800/80 text-slate-400 hover:text-white hover:bg-slate-700'
                    }`}
                  >
                    {sym}
                  </button>
                ))}
              </div>
            </div>

            <span className="text-[11px] font-mono px-2.5 py-1 rounded bg-amber-500/20 text-amber-400 border border-amber-500/40">
              Active: {targetSymbol}
            </span>
          </div>

          {/* Section 1: Top Recommended Pairings for Target Asset */}
          <div>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-xs font-orbitron font-bold text-slate-200 flex items-center gap-2">
                <Compass className="w-4 h-4 text-cyan-400" />
                TOP QUANT PAIRING MATCHES FOR <span className="text-cyan-400">{targetSymbol}</span>
              </h3>
              <span className="text-[10px] font-mono text-slate-500">Scanned against Market Watch</span>
            </div>

            {loading ? (
              <div className="py-12 text-center font-mono text-xs text-slate-400 flex flex-col items-center gap-2">
                <RefreshCw className="w-6 h-6 text-cyan-400 animate-spin" />
                Scanning Market Watch Cointegration & Lead-Lag Matrices...
              </div>
            ) : topRecs.length > 0 ? (
              <div className="grid grid-cols-1 gap-2.5">
                {topRecs.map((rec, idx) => (
                  <div
                    key={rec.recommended_symbol}
                    className="glass-panel p-4 rounded-xl border border-slate-800/90 hover:border-cyan-500/40 transition-all flex items-center justify-between gap-4"
                  >
                    {/* Left Rank & Asset */}
                    <div className="flex items-center gap-3.5 min-w-[180px]">
                      <div className="w-7 h-7 rounded-lg bg-slate-900 border border-slate-800 flex items-center justify-center font-bold text-xs font-mono text-cyan-400">
                        #{idx + 1}
                      </div>
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="font-orbitron font-bold text-sm text-white">
                            {rec.target_symbol} / {rec.recommended_symbol}
                          </span>
                        </div>
                        <span className="text-[10px] text-slate-400 font-mono block">
                          {rec.category}
                        </span>
                      </div>
                    </div>

                    {/* Score Bar */}
                    <div className="w-36 flex flex-col gap-1">
                      <div className="flex justify-between text-[10px] font-mono">
                        <span className="text-slate-400">AFFINITY</span>
                        <span className="text-cyan-400 font-bold">{rec.affinity_score}%</span>
                      </div>
                      <div className="w-full h-1.5 bg-slate-900 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-gradient-to-r from-cyan-500 to-indigo-500"
                          style={{ width: `${rec.affinity_score}%` }}
                        />
                      </div>
                    </div>

                    {/* Stats Metrics */}
                    <div className="grid grid-cols-3 gap-3 text-[11px] font-mono text-right">
                      <div>
                        <span className="text-[9px] text-slate-500 block">ADF P-VAL</span>
                        <span className={`font-bold ${rec.adf_pvalue <= 0.05 ? 'text-emerald-400' : 'text-slate-300'}`}>
                          {rec.adf_pvalue}
                        </span>
                      </div>
                      <div>
                        <span className="text-[9px] text-slate-500 block">HALF-LIFE</span>
                        <span className="text-purple-400 font-bold">{rec.half_life_bars}b</span>
                      </div>
                      <div>
                        <span className="text-[9px] text-slate-500 block">Z-SCORE</span>
                        <span className={`font-bold ${Math.abs(rec.current_z_score) >= 1.5 ? 'text-amber-400' : 'text-slate-300'}`}>
                          {rec.current_z_score > 0 ? '+' : ''}{rec.current_z_score}σ
                        </span>
                      </div>
                    </div>

                    {/* Action Button */}
                    <button
                      onClick={() => {
                        onSelectAsset && onSelectAsset(rec.recommended_symbol);
                        onClose();
                      }}
                      className="px-3.5 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold font-orbitron text-[11px] flex items-center gap-1.5 transition-all shadow-md shadow-cyan-500/20 active:scale-95 whitespace-nowrap"
                    >
                      <span>SELECT</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <div className="py-8 text-center text-xs text-slate-500 font-mono">No matching pairs found.</div>
            )}
          </div>

          {/* Section 2: Market-Wide Top Opportunity Radar */}
          <div className="pt-3 border-t border-slate-800">
            <h3 className="text-xs font-orbitron font-bold text-slate-200 flex items-center gap-2 mb-3">
              <TrendingUp className="w-4 h-4 text-emerald-400" />
              MARKET-WIDE TOP OPPORTUNITY RADAR (ALL ASSETS)
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {marketOpps.map((opp, idx) => (
                <div key={opp.pair} className="glass-panel p-3.5 rounded-xl border border-slate-800 flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <span className="text-xs font-bold font-mono text-emerald-400">#{idx + 1}</span>
                    <div>
                      <span className="font-orbitron font-bold text-xs text-white block">{opp.pair}</span>
                      <span className="text-[10px] font-mono text-slate-400">{opp.signal}</span>
                    </div>
                  </div>

                  <div className="text-right font-mono text-xs">
                    <span className="text-emerald-400 font-bold block">{opp.score} pts</span>
                    <span className="text-[10px] text-slate-500">Z: {opp.z_score}σ | HL: {opp.half_life}b</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

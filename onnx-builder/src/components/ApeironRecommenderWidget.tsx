import React, { useState, useEffect } from 'react';
import { Compass, RefreshCw, ArrowRight, TrendingUp, Sparkles } from 'lucide-react';

interface RecommendationItem {
  target_symbol: string;
  recommended_symbol: string;
  affinity_score: number;
  category: string;
  recommended_action: string;
  adf_pvalue: number;
  half_life_bars: number;
  current_z_score: number;
  dynamic_beta: number;
  correlation: number;
}

interface MarketOppItem {
  pair: string;
  score: number;
  z_score: number;
  half_life: number;
  signal: string;
}

interface ApeironRecommenderWidgetProps {
  activeSymbol: string;
  onSelectSymbol: (symbol: string) => void;
  symbols: string[];
}

export const ApeironRecommenderWidget: React.FC<ApeironRecommenderWidgetProps> = ({
  activeSymbol,
  onSelectSymbol,
  symbols
}) => {
  const [target, setTarget] = useState(activeSymbol || 'XAUUSD');
  const [loading, setLoading] = useState(false);
  const [topRecs, setTopRecs] = useState<RecommendationItem[]>([]);
  const [marketOpps, setMarketOpps] = useState<MarketOppItem[]>([]);

  useEffect(() => {
    if (activeSymbol) setTarget(activeSymbol);
  }, [activeSymbol]);

  useEffect(() => {
    fetchRecommendations(target);
  }, [target]);

  const fetchRecommendations = async (sym: string) => {
    setLoading(true);
    try {
      const res = await fetch(`/api/recommend?target=${sym}`);
      if (res.ok) {
        const json = await res.json();
        setTopRecs(json?.recommendations?.top_recommendations || []);
        setMarketOpps(json?.market_wide_opportunities || []);
      }
    } catch (err) {
      console.error('Recommender fetch error:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Target Asset Selector Toolbar */}
      <div className="p-4 rounded-2xl bg-[#03091e]/80 border border-sky-500/20 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-tr from-amber-500 to-orange-600 flex items-center justify-center shadow-md shadow-amber-500/30">
            <Sparkles className="w-4 h-4 text-white" />
          </div>
          <div>
            <span className="text-xs font-mono text-slate-400 block">CURRENT SCAN TARGET</span>
            <span className="font-extrabold text-base text-white">{target}</span>
          </div>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          {symbols.map((sym) => (
            <button
              key={sym}
              onClick={() => {
                setTarget(sym);
                onSelectSymbol(sym);
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition-all ${
                target === sym
                  ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/30'
                  : 'bg-slate-900/80 text-slate-400 hover:text-white hover:bg-slate-800'
              }`}
            >
              {sym}
            </button>
          ))}
          <button
            onClick={() => fetchRecommendations(target)}
            disabled={loading}
            className="p-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-slate-400 hover:text-white border border-slate-800"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-cyan-400' : ''}`} />
          </button>
        </div>
      </div>

      {/* Section 1: Ranked Pairing Matches */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-extrabold text-white flex items-center gap-2">
            <Compass className="w-4 h-4 text-cyan-400" />
            TOP QUANT PAIRING MATCHES FOR <span className="text-cyan-400">{target}</span>
          </h3>
          <span className="text-[11px] font-mono text-slate-400">Multi-Factor Affinity Model</span>
        </div>

        {loading ? (
          <div className="py-12 text-center font-mono text-xs text-slate-400 flex flex-col items-center gap-2">
            <RefreshCw className="w-6 h-6 text-cyan-400 animate-spin" />
            Scanning MT5 Market Watch Cointegration & Lead-Lag Matrices...
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3">
            {topRecs.map((rec, idx) => (
              <div
                key={rec.recommended_symbol}
                className="p-4 rounded-xl bg-[#03091e]/60 border border-sky-500/15 hover:border-cyan-400/40 transition-all flex flex-wrap items-center justify-between gap-4"
              >
                <div className="flex items-center gap-3 min-w-[200px]">
                  <span className="w-6 h-6 rounded-md bg-slate-900 border border-slate-800 flex items-center justify-center font-mono font-bold text-xs text-cyan-400">
                    #{idx + 1}
                  </span>
                  <div>
                    <span className="font-extrabold text-sm text-white block">
                      {rec.target_symbol} / {rec.recommended_symbol}
                    </span>
                    <span className="text-[10px] text-slate-400 font-mono">{rec.category}</span>
                  </div>
                </div>

                {/* Affinity Score Bar */}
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

                {/* Metrics */}
                <div className="grid grid-cols-3 gap-3 text-right font-mono text-xs">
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
                  onClick={() => onSelectSymbol(rec.recommended_symbol)}
                  className="px-3.5 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold font-mono text-xs flex items-center gap-1.5 transition-all shadow-md shadow-cyan-500/20 active:scale-95"
                >
                  <span>TRADE SPREAD</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Section 2: Market-Wide Top Opportunities */}
      <div className="p-5 rounded-2xl bg-[#03091e]/60 border border-sky-500/20 space-y-3">
        <h3 className="text-xs font-mono font-bold text-slate-300 flex items-center gap-2">
          <TrendingUp className="w-4 h-4 text-emerald-400" />
          MARKET-WIDE TOP OPPORTUNITY RADAR (ACROSS ALL SYMBOLS)
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {marketOpps.map((opp, i) => (
            <div key={opp.pair} className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <span className="text-xs font-bold font-mono text-emerald-400">#{i + 1}</span>
                <div>
                  <span className="font-extrabold text-xs text-white block">{opp.pair}</span>
                  <span className="text-[10px] font-mono text-slate-400">{opp.signal}</span>
                </div>
              </div>
              <div className="text-right font-mono text-xs">
                <span className="text-emerald-400 font-bold block">{opp.score} pts</span>
                <span className="text-[10px] text-slate-500">Z: {opp.z_score}σ</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

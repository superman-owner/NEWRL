import React from 'react';
import { Activity, ShieldAlert, Network, Layers, TrendingUp, Zap, Radio, Gauge, Power, DollarSign, AlertOctagon, Sparkles, ChevronDown } from 'lucide-react';

export default function TelemetryPanels({
  mode,
  setMode,
  currentBar,
  metadata,
  topology,
  bars,
  currentIndex,
  liveData,
  onSendCommand,
  onOpenRecommender,
  activeSymbol,
  onSelectSymbol,
  symbols = ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF"]
}) {
  if (!currentBar) return null;

  const { regime, statarb, risk, pnl, phase_space } = currentBar;
  const isLive = liveData?.connected || false;
  const isSwapFree = liveData?.telemetry?.is_swap_free ?? false;
  const isAutoTrading = liveData?.telemetry?.is_auto_trading ?? false;
  const currentActive = activeSymbol || liveData?.active_target_symbol || 'XAUUSD';

  const regimeName =
    regime.dominant === 0 ? 'BULL REGIME (LOW VOL)' :
    regime.dominant === 1 ? 'BEAR REGIME (HIGH VOL)' :
    'SIDEWAYS / CHOP (MEAN REVERTING)';

  const regimeColor =
    regime.dominant === 0 ? 'text-emerald-400 border-emerald-500/30 bg-emerald-950/30' :
    regime.dominant === 1 ? 'text-rose-400 border-rose-500/30 bg-rose-950/30' :
    'text-purple-400 border-purple-500/30 bg-purple-950/30';

  return (
    <>
      {/* 1. TOP NAVIGATION & COMMAND BAR */}
      <header className="absolute top-4 left-4 right-4 h-16 glass-panel rounded-xl px-6 flex items-center justify-between border border-cyan-500/20 shadow-2xl z-20">
        <div className="flex items-center gap-4">
          <div className="w-10 h-10 rounded-lg bg-gradient-to-tr from-cyan-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-500/30">
            <Zap className="w-6 h-6 text-white animate-pulse" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="font-orbitron font-bold text-lg tracking-wider text-white flex items-center gap-2">
                PROJECT APEIRON <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-400 border border-cyan-500/40">3D COCKPIT</span>
              </h1>
              {isLive ? (
                <span className="flex items-center gap-1 text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/40 animate-pulse">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" /> MT5 LIVE
                </span>
              ) : (
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 border border-slate-700">
                  SIMULATOR
                </span>
              )}
            </div>
            <p className="text-xs text-slate-400 font-mono">Next-Gen Quantitative Engine | Enterprise v2.0</p>
          </div>
        </div>

        {/* Asset Selector & AI Recommender Button */}
        <div className="flex items-center gap-2 bg-slate-900/90 p-1.5 rounded-lg border border-slate-800">
          <div className="relative flex items-center">
            <select
              value={currentActive}
              onChange={(e) => onSelectSymbol && onSelectSymbol(e.target.value)}
              className="bg-slate-800 hover:bg-slate-700 text-cyan-400 font-bold font-orbitron text-xs px-3 py-1.5 rounded-md appearance-none cursor-pointer pr-8 border border-slate-700 focus:outline-none focus:border-cyan-500"
            >
              {symbols.map((sym) => (
                <option key={sym} value={sym} className="bg-slate-900 text-white">
                  {sym}
                </option>
              ))}
            </select>
            <ChevronDown className="w-3.5 h-3.5 text-cyan-400 absolute right-2.5 pointer-events-none" />
          </div>

          <button
            onClick={onOpenRecommender}
            className="px-3 py-1.5 rounded-md bg-gradient-to-r from-amber-500 to-orange-600 hover:from-amber-400 hover:to-orange-500 text-slate-950 font-bold font-orbitron text-xs flex items-center gap-1.5 shadow-md shadow-amber-500/30 transition-all active:scale-95 whitespace-nowrap"
          >
            <Sparkles className="w-3.5 h-3.5 fill-current" />
            AI RECOMMENDER
          </button>
        </div>

        {/* 3D Mode Switcher */}
        <div className="flex items-center gap-1 bg-slate-900/80 p-1.5 rounded-lg border border-slate-800">
          <button
            onClick={() => setMode('network')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold font-orbitron transition-all flex items-center gap-1.5 ${
              mode === 'network'
                ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/40'
                : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <Network className="w-3.5 h-3.5" />
            Network 3D
          </button>
          <button
            onClick={() => setMode('regime')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold font-orbitron transition-all flex items-center gap-1.5 ${
              mode === 'regime'
                ? 'bg-emerald-500 text-slate-950 shadow-md shadow-emerald-500/40'
                : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            Regime 3D
          </button>
          <button
            onClick={() => setMode('statarb')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold font-orbitron transition-all flex items-center gap-1.5 ${
              mode === 'statarb'
                ? 'bg-amber-500 text-slate-950 shadow-md shadow-amber-500/40'
                : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <Gauge className="w-3.5 h-3.5" />
            StatArb 3D
          </button>
          <button
            onClick={() => setMode('risk')}
            className={`px-3 py-1.5 rounded-md text-xs font-semibold font-orbitron transition-all flex items-center gap-1.5 ${
              mode === 'risk'
                ? 'bg-purple-500 text-slate-950 shadow-md shadow-purple-500/40'
                : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            Risk 3D
          </button>
        </div>

        {/* Enterprise Command Action Switches */}
        <div className="flex items-center gap-3 font-mono text-xs">
          {/* Swap-Free Toggle */}
          <button
            onClick={() => onSendCommand && onSendCommand('TOGGLE_SWAP_FREE')}
            title="Toggle Swap-Free Account Mode"
            className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-bold transition-all flex items-center gap-1.5 ${
              isSwapFree
                ? 'bg-emerald-950/40 text-emerald-400 border-emerald-500/50 shadow-sm shadow-emerald-500/30'
                : 'bg-slate-900/80 text-slate-400 border-slate-800 hover:text-slate-300'
            }`}
          >
            <DollarSign className="w-3.5 h-3.5" />
            {isSwapFree ? 'SWAP-FREE (ON)' : 'SWAP (STANDARD)'}
          </button>

          {/* Auto-Trading Bot Switch */}
          <button
            onClick={() => onSendCommand && onSendCommand('TOGGLE_AUTO_TRADER')}
            title="Toggle Live Autonomous Trading Daemon"
            className={`px-3 py-1.5 rounded-lg border text-[11px] font-bold font-orbitron transition-all flex items-center gap-1.5 ${
              isAutoTrading
                ? 'bg-cyan-500 text-slate-950 border-cyan-400 shadow-md shadow-cyan-500/40'
                : 'bg-slate-900/80 text-slate-400 border-slate-800 hover:text-white'
            }`}
          >
            <Power className="w-3.5 h-3.5" />
            {isAutoTrading ? 'AUTO-BOT ON' : 'AUTO-BOT OFF'}
          </button>

          {/* Emergency Kill-Switch */}
          <button
            onClick={() => {
              if (window.confirm('EMERGENCY: Close all open positions immediately?')) {
                onSendCommand && onSendCommand('EMERGENCY_CLOSE');
              }
            }}
            title="Emergency Kill-Switch: Liquidate all MT5 positions"
            className="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-bold font-orbitron text-[11px] flex items-center gap-1.5 shadow-md shadow-rose-600/40 active:scale-95 transition-all"
          >
            <AlertOctagon className="w-3.5 h-3.5" />
            KILL-SWITCH
          </button>
        </div>
      </header>

      {/* 2. LEFT TELEMETRY PANEL: REGIME & ADAPTIVE KALMAN */}
      <aside className="absolute top-24 left-4 w-80 flex flex-col gap-3.5 z-10 pointer-events-auto">
        {/* Phase 1: Meta-Regime Telemetry */}
        <div className="glass-panel p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between mb-3 border-b border-slate-800/80 pb-2">
            <span className="text-xs font-orbitron font-bold text-slate-300 flex items-center gap-2">
              <Activity className="w-4 h-4 text-cyan-400" />
              HMM META-CONTROLLER
            </span>
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
          </div>

          <div className={`px-2.5 py-1.5 rounded-lg border text-center font-bold text-xs mb-3 ${regimeColor}`}>
            {regimeName}
          </div>

          <div className="space-y-2 text-xs font-mono">
            <div>
              <div className="flex justify-between text-slate-400 mb-1">
                <span>P(Bull Trend - State 0)</span>
                <span className="text-emerald-400 font-bold">{(regime.p_bull * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full h-1.5 bg-slate-900 rounded-full overflow-hidden">
                <div className="h-full bg-emerald-500 transition-all duration-300" style={{ width: `${regime.p_bull * 100}%` }} />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-slate-400 mb-1">
                <span>P(Bear Trend - State 1)</span>
                <span className="text-rose-400 font-bold">{(regime.p_bear * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full h-1.5 bg-slate-900 rounded-full overflow-hidden">
                <div className="h-full bg-rose-500 transition-all duration-300" style={{ width: `${regime.p_bear * 100}%` }} />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-slate-400 mb-1">
                <span>P(Chop / Sideways - State 2)</span>
                <span className="text-purple-400 font-bold">{(regime.p_chop * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full h-1.5 bg-slate-900 rounded-full overflow-hidden">
                <div className="h-full bg-purple-500 transition-all duration-300" style={{ width: `${regime.p_chop * 100}%` }} />
              </div>
            </div>
          </div>
        </div>

        {/* Phase 2: Sage-Husa Adaptive Kalman & OU StatArb */}
        <div className="glass-panel p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between mb-3 border-b border-slate-800/80 pb-2">
            <span className="text-xs font-orbitron font-bold text-slate-300 flex items-center gap-2">
              <Gauge className="w-4 h-4 text-amber-400" />
              SAGE-HUSA ADAPTIVE KALMAN
            </span>
            <span className="text-[10px] text-cyan-400 font-mono">{currentActive} PAIR</span>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs font-mono mb-3">
            <div className="bg-slate-900/80 p-2 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 block">ADAPTIVE BETA (\beta_t)</span>
              <span className="text-cyan-400 font-bold text-sm">
                {liveData?.telemetry?.adaptive_beta ? liveData.telemetry.adaptive_beta.toFixed(4) : statarb.kalman_beta.toFixed(4)}
              </span>
            </div>
            <div className="bg-slate-900/80 p-2 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 block">OU Z-SCORE</span>
              <span className={`font-bold text-sm ${Math.abs(statarb.z_score) >= 1.5 ? 'text-amber-400' : 'text-slate-300'}`}>
                {liveData?.telemetry?.z_score ? liveData.telemetry.z_score.toFixed(2) : statarb.z_score.toFixed(2)} \sigma
              </span>
            </div>
            <div className="bg-slate-900/80 p-2 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 block">HALF-LIFE (\tau_1/2)</span>
              <span className="text-purple-400 font-bold">{statarb.half_life} bars</span>
            </div>
            <div className="bg-slate-900/80 p-2 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 block">ACTION SIGNAL</span>
              <span className={`font-bold text-xs ${statarb.signal > 0 ? 'text-emerald-400' : (statarb.signal < 0 ? 'text-rose-400' : 'text-slate-500')}`}>
                {statarb.signal > 0 ? '🟢 LONG SPREAD' : (statarb.signal < 0 ? '🔴 SHORT SPREAD' : '⚪ FLAT')}
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* 3. RIGHT TELEMETRY PANEL: TOPOLOGY & LIVE ACCOUNT */}
      <aside className="absolute top-24 right-4 w-80 flex flex-col gap-3.5 z-10 pointer-events-auto">
        {/* Phase 4: Network Topology HUD */}
        <div className="glass-panel p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between mb-3 border-b border-slate-800/80 pb-2">
            <span className="text-xs font-orbitron font-bold text-slate-300 flex items-center gap-2">
              <Network className="w-4 h-4 text-cyan-400" />
              TOPOLOGY & FLOW
            </span>
            <span className="text-[10px] font-mono text-cyan-400">NTL: {metadata?.normalized_tree_length}</span>
          </div>

          <div className="space-y-2 text-xs font-mono">
            <div className="flex justify-between items-center bg-slate-900/80 p-2 rounded-lg border border-slate-800">
              <span className="text-slate-400">Systemic Risk Hub:</span>
              <span className="text-amber-400 font-bold">⭐ {metadata?.hub_asset}</span>
            </div>
            <div className="flex justify-between items-center bg-slate-900/80 p-2 rounded-lg border border-slate-800">
              <span className="text-slate-400">Lead-Lag Driver:</span>
              <span className="text-emerald-400 font-bold">👑 {metadata?.leader_asset}</span>
            </div>
            <div className="flex justify-between items-center bg-slate-900/80 p-2 rounded-lg border border-slate-800">
              <span className="text-slate-400">Market Fragility (MFI):</span>
              <span className="text-cyan-400 font-bold">
                {liveData?.telemetry?.mfi ? liveData.telemetry.mfi : risk.mfi}%
              </span>
            </div>
          </div>
        </div>

        {/* Live MT5 Positions & Risk */}
        <div className="glass-panel p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between mb-3 border-b border-slate-800/80 pb-2">
            <span className="text-xs font-orbitron font-bold text-slate-300 flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-purple-400" />
              MT5 ACCOUNT & RISK
            </span>
            <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 font-bold font-mono">
              {liveData?.account ? `$${liveData.account.equity.toLocaleString()}` : risk.circuit_breaker}
            </span>
          </div>

          {/* Open Positions List */}
          {liveData?.open_positions && liveData.open_positions.length > 0 ? (
            <div className="space-y-1.5 text-xs font-mono max-h-28 overflow-y-auto pr-1">
              <span className="text-[10px] text-slate-500 block mb-1">LIVE POSITIONS ({liveData.open_positions.length}):</span>
              {liveData.open_positions.map((pos) => (
                <div key={pos.ticket} className="flex justify-between items-center bg-slate-900/60 px-2 py-1 rounded border border-slate-800">
                  <span className="text-cyan-400 font-bold">{pos.symbol} ({pos.type})</span>
                  <span className={pos.profit >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                    ${pos.profit.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-xs font-mono space-y-1.5">
              <span className="text-[10px] text-slate-500 block mb-1">HRP PORTFOLIO ALLOCATION:</span>
              {topology?.hrp_weights && Object.entries(topology.hrp_weights).slice(0, 4).map(([sym, w]) => (
                <div key={sym} className="flex justify-between items-center">
                  <span className="text-slate-400">{sym}</span>
                  <span className="text-purple-400 font-semibold">{(w * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Real-time Mini Equity Sparkline */}
        <div className="glass-panel p-3.5 rounded-xl border border-slate-800">
          <div className="flex justify-between items-center mb-2">
            <span className="text-[10px] font-orbitron text-slate-400">EQUITY TRAJECTORY</span>
            <span className="text-[10px] font-mono text-cyan-400">
              ${liveData?.account?.equity ? liveData.account.equity.toLocaleString() : pnl.strat_equity.toLocaleString()}
            </span>
          </div>
          <svg className="w-full h-12 overflow-visible" viewBox="0 0 200 40">
            {(() => {
              const slice = bars.slice(Math.max(0, currentIndex - 40), currentIndex + 1);
              if (slice.length < 2) return null;
              const minEq = Math.min(...slice.map((b) => b.pnl.strat_equity));
              const maxEq = Math.max(...slice.map((b) => b.pnl.strat_equity)) + 1;
              const points = slice
                .map((b, i) => {
                  const x = (i / (slice.length - 1)) * 200;
                  const y = 35 - ((b.pnl.strat_equity - minEq) / (maxEq - minEq)) * 30;
                  return `${x},${y}`;
                })
                .join(' ');
              return (
                <>
                  <polyline fill="none" stroke="#06b6d4" strokeWidth="2" points={points} />
                  <circle
                    cx="200"
                    cy={35 - ((currentBar.pnl.strat_equity - minEq) / (maxEq - minEq)) * 30}
                    r="3"
                    fill="#38bdf8"
                  />
                </>
              );
            })()}
          </svg>
        </div>
      </aside>
    </>
  );
}

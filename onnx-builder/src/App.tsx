import React, { useState, useEffect } from 'react';
import { 
  Home, 
  Zap, 
  Calendar, 
  BarChart2, 
  Star, 
  Moon, 
  Wallet, 
  ArrowUpRight, 
  Clock, 
  Mic, 
  Send, 
  Sparkles,
  TrendingUp,
  Award,
  ChevronDown
} from 'lucide-react';

export const App: React.FC = () => {
  // Navigation View: 'dashboard' | 'signal_feed'
  const [currentView, setCurrentView] = useState<'dashboard' | 'signal_feed'>('dashboard');
  const [filterCategory, setFilterCategory] = useState<string>('All');

  // AI Chat Input & Prompt State
  const [chatInput, setChatInput] = useState<string>('');
  const [chatResponse, setChatResponse] = useState<string>(
    'Bitcoin (BTC/USD) is bullish due to a confluence of 118.2K liquidity sweeps, strong Spot ETF net inflows (+$480M today), and an RSI divergence on the 15m/1H charts breaking out above the 117,600 pivot support.'
  );

  // Live MT5 / Backend Telemetry
  const [liveData, setLiveData] = useState<any>(null);

  useEffect(() => {
    const fetchLive = async () => {
      try {
        const res = await fetch('/api/live');
        if (res.ok) {
          const json = await res.json();
          setLiveData(json);
        }
      } catch (err) {}
    };

    fetchLive();
    const interval = setInterval(fetchLive, 3000);
    return () => clearInterval(interval);
  }, []);

  const handlePromptClick = (promptText: string) => {
    setChatInput(promptText);
    if (promptText.includes('BTC')) {
      setChatResponse(
        'Bitcoin (BTC/USD) is bullish due to a confluence of 118.2K liquidity sweeps, strong Spot ETF net inflows (+$480M today), and an RSI divergence on the 15m/1H charts breaking out above the 117,600 pivot support.'
      );
    } else if (promptText.includes('XAU') || promptText.includes('Gold')) {
      setChatResponse(
        'Gold (XAU/USD) is executing an intraday Range Reversal after bouncing off the $3,389 support level. Kalman hedge ratio against USD pairs indicates a +2.4σ statistical mispricing reverting towards $3,428.'
      );
    } else if (promptText.includes('NAS100')) {
      setChatResponse(
        'NAS100 (Nasdaq) has triggered a Momentum Breakout past 19,840 driven by tech earnings revisions and institutional order flow with target profit at 20,120.'
      );
    }
  };

  const handleChatSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!chatInput.trim()) return;
    setChatResponse(
      `Signal AI Analysis: For "${chatInput}", real-time orderflow indicates a 84.6% confluence on the M5/M15 timeframe with low structural market fragility.`
    );
  };

  // Signal Feed Cards Dataset
  const signalFeedData = [
    {
      id: 1,
      symbol: 'BTC/USD',
      type: 'BUY',
      strategy: 'Momentum Breakout',
      time: '5min',
      entry: '118,250',
      tp: '120,100',
      sl: '117,600',
      progress: 87,
      winRate: 92,
      risk: '1%',
      status: 'RUNNING',
      icon: 'B',
      iconBg: 'bg-[#533918] text-[#f59e0b]'
    },
    {
      id: 2,
      symbol: 'XAU/USD',
      type: 'BUY',
      strategy: 'Range Reversal',
      time: '10min',
      entry: '3,402.5',
      tp: '3,428',
      sl: '3,389',
      progress: 41,
      winRate: 87,
      risk: '0.8%',
      status: 'RUNNING',
      icon: 'T',
      iconBg: 'bg-[#153e3b] text-[#14b8a6]'
    },
    {
      id: 3,
      symbol: 'EUR/USD',
      type: 'BUY',
      strategy: 'Trend Continuation',
      time: '20min',
      entry: '1.086',
      tp: '1.08',
      sl: '1.09',
      progress: 22,
      winRate: 78,
      risk: '1.2%',
      status: 'RUNNING',
      icon: 'B',
      iconBg: 'bg-[#533918] text-[#f59e0b]'
    },
    {
      id: 4,
      symbol: 'ETH/USD',
      type: 'BUY',
      strategy: 'AI Pattern Recognition',
      time: '22min',
      entry: '4,310',
      tp: '4,520',
      sl: '4,210',
      progress: 58,
      winRate: 81,
      risk: '1.5%',
      status: 'RUNNING',
      icon: 'T',
      iconBg: 'bg-[#153e3b] text-[#14b8a6]'
    },
    {
      id: 5,
      symbol: 'GBP/JPY',
      type: 'SELL',
      strategy: 'News Fade',
      time: '30min',
      entry: '198.42',
      tp: '196.8',
      sl: '199.3',
      progress: 8,
      winRate: 87,
      risk: '0.9%',
      status: 'RUNNING',
      icon: 'T',
      iconBg: 'bg-[#153e3b] text-[#14b8a6]'
    },
    {
      id: 6,
      symbol: 'NAS100',
      type: 'BUY',
      strategy: 'Momentum Breakout',
      time: '20min',
      entry: '19,840',
      tp: '20,120',
      sl: '19,680',
      progress: 35,
      winRate: 84,
      risk: '1.1%',
      status: 'RUNNING',
      icon: 'B',
      iconBg: 'bg-[#533918] text-[#f59e0b]'
    },
    {
      id: 7,
      symbol: 'SOL/USD',
      type: 'BUY',
      strategy: 'AI Pattern Recognition',
      time: '15min',
      entry: '224.1',
      tp: '241.5',
      sl: '214',
      progress: 64,
      winRate: 83,
      risk: '1.4%',
      status: 'RUNNING',
      icon: 'B',
      iconBg: 'bg-[#533918] text-[#f59e0b]'
    }
  ];

  return (
    <div className="min-h-screen bg-[#0c0a0d] text-slate-100 font-sans selection:bg-[#f97316] selection:text-black pb-48">
      
      {/* 1. TOP HEADER BAR */}
      <header className="w-full border-b border-[#241c22] bg-[#0c0a0d]/95 backdrop-blur-md px-6 py-4 sticky top-0 z-40">
        <div className="max-w-[1400px] mx-auto flex items-center justify-between">
          
          {/* Logo */}
          <div className="flex items-center gap-2.5">
            <span className="font-extrabold text-lg tracking-wider text-white">
              SIGNAL AI
            </span>
          </div>

          {/* Center Navigation Pill Selector */}
          <div className="flex items-center gap-1.5 p-1 bg-[#181318] rounded-full border border-[#2b2229]">
            <button
              onClick={() => setCurrentView('dashboard')}
              className={`px-4 py-1.5 rounded-full text-xs font-semibold flex items-center gap-1.5 transition-all ${
                currentView === 'dashboard'
                  ? 'bg-gradient-to-r from-[#f97316] to-[#ea580c] text-white shadow-lg shadow-orange-500/30'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              <Home className="w-3.5 h-3.5" />
              <span>Dashboard</span>
            </button>

            <button
              onClick={() => setCurrentView('signal_feed')}
              className={`px-4 py-1.5 rounded-full text-xs font-semibold flex items-center gap-1.5 transition-all ${
                currentView === 'signal_feed'
                  ? 'bg-gradient-to-r from-[#f97316] to-[#ea580c] text-white shadow-lg shadow-orange-500/30'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              <Zap className="w-3.5 h-3.5 text-slate-300" />
              <span>Signal Feed</span>
            </button>

            <div className="flex items-center gap-2 px-2 text-slate-500">
              <Calendar className="w-3.5 h-3.5 hover:text-slate-300 cursor-pointer" />
              <BarChart2 className="w-3.5 h-3.5 hover:text-slate-300 cursor-pointer" />
              <Star className="w-3.5 h-3.5 hover:text-slate-300 cursor-pointer" />
            </div>
          </div>

          {/* Right Controls */}
          <div className="flex items-center gap-3.5">
            <button className="w-8 h-8 rounded-full bg-[#181318] border border-[#2b2229] flex items-center justify-center text-slate-400 hover:text-white">
              <Moon className="w-4 h-4" />
            </button>
            <button className="w-8 h-8 rounded-full bg-[#181318] border border-[#2b2229] flex items-center justify-center text-slate-400 hover:text-white">
              <Wallet className="w-4 h-4" />
            </button>
            <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-amber-500 to-orange-600 p-0.5 flex items-center justify-center shadow-md shadow-orange-500/20 cursor-pointer">
              <div className="w-full h-full rounded-full bg-[#130f14] flex items-center justify-center text-orange-400 text-xs font-bold">
                J
              </div>
            </div>
          </div>

        </div>
      </header>

      {/* 2. MAIN CONTAINER */}
      <main className="max-w-[1400px] mx-auto px-6 py-8 space-y-8">

        {/* =========================================================================
            VIEW 1: DASHBOARD
            ========================================================================= */}
        {currentView === 'dashboard' && (
          <>
            {/* Greeting Header */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <h1 className="text-2xl font-bold text-white tracking-tight">Good evening, Jordan</h1>
                <p className="text-xs text-slate-400 mt-1">Here's how your signals are performing today.</p>
              </div>

              <button
                onClick={() => setCurrentView('signal_feed')}
                className="px-5 py-2.5 rounded-full bg-gradient-to-r from-[#f97316] to-[#ea580c] hover:from-orange-500 hover:to-orange-600 text-white font-semibold text-xs transition-all shadow-lg shadow-orange-500/30 flex items-center justify-center self-start sm:self-auto cursor-pointer"
              >
                View Signal Feed
              </button>
            </div>

            {/* 4 KPI Top Stat Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {/* Card 1: TODAY'S P&L */}
              <div className="p-5 rounded-2xl bg-[#181318]/90 border border-[#2b2229] flex flex-col justify-between space-y-4 hover:border-[#3d2f3a] transition-all">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono font-medium tracking-wider text-slate-400">TODAY'S P&L</span>
                  <div className="w-6 h-6 rounded-lg bg-[#201820] flex items-center justify-center text-slate-400">
                    <TrendingUp className="w-3.5 h-3.5" />
                  </div>
                </div>
                <div>
                  <div className="text-2xl font-bold text-white tracking-tight">$1,842.30</div>
                  <div className="flex items-center justify-between mt-2">
                    <span className="text-xs font-mono text-emerald-400 font-semibold">+3.4%</span>
                    <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
                  </div>
                </div>
              </div>

              {/* Card 2: ACTIVE SIGNALS */}
              <div className="p-5 rounded-2xl bg-[#181318]/90 border border-[#2b2229] flex flex-col justify-between space-y-4 hover:border-[#3d2f3a] transition-all">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono font-medium tracking-wider text-slate-400">ACTIVE SIGNALS</span>
                  <div className="w-6 h-6 rounded-lg bg-[#201820] flex items-center justify-center text-slate-400">
                    <Zap className="w-3.5 h-3.5" />
                  </div>
                </div>
                <div>
                  <div className="text-2xl font-bold text-white tracking-tight">16</div>
                  <div className="flex items-center justify-between mt-2 font-mono text-xs">
                    <div className="flex items-center gap-2">
                      <span className="text-emerald-400 font-semibold">5 BUY</span>
                      <span className="text-slate-600">|</span>
                      <span className="text-rose-400 font-semibold">4 SELL</span>
                    </div>
                    <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
                  </div>
                </div>
              </div>

              {/* Card 3: WIN RATE (30D) */}
              <div className="p-5 rounded-2xl bg-[#181318]/90 border border-[#2b2229] flex flex-col justify-between space-y-4 hover:border-[#3d2f3a] transition-all">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono font-medium tracking-wider text-slate-400">WIN RATE (30D)</span>
                  <div className="w-6 h-6 rounded-lg bg-[#201820] flex items-center justify-center text-slate-400">
                    <Award className="w-3.5 h-3.5" />
                  </div>
                </div>
                <div>
                  <div className="text-2xl font-bold text-white tracking-tight">71.4%</div>
                  <div className="flex items-center justify-between mt-2">
                    <span className="text-xs font-mono text-emerald-400 font-semibold">+4.2% vs last month</span>
                    <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
                  </div>
                </div>
              </div>

              {/* Card 4: ACCOUNT BALANCE */}
              <div className="p-5 rounded-2xl bg-[#181318]/90 border border-[#2b2229] flex flex-col justify-between space-y-4 hover:border-[#3d2f3a] transition-all">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono font-medium tracking-wider text-slate-400">ACCOUNT BALANCE</span>
                  <div className="w-6 h-6 rounded-lg bg-[#201820] flex items-center justify-center text-slate-400">
                    <Wallet className="w-3.5 h-3.5" />
                  </div>
                </div>
                <div>
                  <div className="text-2xl font-bold text-white tracking-tight">
                    {liveData?.account?.equity ? `$${liveData.account.equity.toLocaleString()}` : '$54,208.11'}
                  </div>
                  <div className="flex items-center justify-between mt-2">
                    <span className="text-xs font-mono text-slate-400">
                      {liveData?.connected ? 'MetaTrader 5 Live' : 'Simulated Portfolio'}
                    </span>
                    <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
                  </div>
                </div>
              </div>
            </div>

            {/* Middle Section: Active Signals (Left) & Market Sentiment (Right) */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              
              {/* Left Column: Active Signals List */}
              <div className="lg:col-span-2 p-6 rounded-3xl bg-[#181318]/90 border border-[#2b2229] space-y-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-bold text-white">Active Signals</h2>
                    <span className="text-xs font-mono text-slate-500">5 Signals</span>
                  </div>
                  <button
                    onClick={() => setCurrentView('signal_feed')}
                    className="text-xs text-orange-400/80 hover:text-orange-400 transition-colors"
                  >
                    View Signals
                  </button>
                </div>

                <div className="space-y-3">
                  {/* Signal 1: BTC/USD */}
                  <div className="p-3.5 rounded-2xl bg-[#1f1920]/80 border border-[#2d222b] flex items-center justify-between hover:border-[#3f2e3c] transition-all">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-xl bg-[#533918] text-[#f59e0b] flex items-center justify-center font-bold text-sm">
                        B
                      </div>
                      <div>
                        <span className="font-bold text-sm text-white block">BTC/USD</span>
                        <span className="text-[11px] text-slate-400">Momentum Breakout</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-3">
                      <span className="font-bold font-mono text-sm text-white">92%</span>
                      <span className="px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-400 border border-emerald-800/60 text-[10px] font-bold font-mono">
                        BUY
                      </span>
                      <span className="px-2.5 py-0.5 rounded-full bg-[#35231c] text-orange-400 border border-orange-800/40 text-[10px] font-mono flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-orange-400 animate-pulse" />
                        RUNNING
                      </span>
                    </div>
                  </div>

                  {/* Signal 2: XAU/USD */}
                  <div className="p-3.5 rounded-2xl bg-[#1f1920]/80 border border-[#2d222b] flex items-center justify-between hover:border-[#3f2e3c] transition-all">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-xl bg-[#153e3b] text-[#14b8a6] flex items-center justify-center font-bold text-sm">
                        T
                      </div>
                      <div>
                        <span className="font-bold text-sm text-white block">XAU/USD</span>
                        <span className="text-[11px] text-slate-400">Range Reversal</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-3">
                      <span className="font-bold font-mono text-sm text-white">87%</span>
                      <span className="px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-400 border border-emerald-800/60 text-[10px] font-bold font-mono">
                        BUY
                      </span>
                      <span className="px-2.5 py-0.5 rounded-full bg-[#35231c] text-orange-400 border border-orange-800/40 text-[10px] font-mono flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-orange-400 animate-pulse" />
                        RUNNING
                      </span>
                    </div>
                  </div>

                  {/* Signal 3: EUR/USD */}
                  <div className="p-3.5 rounded-2xl bg-[#1f1920]/80 border border-[#2d222b] flex items-center justify-between hover:border-[#3f2e3c] transition-all">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-xl bg-[#153e3b] text-[#14b8a6] flex items-center justify-center font-bold text-sm">
                        T
                      </div>
                      <div>
                        <span className="font-bold text-sm text-white block">EUR/USD</span>
                        <span className="text-[11px] text-slate-400">Trend Continuation</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-3">
                      <span className="font-bold font-mono text-sm text-white">78%</span>
                      <span className="px-2.5 py-0.5 rounded-full bg-rose-950/80 text-rose-400 border border-rose-800/60 text-[10px] font-bold font-mono">
                        SELL
                      </span>
                      <span className="px-2.5 py-0.5 rounded-full bg-[#35231c] text-orange-400 border border-orange-800/40 text-[10px] font-mono flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-orange-400 animate-pulse" />
                        RUNNING
                      </span>
                    </div>
                  </div>

                  {/* Signal 4: XAU/USD */}
                  <div className="p-3.5 rounded-2xl bg-[#1f1920]/80 border border-[#2d222b] flex items-center justify-between hover:border-[#3f2e3c] transition-all">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-xl bg-[#153e3b] text-[#14b8a6] flex items-center justify-center font-bold text-sm">
                        T
                      </div>
                      <div>
                        <span className="font-bold text-sm text-white block">XAU/USD</span>
                        <span className="text-[11px] text-slate-400">Range Reversal</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-3">
                      <span className="font-bold font-mono text-sm text-white">87%</span>
                      <span className="px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-400 border border-emerald-800/60 text-[10px] font-bold font-mono">
                        BUY
                      </span>
                      <span className="px-2.5 py-0.5 rounded-full bg-[#35231c] text-orange-400 border border-orange-800/40 text-[10px] font-mono flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-orange-400 animate-pulse" />
                        RUNNING
                      </span>
                    </div>
                  </div>

                  {/* Signal 5: XAU/USD */}
                  <div className="p-3.5 rounded-2xl bg-[#1f1920]/80 border border-[#2d222b] flex items-center justify-between hover:border-[#3f2e3c] transition-all">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-xl bg-[#153e3b] text-[#14b8a6] flex items-center justify-center font-bold text-sm">
                        T
                      </div>
                      <div>
                        <span className="font-bold text-sm text-white block">XAU/USD</span>
                        <span className="text-[11px] text-slate-400">Range Reversal</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-3">
                      <span className="font-bold font-mono text-sm text-white">87%</span>
                      <span className="px-2.5 py-0.5 rounded-full bg-emerald-950/80 text-emerald-400 border border-emerald-800/60 text-[10px] font-bold font-mono">
                        BUY
                      </span>
                      <span className="px-2.5 py-0.5 rounded-full bg-[#35231c] text-orange-400 border border-orange-800/40 text-[10px] font-mono flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-orange-400 animate-pulse" />
                        RUNNING
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Right Column: Market Sentiment Donut Gauge */}
              <div className="p-6 rounded-3xl bg-[#181318]/90 border border-[#2b2229] flex flex-col justify-between items-center text-center space-y-6">
                <div className="w-full text-left">
                  <h2 className="text-base font-bold text-white">Market Sentiment</h2>
                </div>

                {/* Donut Gauge Graphic */}
                <div className="relative w-48 h-48 flex items-center justify-center">
                  <svg className="w-full h-full -rotate-90" viewBox="0 0 100 100">
                    {/* Background track circle */}
                    <circle
                      cx="50"
                      cy="50"
                      r="40"
                      fill="transparent"
                      stroke="#221820"
                      strokeWidth="10"
                    />
                    {/* Active Sentiment Arc (76% filled) */}
                    <circle
                      cx="50"
                      cy="50"
                      r="40"
                      fill="transparent"
                      stroke="url(#orangeGradient)"
                      strokeWidth="10"
                      strokeDasharray="251.2"
                      strokeDashoffset={251.2 * (1 - 0.76)}
                      strokeLinecap="round"
                    />
                    <defs>
                      <linearGradient id="orangeGradient" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stopColor="#f97316" />
                        <stop offset="100%" stopColor="#ea580c" />
                      </linearGradient>
                    </defs>
                  </svg>

                  <div className="absolute flex flex-col items-center justify-center">
                    <span className="text-4xl font-extrabold text-white tracking-tight">76</span>
                    <span className="text-xs font-medium text-slate-400 mt-0.5">Greed</span>
                  </div>
                </div>

                <p className="text-[11px] text-slate-500 font-sans leading-relaxed max-w-[260px]">
                  Aggregated from Orderbook Depth, Volatility, and Social NLP feeds.
                </p>
              </div>

            </div>

            {/* Bottom Row (3 Columns: Economic Calendar, Recent Trades, Watchlist) */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              
              {/* Card 1: Economic Calendar */}
              <div className="p-6 rounded-3xl bg-[#181318]/90 border border-[#2b2229] space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-white">Economic Calendar</h3>
                  <button className="text-xs text-slate-500 hover:text-slate-300">View Calendar</button>
                </div>

                <div className="space-y-3.5 text-xs font-sans">
                  <div className="flex items-center justify-between pb-2 border-b border-[#251b23]">
                    <div>
                      <span className="text-[10px] text-slate-500 block font-mono">08:30pm</span>
                      <span className="font-semibold text-slate-200">Non-Farm Payrolls (NFP)</span>
                    </div>
                    <span className="px-2 py-0.5 rounded bg-[#153e3b] text-[#14b8a6] text-[10px] font-mono font-bold">
                      USD
                    </span>
                  </div>

                  <div className="flex items-center justify-between pb-2 border-b border-[#251b23]">
                    <div>
                      <span className="text-[10px] text-slate-500 block font-mono">08:30pm</span>
                      <span className="font-semibold text-slate-200">Unemployment Rate</span>
                    </div>
                    <span className="px-2 py-0.5 rounded bg-[#153e3b] text-[#14b8a6] text-[10px] font-mono font-bold">
                      USD
                    </span>
                  </div>

                  <div className="flex items-center justify-between pb-2 border-b border-[#251b23]">
                    <div>
                      <span className="text-[10px] text-slate-500 block font-mono">10:00pm</span>
                      <span className="font-semibold text-slate-200">ISM Services PMI</span>
                    </div>
                    <span className="px-2 py-0.5 rounded bg-[#153e3b] text-[#14b8a6] text-[10px] font-mono font-bold">
                      USD
                    </span>
                  </div>

                  <div className="flex items-center justify-between">
                    <div>
                      <span className="text-[10px] text-slate-500 block font-mono">12:30pm</span>
                      <span className="font-semibold text-slate-200">CPI y/y</span>
                    </div>
                    <span className="px-2 py-0.5 rounded bg-[#153e3b] text-[#14b8a6] text-[10px] font-mono font-bold">
                      EUR
                    </span>
                  </div>
                </div>
              </div>

              {/* Card 2: Recent Trades */}
              <div className="p-6 rounded-3xl bg-[#181318]/90 border border-[#2b2229] space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-white">Recent Trades</h3>
                  <button className="text-xs text-slate-500 hover:text-slate-300">View Portfolio</button>
                </div>

                <div className="space-y-3.5 text-xs font-sans">
                  <div className="flex items-center justify-between pb-2 border-b border-[#251b23]">
                    <div>
                      <span className="font-bold text-slate-200 block">SOL/USD</span>
                      <span className="text-[10px] text-slate-500 font-mono">BUY</span>
                    </div>
                    <span className="font-bold font-mono text-emerald-400 text-sm">+$612.40</span>
                  </div>

                  <div className="flex items-center justify-between pb-2 border-b border-[#251b23]">
                    <div>
                      <span className="font-bold text-slate-200 block">USD/CAD</span>
                      <span className="text-[10px] text-slate-500 font-mono">SELL</span>
                    </div>
                    <span className="font-bold font-mono text-rose-400 text-sm">-$142.10</span>
                  </div>

                  <div className="flex items-center justify-between">
                    <div>
                      <span className="font-bold text-slate-200 block">XAU/USD</span>
                      <span className="text-[10px] text-slate-500 font-mono">BUY</span>
                    </div>
                    <span className="font-bold font-mono text-emerald-400 text-sm">+$612.40</span>
                  </div>
                </div>
              </div>

              {/* Card 3: Watchlist */}
              <div className="p-6 rounded-3xl bg-[#181318]/90 border border-[#2b2229] space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-white">Watchlist</h3>
                  <button className="text-xs text-slate-500 hover:text-slate-300">Manage</button>
                </div>

                <div className="space-y-3 text-xs">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <div className="w-7 h-7 rounded-lg bg-[#533918] text-[#f59e0b] flex items-center justify-center font-bold text-xs">
                        B
                      </div>
                      <div>
                        <span className="font-bold text-slate-200 block">Bitcoin</span>
                        <span className="text-[10px] text-slate-500 font-mono">BTC</span>
                      </div>
                    </div>
                    <div className="text-right font-mono">
                      <span className="font-bold text-white block">118,250</span>
                      <span className="text-[10px] text-emerald-400 font-semibold">+2.1%</span>
                    </div>
                  </div>

                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <div className="w-7 h-7 rounded-lg bg-[#382b4a] text-[#a855f7] flex items-center justify-center font-bold text-xs">
                        ◆
                      </div>
                      <div>
                        <span className="font-bold text-slate-200 block">Ethereum</span>
                        <span className="text-[10px] text-slate-500 font-mono">ETH</span>
                      </div>
                    </div>
                    <div className="text-right font-mono">
                      <span className="font-bold text-white block">118,250</span>
                      <span className="text-[10px] text-rose-400 font-semibold">-0.6%</span>
                    </div>
                  </div>

                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <div className="w-7 h-7 rounded-lg bg-[#153e3b] text-[#14b8a6] flex items-center justify-center font-bold text-xs">
                        T
                      </div>
                      <div>
                        <span className="font-bold text-slate-200 block">XAUUSD</span>
                        <span className="text-[10px] text-slate-500 font-mono">Gold</span>
                      </div>
                    </div>
                    <div className="text-right font-mono">
                      <span className="font-bold text-white block">118,250</span>
                      <span className="text-[10px] text-emerald-400 font-semibold">+0.4%</span>
                    </div>
                  </div>

                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <div className="w-7 h-7 rounded-lg bg-[#142e47] text-[#38bdf8] flex items-center justify-center font-bold text-xs">
                        €
                      </div>
                      <div>
                        <span className="font-bold text-slate-200 block">EURUSD</span>
                        <span className="text-[10px] text-slate-500 font-mono">EURO / DOLLAR</span>
                      </div>
                    </div>
                    <div className="text-right font-mono">
                      <span className="font-bold text-white block">118,250</span>
                      <span className="text-[10px] text-rose-400 font-semibold">-0.2%</span>
                    </div>
                  </div>
                </div>
              </div>

            </div>
          </>
        )}

        {/* =========================================================================
            VIEW 2: SIGNAL FEED
            ========================================================================= */}
        {currentView === 'signal_feed' && (
          <div className="space-y-6">
            {/* Feed Header */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <h1 className="text-2xl font-bold text-white tracking-tight">Signal Feed</h1>
                <p className="text-xs text-slate-400 mt-1">Live AI-generated signals across crypto, forex & commodities.</p>
              </div>

              <div className="relative">
                <select
                  value={filterCategory}
                  onChange={(e) => setFilterCategory(e.target.value)}
                  className="bg-[#181318] hover:bg-[#201820] text-slate-300 text-xs px-4 py-2 rounded-xl appearance-none cursor-pointer pr-9 border border-[#2b2229] focus:outline-none focus:border-orange-500"
                >
                  <option value="All">All</option>
                  <option value="Crypto">Crypto</option>
                  <option value="Forex">Forex</option>
                  <option value="Commodities">Commodities</option>
                </select>
                <ChevronDown className="w-3.5 h-3.5 text-slate-400 absolute right-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              </div>
            </div>

            {/* Signal Feed Cards Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {signalFeedData.map((card) => (
                <div
                  key={card.id}
                  className="p-6 rounded-3xl bg-[#181318]/95 border border-[#2b2229] space-y-4 hover:border-[#3e2e3b] transition-all flex flex-col justify-between"
                >
                  {/* Card Header */}
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      <div className={`w-9 h-9 rounded-xl ${card.iconBg} flex items-center justify-center font-bold text-sm`}>
                        {card.icon}
                      </div>
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-base text-white">{card.symbol}</span>
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold font-mono ${
                            card.type === 'BUY'
                              ? 'bg-emerald-950 text-emerald-400 border border-emerald-800/60'
                              : 'bg-rose-950 text-rose-400 border border-rose-800/60'
                          }`}>
                            {card.type}
                          </span>
                        </div>
                        <span className="text-[11px] text-slate-400 block mt-0.5">{card.strategy}</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-1 text-[11px] font-mono text-slate-400">
                      <Clock className="w-3.5 h-3.5" />
                      <span>{card.time}</span>
                    </div>
                  </div>

                  {/* Level Indicators */}
                  <div className="grid grid-cols-3 gap-2 font-mono text-xs pt-2">
                    <div>
                      <span className="text-[10px] text-slate-500 block uppercase">ENTRY</span>
                      <span className="font-bold text-slate-200">{card.entry}</span>
                    </div>
                    <div>
                      <span className="text-[10px] text-slate-500 block uppercase">TOTAL PROFIT</span>
                      <span className="font-bold text-slate-200">{card.tp}</span>
                    </div>
                    <div>
                      <span className="text-[10px] text-slate-500 block uppercase">SL</span>
                      <span className="font-bold text-slate-200">{card.sl}</span>
                    </div>
                  </div>

                  {/* Striped Diagonal Progress Bar */}
                  <div className="space-y-1">
                    <div className="w-full h-4 bg-[#120d13] rounded-full overflow-hidden p-0.5 border border-[#2b2229]">
                      <div
                        className="h-full rounded-full striped-bar bg-[#38261e] border border-orange-500/40"
                        style={{ width: `${card.progress}%` }}
                      />
                    </div>
                    <div className="text-right text-[10px] font-mono text-slate-500">
                      {card.progress}%
                    </div>
                  </div>

                  {/* Card Footer */}
                  <div className="flex items-center justify-between pt-2 border-t border-[#251b23]">
                    <div>
                      <div className="text-2xl font-extrabold text-white tracking-tight">{card.winRate}%</div>
                      <div className="text-[10px] font-mono text-slate-400">RISK : {card.risk}</div>
                    </div>

                    {card.status && (
                      <span className="px-3 py-1 rounded-full bg-[#35231c] text-orange-400 border border-orange-800/40 text-[10px] font-mono flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-orange-400 animate-pulse" />
                        {card.status}
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

      </main>

      {/* =========================================================================
          FLOATING BOTTOM AI COPILOT ASSISTANT (SIGNAL AI CHAT WIDGET)
          ========================================================================= */}
      <div className="fixed bottom-6 left-1/2 -translate-x-1/2 w-full max-w-2xl px-4 z-50">
        <div className="p-4 rounded-3xl bg-[#181318]/95 backdrop-blur-2xl border border-[#3b2b37] shadow-2xl shadow-black/80 space-y-3">
          
          {/* Quick Prompt Chips */}
          <div className="flex items-center gap-2 overflow-x-auto pb-1 text-xs">
            <button
              onClick={() => handlePromptClick('Why is BTC bullish today?')}
              className="px-3 py-1 rounded-full bg-[#3a2217] hover:bg-[#4a2c1e] text-orange-300 border border-orange-700/50 text-[11px] font-medium whitespace-nowrap transition-colors"
            >
              Why is BTC bullish today?
            </button>
            <button
              onClick={() => handlePromptClick('Explain the XAU range reversal')}
              className="px-3 py-1 rounded-full bg-[#201821] hover:bg-[#2c202d] text-slate-300 border border-[#3c2938] text-[11px] font-medium whitespace-nowrap transition-colors"
            >
              Explain the XAU range reversal
            </button>
            <button
              onClick={() => handlePromptClick('Analyze NAS100 breakout')}
              className="px-3 py-1 rounded-full bg-[#201821] hover:bg-[#2c202d] text-slate-300 border border-[#3c2938] text-[11px] font-medium whitespace-nowrap transition-colors"
            >
              Analyze NAS100 breakout
            </button>
          </div>

          {/* Chat Input Bar */}
          <form onSubmit={handleChatSubmit} className="flex items-center gap-3 px-3 py-2 rounded-2xl bg-[#0f0c10] border border-[#2e212c]">
            <div className="w-6 h-6 rounded-full bg-gradient-to-tr from-amber-500 to-orange-600 flex items-center justify-center shrink-0">
              <Sparkles className="w-3.5 h-3.5 text-white" />
            </div>

            <input
              type="text"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask anything about markets..."
              className="w-full bg-transparent text-xs text-white placeholder-slate-500 focus:outline-none"
            />

            <div className="flex items-center gap-2 text-slate-400 shrink-0">
              <Mic className="w-4 h-4 hover:text-slate-200 cursor-pointer" />
              <button
                type="submit"
                className="w-7 h-7 rounded-xl bg-orange-500/20 text-orange-400 hover:bg-orange-500/30 flex items-center justify-center cursor-pointer transition-colors"
              >
                <Send className="w-3.5 h-3.5" />
              </button>
            </div>
          </form>

          {/* AI Response Preview */}
          {chatResponse && (
            <div className="p-3 rounded-2xl bg-[#120e13] border border-[#271b25] text-xs text-slate-300 leading-relaxed font-sans">
              <span className="text-orange-400 font-bold mr-1.5 flex items-center gap-1 inline-flex">
                ✦ Signal AI:
              </span>
              <span>{chatResponse}</span>
            </div>
          )}

        </div>
      </div>

    </div>
  );
};

export default App;

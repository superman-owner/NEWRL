import React from 'react';
import { 
  Activity, 
  Zap, 
  Award, 
  Wallet, 
  ArrowUpRight 
} from 'lucide-react';
import { EconomicEvent, RecentTrade, WatchlistItem } from '../types/signal';

interface SignalDashboardViewProps {
  onViewFeed: () => void;
}

export const SignalDashboardView: React.FC<SignalDashboardViewProps> = ({
  onViewFeed
}) => {
  const dashboardSignals = [
    { pair: 'BTC/USD', strategy: 'Momentum Breakout', winProb: '92%', type: 'BUY', status: 'RUNNING', icon: '₿', color: 'text-amber-400 bg-amber-500/20' },
    { pair: 'XAU/USD', strategy: 'Range Reversal', winProb: '87%', type: 'BUY', status: 'RUNNING', icon: '₮', color: 'text-teal-400 bg-teal-500/20' },
    { pair: 'EUR/USD', strategy: 'Trend Continuation', winProb: '78%', type: 'SELL', status: 'RUNNING', icon: '₮', color: 'text-sky-400 bg-sky-500/20' },
    { pair: 'XAU/USD', strategy: 'Range Reversal', winProb: '87%', type: 'BUY', status: 'RUNNING', icon: '₮', color: 'text-teal-400 bg-teal-500/20' },
    { pair: 'XAU/USD', strategy: 'Range Reversal', winProb: '87%', type: 'BUY', status: 'RUNNING', icon: '₮', color: 'text-teal-400 bg-teal-500/20' }
  ];

  const economicEvents: EconomicEvent[] = [
    { time: '08:30pm', title: 'Non-Farm Payrolls (NFP)', currency: 'USD', impact: 'high' },
    { time: '08:30pm', title: 'Unemployment Rate', currency: 'USD', impact: 'high' },
    { time: '10:00pm', title: 'ISM Services PMI', currency: 'USD', impact: 'medium' },
    { time: '12:30pm', title: 'CPI y/y', currency: 'EUR', impact: 'high' }
  ];

  const recentTrades: RecentTrade[] = [
    { pair: 'SOL/USD', type: 'BUY', pnl: '+$612.40', isProfit: true },
    { pair: 'USD/CAD', type: 'SELL', pnl: '-$142.10', isProfit: false },
    { pair: 'XAU/USD', type: 'BUY', pnl: '+$612.40', isProfit: true }
  ];

  const watchlist: WatchlistItem[] = [
    { name: 'Bitcoin', symbol: 'BTC', price: '118,250', change: '+2.1%', isUp: true, icon: '₿', color: 'text-amber-400 bg-amber-500/20' },
    { name: 'Ethereum', symbol: 'ETH', price: '118,250', change: '-0.6%', isUp: false, icon: '◆', color: 'text-indigo-400 bg-indigo-500/20' },
    { name: 'XAUUSD', symbol: 'Gold', price: '118,250', change: '+0.4%', isUp: true, icon: '₮', color: 'text-teal-400 bg-teal-500/20' },
    { name: 'EURUSD', symbol: 'EURO / DOLLAR', price: '118,250', change: '-0.2%', isUp: false, icon: '€', color: 'text-sky-400 bg-sky-500/20' },
    { name: 'Solana', symbol: 'SOL', price: '118,250', change: '+2.1%', isUp: true, icon: '≡', color: 'text-cyan-400 bg-cyan-500/20' }
  ];

  return (
    <div className="space-y-6 animate-fade-in relative z-10 pb-24">
      
      {/* Greeting Banner */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold text-white tracking-tight">
            Good evening, Jordan
          </h1>
          <p className="text-xs text-slate-400 font-light mt-0.5">
            Here's how your signals are performing today.
          </p>
        </div>

        <button
          onClick={onViewFeed}
          className="px-5 py-2 rounded-full text-xs font-semibold text-white bg-gradient-to-r from-orange-600 to-amber-600 hover:from-orange-500 hover:to-amber-500 shadow-[0_0_20px_rgba(255,87,34,0.4)] transition-all cursor-pointer self-start sm:self-auto"
        >
          View Signal Feed
        </button>
      </div>

      {/* 4 Metric Cards (Top Row) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        
        {/* Card 1: Today's P&L */}
        <div className="signal-ai-card p-4 space-y-3">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[10px] font-semibold uppercase tracking-wider font-mono">TODAY'S P&L</span>
            <div className="w-6 h-6 rounded-full bg-white/5 flex items-center justify-center text-slate-300">
              <Activity className="w-3 h-3" />
            </div>
          </div>
          <div className="text-2xl font-bold font-sans text-white tracking-tight">
            $1,842.30
          </div>
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-emerald-400 font-mono font-medium">+3.4%</span>
            <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
          </div>
        </div>

        {/* Card 2: Active Signals */}
        <div className="signal-ai-card p-4 space-y-3">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[10px] font-semibold uppercase tracking-wider font-mono">ACTIVE SIGNALS</span>
            <div className="w-6 h-6 rounded-full bg-white/5 flex items-center justify-center text-slate-300">
              <Zap className="w-3 h-3" />
            </div>
          </div>
          <div className="text-2xl font-bold font-sans text-white tracking-tight">
            16
          </div>
          <div className="flex items-center justify-between text-[10px] font-mono">
            <span className="text-emerald-400">5 BUY</span>
            <span className="text-slate-600">|</span>
            <span className="text-rose-400">4 SELL</span>
            <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
          </div>
        </div>

        {/* Card 3: Win Rate (30D) */}
        <div className="signal-ai-card p-4 space-y-3">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[10px] font-semibold uppercase tracking-wider font-mono">WIN RATE (30D)</span>
            <div className="w-6 h-6 rounded-full bg-white/5 flex items-center justify-center text-slate-300">
              <Award className="w-3 h-3" />
            </div>
          </div>
          <div className="text-2xl font-bold font-sans text-white tracking-tight">
            71.4%
          </div>
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-emerald-400 font-mono font-medium">+4.2% vs last month</span>
            <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
          </div>
        </div>

        {/* Card 4: Account Balance */}
        <div className="signal-ai-card p-4 space-y-3">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-[10px] font-semibold uppercase tracking-wider font-mono">ACCOUNT BALANCE</span>
            <div className="w-6 h-6 rounded-full bg-white/5 flex items-center justify-center text-slate-300">
              <Wallet className="w-3 h-3" />
            </div>
          </div>
          <div className="text-2xl font-bold font-sans text-white tracking-tight">
            $54,208.11
          </div>
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-slate-400 font-light">Simulated Portfolio</span>
            <ArrowUpRight className="w-3.5 h-3.5 text-slate-500" />
          </div>
        </div>

      </div>

      {/* Middle Section: Active Signals Table (Left) + Market Sentiment Gauge (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        
        {/* Left Column: Active Signals List */}
        <div className="lg:col-span-8 signal-ai-card p-5 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-white/5">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-sm text-white">Active Signals</span>
              <span className="text-xs text-slate-500 font-mono">5 Signals</span>
            </div>
            <button 
              onClick={onViewFeed}
              className="text-xs text-orange-400 hover:text-orange-300 cursor-pointer font-light"
            >
              View Signals
            </button>
          </div>

          <div className="space-y-2.5">
            {dashboardSignals.map((item, idx) => (
              <div 
                key={idx}
                className="flex items-center justify-between p-2.5 rounded-xl bg-black/20 hover:bg-black/40 border border-white/5 transition-colors"
              >
                <div className="flex items-center gap-3">
                  <div className={`w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold ${item.color}`}>
                    {item.icon}
                  </div>
                  <div>
                    <div className="font-semibold text-xs text-white">{item.pair}</div>
                    <div className="text-[10px] text-slate-400 font-light">{item.strategy}</div>
                  </div>
                </div>

                <div className="flex items-center gap-3 font-mono text-xs">
                  <span className="font-bold text-white">{item.winProb}</span>
                  <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                    item.type === 'BUY' ? 'bg-emerald-950/80 text-emerald-400' : 'bg-rose-950/80 text-rose-400'
                  }`}>
                    {item.type}
                  </span>
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-orange-950/60 text-orange-400 border border-orange-800/40">
                    ● {item.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right Column: Market Sentiment Radial Gauge */}
        <div className="lg:col-span-4 signal-ai-card p-5 flex flex-col items-center justify-between text-center space-y-4">
          <div className="w-full flex items-center justify-between pb-2 border-b border-white/5">
            <span className="font-semibold text-sm text-white">Market Sentiment</span>
          </div>

          {/* Circular Donut Dial */}
          <div className="relative w-44 h-44 flex items-center justify-center my-2">
            {/* Outer glowing conic ring */}
            <div 
              className="absolute inset-0 rounded-full sentiment-dial-ring p-3.5 shadow-[0_0_30px_rgba(255,87,34,0.35)]"
            >
              {/* Inner cutout hole */}
              <div className="w-full h-full rounded-full bg-[#120e17] flex flex-col items-center justify-center">
                <div className="text-4xl font-bold font-sans text-white tracking-tight">
                  76
                </div>
                <div className="text-xs text-slate-400 font-light mt-0.5">
                  Greed
                </div>
              </div>
            </div>
          </div>

          <div className="text-[11px] text-slate-400 font-light">
            Aggregated from Orderbook Depth, Volatility, and Social NLP feeds.
          </div>
        </div>

      </div>

      {/* Bottom Section (3 Columns): Economic Calendar | Recent Trades | Watchlist */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        
        {/* 1. Economic Calendar */}
        <div className="signal-ai-card p-4 space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-white/5">
            <span className="font-semibold text-xs text-white">Economic Calendar</span>
            <button className="text-[11px] text-slate-400 hover:text-white font-light">View Calendar</button>
          </div>

          <div className="space-y-2 text-xs">
            {economicEvents.map((evt, i) => (
              <div key={i} className="flex items-center justify-between py-1 border-b border-white/5 last:border-0">
                <div>
                  <div className="text-[10px] text-slate-500 font-mono">{evt.time}</div>
                  <div className="font-medium text-slate-200 text-[11px]">{evt.title}</div>
                </div>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-950/60 text-emerald-400 border border-emerald-800/40 font-mono">
                  {evt.currency}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* 2. Recent Trades */}
        <div className="signal-ai-card p-4 space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-white/5">
            <span className="font-semibold text-xs text-white">Recent Trades</span>
            <button className="text-[11px] text-slate-400 hover:text-white font-light">View Portfolio</button>
          </div>

          <div className="space-y-2 text-xs">
            {recentTrades.map((tr, i) => (
              <div key={i} className="flex items-center justify-between py-1.5 border-b border-white/5 last:border-0">
                <div>
                  <div className="font-semibold text-slate-100 text-[11px]">{tr.pair}</div>
                  <div className="text-[10px] text-slate-500">{tr.type}</div>
                </div>
                <span className={`font-mono text-xs font-semibold ${tr.isProfit ? 'text-emerald-400' : 'text-rose-400'}`}>
                  {tr.pnl}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* 3. Watchlist */}
        <div className="signal-ai-card p-4 space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-white/5">
            <span className="font-semibold text-xs text-white">Watchlist</span>
            <button className="text-[11px] text-slate-400 hover:text-white font-light">Manage</button>
          </div>

          <div className="space-y-2 text-xs">
            {watchlist.map((w, i) => (
              <div key={i} className="flex items-center justify-between py-1 border-b border-white/5 last:border-0">
                <div className="flex items-center gap-2">
                  <div className={`w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-bold ${w.color}`}>
                    {w.icon}
                  </div>
                  <div>
                    <div className="font-semibold text-slate-200 text-[11px]">{w.name}</div>
                    <div className="text-[9px] text-slate-500 font-mono">{w.symbol}</div>
                  </div>
                </div>

                <div className="text-right font-mono">
                  <div className="text-slate-100 text-[11px] font-semibold">{w.price}</div>
                  <div className={`text-[10px] ${w.isUp ? 'text-emerald-400' : 'text-rose-400'}`}>{w.change}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

      </div>

    </div>
  );
};

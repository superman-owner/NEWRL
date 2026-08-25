import React, { useState } from 'react';
import { ChevronDown, Clock } from 'lucide-react';
import { SignalItem } from '../types/signal';

export const SignalFeedView: React.FC = () => {
  const [selectedFilter, setSelectedFilter] = useState<'All' | 'Crypto' | 'Forex' | 'Commodities'>('All');

  const signalCards: SignalItem[] = [
    {
      id: 'sig-1',
      pair: 'BTC/USD',
      name: 'Bitcoin',
      strategy: 'Momentum Breakout',
      type: 'BUY',
      timeframe: '5min',
      entry: '118,250',
      tp: '120,100',
      sl: '117,600',
      progress: 87,
      winProb: '92%',
      risk: '1%',
      status: 'RUNNING',
      category: 'Crypto',
      iconColor: 'bg-amber-500/20 text-amber-400 border-amber-500/40',
      iconSymbol: '₿'
    },
    {
      id: 'sig-2',
      pair: 'XAU/USD',
      name: 'Gold',
      strategy: 'Range Reversal',
      type: 'BUY',
      timeframe: '10min',
      entry: '3,402.5',
      tp: '3,428',
      sl: '3,389',
      progress: 41,
      winProb: '87%',
      risk: '0.8%',
      status: 'RUNNING',
      category: 'Commodities',
      iconColor: 'bg-teal-500/20 text-teal-400 border-teal-500/40',
      iconSymbol: '₮'
    },
    {
      id: 'sig-3',
      pair: 'EUR/USD',
      name: 'Euro / Dollar',
      strategy: 'Trend Continuation',
      type: 'BUY',
      timeframe: '20min',
      entry: '1.086',
      tp: '1.08',
      sl: '1.09',
      progress: 22,
      winProb: '78%',
      risk: '1.2%',
      status: 'RUNNING',
      category: 'Forex',
      iconColor: 'bg-amber-500/20 text-amber-400 border-amber-500/40',
      iconSymbol: '₿'
    },
    {
      id: 'sig-4',
      pair: 'ETH/USD',
      name: 'Ethereum',
      strategy: 'AI Pattern Recognition',
      type: 'BUY',
      timeframe: '22min',
      entry: '4,310',
      tp: '4,520',
      sl: '4,210',
      progress: 58,
      winProb: '81%',
      risk: '1.5%',
      status: 'RUNNING',
      category: 'Crypto',
      iconColor: 'bg-teal-500/20 text-teal-400 border-teal-500/40',
      iconSymbol: '₮'
    },
    {
      id: 'sig-5',
      pair: 'GBP/JPY',
      name: 'British Pound / Yen',
      strategy: 'News Fade',
      type: 'SELL',
      timeframe: '30min',
      entry: '198.42',
      tp: '196.8',
      sl: '199.3',
      progress: 0,
      winProb: '69%',
      risk: '1%',
      status: 'WATCHING',
      category: 'Forex',
      iconColor: 'bg-teal-500/20 text-teal-400 border-teal-500/40',
      iconSymbol: '₮'
    },
    {
      id: 'sig-6',
      pair: 'NAS100',
      name: 'Nasdaq 100 Index',
      strategy: 'Momentum Breakout',
      type: 'BUY',
      timeframe: '20min',
      entry: '19,840',
      tp: '20,120',
      sl: '19,680',
      progress: 35,
      winProb: '74%',
      risk: '1%',
      status: 'RUNNING',
      category: 'Commodities',
      iconColor: 'bg-amber-500/20 text-amber-400 border-amber-500/40',
      iconSymbol: '₿'
    },
    {
      id: 'sig-7',
      pair: 'SOL/USD',
      name: 'Solana',
      strategy: 'AI Pattern Recognition',
      type: 'BUY',
      timeframe: '35min',
      entry: '224.1',
      tp: '241.5',
      sl: '214',
      progress: 100,
      winProb: '88%',
      risk: '1.1%',
      status: 'RUNNING',
      category: 'Crypto',
      iconColor: 'bg-amber-500/20 text-amber-400 border-amber-500/40',
      iconSymbol: '₿'
    },
    {
      id: 'sig-8',
      pair: 'XAU/USD',
      name: 'Gold Spot',
      strategy: 'Range Reversal',
      type: 'BUY',
      timeframe: '10min',
      entry: '3,402.5',
      tp: '3,428',
      sl: '3,389',
      progress: 41,
      winProb: '87%',
      risk: '0.8%',
      status: 'RUNNING',
      category: 'Commodities',
      iconColor: 'bg-teal-500/20 text-teal-400 border-teal-500/40',
      iconSymbol: '₮'
    },
    {
      id: 'sig-9',
      pair: 'EUR/USD',
      name: 'Euro Continuation',
      strategy: 'Trend Continuation',
      type: 'BUY',
      timeframe: '20min',
      entry: '38.4',
      tp: '40.1',
      sl: '37.6',
      progress: 22,
      winProb: '78%',
      risk: '1.2%',
      status: 'RUNNING',
      category: 'Forex',
      iconColor: 'bg-amber-500/20 text-amber-400 border-amber-500/40',
      iconSymbol: '₿'
    }
  ];

  const filteredSignals = selectedFilter === 'All' 
    ? signalCards 
    : signalCards.filter(s => s.category === selectedFilter);

  return (
    <div className="space-y-6 animate-fade-in relative z-10 pb-24">
      
      {/* Title & Filter Row */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl sm:text-2xl font-semibold text-white tracking-tight">
            Signal Feed
          </h1>
          <p className="text-xs text-slate-400 font-light mt-0.5">
            Live AI-generated signals across crypto, forex & commodities.
          </p>
        </div>

        {/* Filter Dropdown */}
        <div className="flex items-center gap-2">
          <div className="relative">
            <select
              value={selectedFilter}
              onChange={(e) => setSelectedFilter(e.target.value as any)}
              className="appearance-none bg-[#181420]/90 border border-white/10 rounded-full px-4 py-1.5 pr-8 text-xs font-medium text-slate-300 focus:outline-none focus:border-orange-500 cursor-pointer shadow-md"
            >
              <option value="All">All</option>
              <option value="Crypto">Crypto</option>
              <option value="Forex">Forex</option>
              <option value="Commodities">Commodities</option>
            </select>
            <ChevronDown className="w-3 h-3 text-slate-400 absolute right-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          </div>
        </div>
      </div>

      {/* 9 Signals Grid (3x3 Layout) */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 sm:gap-5">
        {filteredSignals.map((signal) => (
          <div
            key={signal.id}
            className="signal-ai-card p-4 sm:p-5 flex flex-col justify-between space-y-4"
          >
            {/* Top: Icon + Pair + Strategy + Type Badge + Time */}
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2.5">
                <div className={`w-8 h-8 rounded-full border flex items-center justify-center font-bold text-sm ${signal.iconColor}`}>
                  {signal.iconSymbol}
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-sm text-white tracking-tight">{signal.pair}</span>
                    <span className={`text-[9px] font-bold px-1.5 py-0.2 rounded uppercase ${
                      signal.type === 'BUY' 
                        ? 'bg-emerald-950/80 text-emerald-400 border border-emerald-800/60' 
                        : 'bg-rose-950/80 text-rose-400 border border-rose-800/60'
                    }`}>
                      {signal.type}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-400 font-light mt-0.5">{signal.strategy}</div>
                </div>
              </div>

              <div className="flex items-center gap-1 text-[11px] text-slate-400 font-mono">
                <Clock className="w-3 h-3" />
                <span>{signal.timeframe}</span>
              </div>
            </div>

            {/* Pricing Stats: ENTRY | TOTAL PROFIT | SL */}
            <div className="grid grid-cols-3 gap-2 text-left pt-1 font-mono">
              <div>
                <div className="text-[10px] text-slate-500 tracking-wider uppercase font-sans">ENTRY</div>
                <div className="text-sm font-semibold text-white tracking-tight">{signal.entry}</div>
              </div>
              <div>
                <div className="text-[10px] text-slate-500 tracking-wider uppercase font-sans">TOTAL PROFIT</div>
                <div className="text-sm font-semibold text-slate-200 tracking-tight">{signal.tp}</div>
              </div>
              <div>
                <div className="text-[10px] text-slate-500 tracking-wider uppercase font-sans">SL</div>
                <div className="text-sm font-semibold text-slate-300 tracking-tight">{signal.sl}</div>
              </div>
            </div>

            {/* Striped Lava Energy Bar + Progress Pct */}
            <div className="space-y-1">
              <div className="signal-energy-bar-bg">
                <div 
                  className="signal-energy-bar-fill"
                  style={{ width: `${signal.progress}%` }}
                />
              </div>
              <div className="flex justify-end text-[10px] font-mono text-slate-500">
                {signal.progress}%
              </div>
            </div>

            {/* Bottom: Probability + Risk + Status */}
            <div className="flex items-baseline justify-between pt-1 border-t border-white/5">
              <div>
                <div className="text-2xl font-bold font-sans text-white tracking-tight leading-none">
                  {signal.winProb}
                </div>
                <div className="text-[10px] text-slate-500 font-mono mt-1">
                  RISK : {signal.risk}
                </div>
              </div>

              <span className={`text-[10px] font-mono font-medium px-2.5 py-0.5 rounded-full border flex items-center gap-1.5 ${
                signal.status === 'RUNNING'
                  ? 'bg-orange-950/50 text-orange-400 border-orange-800/40'
                  : 'bg-amber-950/50 text-amber-400 border-amber-800/40'
              }`}>
                <span className="w-1.5 h-1.5 rounded-full bg-orange-400 animate-pulse" />
                {signal.status}
              </span>
            </div>

          </div>
        ))}
      </div>

    </div>
  );
};

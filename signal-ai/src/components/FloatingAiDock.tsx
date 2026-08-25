import React, { useState } from 'react';
import { Sparkles, Mic, Send, ChevronDown, ChevronUp } from 'lucide-react';

export const FloatingAiDock: React.FC = () => {
  // Default to collapsed (minimized) so it never blocks logs or screen content
  const [isExpanded, setIsExpanded] = useState<boolean>(false);
  const [chatInput, setChatInput] = useState<string>('');
  const [aiResponse, setAiResponse] = useState<string | null>(
    'Bitcoin (BTC/USD) is bullish due to a confluence of 118.2K liquidity sweeps, strong Spot ETF net inflows (+$480M today), and an RSI divergence on the 15m/1H charts breaking out above the 117,600 pivot support.'
  );
  const [isAiThinking, setIsAiThinking] = useState<boolean>(false);
  const [activeChip, setActiveChip] = useState<string>('Why is BTC bullish today?');

  const handleAskAi = (promptText: string) => {
    setActiveChip(promptText);
    setChatInput(promptText);
    setIsAiThinking(true);
    setAiResponse(null);

    setTimeout(() => {
      setIsAiThinking(false);
      if (promptText.toLowerCase().includes('btc') || promptText.toLowerCase().includes('bullish')) {
        setAiResponse('Bitcoin (BTC/USD) is bullish due to a confluence of 118.2K liquidity sweeps, strong Spot ETF net inflows (+$480M today), and an RSI divergence on the 15m/1H charts breaking out above the 117,600 pivot support.');
      } else if (promptText.toLowerCase().includes('xau') || promptText.toLowerCase().includes('range')) {
        setAiResponse('XAU/USD is executing a textbook Range Reversal at $3,402.5 support with stochastic oversold recovery and 87% AI pattern alignment aiming for $3,428 target.');
      } else if (promptText.toLowerCase().includes('nas100') || promptText.toLowerCase().includes('breakout')) {
        setAiResponse('NAS100 momentum breakout triggered at 19,840 following semiconductor earnings beats and high-volume index call option accumulation.');
      } else {
        setAiResponse('AI Model analysis confirms multi-timeframe trend alignment with 92% win probability and controlled risk parameters under 1.2%.');
      }
    }, 700);
  };

  // 1. Minimized / Collapsed Floating Pill State
  if (!isExpanded) {
    return (
      <button
        onClick={() => setIsExpanded(true)}
        className="fixed bottom-6 right-6 z-50 flex items-center gap-2.5 px-4 py-2.5 rounded-full bg-black/85 hover:bg-black border border-orange-500/40 text-white shadow-2xl backdrop-blur-xl transition-all cursor-pointer hover:border-orange-400 group shadow-orange-500/20 hover:scale-105"
        title="ขยายหน้าต่าง AI Assistant"
      >
        <div className="w-6 h-6 rounded-full bg-gradient-to-br from-orange-500 to-amber-600 flex items-center justify-center text-white shadow-[0_0_8px_rgba(255,87,34,0.6)]">
          <Sparkles className="w-3.5 h-3.5 fill-current group-hover:rotate-12 transition-transform" />
        </div>
        <span className="text-xs font-medium text-slate-200 group-hover:text-white">Ask AI Assistant</span>
        <ChevronUp className="w-4 h-4 text-slate-400 group-hover:text-orange-400" />
      </button>
    );
  }

  // 2. Expanded Floating AI Assistant Dock
  return (
    <div className="fixed bottom-6 left-1/2 -translate-x-1/2 w-full max-w-2xl px-4 z-50 animate-in fade-in slide-in-from-bottom-4 duration-200">
      <div className="signal-ai-dock p-3.5 space-y-2.5 relative shadow-2xl">
        
        {/* Header with Minimize Button */}
        <div className="flex items-center justify-between pb-1 border-b border-white/5">
          <div className="flex items-center gap-2">
            <div className="w-5 h-5 rounded-full bg-gradient-to-br from-orange-500 to-amber-600 flex items-center justify-center text-white text-[10px]">
              <Sparkles className="w-3 h-3 fill-current" />
            </div>
            <span className="text-xs font-medium text-slate-200">Market Intelligence AI</span>
          </div>

          <button
            onClick={() => setIsExpanded(false)}
            className="flex items-center gap-1 px-2 py-0.5 rounded-md bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white text-[10px] font-mono transition-colors cursor-pointer"
            title="พับหน้าต่าง AI Assistant ลง"
          >
            <ChevronDown className="w-3.5 h-3.5" />
            <span>พับเก็บ (Hide)</span>
          </button>
        </div>

        {/* Quick Prompt Chips */}
        <div className="flex items-center gap-2 overflow-x-auto pb-1 text-[11px] text-slate-300 font-light">
          <button
            onClick={() => handleAskAi('Why is BTC bullish today?')}
            className={`px-3 py-1 rounded-full border transition-colors whitespace-nowrap cursor-pointer ${
              activeChip === 'Why is BTC bullish today?'
                ? 'bg-orange-500/20 border-orange-500/50 text-orange-300 font-medium'
                : 'bg-black/40 hover:bg-black/70 border-white/10 text-slate-300 hover:text-white'
            }`}
          >
            Why is BTC bullish today?
          </button>
          
          <button
            onClick={() => handleAskAi('Explain the XAU range reversal')}
            className={`px-3 py-1 rounded-full border transition-colors whitespace-nowrap cursor-pointer ${
              activeChip === 'Explain the XAU range reversal'
                ? 'bg-orange-500/20 border-orange-500/50 text-orange-300 font-medium'
                : 'bg-black/40 hover:bg-black/70 border-white/10 text-slate-300 hover:text-white'
            }`}
          >
            Explain the XAU range reversal
          </button>
          
          <button
            onClick={() => handleAskAi('Analyze NAS100 breakout')}
            className={`px-3 py-1 rounded-full border transition-colors whitespace-nowrap cursor-pointer ${
              activeChip === 'Analyze NAS100 breakout'
                ? 'bg-orange-500/20 border-orange-500/50 text-orange-300 font-medium'
                : 'bg-black/40 hover:bg-black/70 border-white/10 text-slate-300 hover:text-white'
            }`}
          >
            Analyze NAS100 breakout
          </button>
        </div>

        {/* Input Box */}
        <div className="flex items-center gap-2.5 bg-black/50 border border-white/10 rounded-full px-3.5 py-2">
          <div className="w-6 h-6 rounded-full bg-gradient-to-br from-orange-500 to-amber-600 flex items-center justify-center text-white shadow-[0_0_10px_rgba(255,87,34,0.6)] shrink-0">
            <Sparkles className="w-3.5 h-3.5 fill-current" />
          </div>

          <input
            type="text"
            value={chatInput}
            onChange={(e) => setChatInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && chatInput && handleAskAi(chatInput)}
            placeholder="Ask anything about markets..."
            className="w-full bg-transparent text-xs sm:text-sm text-white placeholder-slate-500 focus:outline-none font-light"
          />

          <button className="p-1 text-slate-400 hover:text-white transition-colors cursor-pointer shrink-0">
            <Mic className="w-4 h-4" />
          </button>

          <button
            onClick={() => chatInput && handleAskAi(chatInput)}
            className="p-1 text-orange-400 hover:text-orange-300 transition-colors cursor-pointer shrink-0"
          >
            <Send className="w-4 h-4" />
          </button>
        </div>

        {/* Live AI Response Bubble */}
        {(isAiThinking || aiResponse) && (
          <div className="p-3.5 rounded-xl bg-black/80 border border-orange-500/30 text-xs text-slate-200 animate-fade-in leading-relaxed">
            {isAiThinking ? (
              <div className="flex items-center gap-2 text-orange-400 font-mono">
                <span className="w-2 h-2 rounded-full bg-orange-400 animate-ping" />
                <span>Analyzing live order flow & NLP sentiment...</span>
              </div>
            ) : (
              <div>
                <span className="text-orange-400 font-bold mr-1.5">✦ Signal AI:</span>
                <span className="text-slate-200 font-light">{aiResponse}</span>
              </div>
            )}
          </div>
        )}

      </div>
    </div>
  );
};

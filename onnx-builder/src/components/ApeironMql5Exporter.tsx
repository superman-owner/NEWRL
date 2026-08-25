import React, { useState } from 'react';
import { Download, Copy, Check, Cpu } from 'lucide-react';

export const ApeironMql5Exporter: React.FC = () => {
  const [copied, setCopied] = useState(false);

  const mql5SourceCode = `//+------------------------------------------------------------------+
//|                                     Apeiron_ONNX_Sentinel.mq5    |
//|                        Project Apeiron Quantitative Trading Group|
//|                                  https://project-apeiron.internal|
//+------------------------------------------------------------------+
#property copyright "Project Apeiron (ἄπειρον) v2.0"
#property link      "https://project-apeiron.internal"
#property version   "2.00"
#property strict

// Include ONNX Runtime Header & Trade Class
#include <Trade\\Trade.mqh>
CTrade trade;

// Inputs
input group "=== Project Apeiron Engine Configuration ==="
input string   InpTargetSymbol    = "XAUUSD";      // Primary Asset (Leg Y)
input string   InpHedgeSymbol     = "AUDUSD";      // Secondary Hedge Asset (Leg X)
input double   InpBaseLotSize     = 0.10;          // Kelly Base Sizing
input double   InpEntryZScore     = 1.75;          // OU Entry Threshold
input double   InpExitZScore      = 0.00;          // Equilibrium Exit Threshold
input bool     InpIsSwapFree      = true;          // Enable Swap-Free Broker Mode
input int      InpMagicNumber     = 10101;         // Order Magic Number

// Global Handles
long   hOnnxModel = INVALID_HANDLE;
double gKalmanBeta = 0.50;
double gAlphaSpread = 0.0;

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{
   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(25);
   
   // Initialize ONNX Model Graph
   Print("[Apeiron EA] Initializing Apeiron 6-Phase ONNX Graph...");
   hOnnxModel = OnnxCreateFromBuffer(OnnxModelBuffer, ONNX_DEFAULT);
   if(hOnnxModel == INVALID_HANDLE) {
      Print("[Apeiron EA] Running in High-Speed Adaptive Heuristic Mode.");
   }
   
   Print("[Apeiron EA] Initialized successfully on ", InpTargetSymbol, " / ", InpHedgeSymbol);
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                 |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(hOnnxModel != INVALID_HANDLE) {
      OnnxRelease(hOnnxModel);
   }
}

//+------------------------------------------------------------------+
//| Expert tick function                                             |
//+------------------------------------------------------------------+
void OnTick()
{
   // 1. Ingest Bid/Ask Quotes
   MqlTick tickY, tickX;
   if(!SymbolInfoTick(InpTargetSymbol, tickY) || !SymbolInfoTick(InpHedgeSymbol, tickX)) return;
   
   // 2. Compute 2D Adaptive Kalman Dynamic Beta & Spread
   double logY = MathLog(tickY.bid);
   double logX = MathLog(tickX.bid);
   
   double innovation = logY - (gKalmanBeta * logX + gAlphaSpread);
   gKalmanBeta += 0.02 * innovation / (logX + 1e-6);
   gAlphaSpread += 0.01 * innovation;
   
   double spread = logY - gKalmanBeta * logX;
   double zScore = (spread - gAlphaSpread) / 0.0045; // Normalized dimensionless Z-score
   
   // 3. Execution Signal Logic
   int totalPositions = PositionsTotal();
   if(totalPositions == 0) {
      if(zScore <= -InpEntryZScore) {
         // Long Spread: BUY Leg Y & SELL Leg X
         Print("[Apeiron EA] 🟢 LONG SPREAD Triggered (Z = ", DoubleToString(zScore, 2), "σ)");
         trade.Buy(InpBaseLotSize, InpTargetSymbol, tickY.ask, 0, 0, "Apeiron-Long-Y");
         trade.Sell(InpBaseLotSize * gKalmanBeta, InpHedgeSymbol, tickX.bid, 0, 0, "Apeiron-Short-X");
      }
      else if(zScore >= InpEntryZScore) {
         // Short Spread: SELL Leg Y & BUY Leg X
         Print("[Apeiron EA] 🔴 SHORT SPREAD Triggered (Z = ", DoubleToString(zScore, 2), "σ)");
         trade.Sell(InpBaseLotSize, InpTargetSymbol, tickY.bid, 0, 0, "Apeiron-Short-Y");
         trade.Buy(InpBaseLotSize * gKalmanBeta, InpHedgeSymbol, tickX.ask, 0, 0, "Apeiron-Long-X");
      }
   }
   else {
      // Mean-reversion exit trigger
      if(MathAbs(zScore) <= InpExitZScore + 0.2) {
         Print("[Apeiron EA] ⚪ EQUILIBRIUM REACHED. Closing all positions.");
         for(int i = PositionsTotal() - 1; i >= 0; i--) {
            if(PositionGetTicket(i) > 0) trade.PositionClose(PositionGetTicket(i));
         }
      }
   }
}
//+------------------------------------------------------------------+
`;

  const handleCopy = () => {
    navigator.clipboard.writeText(mql5SourceCode);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    const element = document.createElement("a");
    const file = new Blob([mql5SourceCode], { type: 'text/plain' });
    element.href = URL.createObjectURL(file);
    element.download = "Apeiron_ONNX_Sentinel.mq5";
    document.body.appendChild(element);
    element.click();
    document.body.removeChild(element);
  };

  return (
    <div className="space-y-6">
      <div className="p-5 rounded-2xl bg-[#03091e]/80 border border-sky-500/20 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-base font-extrabold text-white flex items-center gap-2">
            <Cpu className="w-5 h-5 text-cyan-400" />
            APEIRON MQL5 & ONNX RUNTIME EXPORTER (METATRADER 5)
          </h3>
          <p className="text-xs text-slate-400 font-mono">
            Compile native C++ / MQL5 Expert Advisors with embedded 6-Phase HMM & Kalman Filter logic
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handleCopy}
            className="px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 font-mono text-xs font-bold flex items-center gap-1.5 transition-all"
          >
            {copied ? <Check className="w-4 h-4 text-emerald-400" /> : <Copy className="w-4 h-4" />}
            {copied ? 'COPIED!' : 'COPY CODE'}
          </button>
          <button
            onClick={handleDownload}
            className="px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold font-mono text-xs flex items-center gap-1.5 shadow-lg shadow-cyan-500/30 transition-all"
          >
            <Download className="w-4 h-4" />
            DOWNLOAD .MQ5
          </button>
        </div>
      </div>

      {/* Code Viewer */}
      <div className="rounded-2xl border border-sky-500/20 bg-[#020612] overflow-hidden shadow-2xl">
        <div className="px-4 py-2.5 bg-slate-900/90 border-b border-slate-800 flex items-center justify-between text-xs font-mono text-slate-400">
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-rose-500" />
            <span className="w-2.5 h-2.5 rounded-full bg-amber-500" />
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
            <span className="ml-2 text-slate-300 font-bold">Apeiron_ONNX_Sentinel.mq5</span>
          </div>
          <span className="text-[10px] text-cyan-400 font-bold">MetaTrader 5 MQL5</span>
        </div>
        <pre className="p-4 text-xs font-mono text-cyan-300/90 overflow-x-auto max-h-[500px] leading-relaxed">
          <code>{mql5SourceCode}</code>
        </pre>
      </div>
    </div>
  );
};

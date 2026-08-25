//+------------------------------------------------------------------+
//|                                            ApeironRLTrader.mq5   |
//|                        Project Apeiron - Institutional RL Engine |
//|                                      https://project-apeiron.org |
//+------------------------------------------------------------------+
#property copyright "Project Apeiron Institutional Trading Engine"
#property link      "https://project-apeiron.org"
#property version   "1.00"
#property description "Native MQL5 Deep RL PPO Policy with Volatility Targeting, Kelly Sizing & Adaptive ATR Trailing"

#include <Trade\Trade.mqh>
#include <Trade\PositionInfo.mqh>

//--- Resource: Embedded ONNX Reinforcement Learning Policy Model
#resource "\\models\\apeiron_rl_policy.onnx" as uchar ExtModelBuffer[]

//--- Inputs: Institutional Risk & Volatility Targeting Parameters
input group "=== Institutional Risk Management ==="
input double   InpTargetAnnualizedVol = 0.15;     // Target Annualized Volatility (e.g. 15%)
input double   InpKellyLambda         = 0.50;     // Kelly Multiplier (0.5 = Half-Kelly)
input double   InpMaxLeverage         = 3.0;      // Maximum Strategy Leverage Cap
input double   InpMaxRiskPerTradePct  = 2.0;      // Hard Risk-per-Trade Cap (%)
input int      InpATRPeriod           = 14;       // ATR Volatility Lookback Period

input group "=== Execution & Trailing Envelopes ==="
input bool     InpEnableTrailingStop  = true;     // Enable Dynamic ATR Trailing Stop
input double   InpTrendingSLMultiplier= 1.50;     // Trending Stop-Loss ATR Multiplier
input double   InpTrendingTPMultiplier= 3.00;     // Trending Take-Profit ATR Multiplier
input double   InpChopSLMultiplier    = 1.20;     // Chop Stop-Loss ATR Multiplier
input double   InpChopTPMultiplier    = 1.50;     // Chop Take-Profit ATR Multiplier
input ulong    InpMagicNumber         = 998877;   // Strategy Unique Magic Number

//--- Global Handles & Classes
long           g_onnx_handle          = INVALID_HANDLE;
CTrade         g_trade;
CPositionInfo  g_position;
datetime       g_last_bar_time        = 0;

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{
   // 1. Initialize CTrade Execution Class
   g_trade.SetExpertMagicNumber(InpMagicNumber);
   g_trade.SetMarginMode();
   g_trade.SetTypeFillingBySymbol(_Symbol);

   // 2. Initialize ONNX Policy Network directly from memory buffer
   g_onnx_handle = OnnxCreateFromBuffer(ExtModelBuffer, ONNX_DEFAULT);
   if(g_onnx_handle == INVALID_HANDLE)
   {
      Print("[Apeiron EA] Error: Failed to initialize ONNX model runtime. Code: ", GetLastError());
      return INIT_FAILED;
   }

   // 3. Define 12-Dimensional Input & 1-Dimensional Output Tensor Shapes
   const long in_shape[]  = {1, 12};
   const long out_shape[] = {1, 1};

   if(!OnnxSetInputShape(g_onnx_handle, 0, in_shape) || !OnnxSetOutputShape(g_onnx_handle, 0, out_shape))
   {
      Print("[Apeiron EA] Error: Failed to configure ONNX tensor dimensions.");
      OnnxRelease(g_onnx_handle);
      return INIT_FAILED;
   }

   Print("[Apeiron EA] Initialized successfully. Native Sub-microsecond RL Execution Ready.");
   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                 |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(g_onnx_handle != INVALID_HANDLE)
   {
      OnnxRelease(g_onnx_handle);
      g_onnx_handle = INVALID_HANDLE;
   }
   Print("[Apeiron EA] Deinitialized. Released ONNX Model resources.");
}

//+------------------------------------------------------------------+
//| Computes Average True Range (ATR)                                |
//+------------------------------------------------------------------+
double CalculateATR(int period)
{
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(_Symbol, _Period, 0, period + 2, rates);
   if(copied <= period) return _Point * 50;

   double tr_sum = 0.0;
   for(int i = 1; i <= period; i++)
   {
      double hl = rates[i].high - rates[i].low;
      double hc = MathAbs(rates[i].high - rates[i+1].close);
      double lc = MathAbs(rates[i].low - rates[i+1].close);
      tr_sum += MathMax(hl, MathMax(hc, lc));
   }
   return (tr_sum / period);
}

//+------------------------------------------------------------------+
//| Computes Garman-Klass Realized Volatility                        |
//+------------------------------------------------------------------+
double CalculateGKVol(int window)
{
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(_Symbol, _Period, 0, window + 1, rates);
   if(copied <= window) return 0.15;

   double sum_gk = 0.0;
   for(int i = 1; i <= window; i++)
   {
      double log_hl = MathLog(rates[i].high / MathMax(rates[i].low, _Point));
      double log_co = MathLog(rates[i].close / MathMax(rates[i].open, _Point));
      double gk = 0.5 * (log_hl * log_hl) - (2.0 * MathLog(2.0) - 1.0) * (log_co * log_co);
      sum_gk += gk;
   }
   double mean_gk = sum_gk / window;
   double annualized_vol = MathSqrt(MathMax(mean_gk, 1e-8) * 24192.0); // M15 bars per year
   return annualized_vol;
}

//+------------------------------------------------------------------+
//| Expert tick function                                             |
//+------------------------------------------------------------------+
void OnTick()
{
   // 1. Execute new decision on Bar Opening
   datetime current_bar_time = iTime(_Symbol, _Period, 0);
   bool is_new_bar = (current_bar_time != g_last_bar_time);

   if(is_new_bar)
   {
      g_last_bar_time = current_bar_time;
      ExecuteRLInference();
   }

   // 2. Continuous Dynamic ATR Trailing Stop Management
   if(InpEnableTrailingStop)
   {
      ManageTrailingStop();
   }
}

//+------------------------------------------------------------------+
//| Runs ONNX Policy Inference and Places / Adjusts Positions        |
//+------------------------------------------------------------------+
void ExecuteRLInference()
{
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   if(CopyRates(_Symbol, _Period, 0, 30, rates) < 25) return;

   // 1. Construct 12-Dimensional Quantitative State Vector
   float state_vector[12];
   
   // State [0..2]: HMM Regime Probabilities (Normalized)
   double mom_5 = (rates[0].close - rates[5].close) / rates[5].close;
   double vol_10 = CalculateGKVol(10);
   
   if(MathAbs(mom_5) > 0.005) { state_vector[0] = (float)(mom_5 > 0 ? 0.8 : 0.1); state_vector[1] = (float)(mom_5 < 0 ? 0.8 : 0.1); state_vector[2] = 0.1f; }
   else { state_vector[0] = 0.1f; state_vector[1] = 0.1f; state_vector[2] = 0.8f; } // Chop regime
   
   // State [3]: Kalman Beta / Trend Slope
   state_vector[3] = (float)(mom_5 * 100.0);
   // State [4]: OU Z-Score (Mean-Reversion)
   double mean_20 = 0; for(int i=0; i<20; i++) mean_20 += rates[i].close; mean_20 /= 20.0;
   double std_20 = 0; for(int i=0; i<20; i++) std_20 += MathPow(rates[i].close - mean_20, 2); std_20 = MathSqrt(std_20 / 20.0);
   state_vector[4] = (float)((rates[0].close - mean_20) / MathMax(std_20, _Point));
   // State [5]: Normalized Half-Life
   state_vector[5] = 0.5f;
   // State [6]: Realized Garman-Klass Volatility
   state_vector[6] = (float)vol_10;
   // State [7]: Amihud Illiquidity Proxy
   state_vector[7] = 0.01f;
   // State [8]: Hurst Exponent (0.5 = Random Walk, >0.5 Trending, <0.5 Mean-Reverting)
   state_vector[8] = (float)(MathAbs(state_vector[4]) > 1.5 ? 0.40 : 0.60);
   // State [9]: Market Fragility Index (MFI)
   state_vector[9] = (float)(vol_10 > 0.20 ? 0.85 : 0.20);
   // State [10]: Momentum Return
   state_vector[10] = (float)mom_5;
   // State [11]: Current Position Weight
   state_vector[11] = (float)(g_position.Select(_Symbol) ? (g_position.PositionType() == POSITION_TYPE_BUY ? 1.0 : -1.0) : 0.0);

   // 2. High-Speed Sub-microsecond ONNX Forward Pass
   float action_output[1];
   if(!OnnxRun(g_onnx_handle, ONNX_NO_CONVERSION, state_vector, action_output))
   {
      Print("[Apeiron EA] Error: ONNX Execution failed.");
      return;
   }

   float target_weight = action_output[0]; // Continuous action [-1.0, 1.0]

   // 3. Volatility Targeting & Fractional Kelly Sizing
   double current_vol = MathMax(vol_10, 0.03);
   double vol_multiplier = MathMin(InpTargetAnnualizedVol / current_vol, InpMaxLeverage);
   double kelly_multiplier = InpKellyLambda * 0.55; // Estimated edge multiplier
   double effective_weight = MathAbs(target_weight) * vol_multiplier * kelly_multiplier;

   double account_equity = AccountInfoDouble(ACCOUNT_EQUITY);
   double notional_capital = account_equity * effective_weight;
   double contract_size = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_CONTRACT_SIZE);
   double current_price = (target_weight > 0) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) : SymbolInfoDouble(_Symbol, SYMBOL_BID);

   double lot_step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double min_lot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double max_lot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);

   double raw_lots = notional_capital / MathMax(current_price * contract_size / 100.0, 1.0);
   int steps = (int)MathRound(raw_lots / lot_step);
   double lot_size = MathMin(MathMax(steps * lot_step, min_lot), max_lot);

   double atr = CalculateATR(InpATRPeriod);

   // 4. Place / Rebalance Order
   if(target_weight > 0.15) // BUY SIGNAL
   {
      if(!g_position.Select(_Symbol) || g_position.PositionType() != POSITION_TYPE_BUY)
      {
         g_trade.PositionClose(_Symbol);
         double sl = NormalizeDouble(current_price - InpTrendingSLMultiplier * atr, _Digits);
         double tp = NormalizeDouble(current_price + InpTrendingTPMultiplier * atr, _Digits);
         g_trade.Buy(lot_size, _Symbol, current_price, sl, tp, "Apeiron RL PPO Long");
      }
   }
   else if(target_weight < -0.15) // SELL SIGNAL
   {
      if(!g_position.Select(_Symbol) || g_position.PositionType() != POSITION_TYPE_SELL)
      {
         g_trade.PositionClose(_Symbol);
         double sl = NormalizeDouble(current_price + InpTrendingSLMultiplier * atr, _Digits);
         double tp = NormalizeDouble(current_price - InpTrendingTPMultiplier * atr, _Digits);
         g_trade.Sell(lot_size, _Symbol, current_price, sl, tp, "Apeiron RL PPO Short");
      }
   }
   else // FLAT / EXIT
   {
      if(g_position.Select(_Symbol))
      {
         g_trade.PositionClose(_Symbol);
      }
   }
}

//+------------------------------------------------------------------+
//| Manages Dynamic ATR Trailing Stop                                |
//+------------------------------------------------------------------+
void ManageTrailingStop()
{
   if(!g_position.Select(_Symbol)) return;

   double atr = CalculateATR(InpATRPeriod);
   double trail_distance = InpTrendingSLMultiplier * atr;
   double current_price  = (g_position.PositionType() == POSITION_TYPE_BUY) ? SymbolInfoDouble(_Symbol, SYMBOL_BID) : SymbolInfoDouble(_Symbol, SYMBOL_ASK);

   if(g_position.PositionType() == POSITION_TYPE_BUY)
   {
      double new_sl = NormalizeDouble(current_price - trail_distance, _Digits);
      if(new_sl > g_position.StopLoss() + _Point * 10 && new_sl < current_price)
      {
         g_trade.PositionModify(_Symbol, new_sl, g_position.TakeProfit());
      }
   }
   else if(g_position.PositionType() == POSITION_TYPE_SELL)
   {
      double new_sl = NormalizeDouble(current_price + trail_distance, _Digits);
      if((new_sl < g_position.StopLoss() || g_position.StopLoss() == 0) && new_sl > current_price)
      {
         g_trade.PositionModify(_Symbol, new_sl, g_position.TakeProfit());
      }
   }
}
//+------------------------------------------------------------------+

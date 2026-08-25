"""
Project Apeiron - AI Quant Asset Recommender & Opportunity Engine
Scans Market Watch to recommend optimal pairing assets, lead-lag partners,
and ranks the highest-probability trading opportunities across the entire market.
"""

import numpy as np
import pandas as pd
from itertools import combinations
from typing import Dict, List, Tuple, Optional, Union

from src.models.cointegration import engle_granger_cointegration_test
from src.models.adaptive_kalman import SageHusaAdaptiveKalman
from src.models.ou_process import compute_rolling_ou_features
from src.graph.lead_lag_graph import LeadLagDirectedNetwork


class AssetRecommenderEngine:
    r"""
    AI Quant Asset Recommender & Opportunity Scanner:
    1. Scans candidates to find the highest-affinity pairs for a chosen Target Asset (e.g. XAUUSD).
    2. Identifies Lead-Lag drivers and followers.
    3. Ranks top market-wide statistical arbitrage opportunities across all symbols.
    """
    def __init__(self, p_threshold: float = 0.05, max_half_life: float = 40.0):
        self.p_threshold = float(p_threshold)
        self.max_half_life = float(max_half_life)

    def recommend_for_asset(
        self,
        target_symbol: str,
        price_matrix: pd.DataFrame
    ) -> Dict[str, any]:
        """
        Analyzes all candidates in price_matrix against target_symbol,
        returning ranked recommended pairing assets with comprehensive metrics.
        """
        target = target_symbol.upper().strip()
        symbols = [s for s in price_matrix.columns if s.upper().strip() != target]
        
        if target not in price_matrix.columns:
            # Fallback if target symbol not found in matrix
            target = price_matrix.columns[0]
            symbols = [s for s in price_matrix.columns if s != target]
            
        target_prices = price_matrix[target].values
        log_target = np.log(target_prices)
        
        # Also run Lead-Lag network on the matrix
        returns_matrix = price_matrix.pct_change().dropna()
        ll_net = LeadLagDirectedNetwork(max_lag=4, min_significance=0.005)
        try:
            ll_net.fit(returns_matrix)
            lead_scores = ll_net.lead_scores
        except Exception:
            lead_scores = {s: 0.0 for s in price_matrix.columns}
            
        pair_results = []
        
        for cand in symbols:
            cand_prices = price_matrix[cand].values
            log_cand = np.log(cand_prices)
            
            # 1. Cointegration Test
            try:
                eg_res = engle_granger_cointegration_test(log_target, log_cand)
                p_val = float(eg_res["p_value"])
                adf_stat = float(eg_res["adf_stat"])
                static_beta = float(eg_res["static_beta"])
            except Exception:
                p_val = 0.50
                adf_stat = -1.0
                static_beta = 1.0
                
            # 2. Adaptive Kalman Beta & OU Spread
            akf = SageHusaAdaptiveKalman(initial_beta=static_beta)
            df_akf = akf.filter_series(log_cand, log_target)
            df_ou = compute_rolling_ou_features(df_akf["adaptive_spread"], window=30)
            
            latest_beta = float(df_akf["adaptive_beta"].iloc[-1])
            latest_z = float(df_ou["ou_zscore"].iloc[-1]) if not np.isnan(df_ou["ou_zscore"].iloc[-1]) else 0.0
            half_life = float(df_ou["ou_half_life"].iloc[-1]) if not np.isnan(df_ou["ou_half_life"].iloc[-1]) else 20.0
            half_life = max(half_life, 0.5)
            
            # Correlation
            corr = float(np.corrcoef(target_prices, cand_prices)[0, 1])
            
            # 3. Composite Affinity Scoring (0 - 100%)
            # Weight 1: Cointegration p-value (35 pts)
            coint_score = max(0.0, (1.0 - p_val)) * 35.0
            
            # Weight 2: Fast Mean-Reversion Half-Life (25 pts)
            hl_score = min(1.0, 15.0 / half_life) * 25.0
            
            # Weight 3: Opportunity Deviation |Z| (25 pts)
            z_score_pts = min(1.0, abs(latest_z) / 2.0) * 25.0
            
            # Weight 4: Correlation Consistency (15 pts)
            corr_pts = abs(corr) * 15.0
            
            total_score = round(float(coint_score + hl_score + z_score_pts + corr_pts), 1)
            total_score = min(100.0, max(0.0, total_score))
            
            # Category & Recommended Action
            if abs(latest_z) >= 1.5 and p_val <= 0.05:
                category = "🌟 High-Edge StatArb Spread"
                action = f"LONG SPREAD ({target} / {cand})" if latest_z < -1.5 else f"SHORT SPREAD ({target} / {cand})"
            elif abs(lead_scores.get(target, 0) - lead_scores.get(cand, 0)) > 0.02:
                category = "⚡ Lead-Lag Momentum Channel"
                action = "Follower Momentum Spillover"
            elif p_val <= 0.10:
                category = "🛡️ Structural Cointegrated Hedge"
                action = "Mean-Reverting Equilibrium"
            else:
                category = "📊 Correlated Secondary Factor"
                action = "Monitoring"
                
            pair_results.append({
                "target_symbol": target,
                "recommended_symbol": cand,
                "affinity_score": total_score,
                "category": category,
                "recommended_action": action,
                "adf_pvalue": round(p_val, 4),
                "adf_stat": round(adf_stat, 2),
                "current_z_score": round(latest_z, 2),
                "half_life_bars": round(half_life, 1),
                "dynamic_beta": round(latest_beta, 4),
                "correlation": round(corr * 100, 1),
                "lead_lag_delta": round(lead_scores.get(target, 0) - lead_scores.get(cand, 0), 4)
            })
            
        # Sort by Affinity Score Descending
        pair_results.sort(key=lambda x: x["affinity_score"], reverse=True)
        
        return {
            "selected_asset": target,
            "total_candidates_analyzed": len(symbols),
            "top_recommendations": pair_results[:5],
            "all_ranked_pairs": pair_results
        }

    def scan_market_wide_top_opportunities(
        self,
        price_matrix: pd.DataFrame,
        top_n: int = 5
    ) -> List[Dict[str, any]]:
        """
        Scans all pairwise combinations in the market and returns top alpha opportunities.
        """
        symbols = price_matrix.columns.tolist()
        all_pairs = list(combinations(symbols, 2))
        
        opportunities = []
        
        for sym_a, sym_b in all_pairs:
            p_a = price_matrix[sym_a].values
            p_b = price_matrix[sym_b].values
            
            try:
                eg = engle_granger_cointegration_test(np.log(p_a), np.log(p_b))
                p_val = float(eg["p_value"])
                beta = float(eg["static_beta"])
            except Exception:
                continue
                
            akf = SageHusaAdaptiveKalman(initial_beta=beta)
            df_akf = akf.filter_series(np.log(p_b), np.log(p_a))
            df_ou = compute_rolling_ou_features(df_akf["adaptive_spread"], window=30)
            
            latest_z = float(df_ou["ou_zscore"].iloc[-1]) if not np.isnan(df_ou["ou_zscore"].iloc[-1]) else 0.0
            half_life = float(df_ou["ou_half_life"].iloc[-1]) if not np.isnan(df_ou["ou_half_life"].iloc[-1]) else 20.0
            
            # Opportunity Score
            opp_score = (
                max(0.0, 1.0 - p_val) * 40.0 +
                min(1.0, abs(latest_z) / 2.0) * 35.0 +
                min(1.0, 15.0 / max(half_life, 0.5)) * 25.0
            )
            
            signal = "🟢 STRONG BUY SPREAD" if latest_z < -1.5 else ("🔴 STRONG SELL SPREAD" if latest_z > 1.5 else "⚪ EQUILIBRIUM")
            
            opportunities.append({
                "pair": f"{sym_a} / {sym_b}",
                "symbol_y": sym_a,
                "symbol_x": sym_b,
                "score": round(opp_score, 1),
                "z_score": round(latest_z, 2),
                "half_life": round(half_life, 1),
                "adf_pvalue": round(p_val, 4),
                "signal": signal
            })
            
        opportunities.sort(key=lambda x: x["score"], reverse=True)
        return opportunities[:top_n]

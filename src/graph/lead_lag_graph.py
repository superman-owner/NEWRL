"""
Project Apeiron - Cross-Asset Lead-Lag Directed Graph & Spillover Alpha Engine
Identifies Directed Information Flow, Leader-Follower hierarchies,
and generates Predictive Spillover Momentum Signals.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union


class LeadLagDirectedNetwork:
    r"""
    Directed Lead-Lag Network Analyzer:
    Measures asymmetric lagged cross-correlations to construct Directed Information Flow Graph:
      \rho_{ij}(\tau) = \text{Corr}(X_{i, t-\tau}, X_{j, t}), \quad \tau \in [1, \tau_{max}]
      
    Directed Edge Weight:
      \Delta_{ij} = \max_{\tau \ge 1} \rho_{ij}(\tau) - \max_{\tau \ge 1} \rho_{ji}(\tau)
      
    Net Lead Score:
      \text{LeadScore}(i) = \sum_{j \ne i} \Delta_{ij}
      - Positive: Information Source / Market Leader
      - Negative: Information Receiver / Market Follower
    """
    def __init__(self, max_lag: int = 5, min_significance: float = 0.05):
        self.max_lag = int(max_lag)
        self.min_significance = float(min_significance)
        
        self.symbols: List[str] = []
        self.lead_scores: Dict[str, float] = {}
        self.directed_edges: List[Tuple[str, str, float, int]] = []  # (Leader, Follower, Strength, BestLag)
        self.leader_symbol: str = ""
        self.follower_symbol: str = ""

    def fit(self, returns_df: pd.DataFrame) -> "LeadLagDirectedNetwork":
        """
        Estimates directed lead-lag flow matrix across all asset pairs.
        """
        clean_df = returns_df.dropna().copy()
        self.symbols = clean_df.columns.tolist()
        n = len(self.symbols)
        
        if n < 2:
            raise ValueError("Lead-Lag network requires at least 2 assets.")
            
        directed_edges = []
        lead_scores = {sym: 0.0 for sym in self.symbols}
        
        for i in range(n):
            sym_i = self.symbols[i]
            ret_i = clean_df[sym_i].values
            
            for j in range(i + 1, n):
                sym_j = self.symbols[j]
                ret_j = clean_df[sym_j].values
                
                # Check lags \tau in [1, max_lag]
                max_corr_i_leads_j = -1.0
                best_lag_i = 1
                max_corr_j_leads_i = -1.0
                best_lag_j = 1
                
                for lag in range(1, self.max_lag + 1):
                    # i leads j: ret_i[t-lag] vs ret_j[t]
                    corr_ij = np.corrcoef(ret_i[:-lag], ret_j[lag:])[0, 1]
                    if not np.isnan(corr_ij) and abs(corr_ij) > max_corr_i_leads_j:
                        max_corr_i_leads_j = abs(corr_ij)
                        best_lag_i = lag
                        
                    # j leads i: ret_j[t-lag] vs ret_i[t]
                    corr_ji = np.corrcoef(ret_j[:-lag], ret_i[lag:])[0, 1]
                    if not np.isnan(corr_ji) and abs(corr_ji) > max_corr_j_leads_i:
                        max_corr_j_leads_i = abs(corr_ji)
                        best_lag_j = lag
                        
                delta = max_corr_i_leads_j - max_corr_j_leads_i
                
                if delta > self.min_significance:
                    # sym_i leads sym_j
                    directed_edges.append((sym_i, sym_j, float(delta), best_lag_i))
                    lead_scores[sym_i] += delta
                    lead_scores[sym_j] -= delta
                elif delta < -self.min_significance:
                    # sym_j leads sym_i
                    directed_edges.append((sym_j, sym_i, float(-delta), best_lag_j))
                    lead_scores[sym_j] += (-delta)
                    lead_scores[sym_i] -= (-delta)
                    
        self.directed_edges = directed_edges
        self.lead_scores = lead_scores
        
        self.leader_symbol = max(lead_scores, key=lead_scores.get)
        self.follower_symbol = min(lead_scores, key=lead_scores.get)
        
        return self

    def generate_spillover_forecasts(
        self,
        current_returns: pd.Series
    ) -> pd.Series:
        """
        Generates 1-bar ahead directional forecast for followers based on leader shocks.
        """
        forecasts = pd.Series(0.0, index=self.symbols)
        
        for leader, follower, strength, lag in self.directed_edges:
            leader_ret = current_returns.get(leader, 0.0)
            # Forecast follower move proportional to leader move * spillover strength
            forecasts[follower] += leader_ret * strength
            
        return forecasts

    def get_summary(self) -> Dict[str, any]:
        return {
            "top_market_leader": self.leader_symbol,
            "top_market_follower": self.follower_symbol,
            "lead_scores": self.lead_scores,
            "directed_spillover_channels": self.directed_edges
        }

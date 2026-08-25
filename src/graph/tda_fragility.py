"""
Project Apeiron - Topological Data Analysis (TDA) Market Fragility Engine
Computes Persistent Homology Barcodes, Persistent Entropy, and Market Fragility Index (MFI)
to provide early warning of systemic crashes and liquidity phase transitions.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage
from typing import Dict, Tuple, Optional, Union, List


class TopologicalFragilityDetector:
    r"""
    Topological Data Analysis (TDA) & Persistent Homology Analyzer (Atienza et al., 2020):
    Analyzes the multi-dimensional geometric topology of the financial market.
    
    Mathematical Formulation:
    - Distance Matrix: D_{i,j} = \sqrt{ 2 * (1 - \rho_{i,j}) }
    - Filtration: Vietoris-Rips / Single-Linkage Dendrogram
    - Barcode Lifetimes: L_i = d_i - b_i (Birth to Death distances of \beta_0 components)
    - Topological Scale: \bar{L}(t) = \frac{1}{M} \sum_{i=1}^M L_i
    - Persistent Entropy: E(t) = -\sum_{i=1}^M p_i \ln p_i, \quad p_i = L_i / \sum L_j
    - Market Fragility Index (MFI):
        MFI(t) = 1.0 - (\bar{L}(t) / \sqrt{2})
        - In uncorrelated robust markets (\rho \approx 0): \bar{L} \approx \sqrt{2} -> MFI \approx 0.0
        - In synchronized panic crashes (\rho \to 1): \bar{L} \to 0 -> MFI \to 1.0
    """
    def __init__(
        self,
        fragility_threshold: float = 0.60,
        critical_threshold: float = 0.80
    ):
        self.fragility_threshold = float(fragility_threshold)
        self.critical_threshold = float(critical_threshold)
        
        self.persistent_entropy: float = 0.0
        self.normalized_entropy: float = 1.0
        self.topological_scale: float = 1.414
        self.market_fragility_index: float = 0.0
        self.barcode_lifetimes: List[float] = []
        self.status: str = "Normal"

    def fit(self, returns_df: pd.DataFrame) -> "TopologicalFragilityDetector":
        """
        Fits TDA Persistent Homology on multi-asset returns matrix.
        """
        clean_df = returns_df.dropna().copy()
        symbols = clean_df.columns.tolist()
        n = len(symbols)
        
        if n < 3:
            raise ValueError("TDA requires at least 3 assets to compute topological persistence.")
            
        # 1. Empirical Correlation & Mantegna Distance
        corr = clean_df.corr().values
        corr_clipped = np.clip(corr, -1.0, 1.0)
        dist_mat = np.sqrt(np.maximum(2.0 * (1.0 - corr_clipped), 0.0))
        np.fill_diagonal(dist_mat, 0.0)
        
        # 2. Build Single-Linkage Hierarchical Filtration (Condensed Form)
        condensed_dist = squareform(dist_mat, checks=False)
        link = linkage(condensed_dist, method="single")
        
        # 3. Extract 0-Dimensional Barcode Lifetimes
        # In Single Linkage, N-1 merges occur.
        death_distances = link[:, 2]
        lifetimes = np.sort(death_distances)
        lifetimes = lifetimes[lifetimes > 1e-6]
        
        m = len(lifetimes)
        if m < 2:
            self.persistent_entropy = 0.0
            self.normalized_entropy = 1.0
            self.topological_scale = 1.414
            self.market_fragility_index = 0.0
            self.status = "Normal"
            return self
            
        # 4. Compute Topological Scale & Persistent Entropy
        mean_scale = float(np.mean(lifetimes))
        total_lifetime = np.sum(lifetimes)
        probs = lifetimes / (total_lifetime + 1e-12)
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        max_entropy = np.log(float(m))
        norm_entropy = float(entropy / max_entropy) if max_entropy > 1e-6 else 1.0
        
        # Market Fragility Index (MFI):
        # Scale metric: 1 - (mean_scale / sqrt(2))
        # Uncorrelated baseline has distance ~ sqrt(2) = 1.4142
        mfi_scale = 1.0 - (mean_scale / np.sqrt(2.0))
        mfi = float(np.clip(mfi_scale, 0.0, 1.0))
        
        self.topological_scale = mean_scale
        self.persistent_entropy = float(entropy)
        self.normalized_entropy = float(norm_entropy)
        self.market_fragility_index = mfi
        self.barcode_lifetimes = lifetimes.tolist()
        
        if mfi >= self.critical_threshold:
            self.status = "Critical Fragility (Pre-Crash Shock Alert)"
        elif mfi >= self.fragility_threshold:
            self.status = "Elevated Fragility"
        else:
            self.status = "Normal Structure (Robust)"
            
        return self

    def get_summary(self) -> Dict[str, any]:
        return {
            "market_fragility_index": self.market_fragility_index,
            "topological_scale": self.topological_scale,
            "normalized_entropy": self.normalized_entropy,
            "persistent_entropy": self.persistent_entropy,
            "status": self.status,
            "is_stressed": self.market_fragility_index >= self.fragility_threshold
        }

    def compute_rolling_fragility(
        self,
        returns_df: pd.DataFrame,
        window: int = 60
    ) -> pd.DataFrame:
        """
        Computes rolling zero-lookahead Market Fragility Index (MFI).
        """
        n_bars = len(returns_df)
        mfis = np.full(n_bars, np.nan)
        scales = np.full(n_bars, np.nan)
        alerts = np.zeros(n_bars, dtype=bool)
        
        for t in range(window, n_bars):
            window_slice = returns_df.iloc[t - window : t]
            self.fit(window_slice)
            mfis[t] = self.market_fragility_index
            scales[t] = self.topological_scale
            alerts[t] = self.market_fragility_index >= self.fragility_threshold
            
        df_tda = pd.DataFrame({
            "tda_mfi": mfis,
            "tda_scale": scales,
            "tda_fragile_alert": alerts
        }, index=returns_df.index)
        
        return df_tda

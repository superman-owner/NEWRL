"""
Project Apeiron - Minimum Spanning Tree (MST) Asset Network Engine
Constructs financial asset correlation networks via Mantegna Metric Distances,
computes Normalized Tree Length (NTL), and detects Systemic Risk Hubs.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional, Union


class UnionFind:
    """Disjoint-Set data structure for Kruskal's algorithm."""
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, u: int) -> int:
        if self.parent[u] != u:
            self.parent[u] = self.find(self.parent[u])
        return self.parent[u]

    def union(self, u: int, v: int) -> bool:
        root_u = self.find(u)
        root_v = self.find(v)
        if root_u == root_v:
            return False
        if self.rank[root_u] < self.rank[root_v]:
            self.parent[root_u] = root_v
        elif self.rank[root_u] > self.rank[root_v]:
            self.parent[root_v] = root_u
        else:
            self.parent[root_v] = root_u
            self.rank[root_u] += 1
        return True


class MinimumSpanningTreeNetwork:
    r"""
    Minimum Spanning Tree (MST) Network Analyzer (Mantegna, 1999):
    Constructs the most economically meaningful backbone of an N-asset correlation matrix.
    
    Metrics:
    - Mantegna Distance: d_{i,j} = \sqrt{ 2 * (1 - \rho_{i,j}) }
    - Normalized Tree Length (NTL): L(t) = \frac{1}{N - 1} \sum_{(i,j) \in MST} d_{i,j}
    - Degree & Betweenness Centrality (Identifies Systemic Risk Hubs)
    """
    def __init__(self):
        self.edges: List[Tuple[str, str, float]] = []
        self.adj_matrix: Optional[pd.DataFrame] = None
        self.degrees: Dict[str, int] = {}
        self.normalized_tree_length: float = 0.0
        self.hub_symbol: str = ""

    def compute_distance_matrix(self, corr: np.ndarray) -> np.ndarray:
        r"""
        Computes Mantegna metric distance:
          d_{i,j} = \sqrt{2 * (1 - \rho_{i,j})}
        """
        corr_clipped = np.clip(corr, -1.0, 1.0)
        dist = np.sqrt(np.maximum(2.0 * (1.0 - corr_clipped), 0.0))
        np.fill_diagonal(dist, 0.0)
        return dist

    def fit(self, returns_df: pd.DataFrame) -> "MinimumSpanningTreeNetwork":
        """
        Constructs MST from multi-asset return DataFrame.
        """
        clean_df = returns_df.dropna().copy()
        symbols = clean_df.columns.tolist()
        n = len(symbols)
        
        if n < 2:
            raise ValueError("MST requires at least 2 assets in returns matrix.")
            
        # 1. Empirical Correlation & Mantegna Distance
        corr = clean_df.corr().values
        dist_mat = self.compute_distance_matrix(corr)
        
        # 2. Extract All Edges (Upper Triangle)
        all_edges = []
        for i in range(n):
            for j in range(i + 1, n):
                all_edges.append((i, j, dist_mat[i, j]))
                
        # Sort edges by increasing distance
        all_edges.sort(key=lambda x: x[2])
        
        # 3. Kruskal's Algorithm to form MST (N-1 edges)
        uf = UnionFind(n)
        mst_edges = []
        total_length = 0.0
        degree_counts = {sym: 0 for sym in symbols}
        
        for u_idx, v_idx, w in all_edges:
            if uf.union(u_idx, v_idx):
                u_sym = symbols[u_idx]
                v_sym = symbols[v_idx]
                mst_edges.append((u_sym, v_sym, float(w)))
                total_length += float(w)
                degree_counts[u_sym] += 1
                degree_counts[v_sym] += 1
                if len(mst_edges) == n - 1:
                    break
                    
        self.edges = mst_edges
        self.degrees = degree_counts
        self.normalized_tree_length = float(total_length / (n - 1))
        
        # Determine Hub Asset (Node with highest degree centrality)
        self.hub_symbol = max(degree_counts, key=degree_counts.get)
        
        # Build Adjacency Matrix
        adj = pd.DataFrame(0.0, index=symbols, columns=symbols)
        for u, v, w in mst_edges:
            adj.loc[u, v] = w
            adj.loc[v, u] = w
        self.adj_matrix = adj
        
        return self

    def get_summary(self) -> Dict[str, any]:
        return {
            "normalized_tree_length": self.normalized_tree_length,
            "hub_asset": self.hub_symbol,
            "max_degree": self.degrees.get(self.hub_symbol, 0),
            "degrees": self.degrees,
            "mst_edges": self.edges
        }

    def compute_rolling_ntl(
        self,
        returns_df: pd.DataFrame,
        window: int = 60
    ) -> pd.Series:
        """
        Computes rolling zero-lookahead Normalized Tree Length (NTL).
        A sharp drop in NTL indicates market correlation compression / crash panic.
        """
        n_bars = len(returns_df)
        ntl_series = np.full(n_bars, np.nan)
        
        for t in range(window, n_bars):
            window_slice = returns_df.iloc[t - window : t]
            self.fit(window_slice)
            ntl_series[t] = self.normalized_tree_length
            
        return pd.Series(ntl_series, index=returns_df.index, name="rolling_ntl")

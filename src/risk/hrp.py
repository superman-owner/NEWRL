"""
Project Apeiron - Hierarchical Risk Parity (HRP) Engine
Implements Marcos Lopez de Prado (2016) Non-Euclidean Portfolio Allocation:
1. Tree Clustering (Correlation Distance Matrix)
2. Quasi-Diagonalization (Dendrogram Reordering)
3. Recursive Bisection (Inverse-Variance Cluster Allocation)
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform
from typing import List, Union, Optional, Dict


class HierarchicalRiskParity:
    r"""
    Hierarchical Risk Parity (HRP) Portfolio Optimizer:
    Allocates capital across N assets without matrix inversion (\Sigma^-1),
    preventing error maximization of classical Markowitz Mean-Variance.
    """
    def __init__(self, linkage_method: str = "single"):
        self.linkage_method = linkage_method
        self.weights: Optional[pd.Series] = None
        self.ordered_symbols: List[str] = []

    def compute_distance_matrix(self, corr: np.ndarray) -> np.ndarray:
        r"""
        Computes correlation distance metric:
          D_{i,j} = \sqrt{ 0.5 * (1 - \rho_{i,j}) }
        """
        corr_clipped = np.clip(corr, -1.0, 1.0)
        dist = np.sqrt(0.5 * (1.0 - corr_clipped))
        np.fill_diagonal(dist, 0.0)
        return dist

    def _get_quasi_diag(self, link: np.ndarray) -> List[int]:
        """
        Sorts clustered items to quasi-diagonalize the covariance matrix.
        """
        root = to_tree(link, rd=False)
        
        def _traverse(node):
            if node.is_leaf():
                return [node.id]
            return _traverse(node.left) + _traverse(node.right)
            
        return _traverse(root)

    def _get_cluster_variance(self, cov: np.ndarray, items: List[int]) -> float:
        r"""
        Computes the aggregate variance of a cluster under inverse-variance weighting:
          V = w_c^T \Sigma_c w_c
        """
        sub_cov = cov[np.ix_(items, items)]
        # Inverse-variance intra-cluster weights
        diag_vars = np.diag(sub_cov)
        diag_vars = np.maximum(diag_vars, 1e-8)
        inv_vars = 1.0 / diag_vars
        w = inv_vars / np.sum(inv_vars)
        
        cluster_var = float(w @ sub_cov @ w.T)
        return max(cluster_var, 1e-8)

    def _recursive_bisection(self, cov: np.ndarray, ordered_items: List[int]) -> np.ndarray:
        r"""
        Recursively bisects clusters and allocates capital inversely to cluster risk.
        """
        weights = np.ones(len(ordered_items), dtype=float)
        clusters = [ordered_items]
        
        while len(clusters) > 0:
            next_clusters = []
            for cluster in clusters:
                if len(cluster) > 1:
                    # Split cluster into two equal halves
                    mid = len(cluster) // 2
                    c1 = cluster[:mid]
                    c2 = cluster[mid:]
                    
                    v1 = self._get_cluster_variance(cov, c1)
                    v2 = self._get_cluster_variance(cov, c2)
                    
                    # Split factor \alpha_1
                    alpha1 = 1.0 - (v1 / (v1 + v2))
                    alpha2 = 1.0 - alpha1
                    
                    # Scale weights of items in each half
                    for idx in c1:
                        weights[ordered_items.index(idx)] *= alpha1
                    for idx in c2:
                        weights[ordered_items.index(idx)] *= alpha2
                        
                    next_clusters.append(c1)
                    next_clusters.append(c2)
                    
            clusters = next_clusters
            
        return weights

    def allocate(
        self,
        returns: pd.DataFrame
    ) -> pd.Series:
        """
        Allocates risk-parity weights for multi-asset DataFrame of returns.
        Columns: Asset symbols
        Index: Timestamps
        """
        clean_rets = returns.dropna().copy()
        symbols = clean_rets.columns.tolist()
        n_assets = len(symbols)
        
        if n_assets == 1:
            return pd.Series([1.0], index=symbols)
            
        # 1. Empirical Correlation & Covariance (Annualized ~ 252)
        cov = clean_rets.cov().values * 252.0
        corr = clean_rets.corr().values
        
        # 2. Distance Matrix & Hierarchical Clustering
        dist_matrix = self.compute_distance_matrix(corr)
        condensed_dist = squareform(dist_matrix, checks=False)
        link = linkage(condensed_dist, method=self.linkage_method)
        
        # 3. Quasi-Diagonalization
        sort_order = self._get_quasi_diag(link)
        self.ordered_symbols = [symbols[i] for i in sort_order]
        
        # 4. Recursive Bisection Allocation
        hrp_weights_ordered = self._recursive_bisection(cov, sort_order)
        
        # Map weights back to original symbol ordering
        weight_dict = {symbols[orig_idx]: hrp_weights_ordered[sort_order.index(orig_idx)] for orig_idx in range(n_assets)}
        
        self.weights = pd.Series(weight_dict)[symbols]
        # Normalize to ensure exactly 1.0 sum
        self.weights = self.weights / self.weights.sum()
        
        return self.weights

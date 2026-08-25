"""
Project Apeiron - Combinatorial Purged Cross-Validation (CPCV) Engine
Implements Marcos Lopez de Prado (2018) Combinatorial Cross-Validation with Purging & Embargoing
and calculates Probability of Backtest Overfitting (PBO).
"""

import itertools
import numpy as np
import pandas as pd
from typing import Generator, Tuple, List, Dict, Optional, Union


class CombinatorialPurgedCV:
    r"""
    Combinatorial Purged Cross-Validation (CPCV) Generator:
    Splits time series of length T into N groups, choosing k groups as test partitions,
    yielding \binom{N}{k} distinct backtest paths with strict Information Leak Purging and Embargoing.
    """
    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        embargo_pct: float = 0.01
    ):
        self.n_splits = int(n_splits)
        self.n_test = int(n_test_splits)
        self.embargo_pct = float(embargo_pct)
        self.total_combinations = int(
            np.math.comb(self.n_splits, self.n_test)
            if hasattr(np, "math") and hasattr(np.math, "comb")
            else len(list(itertools.combinations(range(self.n_splits), self.n_test)))
        )

    def split(
        self,
        data: Union[pd.DataFrame, pd.Series, np.ndarray],
        holding_period: int = 1
    ) -> Generator[Tuple[np.ndarray, np.ndarray, int], None, None]:
        """
        Yields (train_indices, test_indices, combo_idx) for each combinatorial split.
        """
        n_samples = len(data)
        indices = np.arange(n_samples)
        
        # 1. Divide into N contiguous groups
        group_bounds = np.linspace(0, n_samples, self.n_splits + 1, dtype=int)
        groups = [
            (group_bounds[i], group_bounds[i + 1])
            for i in range(self.n_splits)
        ]
        
        embargo_size = int(np.ceil(n_samples * self.embargo_pct))
        
        # 2. Generate all combinations of k test groups
        all_combos = list(itertools.combinations(range(self.n_splits), self.n_test))
        
        for combo_idx, test_group_indices in enumerate(all_combos):
            test_mask = np.zeros(n_samples, dtype=bool)
            test_ranges = []
            
            for g_idx in test_group_indices:
                start_idx, end_idx = groups[g_idx]
                test_mask[start_idx:end_idx] = True
                test_ranges.append((start_idx, end_idx))
                
            # Initial train mask is the complement of test mask
            train_mask = ~test_mask
            
            # 3. Apply Purging & Embargoing
            for test_start, test_end in test_ranges:
                # Purging: Remove samples immediately before test period if holding_period > 1
                if holding_period > 1:
                    purge_start = max(0, test_start - holding_period)
                    train_mask[purge_start:test_start] = False
                    
                # Embargoing: Remove samples immediately after test period
                embargo_end = min(n_samples, test_end + embargo_size)
                train_mask[test_end:embargo_end] = False
                
            train_indices = indices[train_mask]
            test_indices = indices[test_mask]
            
            yield train_indices, test_indices, combo_idx

    def compute_pbo(
        self,
        is_performances: Union[List[float], np.ndarray],
        oos_performances: Union[List[float], np.ndarray]
    ) -> Dict[str, any]:
        """
        Computes Probability of Backtest Overfitting (PBO).
        Measures the probability that the best In-Sample model underperforms the median Out-of-Sample model.
        """
        is_perf = np.asarray(is_performances, dtype=float)
        oos_perf = np.asarray(oos_performances, dtype=float)
        
        n_models = len(is_perf)
        if n_models < 2:
            return {"pbo": 0.0, "is_overfit": False, "oos_rank": 1.0}
            
        best_is_idx = np.argmax(is_perf)
        best_oos_val = oos_perf[best_is_idx]
        
        # Rank of the chosen model in OOS (0.0 = worst, 1.0 = best)
        rank_oos = float(np.sum(oos_perf <= best_oos_val) / n_models)
        
        # PBO proxy from the OOS rank of the model selected in-sample.
        # The previous implementation counted observations below the OOS median,
        # which is ~50% by definition and therefore could not diagnose selection.
        median_oos = np.median(oos_perf)
        pbo = float(1.0 - rank_oos)
        
        return {
            "pbo": pbo,
            "is_overfit": pbo > 0.30 or rank_oos < 0.50,
            "selected_model_oos_rank": rank_oos,
            "oos_median": float(median_oos),
            "oos_mean": float(np.mean(oos_perf)),
            "oos_std": float(np.std(oos_perf))
        }

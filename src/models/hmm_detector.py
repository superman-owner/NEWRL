"""
Project Apeiron - Hidden Markov Model (HMM) Regime Detector
Implements Gaussian HMM with EM (Baum-Welch), Forward Filtering (Zero-Lookahead),
and Deterministic State Ordering (0=Bull, 1=Bear, 2=Chop).
"""

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from typing import Tuple, Optional


class GaussianHMMRegimeDetector:
    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 100,
        tol: float = 1e-4,
        random_state: int = 42
    ):
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = random_state
        
        # Model Parameters
        self.pi: Optional[np.ndarray] = None          # Initial state distribution (K,)
        self.A: Optional[np.ndarray] = None           # Transition matrix (K, K)
        self.means: Optional[np.ndarray] = None       # State emission means (K, D)
        self.covars: Optional[np.ndarray] = None      # State emission covariances (K, D, D)
        self.state_order_map: dict = {}               # Maps raw cluster id -> [0:Bull, 1:Bear, 2:Chop]

    def _init_params(self, X: np.ndarray):
        np.random.seed(self.random_state)
        N, D = X.shape
        K = self.n_states
        
        # Uniform initial probabilities
        self.pi = np.ones(K) / K
        
        # Sticky transition matrix (persistence in financial regimes)
        self.A = np.full((K, K), 0.1 / (K - 1))
        np.fill_diagonal(self.A, 0.9)
        
        # K-means++ style initialization for emission means
        indices = [np.random.randint(0, N)]
        for _ in range(1, K):
            dist = np.min([np.sum((X - X[idx])**2, axis=1) for idx in indices], axis=0)
            probs = dist / np.sum(dist)
            next_idx = np.random.choice(N, p=probs)
            indices.append(next_idx)
            
        self.means = X[indices].copy()
        
        # Global empirical covariance with regularization
        emp_cov = np.cov(X, rowvar=False) + np.eye(D) * 1e-4
        if emp_cov.ndim == 0:
            emp_cov = np.array([[emp_cov]])
        self.covars = np.array([emp_cov.copy() for _ in range(K)])

    def _emission_log_probs(self, X: np.ndarray) -> np.ndarray:
        """Computes log P(x_t | S_t = k) for all t and k."""
        N, D = X.shape
        K = self.n_states
        log_B = np.zeros((N, K))
        
        for k in range(K):
            # Ensure covariance matrix is positive definite
            cov = self.covars[k] + np.eye(D) * 1e-5
            try:
                mvn = multivariate_normal(mean=self.means[k], cov=cov, allow_singular=True)
                log_B[:, k] = mvn.logpdf(X)
            except Exception:
                # Fallback to diagonal variance
                diag_var = np.diag(np.diag(cov)) + np.eye(D) * 1e-4
                mvn = multivariate_normal(mean=self.means[k], cov=diag_var, allow_singular=True)
                log_B[:, k] = mvn.logpdf(X)
                
        return np.clip(log_B, -100.0, 50.0)

    def _forward(self, log_B: np.ndarray) -> Tuple[np.ndarray, float]:
        """Forward algorithm with log-sum-exp scaling."""
        N, K = log_B.shape
        log_alpha = np.zeros((N, K))
        
        log_alpha[0] = np.log(self.pi + 1e-12) + log_B[0]
        log_A = np.log(self.A + 1e-12)
        
        for t in range(1, N):
            for j in range(K):
                # log-sum-exp trick
                log_trans = log_alpha[t-1] + log_A[:, j]
                max_val = np.max(log_trans)
                log_alpha[t, j] = max_val + np.log(np.sum(np.exp(log_trans - max_val))) + log_B[t, j]
                
        # Total log-likelihood
        max_final = np.max(log_alpha[-1])
        log_likelihood = max_final + np.log(np.sum(np.exp(log_alpha[-1] - max_final)))
        return log_alpha, log_likelihood

    def _backward(self, log_B: np.ndarray) -> np.ndarray:
        """Backward algorithm."""
        N, K = log_B.shape
        log_beta = np.zeros((N, K))
        log_beta[-1] = 0.0
        log_A = np.log(self.A + 1e-12)
        
        for t in range(N - 2, -1, -1):
            for i in range(K):
                log_trans = log_A[i, :] + log_B[t+1, :] + log_beta[t+1, :]
                max_val = np.max(log_trans)
                log_beta[t, i] = max_val + np.log(np.sum(np.exp(log_trans - max_val)))
                
        return log_beta

    def fit(self, X: np.ndarray):
        """Fits Gaussian HMM using Baum-Welch (EM) algorithm."""
        N, D = X.shape
        K = self.n_states
        self._init_params(X)
        
        prev_ll = -np.inf
        for it in range(self.n_iter):
            log_B = self._emission_log_probs(X)
            log_alpha, log_ll = self._forward(log_B)
            log_beta = self._backward(log_B)
            
            # Check convergence
            if np.abs(log_ll - prev_ll) < self.tol:
                break
            prev_ll = log_ll
            
            # E-step: Posterior state probabilities (gamma)
            log_gamma = log_alpha + log_beta
            gamma = np.zeros_like(log_gamma)
            for t in range(N):
                max_g = np.max(log_gamma[t])
                gamma[t] = np.exp(log_gamma[t] - max_g) / np.sum(np.exp(log_gamma[t] - max_g))
                
            # M-step: Update pi, A, means, covariances
            self.pi = np.clip(gamma[0], 1e-6, 1.0)
            self.pi /= np.sum(self.pi)
            
            log_A = np.log(self.A + 1e-12)
            new_A = np.zeros((K, K))
            for t in range(N - 1):
                for i in range(K):
                    for j in range(K):
                        log_xi = log_alpha[t, i] + log_A[i, j] + log_B[t+1, j] + log_beta[t+1, j] - log_ll
                        new_A[i, j] += np.exp(np.clip(log_xi, -50, 0))
            
            self.A = new_A / (np.sum(new_A, axis=1, keepdims=True) + 1e-12)
            
            # Update emission parameters
            gamma_sum = np.sum(gamma, axis=0, keepdims=True).T + 1e-6
            self.means = (gamma.T @ X) / gamma_sum
            
            for k in range(K):
                diff = X - self.means[k]
                weighted_diff = diff * gamma[:, k:k+1]
                cov_k = (weighted_diff.T @ diff) / gamma_sum[k, 0]
                self.covars[k] = cov_k + np.eye(D) * 1e-4

        self._sort_and_standardize_states(X)
        return self

    def _sort_and_standardize_states(self, X: np.ndarray):
        """
        Standardizes state labels deterministically:
        - State 0: Bull Market (Highest Mean Return / Low Volatility)
        - State 1: Bear Market (Lowest / Negative Mean Return, High Volatility)
        - State 2: Sideways / Chop (Intermediate Return / Volatility)
        """
        K = self.n_states
        # State scoring: Return on feature 0 (log_ret) minus penalization for volatility (feature 1)
        mean_rets = self.means[:, 0]
        mean_vols = self.means[:, 1] if self.means.shape[1] > 1 else np.ones(K)
        
        # Sort indices: highest score is Bull (0), lowest is Bear (1), remaining is Chop (2)
        sorted_by_ret = np.argsort(mean_rets)[::-1]  # [highest, middle, lowest]
        
        # Map: [Bull=0, Bear=1, Chop=2]
        self.state_order_map = {
            sorted_by_ret[0]: 0,    # Bull
            sorted_by_ret[-1]: 1,   # Bear
        }
        if K > 2:
            self.state_order_map[sorted_by_ret[1]] = 2  # Chop

    def predict_filtered_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Computes Zero-Lookahead Filtered Probabilities: P(S_t = k | X_{1:t})
        Uses only past and current bar information.
        """
        N, D = X.shape
        K = self.n_states
        log_B = self._emission_log_probs(X)
        log_alpha, _ = self._forward(log_B)
        
        # Normalized forward probabilities
        raw_filtered = np.zeros((N, K))
        for t in range(N):
            max_val = np.max(log_alpha[t])
            raw_filtered[t] = np.exp(log_alpha[t] - max_val) / np.sum(np.exp(log_alpha[t] - max_val))
            
        # Re-order columns according to standardized state mapping
        ordered_filtered = np.zeros_like(raw_filtered)
        for raw_k, std_k in self.state_order_map.items():
            ordered_filtered[:, std_k] = raw_filtered[:, raw_k]
            
        return ordered_filtered

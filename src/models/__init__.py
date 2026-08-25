"""
Project Apeiron - Models Module
"""

from .hmm_detector import GaussianHMMRegimeDetector
from .kalman_filter import KalmanHedgeRatioEstimator
from .ou_process import OrnsteinUhlenbeckEstimator, compute_rolling_ou_features
from .cointegration import augmented_dickey_fuller_test, engle_granger_cointegration_test, scan_cointegrated_pairs
from .adaptive_kalman import SageHusaAdaptiveKalman
from .johansen_vecm import JohansenBasketCointegration

__all__ = [
    "GaussianHMMRegimeDetector",
    "KalmanHedgeRatioEstimator",
    "OrnsteinUhlenbeckEstimator",
    "compute_rolling_ou_features",
    "augmented_dickey_fuller_test",
    "engle_granger_cointegration_test",
    "scan_cointegrated_pairs",
    "SageHusaAdaptiveKalman",
    "JohansenBasketCointegration"
]

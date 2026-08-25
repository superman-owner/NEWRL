"""
Project Apeiron - Institutional Falsification & Anti-Overfitting Suite
"""

from .fracdiff import FractionalDifferentiator
from .cpcv import CombinatorialPurgedCV
from .deflated_sharpe import DeflatedSharpeRatio

__all__ = [
    "FractionalDifferentiator",
    "CombinatorialPurgedCV",
    "DeflatedSharpeRatio"
]

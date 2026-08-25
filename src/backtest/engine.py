"""
Project Apeiron - Institutional Backtesting Engine
Calculates returns, slippage/frictional costs, drawdowns, and institutional risk metrics
for single-asset and 2-leg pairs trading strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional


class BacktestEngine:
    def __init__(
        self,
        transaction_cost_bps: float = 5.0,  # 5 basis points (0.05%) per turnover
        risk_free_rate: float = 0.02         # 2% annual risk-free rate
    ):
        self.cost_per_trade = transaction_cost_bps / 10000.0
        self.rf = risk_free_rate

    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes single-asset backtest on DataFrame containing 'log_ret' and 'position_weight'.
        """
        data = df.copy()
        
        # Simple arithmetic returns from log returns
        asset_ret = np.exp(data["log_ret"]) - 1.0
        data["asset_ret"] = asset_ret
        
        # Portfolio Turnover and Transaction Costs
        weight = data["position_weight"]
        turnover = np.abs(weight - weight.shift(1).fillna(0.0))
        costs = turnover * self.cost_per_trade
        data["costs"] = costs
        
        # Strategy Return = Position * Asset Return - Costs
        data["strat_ret"] = (weight * asset_ret) - costs
        
        # Cumulative Equity Curves (Starting from $10,000)
        initial_capital = 10000.0
        data["strat_equity"] = initial_capital * (1.0 + data["strat_ret"]).cumprod()
        data["bench_equity"] = initial_capital * (1.0 + asset_ret).cumprod()
        
        # Drawdowns
        strat_peak = data["strat_equity"].cummax()
        data["strat_drawdown"] = (data["strat_equity"] - strat_peak) / strat_peak
        
        bench_peak = data["bench_equity"].cummax()
        data["bench_drawdown"] = (data["bench_equity"] - bench_peak) / bench_peak
        
        # Performance Metrics Computation
        metrics = self._compute_metrics(data, strat_col="strat_ret", bench_col="asset_ret", active_col="position_weight")
        
        return data, metrics

    def run_pairs(
        self,
        df: pd.DataFrame,
        y_col: str = "y_close",
        x_col: str = "x_close"
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes 2-leg Statistical Arbitrage (Pairs Trading) backtest:
        - Position Y: 'position_y'
        - Position X: 'position_x'
        """
        data = df.copy()
        
        ret_y = data[y_col].pct_change().fillna(0.0)
        ret_x = data[x_col].pct_change().fillna(0.0)
        data["ret_y"] = ret_y
        data["ret_x"] = ret_x
        
        # 2-Leg Turnover & Transaction Costs
        pos_y = data["position_y"]
        pos_x = data["position_x"]
        
        turnover_y = np.abs(pos_y - pos_y.shift(1).fillna(0.0))
        turnover_x = np.abs(pos_x - pos_x.shift(1).fillna(0.0))
        total_turnover = turnover_y + turnover_x
        costs = total_turnover * self.cost_per_trade
        
        data["turnover_y"] = turnover_y
        data["turnover_x"] = turnover_x
        data["total_turnover"] = total_turnover
        data["costs"] = costs
        
        # Net Strategy Return
        gross_ret = (pos_y * ret_y) + (pos_x * ret_x)
        strat_ret = gross_ret - costs
        data["gross_ret"] = gross_ret
        data["strat_ret"] = strat_ret
        
        # Benchmark: Equal-weighted 50/50 Buy & Hold of Y and X
        bench_ret = 0.5 * ret_y + 0.5 * ret_x
        data["bench_ret"] = bench_ret
        
        # Cumulative Equities
        initial_capital = 10000.0
        data["strat_equity"] = initial_capital * (1.0 + strat_ret).cumprod()
        data["bench_equity"] = initial_capital * (1.0 + bench_ret).cumprod()
        
        # Drawdowns
        strat_peak = data["strat_equity"].cummax()
        data["strat_drawdown"] = (data["strat_equity"] - strat_peak) / strat_peak
        
        bench_peak = data["bench_equity"].cummax()
        data["bench_drawdown"] = (data["bench_equity"] - bench_peak) / bench_peak
        
        # Active exposure indicator
        data["active_exposure"] = (np.abs(pos_y) + np.abs(pos_x)) > 0.05
        
        metrics = self._compute_metrics(data, strat_col="strat_ret", bench_col="bench_ret", active_col="active_exposure")
        
        return data, metrics

    def _compute_metrics(
        self,
        data: pd.DataFrame,
        strat_col: str = "strat_ret",
        bench_col: str = "asset_ret",
        active_col: str = "position_weight"
    ) -> Dict[str, Any]:
        n_days = len(data)
        years = n_days / 252.0
        
        # Returns
        strat_total_ret = (data["strat_equity"].iloc[-1] / data["strat_equity"].iloc[0]) - 1.0
        bench_total_ret = (data["bench_equity"].iloc[-1] / data["bench_equity"].iloc[0]) - 1.0
        
        strat_cagr = (1.0 + strat_total_ret) ** (1.0 / max(years, 0.1)) - 1.0
        bench_cagr = (1.0 + bench_total_ret) ** (1.0 / max(years, 0.1)) - 1.0
        
        # Volatilities (Annualized)
        strat_vol = data[strat_col].std() * np.sqrt(252)
        bench_vol = data[bench_col].std() * np.sqrt(252)
        
        # Sharpe Ratios
        strat_sharpe = (strat_cagr - self.rf) / (strat_vol + 1e-8)
        bench_sharpe = (bench_cagr - self.rf) / (bench_vol + 1e-8)
        
        # Sortino Ratios (Downside deviation only)
        strat_downside = data[strat_col][data[strat_col] < 0].std() * np.sqrt(252)
        bench_downside = data[bench_col][data[bench_col] < 0].std() * np.sqrt(252)
        strat_sortino = (strat_cagr - self.rf) / (strat_downside + 1e-8)
        bench_sortino = (bench_cagr - self.rf) / (bench_downside + 1e-8)
        
        # Max Drawdowns
        strat_mdd = data["strat_drawdown"].min()
        bench_mdd = data["bench_drawdown"].min()
        
        # Calmar Ratio
        strat_calmar = strat_cagr / (abs(strat_mdd) + 1e-8)
        bench_calmar = bench_cagr / (abs(bench_mdd) + 1e-8)
        
        # Win Rate (Trading days with active exposure)
        if isinstance(data[active_col].iloc[0], (bool, np.bool_)):
            active_days = data[data[active_col]]
        else:
            active_days = data[np.abs(data[active_col]) > 0.05]
            
        win_rate = (active_days[strat_col] > 0).mean() if len(active_days) > 0 else 0.0
        
        # Profit Factor
        gains = active_days[strat_col][active_days[strat_col] > 0].sum()
        losses = np.abs(active_days[strat_col][active_days[strat_col] < 0].sum())
        profit_factor = float(gains / (losses + 1e-8))
        
        return {
            "Total Trading Days": n_days,
            "Strategy Total Return": f"{strat_total_ret * 100:.2f}%",
            "Benchmark Total Return": f"{bench_total_ret * 100:.2f}%",
            "Strategy CAGR": f"{strat_cagr * 100:.2f}%",
            "Benchmark CAGR": f"{bench_cagr * 100:.2f}%",
            "Strategy Annualized Vol": f"{strat_vol * 100:.2f}%",
            "Benchmark Annualized Vol": f"{bench_vol * 100:.2f}%",
            "Strategy Sharpe Ratio": f"{strat_sharpe:.2f}",
            "Benchmark Sharpe Ratio": f"{bench_sharpe:.2f}",
            "Strategy Sortino Ratio": f"{strat_sortino:.2f}",
            "Benchmark Sortino Ratio": f"{bench_sortino:.2f}",
            "Strategy Max Drawdown": f"{strat_mdd * 100:.2f}%",
            "Benchmark Max Drawdown": f"{bench_mdd * 100:.2f}%",
            "Strategy Calmar Ratio": f"{strat_calmar:.2f}",
            "Benchmark Calmar Ratio": f"{bench_calmar:.2f}",
            "Win Rate (Active Days)": f"{win_rate * 100:.2f}%",
            "Profit Factor": f"{profit_factor:.2f}"
        }

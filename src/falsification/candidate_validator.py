"""Evaluate an exported candidate artifact on a chronological holdout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from src.rl.apeiron_gym_env import ApeironTradingEnv
from src.rl.policy_evaluator import PolicyEvaluator


class OnnxActor:
    """Small torch-compatible adapter used by the existing policy evaluator."""

    def __init__(self, model_path: str | Path):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def eval(self) -> "OnnxActor":
        return self

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        values = state.detach().cpu().numpy().astype(np.float32, copy=False)
        output = self.session.run(None, {self.input_name: values})[0]
        return torch.from_numpy(np.asarray(output, dtype=np.float32))


def evaluate_candidate_artifact(
    model_path: str | Path,
    df_y: pd.DataFrame,
    *,
    timeframe: str,
    validation_fraction: float = 0.20,
    periods_per_year: int = 252 * 288,
) -> dict[str, Any]:
    """Run the exact exported ONNX artifact on the newest chronological holdout."""

    if len(df_y) < 140:
        raise ValueError("At least 140 bars are required for candidate holdout validation")
    validation_bars = max(60, int(len(df_y) * float(validation_fraction)))
    df_oos = df_y.iloc[-validation_bars:].copy()
    prices = df_oos["close"].to_numpy(dtype=float)
    env = ApeironTradingEnv(
        price_y=prices,
        ohlcv_df=df_oos,
        spread_cost_bps=2.5,
        cvar_penalty_weight=2.5,
        turnover_penalty_weight=0.002,
        window_size=min(30, max(5, validation_bars // 5)),
        periods_per_year=int(periods_per_year),
    )
    metrics = PolicyEvaluator.evaluate_policy(env, OnnxActor(model_path), include_returns=True)
    trade_returns = metrics.pop("trade_returns", [])
    metrics.update({
        "validation_method": "exact_candidate_chronological_holdout",
        "validation_bars": int(validation_bars),
        "total_source_bars": int(len(df_y)),
        "timeframe": timeframe,
        "trade_returns": trade_returns,
    })
    return metrics

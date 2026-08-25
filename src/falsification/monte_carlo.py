"""Monte Carlo stress testing for out-of-sample return streams.

This module deliberately operates on a frozen return stream. It must not be
used as a second optimizer: a failed candidate is rejected and a new
experiment is created instead of tuning against the same simulated paths.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


class MonteCarloStressTester:
    """Block-bootstrap adverse-cost stress test with deterministic seed control."""

    def run(
        self,
        returns: Iterable[float],
        *,
        n_paths: int = 500,
        block_size: int = 20,
        seed: int = 42,
        initial_equity: float = 10_000.0,
        cost_multiplier: float = 1.50,
        max_drawdown_limit_pct: float = 20.0,
        max_ruin_probability_pct: float = 1.0,
        min_p05_return_pct: float = 0.0,
    ) -> dict[str, Any]:
        values = np.asarray(list(returns), dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size < 10:
            return {
                "passed": False,
                "reason": "At least 10 finite OOS returns are required",
                "n_returns": int(values.size),
                "n_paths": 0,
            }

        path_count = max(50, int(n_paths))
        path_length = int(values.size)
        block = max(1, min(int(block_size), path_length))
        rng = np.random.default_rng(int(seed))
        terminal_returns: list[float] = []
        max_drawdowns: list[float] = []
        ruined = 0

        # A conservative adverse-cost perturbation. It cannot turn a losing
        # return into a winning one and therefore remains a stress test rather
        # than another source of optimistic backtest results.
        cost_drag = max(0.0, float(cost_multiplier) - 1.0) * 0.10
        for _ in range(path_count):
            indices: list[int] = []
            while len(indices) < path_length:
                start = int(rng.integers(0, path_length))
                indices.extend((start + np.arange(block)) % path_length)
            sampled = values[np.asarray(indices[:path_length], dtype=np.int64)]
            stressed = sampled - np.abs(sampled) * cost_drag

            # Add rare adverse shocks without introducing positive drift.
            shock_mask = rng.random(path_length) < 0.02
            stressed = stressed - shock_mask * np.abs(stressed) * 0.50
            stressed = np.clip(stressed, -0.95, None)

            equity = float(initial_equity) * np.cumprod(1.0 + stressed)
            running_max = np.maximum.accumulate(np.concatenate(([initial_equity], equity)))
            drawdown = (np.concatenate(([initial_equity], equity)) - running_max) / running_max
            terminal_returns.append(float((equity[-1] / initial_equity - 1.0) * 100.0))
            max_drawdowns.append(float(abs(np.min(drawdown)) * 100.0))
            if float(np.min(equity)) <= float(initial_equity) * 0.50:
                ruined += 1

        terminal = np.asarray(terminal_returns, dtype=np.float64)
        drawdowns = np.asarray(max_drawdowns, dtype=np.float64)
        p05_return = float(np.percentile(terminal, 5))
        p01_return = float(np.percentile(terminal, 1))
        p95_drawdown = float(np.percentile(drawdowns, 95))
        ruin_probability = float(ruined / path_count * 100.0)
        passed = bool(
            p05_return >= float(min_p05_return_pct)
            and p95_drawdown <= float(max_drawdown_limit_pct)
            and ruin_probability <= float(max_ruin_probability_pct)
        )
        return {
            "passed": passed,
            "n_returns": path_length,
            "n_paths": path_count,
            "block_size": block,
            "seed": int(seed),
            "cost_multiplier": float(cost_multiplier),
            "median_return_pct": float(np.median(terminal)),
            "p05_return_pct": p05_return,
            "p01_return_pct": p01_return,
            "p95_max_drawdown_pct": p95_drawdown,
            "ruin_probability_pct": ruin_probability,
            "thresholds": {
                "min_p05_return_pct": float(min_p05_return_pct),
                "max_drawdown_limit_pct": float(max_drawdown_limit_pct),
                "max_ruin_probability_pct": float(max_ruin_probability_pct),
            },
            "reason": (
                "Adverse block-bootstrap paths passed the configured risk gates"
                if passed
                else "Adverse block-bootstrap paths breached at least one configured risk gate"
            ),
        }

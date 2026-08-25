import unittest

import numpy as np

from src.falsification.monte_carlo import MonteCarloStressTester


class TestMonteCarloStressTester(unittest.TestCase):
    def test_positive_stream_passes_deterministically(self):
        returns = np.full(200, 0.001, dtype=float)
        tester = MonteCarloStressTester()
        first = tester.run(returns, n_paths=100, seed=7)
        second = tester.run(returns, n_paths=100, seed=7)
        self.assertTrue(first["passed"])
        self.assertEqual(first, second)

    def test_negative_stream_fails_return_gate(self):
        result = MonteCarloStressTester().run(np.full(200, -0.001, dtype=float), n_paths=100, seed=7)
        self.assertFalse(result["passed"])
        self.assertLess(result["p05_return_pct"], 0.0)

    def test_short_stream_fails_closed(self):
        result = MonteCarloStressTester().run([0.001] * 9)
        self.assertFalse(result["passed"])
        self.assertEqual(result["n_paths"], 0)


if __name__ == "__main__":
    unittest.main()

"""Tests for the float64 RMSNorm oracle. No kernel import: the oracle stands alone."""

from __future__ import annotations

import math
import unittest

import numpy as np

from reference.rmsnorm import DEFAULT_EPS, rmsnorm


class TestRmsNorm(unittest.TestCase):
    def test_known_value(self) -> None:
        """3, 4 gives mean square 12.5; the hand value is 3/sqrt(12.5+1e-6)."""
        got = rmsnorm(np.array([[3.0, 4.0]]), np.ones(2))
        want = np.array([[3.0, 4.0]]) / math.sqrt(12.5 + DEFAULT_EPS)
        np.testing.assert_allclose(got, want, rtol=1e-15, atol=0.0)

    def test_matches_independent_norm(self) -> None:
        """The oracle agrees with a dot-product norm written in this test."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(3, 7))
        w = rng.normal(size=7)
        got = rmsnorm(x, w)
        for row, out in zip(x, got, strict=True):
            denom = math.sqrt(float(np.dot(row, row)) / row.size + DEFAULT_EPS)
            np.testing.assert_allclose(out, row / denom * w, rtol=1e-14, atol=1e-14)

    def test_zero_row_is_zero(self) -> None:
        out = rmsnorm(np.zeros((2, 3)), np.ones(3))
        np.testing.assert_array_equal(out, np.zeros((2, 3)))
        self.assertFalse(bool(np.isnan(out).any()))

    def test_eps_must_be_positive(self) -> None:
        for eps in (0.0, -1e-6):
            with self.assertRaises(ValueError):
                rmsnorm(np.ones((1, 2)), np.ones(2), eps=eps)

    def test_weight_shape_must_match(self) -> None:
        with self.assertRaises(ValueError):
            rmsnorm(np.ones((1, 2)), np.ones(3))

    def test_scalar_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rmsnorm(np.array(1.0), np.ones(1))

    def test_returns_float64(self) -> None:
        out = rmsnorm(np.ones((1, 2), dtype=np.float32), np.ones(2))
        self.assertEqual(out.dtype, np.float64)


if __name__ == "__main__":
    unittest.main()

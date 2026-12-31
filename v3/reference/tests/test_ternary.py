"""Tests for the float64 ternary oracle: the zero scale, the tie, the clamp."""

from __future__ import annotations

import unittest

import numpy as np

from reference.ternary import clamp_code, codes, dequant, nearest_even, quantise, scale


class TestTernary(unittest.TestCase):
    def test_known_quantisation(self) -> None:
        """mean|w| = 2.5, ratios 0.4 0.8 1.2 1.6, codes 0 1 1 1."""
        q, wq = quantise(np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(q, np.array([0, 1, 1, 1]))
        np.testing.assert_allclose(wq, np.array([0.0, 2.5, 2.5, 2.5]))

    def test_ties_round_half_to_even(self) -> None:
        got = nearest_even(np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5]))
        np.testing.assert_array_equal(got, np.array([0, 2, 2, 0, -2, -2]))

    def test_clamp_is_idempotent(self) -> None:
        once = clamp_code(np.array([-3, -2, -1, 0, 1, 2, 3]))
        np.testing.assert_array_equal(once, np.array([-1, -1, -1, 0, 1, 1, 1]))
        np.testing.assert_array_equal(clamp_code(once), once)

    def test_zero_scale(self) -> None:
        q, s = codes(np.zeros((2, 3)))
        self.assertEqual(s, 0.0)
        np.testing.assert_array_equal(q, np.zeros((2, 3), dtype=np.int64))
        out = dequant(q, s)
        np.testing.assert_array_equal(out, np.zeros((2, 3)))
        self.assertFalse(bool(np.isnan(out).any()))

    def test_zero_weight_with_nonzero_scale(self) -> None:
        q, s = codes(np.array([0.0, 1.0]))
        self.assertEqual(s, 0.5)
        self.assertEqual(int(q[0]), 0)

    def test_tie_survives_the_scale(self) -> None:
        """mean|w| is exactly 1, so 0.5 and 1.5 are exact ratios at the tie."""
        w = np.array([0.5, 1.5, 1.0, 1.0])
        self.assertEqual(scale(w), 1.0)
        q, _ = quantise(w)
        np.testing.assert_array_equal(q, np.array([0, 1, 1, 1]))

    def test_small_scale_is_not_floored(self) -> None:
        """The spec has no 1e-8 floor: a 1e-9 matrix still carries its codes."""
        w = np.array([1e-9, -1e-9])
        np.testing.assert_allclose(scale(w), 1e-9, rtol=0.0, atol=1e-24)
        q, wq = quantise(w)
        np.testing.assert_array_equal(q, np.array([1, -1]))
        np.testing.assert_allclose(wq, w, rtol=1e-12, atol=0.0)

    def test_dequant_zero_scale_for_every_code(self) -> None:
        for code in (-1, 0, 1):
            self.assertEqual(float(dequant(np.array([code]), 0.0)[0]), 0.0)

    def test_empty_weight_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scale(np.array([]))


if __name__ == "__main__":
    unittest.main()

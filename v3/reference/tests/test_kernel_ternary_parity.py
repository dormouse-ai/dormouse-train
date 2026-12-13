"""Kernel float32 vs reference float64 for ternary quantisation.

The OpenSpec delta fixes the contract: codes exactly equal, dequantised values
within ``atol=1e-6 rtol=1e-5``. The kernel also keeps its scale in float32; a
Python ``float`` there would be a host read of a value that never leaves the CPU
array, so the dtype itself is asserted.
"""

from __future__ import annotations

import unittest

import numpy as np
from kernel import ternary as kernel

from reference import ternary as reference

ATOL = 1e-6
RTOL = 1e-5


class TestKernelTernaryParity(unittest.TestCase):
    def test_scale_stays_a_float32_array_scalar(self) -> None:
        s = kernel.scale(np.array([1.0, -3.0, 2.0], dtype=np.float32))
        self.assertIsInstance(s, np.float32)
        self.assertAlmostEqual(float(s), 2.0, places=7)

    def test_codes_exact_and_dequantised_within_spec_tolerance(self) -> None:
        rng = np.random.default_rng(1)
        cases = [
            rng.normal(size=(8, 8)),
            rng.normal(size=(3, 5, 7)),
            np.zeros((4, 4)),
            np.array([0.5, 1.5, 1.0, 1.0]),
            np.array([1e-9, -1e-9]),
        ]
        for index, w in enumerate(cases):
            want_q, want_w = reference.quantise(w)
            got_q, got_w = kernel.quantise(w.astype(np.float32))
            np.testing.assert_array_equal(got_q, want_q, err_msg=f"case {index} codes")
            np.testing.assert_allclose(
                got_w, want_w, atol=ATOL, rtol=RTOL, err_msg=f"case {index} dequant"
            )

    def test_removing_the_host_conversion_is_bitwise_neutral(self) -> None:
        rng = np.random.default_rng(2)
        w = rng.normal(size=(16, 16)).astype(np.float32)
        q, s = kernel.codes(w)
        legacy = np.float32(float(s))
        self.assertEqual(legacy.tobytes(), s.tobytes())
        self.assertEqual(kernel.dequant(q, legacy).tobytes(), kernel.dequant(q, s).tobytes())


if __name__ == "__main__":
    unittest.main()

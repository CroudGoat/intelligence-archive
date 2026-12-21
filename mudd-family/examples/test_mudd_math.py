import math
import unittest

from mudd_math import (
    dynamic_dense,
    dynamic_weights,
    gelu,
    limite_taps,
    residual_update,
    rms_norm,
    weighted_sum,
)


class MuddMathTests(unittest.TestCase):
    def test_rms_norm_uses_root_mean_square(self):
        actual = rms_norm([3.0, 4.0])
        scale = math.sqrt((9.0 + 16.0) / 2.0)
        self.assertAlmostEqual(actual[0], 3.0 / scale)
        self.assertAlmostEqual(actual[1], 4.0 / scale)
        self.assertEqual(rms_norm([0.0, 0.0]), [0.0, 0.0])

    def test_dynamic_weight_and_aggregation_matches_manual_calculation(self):
        hidden = [1.0, 1.0]
        first = [[1.0, 0.0], [0.0, 1.0]]
        second = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
        prior = [0.0, 0.0, 0.0]
        taps = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
        expected_gelu = 0.8413447460685429
        self.assertAlmostEqual(gelu(1.0), expected_gelu, places=12)
        weights = dynamic_weights(hidden, first, second, prior)
        self.assertAlmostEqual(weights[0], expected_gelu)
        self.assertAlmostEqual(weights[1], expected_gelu)
        self.assertAlmostEqual(weights[2], 2.0 * expected_gelu)
        mixed = dynamic_dense(taps, hidden, first, second, prior)
        self.assertAlmostEqual(mixed[0], 5.0 * expected_gelu)
        self.assertAlmostEqual(mixed[1], 5.0 * expected_gelu)

    def test_identity_initialization_selects_current_tap(self):
        taps = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        self.assertEqual(weighted_sum(taps, [0.0, 0.0, 1.0]), [5.0, 6.0])
        first = [[1.0, 0.0], [0.0, 1.0]]
        second = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        prior = [0.0, 0.0, 1.0]
        self.assertEqual(dynamic_dense(taps, [1.0, 1.0], first, second, prior), [5.0, 6.0])

    def test_limite_tap_lists(self):
        self.assertEqual(limite_taps(24), [0, 12, 24])
        self.assertEqual(limite_taps(47), [0, 23, 47])
        for invalid in (0, 1, 1.5):
            with self.assertRaises(ValueError):
                limite_taps(invalid)

    def test_residual_update_applies_both_scales(self):
        self.assertEqual(
            residual_update([1.0, 2.0], [3.0, 4.0], 0.5, 2.0),
            [6.5, 9.0],
        )

    def test_invalid_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            weighted_sum([[1.0], [2.0, 3.0]], [1.0, 1.0])
        with self.assertRaises(ValueError):
            residual_update([1.0], [2.0, 3.0], 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()

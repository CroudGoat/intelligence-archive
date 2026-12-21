import unittest
from math import sqrt

from residual_example import (
    accumulate_writes,
    layer_norm,
    linear_residual_derivative,
    path_length_counts,
    post_norm_update,
    pre_norm_update,
    scaled_residual,
)


class ResidualExampleTests(unittest.TestCase):
    def test_layer_norm_known_vector(self):
        normalized = layer_norm([1.0, 2.0, 3.0], epsilon=0.0)
        expected = [-sqrt(1.5), 0.0, sqrt(1.5)]
        for actual, wanted in zip(normalized, expected):
            self.assertAlmostEqual(actual, wanted)
        mean = sum(normalized) / len(normalized)
        variance = sum((value - mean) ** 2 for value in normalized) / len(normalized)
        self.assertAlmostEqual(mean, 0.0)
        self.assertAlmostEqual(variance, 1.0)

    def test_pre_and_post_norm_are_not_interchangeable(self):
        def branch(values):
            return [values[1], -values[0]]

        pre = pre_norm_update([1.0, 2.0], branch, epsilon=0.0)
        post = post_norm_update([1.0, 2.0], branch, epsilon=0.0)
        self.assertEqual(pre, [2.0, 3.0])
        self.assertEqual(post, [1.0, -1.0])
        self.assertNotEqual(pre, post)
        self.assertAlmostEqual(sum(pre) / len(pre), 2.5)
        self.assertAlmostEqual(sum(post) / len(post), 0.0)
        variance = sum(value * value for value in post) / len(post)
        self.assertAlmostEqual(variance, 1.0)

    def test_zero_scale_is_identity_but_gate_has_gradient(self):
        value, derivative_x, derivative_scale = scaled_residual(2.0, 4.0, 4.0, 0.0)
        self.assertEqual((value, derivative_x, derivative_scale), (2.0, 1.0, 4.0))
        value, derivative_x, derivative_scale = scaled_residual(2.0, 4.0, 4.0, 0.1)
        self.assertAlmostEqual(value, 2.4)
        self.assertAlmostEqual(derivative_x, 1.4)
        self.assertEqual(derivative_scale, 4.0)

    def test_linear_residual_chain_can_vanish_or_explode(self):
        self.assertEqual(linear_residual_derivative(0.0, 100), 1.0)
        self.assertAlmostEqual(linear_residual_derivative(-0.5, 8), 1.0 / 256.0)
        self.assertEqual(linear_residual_derivative(1.0, 8), 256.0)

    def test_path_counts_by_branch_traversals(self):
        self.assertEqual(path_length_counts(4), [1, 4, 6, 4, 1])
        self.assertEqual(sum(path_length_counts(4)), 16)
        self.assertEqual(path_length_counts(3), [1, 3, 3, 1])
        self.assertEqual(sum(path_length_counts(3)), 8)

    def test_fixed_writes_accumulate_additively(self):
        result = accumulate_writes([1.0, 2.0], [[0.5, -1.0], [0.25, 0.5]])
        self.assertEqual(result, [1.75, 1.5])

    def test_validation_is_explicit(self):
        with self.assertRaises(ValueError):
            layer_norm([])
        with self.assertRaises(ValueError):
            layer_norm([1.0, 1.0], epsilon=0.0)
        with self.assertRaises(ValueError):
            path_length_counts(-1)
        with self.assertRaises(ValueError):
            accumulate_writes([1.0], [[1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()

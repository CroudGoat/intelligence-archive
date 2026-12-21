"""Original, dependency-free arithmetic examples for the kernel-optimization note.

The traffic and timing values are idealized models, not hardware measurements.
Run this file directly to execute the standard-library unit tests.
"""

import math
import unittest


def gemm_traffic_elements(m, n, k, bm, bn, bk):
    """Return ideal input and output element counts for an exact-tile GEMM.

    The model assumes one fetch of each input tile, no cross-tile cache reuse,
    and dimensions divisible by their corresponding tile sizes.
    """
    dimensions = (m, n, k, bm, bn, bk)
    if any(not isinstance(value, int) or value <= 0 for value in dimensions):
        raise ValueError("dimensions and tile sizes must be positive integers")
    if m % bm or n % bn or k % bk:
        raise ValueError("this exact-tile model requires divisible dimensions")

    output_tiles = (m // bm) * (n // bn)
    k_steps = k // bk
    input_elements = output_tiles * k_steps * (bm * bk + bk * bn)
    return input_elements, m * n


def gemm_model_bytes(m, n, k, bm, bn, bk, element_bytes):
    """Return modeled bytes for the exact-tile GEMM traffic model."""
    if not isinstance(element_bytes, int) or element_bytes <= 0:
        raise ValueError("element_bytes must be a positive integer")
    input_elements, output_elements = gemm_traffic_elements(m, n, k, bm, bn, bk)
    return element_bytes * (input_elements + output_elements)


def roofline_lower_bound(flops, bytes_moved, peak_flops, bandwidth):
    """Return max(F/P, B/W) for positive, consistently scaled inputs."""
    if any(value <= 0 for value in (flops, bytes_moved, peak_flops, bandwidth)):
        raise ValueError("roofline inputs must be positive")
    return max(flops / peak_flops, bytes_moved / bandwidth)


def elementwise_chain_bytes(num_elements, element_bytes, operations):
    """Model one-input/one-output elementwise chains with and without fusion.

    Each unfused operation reads one tensor and writes one tensor. The fused
    chain reads the original input once and writes the final output once.
    Caching, launch overhead, and additional operands are deliberately omitted.
    """
    if any(not isinstance(value, int) or value <= 0
           for value in (num_elements, element_bytes, operations)):
        raise ValueError("chain inputs must be positive integers")
    unfused = 2 * operations * num_elements * element_bytes
    fused = 2 * num_elements * element_bytes
    return unfused, fused


def _validate_stats(stats):
    maximum, normalizer = stats
    if not math.isfinite(maximum) or not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("stats must be finite with a positive normalizer")


def softmax_stats(values):
    """Return finite (running maximum, normalizer) statistics."""
    if not values:
        raise ValueError("values must not be empty")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("values must be finite")
    maximum = max(values)
    normalizer = math.fsum(math.exp(value - maximum) for value in values)
    stats = (maximum, normalizer)
    _validate_stats(stats)
    return stats


def merge_softmax_stats(left, right):
    """Merge two finite blocks' softmax statistics without revisiting values."""
    _validate_stats(left)
    _validate_stats(right)
    left_max, left_sum = left
    right_max, right_sum = right
    maximum = max(left_max, right_max)
    normalizer = (math.exp(left_max - maximum) * left_sum
                  + math.exp(right_max - maximum) * right_sum)
    stats = (maximum, normalizer)
    _validate_stats(stats)
    return stats


class KernelModelTests(unittest.TestCase):
    def test_exact_tile_gemm_traffic_and_memory_roof(self):
        inputs, outputs = gemm_traffic_elements(1024, 1024, 1024, 64, 64, 64)
        self.assertEqual(inputs, 33_554_432)
        self.assertEqual(outputs, 1_048_576)
        byte_count = gemm_model_bytes(1024, 1024, 1024, 64, 64, 64, 2)
        self.assertEqual(byte_count, 69_206_016)

        flops = 2 * 1024**3
        bound = roofline_lower_bound(flops, byte_count, 10**12, 10**9)
        self.assertEqual(bound, byte_count / 10**9)
        self.assertLess(flops / byte_count, 1000)

    def test_roofline_compute_term_can_dominate(self):
        bound = roofline_lower_bound(2**31, 69_206_016, 10**12, 10**15)
        self.assertEqual(bound, 2**31 / 10**12)

    def test_elementwise_fusion_removes_intermediate_traffic(self):
        unfused, fused = elementwise_chain_bytes(1024, 2, 2)
        self.assertEqual((unfused, fused), (8192, 4096))
        self.assertEqual(elementwise_chain_bytes(1024, 2, 1), (4096, 4096))

    def test_online_softmax_merge_matches_direct_statistics(self):
        cases = (
            ([1000.0, 1001.0], [999.0, -1000.0]),
            ([-1000.0, -1001.0], [-1002.0, -999.0]),
        )
        for left_values, right_values in cases:
            with self.subTest(left=left_values, right=right_values):
                expected = softmax_stats(left_values + right_values)
                actual = merge_softmax_stats(
                    softmax_stats(left_values), softmax_stats(right_values)
                )
                self.assertEqual(actual[0], expected[0])
                self.assertAlmostEqual(actual[1], expected[1], places=12)

    def test_non_finite_softmax_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            softmax_stats([float("inf"), 1.0])
        with self.assertRaises(ValueError):
            softmax_stats([float("-inf"), float("-inf")])
        with self.assertRaises(ValueError):
            merge_softmax_stats((float("inf"), 1.0), (0.0, 1.0))

    def test_model_rejects_unsupported_tiling(self):
        with self.assertRaises(ValueError):
            gemm_traffic_elements(10, 10, 10, 4, 4, 4)
        with self.assertRaises(ValueError):
            roofline_lower_bound(1, 1, 0, 1)


if __name__ == "__main__":
    unittest.main()

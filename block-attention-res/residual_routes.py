"""Small, original scalar/vector illustrations of depth and value routes.

This is an algebraic toy model, not a Transformer implementation. It uses only
Python's standard library and does not reproduce any upstream implementation.
"""

import math
import unittest


def softmax(logits):
    """Return normalized weights without overflowing on large finite logits."""
    if not logits:
        raise ValueError("softmax needs at least one logit")
    peak = max(logits)
    exponentials = [math.exp(value - peak) for value in logits]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


def rms_normalize(vector, epsilon=1e-8):
    """Scale a nonzero vector to unit RMS; zero remains zero."""
    if not vector:
        raise ValueError("RMS normalization needs a nonempty vector")
    mean_square = sum(value * value for value in vector) / len(vector)
    scale = math.sqrt(mean_square + epsilon)
    return [value / scale for value in vector]


def dot(left, right):
    if len(left) != len(right):
        raise ValueError("dot products require equal dimensions")
    return sum(a * b for a, b in zip(left, right))


def weighted_sum(weights, vectors):
    """Mix equally sized vectors without changing their dimension."""
    if not vectors or len(weights) != len(vectors):
        raise ValueError("weights and vectors must be nonempty and aligned")
    dimension = len(vectors[0])
    if any(len(vector) != dimension for vector in vectors):
        raise ValueError("all vectors must have the same dimension")
    return [
        sum(weight * vector[index] for weight, vector in zip(weights, vectors))
        for index in range(dimension)
    ]


def depth_route(query, sources):
    """Compute one content-dependent mixture over already available sources."""
    if not sources:
        raise ValueError("a depth route needs at least one source")
    keys = [rms_normalize(source) for source in sources]
    logits = [dot(query, key) for key in keys]
    weights = softmax(logits)
    return weighted_sum(weights, sources), weights


def block_route(query, embedding, completed_blocks, partial_block=None):
    """Route over caller-supplied available sources; no causal metadata is checked."""
    sources = [embedding, *completed_blocks]
    if partial_block is not None:
        sources.append(partial_block)
    return depth_route(query, sources)


def value_mix(initial_value, current_value, initial_weight, current_weight):
    """Mix two value vectors with independent, not necessarily normalized, coefficients."""
    if len(initial_value) != len(current_value):
        raise ValueError("value vectors must have equal dimensions")
    return [
        initial_weight * initial + current_weight * current
        for initial, current in zip(initial_value, current_value)
    ]


class ResidualRouteTests(unittest.TestCase):
    def test_softmax_is_stable_and_normalized(self):
        weights = softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertTrue(all(math.isfinite(weight) for weight in weights))
        self.assertEqual(max(range(3), key=weights.__getitem__), 1)

    def test_zero_query_produces_average_not_sum(self):
        sources = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
        mixture, weights = depth_route([0.0, 0.0], sources)
        self.assertEqual(weights, [1.0 / 3.0] * 3)
        for actual, expected in zip(mixture, [1.0, 1.0]):
            self.assertAlmostEqual(actual, expected)
        self.assertNotEqual(mixture, [3.0, 3.0])

    def test_rms_normalization_has_unit_root_mean_square(self):
        normalized = rms_normalize([3.0, 4.0])
        mean_square = sum(value * value for value in normalized) / 2
        self.assertAlmostEqual(mean_square, 1.0, places=6)
        self.assertEqual(rms_normalize([0.0, 0.0]), [0.0, 0.0])

    def test_depth_route_prefers_the_matching_source(self):
        _, weights = depth_route([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[0], weights[2])

    def test_block_route_uses_supplied_source_list(self):
        embedding = [1.0]
        completed = [[2.0], [3.0]]
        mixture, weights = block_route([0.0], embedding, completed, [4.0])
        self.assertEqual(len(weights), 4)
        for actual, expected in zip(mixture, [2.5]):
            self.assertAlmostEqual(actual, expected)
        _, without_partial = block_route([0.0], embedding, completed)
        self.assertEqual(len(without_partial), 3)

    def test_value_mix_uses_independent_coefficients(self):
        mixed = value_mix([2.0, 4.0], [10.0, 20.0], 0.5, 0.5)
        self.assertEqual(mixed, [6.0, 12.0])
        unchanged = value_mix([2.0, 4.0], [10.0, 20.0], 0.0, 1.0)
        self.assertEqual(unchanged, [10.0, 20.0])
        amplified = value_mix([2.0, 4.0], [10.0, 20.0], 2.0, 1.0)
        self.assertEqual(amplified, [14.0, 28.0])

    def test_empty_route_is_rejected(self):
        with self.assertRaises(ValueError):
            depth_route([1.0], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

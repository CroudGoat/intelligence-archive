import unittest

from depth_mix import (
    block_summaries,
    causal_view,
    fuse_streams,
    route_sources,
    softmax,
)


class DepthMixTests(unittest.TestCase):
    def test_softmax_is_stable_and_normalized(self):
        weights = softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertTrue(all(weight > 0.0 for weight in weights))

    def test_single_head_matches_manual_mixture(self):
        sources = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        query = [1.0, 0.0]
        weights = softmax([source[0] for source in sources])
        expected = [
            sum(weight * source[column] for weight, source in zip(weights, sources))
            for column in range(2)
        ]
        self.assertEqual(route_sources(sources, [query]), expected)

    def test_heads_use_independent_feature_slices(self):
        sources = [[1.0, 100.0], [3.0, 1.0], [5.0, 50.0]]
        result = route_sources(sources, [[1.0], [1.0]])
        first_weights = softmax([1.0, 3.0, 5.0])
        second_weights = softmax([100.0, 1.0, 50.0])
        expected_first = sum(
            weight * source[0] for weight, source in zip(first_weights, sources)
        )
        expected_second = sum(
            weight * source[1] for weight, source in zip(second_weights, sources)
        )
        self.assertAlmostEqual(result[0], expected_first)
        self.assertAlmostEqual(result[1], expected_second)
        self.assertGreater(result[0], 4.0)
        self.assertGreater(result[1], 90.0)

    def test_causal_view_zero_pads_and_ignores_future(self):
        tokens = [1.0, 2.0, 3.0, 4.0]
        coefficients = [0.5, 0.25]
        self.assertEqual(causal_view(tokens, coefficients), [0.5, 1.25, 2.0, 2.75])
        changed_future = tokens.copy()
        changed_future[3] = 1000.0
        self.assertEqual(causal_view(tokens, coefficients)[:3], causal_view(changed_future, coefficients)[:3])

    def test_block_summaries_keep_short_final_block(self):
        self.assertEqual(block_summaries([1.0, 2.0, 3.0, 4.0, 5.0], 2), [3.0, 7.0, 5.0])

    def test_fuse_streams_uses_supplied_gates(self):
        self.assertEqual(fuse_streams([[1.0, 2.0], [3.0, 4.0]], [0.25, 0.75]), [2.5, 3.5])


if __name__ == "__main__":
    unittest.main()

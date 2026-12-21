"""Tests for the original sliding-window reference utilities."""

import unittest

from swa import (
    bottom_right_swa_keys,
    causal_swa_keys,
    causal_swa_mask,
    causal_swa_pair_count,
    global_causal_pair_count,
    local_receptive_field_keys,
    local_lookback,
    materialized_score_bytes,
    symmetric_band_keys,
)


class MaskTests(unittest.TestCase):
    def test_tiny_causal_windows(self):
        expected = [
            (0,),
            (0, 1),
            (0, 1, 2),
            (1, 2, 3),
            (2, 3, 4),
            (3, 4, 5),
        ]
        self.assertEqual(
            [causal_swa_keys(i, 3, 6) for i in range(6)], expected
        )

    def test_mask_matches_key_sets(self):
        mask = causal_swa_mask(6, 3)
        for query, row in enumerate(mask):
            actual = tuple(key for key, allowed in enumerate(row) if allowed)
            self.assertEqual(actual, causal_swa_keys(query, 3, 6))
            self.assertTrue(all(key <= query for key in actual))

    def test_bottom_right_alignment(self):
        self.assertEqual(bottom_right_swa_keys(0, 2, 5, 8), (0, 1, 2, 3))
        self.assertEqual(bottom_right_swa_keys(1, 2, 5, 8), (0, 1, 2, 3, 4))
        self.assertEqual(bottom_right_swa_keys(0, 2, 5, 3), (1, 2, 3))
        self.assertEqual(bottom_right_swa_keys(1, 2, 5, 3), (2, 3, 4))

    def test_bottom_right_empty_rows_are_explicit(self):
        self.assertEqual(
            [bottom_right_swa_keys(i, 5, 2, 8) for i in range(5)],
            [(), (), (), (0,), (0, 1)],
        )
        self.assertEqual(bottom_right_swa_keys(4, 5, 2, 1), (1,))

    def test_symmetric_band_is_noncausal(self):
        self.assertEqual(symmetric_band_keys(0, 1, 6), (0, 1))
        self.assertEqual(symmetric_band_keys(3, 1, 6), (2, 3, 4))
        self.assertEqual(symmetric_band_keys(5, 1, 6), (4, 5))

    def test_window_covering_sequence_equals_global_causal(self):
        self.assertEqual(causal_swa_pair_count(6, 6), global_causal_pair_count(6))
        self.assertEqual(causal_swa_pair_count(6, 20), global_causal_pair_count(6))


class CountTests(unittest.TestCase):
    def test_pair_count_matches_brute_force(self):
        for length in range(13):
            for window in range(1, 16):
                with self.subTest(length=length, window=window):
                    expected = sum(
                        len(causal_swa_keys(i, window, length))
                        for i in range(length)
                    )
                    self.assertEqual(causal_swa_pair_count(length, window), expected)

    def test_tiny_pair_count_and_bytes(self):
        self.assertEqual(global_causal_pair_count(6), 21)
        self.assertEqual(causal_swa_pair_count(6, 3), 15)
        self.assertEqual(materialized_score_bytes(15, 4), 60)

    def test_pure_stack_receptive_field(self):
        self.assertEqual(local_lookback(4, 1), 3)
        self.assertEqual(local_lookback(4, 3), 9)
        self.assertEqual(local_receptive_field_keys(20, 4, 1, 30), tuple(range(17, 21)))
        self.assertEqual(local_receptive_field_keys(20, 4, 3, 30), tuple(range(11, 21)))
        self.assertEqual(local_receptive_field_keys(2, 4, 3, 30), (0, 1, 2))
        self.assertEqual(local_receptive_field_keys(20, 4, 0, 30), (20,))

    def test_validation(self):
        with self.assertRaises(ValueError):
            causal_swa_keys(0, 0)
        with self.assertRaises(ValueError):
            causal_swa_pair_count(-1, 2)
        with self.assertRaises(ValueError):
            causal_swa_keys(3, 2, 3)
        with self.assertRaises(ValueError):
            materialized_score_bytes(2, 0)


if __name__ == "__main__":
    unittest.main()

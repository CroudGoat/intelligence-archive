"""Tests for the original analytical prefill/decode and KV-cache examples."""

import unittest

from serving_math import (
    decode_key_count,
    decode_swa_keys,
    generation_decode_pairs,
    global_generation_pairs,
    kv_cache_bytes,
    paged_block_count,
    prefill_decode_pairs,
    prefill_swa_pair_count,
)


class DecodeTests(unittest.TestCase):
    def test_decode_window_includes_current_token(self):
        self.assertEqual(decode_swa_keys(10, 4), (6, 7, 8, 9))
        self.assertEqual(decode_swa_keys(3, 4), (0, 1, 2))
        self.assertEqual(decode_swa_keys(10, 1), (9,))
        self.assertEqual(decode_swa_keys(0, 4), ())

    def test_decode_pair_schedule(self):
        self.assertEqual(generation_decode_pairs(5, 3, 3), 9)
        self.assertEqual(generation_decode_pairs(5, 3, 20), 6 + 7 + 8)
        self.assertEqual(generation_decode_pairs(5, 0, 3), 0)

    def test_prefill_and_decode_match_brute_force(self):
        for prompt in range(8):
            for steps in range(4):
                for window in range(1, 10):
                    with self.subTest(prompt=prompt, steps=steps, window=window):
                        expected_prefill = sum(
                            min(i + 1, window) for i in range(prompt)
                        )
                        expected_decode = sum(
                            min(prompt + step, window)
                            for step in range(1, steps + 1)
                        )
                        self.assertEqual(
                            prefill_swa_pair_count(prompt, window), expected_prefill
                        )
                        self.assertEqual(
                            generation_decode_pairs(prompt, steps, window),
                            expected_decode,
                        )
                        self.assertEqual(
                            prefill_decode_pairs(prompt, steps, window),
                            expected_prefill + expected_decode,
                        )

    def test_large_window_matches_dense_schedule(self):
        self.assertEqual(
            prefill_decode_pairs(5, 3, 20), global_generation_pairs(5, 3)
        )


class MemoryTests(unittest.TestCase):
    def test_kv_cache_bytes(self):
        self.assertEqual(kv_cache_bytes(10, 2, 4, 8, 2), 2560)
        self.assertEqual(kv_cache_bytes(10, 2, 4, 8, 2, False), 1280)
        self.assertEqual(kv_cache_bytes(0, 2, 4, 8, 2), 0)

    def test_paged_block_count(self):
        self.assertEqual(paged_block_count(0, 16), 0)
        self.assertEqual(paged_block_count(1, 16), 1)
        self.assertEqual(paged_block_count(16, 16), 1)
        self.assertEqual(paged_block_count(17, 16), 2)
        self.assertEqual(paged_block_count(32, 16), 2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            decode_key_count(2, 0)
        with self.assertRaises(ValueError):
            generation_decode_pairs(-1, 2, 3)
        with self.assertRaises(ValueError):
            kv_cache_bytes(2, 1, 1, 1, 0)
        with self.assertRaises(ValueError):
            paged_block_count(2, 0)


if __name__ == "__main__":
    unittest.main()

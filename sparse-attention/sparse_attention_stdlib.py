"""Original, standard-library-only teaching examples for sparse attention.

These functions are deliberately small and are not faithful reimplementations of
NSA, DSA, CSA, MSA, HySparse, HISA, or any other published system. They illustrate
mask construction, deterministic routing, approximate hierarchical selection,
compression windows, and operation counts without GPU dependencies.
"""

from __future__ import annotations

import unittest


def causal_mask(size: int) -> list[set[int]]:
    """Return causally visible key indices for each query in a square sequence."""
    if size < 0:
        raise ValueError("size must be non-negative")
    return [set(range(query + 1)) for query in range(size)]


def local_sink_mask(size: int, window: int, sinks: int = 1) -> list[set[int]]:
    """Return a causal local-window-plus-sink mask.

    The current token is always visible. Sinks are the first ``sinks`` positions;
    the local window contains at most ``window`` recent causal positions.
    """
    if size < 0 or window < 1 or sinks < 0 or sinks > size:
        raise ValueError("require size >= 0, window >= 1, and 0 <= sinks <= size")
    masks: list[set[int]] = []
    for query in range(size):
        local_start = max(sinks, query - window + 1)
        visible = set(range(min(sinks, query + 1))) | set(range(local_start, query + 1))
        masks.append(visible)
    return masks


def topk(indices, scores, k: int) -> list[int]:
    """Select highest scores with deterministic lower-index tie breaking."""
    if k < 0:
        raise ValueError("k must be non-negative")
    chosen = sorted(indices, key=lambda index: (-scores[index], index))[:k]
    return chosen


def two_stage_topk(
    token_scores: list[float], block_size: int, block_topk: int, token_topk: int
) -> tuple[list[int], list[int], list[int]]:
    """Illustrate approximate block filtering followed by token refinement.

    Blocks are ranked by their mean token score. This is an original teaching
    router, not a claim about any paper's key-pooling rule. A high token score
    can be diluted by low-scoring neighbors and pruned with its block.

    Returns selected block numbers, the candidate token list, and ranked final
    token indices.
    """
    if not token_scores or block_size < 1:
        raise ValueError("scores must be non-empty and block_size must be positive")
    blocks = [
        list(range(start, min(start + block_size, len(token_scores))))
        for start in range(0, len(token_scores), block_size)
    ]
    block_scores = [
        sum(token_scores[index] for index in block) / len(block) for block in blocks
    ]
    selected_blocks = topk(range(len(blocks)), block_scores, block_topk)
    candidates = sorted(
        {index for block_number in selected_blocks for index in blocks[block_number]}
    )
    final = topk(candidates, token_scores, token_topk)
    return selected_blocks, candidates, final


def compression_windows(size: int, window: int, stride: int) -> list[tuple[int, int]]:
    """Return half-open, possibly overlapping compression windows."""
    if size < 0 or window < 1 or stride < 1:
        raise ValueError("require size >= 0, window >= 1, and stride >= 1")
    return [
        (start, min(start + window, size))
        for start in range(0, size, stride)
    ]


def work_counts(size: int, token_budget: int) -> dict[str, int]:
    """Count causal query-key pairs for dense and fixed-budget main branches.

    ``flat_indexer`` intentionally remains dense: selecting a small main-branch
    support does not by itself make a flat all-prefix indexer subquadratic.
    """
    if size < 0 or token_budget < 1:
        raise ValueError("require size >= 0 and token_budget >= 1")
    dense = size * (size + 1) // 2
    sparse_main = sum(min(query + 1, token_budget) for query in range(size))
    return {"dense_main": dense, "sparse_main": sparse_main, "flat_indexer": dense}


class SparseAttentionTeachingTests(unittest.TestCase):
    def test_causal_mask(self) -> None:
        self.assertEqual(causal_mask(4), [{0}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3}])

    def test_local_sink_mask(self) -> None:
        masks = local_sink_mask(6, window=2, sinks=1)
        self.assertEqual(masks[0], {0})
        self.assertEqual(masks[3], {0, 2, 3})
        self.assertEqual(masks[5], {0, 4, 5})
        for query, visible in enumerate(masks):
            self.assertIn(query, visible)
            self.assertTrue(all(index <= query for index in visible))

    def test_sink_mask_remains_causal_when_all_positions_are_sinks(self) -> None:
        masks = local_sink_mask(4, window=2, sinks=4)
        for query, visible in enumerate(masks):
            self.assertIn(query, visible)
            self.assertTrue(all(index <= query for index in visible))

    def test_topk_tie_breaking(self) -> None:
        self.assertEqual(topk(range(4), [0.5, 0.5, 0.4, 0.5], 2), [0, 1])

    def test_two_stage_router_can_dilute_a_high_score(self) -> None:
        scores = [0.9, 0.0, 0.8, 0.8, 0.1, 0.1, 0.0, 0.0]
        blocks, candidates, final = two_stage_topk(scores, 2, 1, 2)
        self.assertEqual(blocks, [1])
        self.assertEqual(candidates, [2, 3])
        self.assertEqual(final, [2, 3])
        self.assertNotIn(0, candidates)

    def test_overlapping_compression_windows(self) -> None:
        self.assertEqual(
            compression_windows(7, window=4, stride=2),
            [(0, 4), (2, 6), (4, 7), (6, 7)],
        )
        self.assertEqual([index % 2 for index in range(6)], [0, 1, 0, 1, 0, 1])

    def test_sparse_main_does_not_remove_flat_indexer_cost(self) -> None:
        self.assertEqual(
            work_counts(4, 2),
            {"dense_main": 10, "sparse_main": 7, "flat_indexer": 10},
        )

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            causal_mask(-1)
        with self.assertRaises(ValueError):
            local_sink_mask(3, window=0)
        with self.assertRaises(ValueError):
            compression_windows(3, window=2, stride=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

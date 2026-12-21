"""Original standard-library reference utilities for causal sliding-window attention.

The conventions are explicit: positions are zero-based and a window of W includes
the query/self position. These utilities construct small masks and analytical
counts; they do not implement or benchmark a fused attention kernel.
"""

from __future__ import annotations

import argparse


def _nonnegative_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _positive_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def causal_swa_keys(
    query: int, window: int, key_count: int | None = None
) -> tuple[int, ...]:
    """Return keys visible to one causal query under the self-inclusive W convention."""
    _positive_int(window, "window")
    if key_count is None:
        key_count = query + 1
    _nonnegative_int(key_count, "key_count")
    _nonnegative_int(query, "query")
    if query >= key_count:
        raise ValueError("query must be smaller than key_count")
    return tuple(range(max(0, query - window + 1), query + 1))


def bottom_right_swa_keys(
    query_index: int, query_count: int, key_count: int, window: int
) -> tuple[int, ...]:
    """Return causal local keys with the causal diagonal aligned at bottom right.

    Aligned query position is query_index + key_count - query_count. An empty
    tuple denotes a row with no visible key, which can occur for early queries
    when query_count exceeds key_count or the window is too small.
    """
    _positive_int(window, "window")
    _positive_int(query_count, "query_count")
    _nonnegative_int(key_count, "key_count")
    _nonnegative_int(query_index, "query_index")
    if query_index >= query_count:
        raise ValueError("query_index must be smaller than query_count")
    aligned = query_index + key_count - query_count
    lower = max(0, aligned - window + 1)
    upper = min(key_count - 1, aligned)
    if lower > upper:
        return ()
    return tuple(range(lower, upper + 1))


def symmetric_band_keys(
    query: int, radius: int, key_count: int | None = None
) -> tuple[int, ...]:
    """Return a noncausal band containing at most 2 * radius + 1 keys."""
    _nonnegative_int(radius, "radius")
    if key_count is None:
        key_count = query + 1
    _nonnegative_int(key_count, "key_count")
    _nonnegative_int(query, "query")
    if query >= key_count:
        raise ValueError("query must be smaller than key_count")
    return tuple(
        range(max(0, query - radius), min(key_count - 1, query + radius) + 1)
    )


def causal_swa_mask(length: int, window: int) -> tuple[tuple[bool, ...], ...]:
    """Materialize a small Boolean mask for testing, not for large sequences."""
    _nonnegative_int(length, "length")
    _positive_int(window, "window")
    mask = []
    for query in range(length):
        allowed = set(causal_swa_keys(query, window, length))
        mask.append(tuple(key in allowed for key in range(length)))
    return tuple(mask)


def global_causal_pair_count(length: int) -> int:
    """Count allowed query-key pairs in dense causal attention."""
    _nonnegative_int(length, "length")
    return length * (length + 1) // 2


def causal_swa_pair_count(length: int, window: int) -> int:
    """Count sum_i min(i + 1, W) without constructing a mask."""
    _nonnegative_int(length, "length")
    _positive_int(window, "window")
    if length <= window:
        return global_causal_pair_count(length)
    return length * window - window * (window - 1) // 2


def local_lookback(window: int, layers: int) -> int:
    """Maximum input lookback for a pure stack of identical causal local layers."""
    _positive_int(window, "window")
    _nonnegative_int(layers, "layers")
    return layers * (window - 1)


def local_receptive_field_keys(
    query: int, window: int, layers: int, key_count: int | None = None
) -> tuple[int, ...]:
    """Return the theoretical input reach of a pure stack of local causal layers.

    This is a reachability bound, not a claim about what a trained model uses.
    Full-attention, global-token, dilated, random, or recurrent layers require a
    different graph analysis.
    """
    lookback = local_lookback(window, layers)
    return causal_swa_keys(query, lookback + 1, key_count)


def materialized_score_bytes(pair_count: int, bytes_per_element: int = 4) -> int:
    """Bytes for a materialized score/weight matrix with one entry per allowed pair."""
    _nonnegative_int(pair_count, "pair_count")
    _positive_int(bytes_per_element, "bytes_per_element")
    return pair_count * bytes_per_element


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--bytes", type=int, default=4)
    args = parser.parse_args()

    global_pairs = global_causal_pair_count(args.length)
    local_pairs = causal_swa_pair_count(args.length, args.window)
    print(f"length={args.length}, self-inclusive window={args.window}")
    print(f"global causal pairs: {global_pairs}")
    print(f"causal SWA pairs: {local_pairs}")
    print(f"global score bytes if materialized: {materialized_score_bytes(global_pairs, args.bytes)}")
    print(f"SWA score bytes if materialized: {materialized_score_bytes(local_pairs, args.bytes)}")
    print(f"maximum lookback after {args.layers} pure local layers: {local_lookback(args.window, args.layers)}")
    print("Analytical reference counts only; no kernel benchmark was run.")


if __name__ == "__main__":
    main()

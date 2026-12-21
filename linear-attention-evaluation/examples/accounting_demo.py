"""Original, standard-library-only accounting for sequence-layer memory and work.

This is not a benchmark and does not measure FLOPs, latency, or memory use.
The counts intentionally use different units: causal score positions, cache
scalars, recurrent-state scalars, and recurrent update products.  They must not
be divided to infer a speedup.  Real models add projections, normalization,
gating, backward passes, optimizers, kernels, and other overheads.
"""


def causal_score_positions(tokens, heads=1):
    """Number of causal query-key score positions, including the diagonal."""
    if tokens < 0 or heads < 1:
        raise ValueError("tokens must be nonnegative and heads must be positive")
    return heads * tokens * (tokens + 1) // 2


def attention_kv_scalars(tokens, heads, key_dimension, value_dimension):
    """Key and value scalars in a prefix cache, before dtype/allocator overhead."""
    if tokens < 0 or heads < 1 or key_dimension < 1 or value_dimension < 1:
        raise ValueError("invalid cache dimensions")
    return tokens * heads * (key_dimension + value_dimension)


def linear_state_scalars(heads, key_dimension, value_dimension):
    """Scalars in one matrix-valued recurrent state per head."""
    if heads < 1 or key_dimension < 1 or value_dimension < 1:
        raise ValueError("invalid state dimensions")
    return heads * key_dimension * value_dimension


def linear_update_products(tokens, heads, key_dimension, value_dimension):
    """Outer-product scalar terms in a simplified additive state update."""
    if tokens < 0:
        raise ValueError("tokens must be nonnegative")
    return tokens * linear_state_scalars(heads, key_dimension, value_dimension)


def main():
    heads = 8
    key_dimension = 64
    value_dimension = 64
    print("Simplified counts; not FLOPs, bytes, latency, or a benchmark.")
    print("tokens | causal score positions | attention KV scalars | linear state scalars | linear update products")
    for tokens in (1024, 4096, 16384):
        print(
            tokens,
            causal_score_positions(tokens, heads),
            attention_kv_scalars(tokens, heads, key_dimension, value_dimension),
            linear_state_scalars(heads, key_dimension, value_dimension),
            linear_update_products(tokens, heads, key_dimension, value_dimension),
            sep=" | ",
        )

    # Independent arithmetic checks; these are not empirical claims.
    assert causal_score_positions(4) == 10
    assert attention_kv_scalars(4, 2, 3, 3) == 48
    assert attention_kv_scalars(4, 2, 3, 5) == 64
    assert linear_state_scalars(2, 3, 5) == 30
    assert linear_update_products(4, 2, 3, 5) == 120
    assert linear_state_scalars(8, 64, 64) == 32768
    print("All accounting assertions passed.")


if __name__ == "__main__":
    main()

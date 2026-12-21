"""Original standard-library RWKV recurrence and state-accounting checks.

The equations follow arXiv:2305.13048v2 (Appendix D),
arXiv:2404.05892v4 (Sections 4.1-4.2), and arXiv:2503.14456v2
(Section 4.1). This is an original, small algebraic implementation, not
upstream code, an official numerical kernel, or a performance benchmark.
"""

import math
import random
import unittest


def add(left, right):
    return [[a + b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(left, right)]


def scale_rows(matrix, factors):
    return [[factor * value for value in row] for factor, row in zip(factors, matrix)]


def outer(column, row):
    return [[a * b for b in row] for a in column]


def mat_mul(left, right):
    columns = list(zip(*right))
    return [[sum(a * b for a, b in zip(row, column)) for column in columns] for row in left]


def vec_mat(row, matrix):
    return [sum(a * b for a, b in zip(row, column)) for column in zip(*matrix)]


def vec_mat_transpose(row, matrix):
    return [sum(a * b for a, b in zip(row, matrix_row)) for matrix_row in matrix]


def zeros(rows, columns):
    return [[0.0 for _ in range(columns)] for _ in range(rows)]


def rwkv4_step(state, key, value, boost, decay):
    """One algebraic RWKV-4 step; vectors use elementwise operations."""
    numerator, denominator = state
    current_weight = [math.exp(boost[i] + key[i]) for i in range(len(key))]
    read = [
        (numerator[i] + current_weight[i] * value[i]) / (denominator[i] + current_weight[i])
        for i in range(len(key))
    ]
    new_numerator = [
        math.exp(-decay[i]) * numerator[i] + math.exp(key[i]) * value[i]
        for i in range(len(key))
    ]
    new_denominator = [
        math.exp(-decay[i]) * denominator[i] + math.exp(key[i])
        for i in range(len(key))
    ]
    return read, (new_numerator, new_denominator)


def rwkv6_step(state, receptance, key, value, decay, boost):
    """One RWKV-5/6 step with a row-decayed matrix state."""
    current = outer(key, value)
    read = add(state, scale_rows(current, boost))
    output = vec_mat(receptance, read)
    new_state = add(scale_rows(state, decay), current)
    return output, new_state


def rwkv7_transition(decay, removal_key, learning_rate):
    norm = math.sqrt(sum(value * value for value in removal_key))
    if norm == 0:
        raise ValueError("RWKV-7 removal key must be nonzero")
    normalized = [value / norm for value in removal_key]
    return [
        [
            (decay[i] if i == j else 0.0)
            - normalized[i] * learning_rate[j] * normalized[j]
            for j in range(len(normalized))
        ]
        for i in range(len(normalized))
    ]


def rwkv7_step(state, receptance, decay, removal_key, learning_rate, value, replacement_key):
    """One RWKV-7 state update and simplified r WKVᵀ read, excluding bonus/gating."""
    transition = rwkv7_transition(decay, removal_key, learning_rate)
    new_state = add(mat_mul(state, transition), outer(value, replacement_key))
    read = vec_mat_transpose(receptance, new_state)
    return read, new_state


def rwkv4_state_scalars(layers, width, numerical_scale=True):
    if layers < 1 or width < 1:
        raise ValueError("invalid RWKV-4 dimensions")
    vectors = 5 if numerical_scale else 4
    return layers * width * vectors


def matrix_state_scalars(layers, width, heads, head_width):
    if min(layers, width, heads, head_width) < 1 or width != heads * head_width:
        raise ValueError("width must equal heads times head width")
    return layers * (2 * width + heads * head_width * head_width)


def attention_kv_scalars(layers, width, tokens):
    if min(layers, width) < 1 or tokens < 0:
        raise ValueError("invalid attention dimensions")
    return 2 * layers * width * tokens


class RecurrenceTests(unittest.TestCase):
    def assert_vector_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, delta=1e-9)

    def assert_matrix_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for row_a, row_b in zip(actual, expected):
            self.assert_vector_close(row_a, row_b)

    def test_rwkv4_matches_direct_normalized_sum(self):
        rng = random.Random(4104)
        width, tokens = 3, 4
        keys = [[rng.uniform(-0.5, 0.5) for _ in range(width)] for _ in range(tokens)]
        values = [[rng.uniform(-0.5, 0.5) for _ in range(width)] for _ in range(tokens)]
        boosts = [[rng.uniform(-0.3, 0.3) for _ in range(width)] for _ in range(tokens)]
        decay = [rng.uniform(0.2, 0.8) for _ in range(width)]
        state = ([0.0] * width, [0.0] * width)
        for t in range(tokens):
            actual, state = rwkv4_step(state, keys[t], values[t], boosts[t], decay)
            current = [math.exp(boosts[t][channel] + keys[t][channel]) for channel in range(width)]
            expected = []
            for channel in range(width):
                numerator = current[channel] * values[t][channel]
                denominator = current[channel]
                for i in range(t):
                    weight = math.exp(-(t - 1 - i) * decay[channel] + keys[i][channel])
                    numerator += weight * values[i][channel]
                    denominator += weight
                expected.append(numerator / denominator)
            self.assert_vector_close(actual, expected)

    def test_rwkv6_dynamic_decay_matches_direct_sum(self):
        rng = random.Random(6106)
        width, tokens = 2, 4
        receptance = [[rng.uniform(-0.4, 0.4) for _ in range(width)] for _ in range(tokens)]
        keys = [[rng.uniform(-0.4, 0.4) for _ in range(width)] for _ in range(tokens)]
        values = [[rng.uniform(-0.4, 0.4) for _ in range(width)] for _ in range(tokens)]
        decays = [[rng.uniform(0.5, 0.9) for _ in range(width)] for _ in range(tokens)]
        boosts = [[rng.uniform(-0.3, 0.3) for _ in range(width)] for _ in range(tokens)]
        state = zeros(width, width)
        for t in range(tokens):
            actual, state = rwkv6_step(
                state, receptance[t], keys[t], values[t], decays[t], boosts[t]
            )
            read = scale_rows(outer(keys[t], values[t]), boosts[t])
            for i in range(t):
                factors = [
                    math.prod(decays[j][channel] for j in range(i + 1, t))
                    for channel in range(width)
                ]
                read = add(read, scale_rows(outer(keys[i], values[i]), factors))
            self.assert_vector_close(actual, vec_mat(receptance[t], read))

    def test_rwkv7_matches_expanded_transition_product(self):
        rng = random.Random(7107)
        width, tokens = 2, 3
        receptance = [[rng.uniform(-0.4, 0.4) for _ in range(width)] for _ in range(tokens)]
        removal = [[rng.uniform(-0.4, 0.4) or 0.2 for _ in range(width)] for _ in range(tokens)]
        learning = [[rng.uniform(0.1, 0.4) for _ in range(width)] for _ in range(tokens)]
        values = [[rng.uniform(-0.4, 0.4) for _ in range(width)] for _ in range(tokens)]
        replacement = [[rng.uniform(-0.4, 0.4) for _ in range(width)] for _ in range(tokens)]
        decays = [[rng.uniform(0.6, 0.95) for _ in range(width)] for _ in range(tokens)]
        transitions = [
            rwkv7_transition(decays[t], removal[t], learning[t]) for t in range(tokens)
        ]
        state = zeros(width, width)
        for t in range(tokens):
            actual, state = rwkv7_step(
                state,
                receptance[t],
                decays[t],
                removal[t],
                learning[t],
                values[t],
                replacement[t],
            )
            expected = zeros(width, width)
            for i in range(t + 1):
                term = outer(values[i], replacement[i])
                for j in range(i + 1, t + 1):
                    term = mat_mul(term, transitions[j])
                expected = add(expected, term)
            self.assert_matrix_close(state, expected)
            self.assert_vector_close(actual, vec_mat_transpose(receptance[t], expected))

    def test_state_accounting(self):
        self.assertEqual(rwkv4_state_scalars(24, 2048), 245760)
        self.assertEqual(rwkv4_state_scalars(24, 2048, numerical_scale=False), 196608)
        self.assertEqual(matrix_state_scalars(24, 2048, 32, 64), 3244032)
        with self.assertRaises(ValueError):
            matrix_state_scalars(24, 2048, 31, 64)

    def test_attention_cache_grows_with_context(self):
        self.assertEqual(attention_kv_scalars(24, 2048, 4096), 402653184)
        self.assertEqual(attention_kv_scalars(24, 2048, 8192), 805306368)


def print_accounting():
    layers, width, heads, head_width = 24, 2048, 32, 64
    print("Scalar counts only; not trainable parameters, bytes, FLOPs, latency, or quality.")
    print("RWKV-4 numerical state:", rwkv4_state_scalars(layers, width))
    print("RWKV-4 algebraic state without log scale:", rwkv4_state_scalars(layers, width, False))
    print("RWKV-5/6/7 matrix-plus-shift state:", matrix_state_scalars(layers, width, heads, head_width))
    for tokens in (4096, 8192):
        print(
            "Full-attention KV scalars at", tokens, "tokens:",
            attention_kv_scalars(layers, width, tokens),
        )


if __name__ == "__main__":
    print_accounting()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RecurrenceTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)

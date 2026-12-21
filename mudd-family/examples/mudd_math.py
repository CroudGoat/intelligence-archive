"""Original standard-library toy for MUDD-style tap mixing.

The functions here implement small mathematical examples, not a Transformer.
They use row vectors and exact GELU; no third-party packages are required.
"""

import math


def rms_norm(values):
    """Return the root-mean-square normalization of a non-empty vector."""
    if not values:
        raise ValueError("RMSNorm needs at least one value")
    scale = math.sqrt(sum(value * value for value in values) / len(values))
    if scale == 0.0:
        return [0.0 for _ in values]
    return [value / scale for value in values]


def gelu(value):
    """Exact GELU, using the error function rather than a tanh approximation."""
    return 0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0)))


def dot(left, right):
    if len(left) != len(right):
        raise ValueError("dot product dimensions differ")
    return sum(a * b for a, b in zip(left, right))


def row_mat_vec(vector, matrix):
    """Multiply a row vector by a matrix with matching inner dimension."""
    if not matrix or not matrix[0]:
        raise ValueError("matrix must be non-empty")
    if len(vector) != len(matrix):
        raise ValueError("vector length must match matrix row count")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError("matrix must be rectangular")
    return [sum(vector[i] * matrix[i][j] for i in range(len(vector))) for j in range(width)]


def dynamic_weights(hidden, first, second, prior):
    """Compute row-vector MLP weights with W1 and W2 in source orientation."""
    normalized = rms_norm(hidden)
    hidden_layer = [gelu(value) for value in row_mat_vec(normalized, first)]
    if len(second) != len(hidden_layer):
        raise ValueError("second layer row count must match hidden layer width")
    if any(len(row) != len(prior) for row in second):
        raise ValueError("second layer column count must match prior length")
    return [value + bias for value, bias in zip(row_mat_vec(hidden_layer, second), prior)]


def weighted_sum(taps, weights):
    """Mix equally sized tap vectors using one weight per tap."""
    if not taps or len(taps) != len(weights):
        raise ValueError("each tap needs exactly one weight")
    width = len(taps[0])
    if width == 0 or any(len(tap) != width for tap in taps):
        raise ValueError("tap vectors must have the same non-zero width")
    return [
        sum(weight * tap[index] for weight, tap in zip(weights, taps))
        for index in range(width)
    ]


def dynamic_dense(taps, hidden, first, second, prior):
    """Generate position-dependent weights and aggregate the supplied taps."""
    return weighted_sum(taps, dynamic_weights(hidden, first, second, prior))


def limite_taps(layer):
    """Return the tap list for one of the two verified Limite mixing sites."""
    if layer not in (24, 47):
        raise ValueError("the verified Limite mixing sites are 24 and 47")
    return [0, layer // 2, layer]


def residual_update(base, update, base_scale, update_scale):
    """Apply independent scales to a residual base and a block update."""
    if len(base) != len(update):
        raise ValueError("residual dimensions differ")
    return [
        base_scale * old + update_scale * new
        for old, new in zip(base, update)
    ]


def demo():
    hidden = [1.0, 1.0]
    first = [[1.0, 0.0], [0.0, 1.0]]
    second = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    prior = [0.0, 0.0, 0.0]
    taps = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
    weights = dynamic_weights(hidden, first, second, prior)
    mixed = weighted_sum(taps, weights)
    identity = weighted_sum(taps, [0.0, 0.0, 1.0])
    print("dynamic weights:", weights)
    print("weighted taps:", mixed)
    print("identity taps:", identity)
    print("Limite taps at 24 and 47:", limite_taps(24), limite_taps(47))


if __name__ == "__main__":
    demo()

"""Original, tiny associative-memory recurrences using only the standard library.

A state is a matrix with value dimension rows and key dimension columns.  The
inputs are already projected (and, where appropriate, feature-mapped); this
module does not train a model, load weights, or implement a complete language
model.  Reads in this example happen after the state update.
"""

from math import exp


def zeros(rows, columns):
    return [[0.0 for _ in range(columns)] for _ in range(rows)]


def mat_vec(state, vector):
    """Return state @ vector for a row-major nested-list matrix."""
    return [sum(row[j] * vector[j] for j in range(len(vector))) for row in state]


def outer(value, key):
    """Return value key^T, with value rows and key columns."""
    return [[value[i] * key[j] for j in range(len(key))] for i in range(len(value))]


def elu_plus_one(x):
    """The ELU+1 feature map with ELU slope one, applied to a scalar."""
    return x + 1.0 if x > 0.0 else exp(x)


def _validate(state, key, value):
    if not state or not state[0] or not key or not value:
        raise ValueError("state, key, and value must be non-empty")
    if len(value) != len(state):
        raise ValueError("value dimension must equal the state row count")
    if any(len(row) != len(key) for row in state):
        raise ValueError("every state row must have the key dimension")


def additive_step(state, key, value):
    """Return state + value key^T (the unnormalized additive update)."""
    _validate(state, key, value)
    write = outer(value, key)
    return [
        [state[i][j] + write[i][j] for j in range(len(key))]
        for i in range(len(state))
    ]


def gated_additive_step(state, key, value, decay=1.0, write=1.0):
    """Return decay * state + write * value key^T.

    This is a toy gated additive/covariance update, not a claim that every
    gated architecture uses the same gate parameterization.
    """
    _validate(state, key, value)
    association = outer(value, key)
    return [
        [
            decay * state[i][j] + write * association[i][j]
            for j in range(len(key))
        ]
        for i in range(len(state))
    ]


def gated_delta_step(state, key, value, beta, decay=1.0):
    """Return decay * state * (I - beta key key^T) + beta value key^T.

    ``beta`` is the delta-rule learning rate and ``decay`` is the old-state
    gate.  In particular, beta=0 removes the write as well as the correction;
    it does not mean "gated additive attention with an ungated write".
    """
    _validate(state, key, value)
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be between zero and one")
    if not 0.0 <= decay <= 1.0:
        raise ValueError("decay must be between zero and one")
    old_read = mat_vec(state, key)
    return [
        [
            decay * (state[i][j] - beta * old_read[i] * key[j])
            + beta * value[i] * key[j]
            for j in range(len(key))
        ]
        for i in range(len(state))
    ]


def demo():
    state = zeros(2, 2)
    state = additive_step(state, [1.0, 0.0], [2.0, 3.0])
    state = additive_step(state, [0.0, 1.0], [4.0, 5.0])
    print("additive read:", mat_vec(state, [1.0, 1.0]))

    state = additive_step(zeros(2, 2), [1.0, 0.0], [2.0, 3.0])
    state = gated_delta_step(state, [1.0, 0.0], [5.0, 7.0], beta=0.5)
    print("delta read:", mat_vec(state, [1.0, 0.0]))
    print("ELU+1 samples:", [elu_plus_one(x) for x in (-1.0, 0.0, 2.0)])


if __name__ == "__main__":
    demo()

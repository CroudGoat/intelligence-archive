"""Original, deterministic illustrations of two interpretability cautions.

This is synthetic arithmetic, not a neural-network experiment.  It uses only
the Python standard library and performs no downloads or file I/O.
"""


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def mean(vectors):
    count = len(vectors)
    return tuple(sum(vector[i] for vector in vectors) / count for i in range(len(vectors[0])))


def combine(directions, coefficients):
    """Return sum_i coefficients[i] * directions[i]."""
    width = len(directions[0])
    return tuple(
        sum(coefficient * direction[i] for coefficient, direction in zip(coefficients, directions))
        for i in range(width)
    )


def probe_without_causal_use():
    # The first coordinate encodes the label.  The downstream readout uses only
    # the second coordinate, so it does not use the probed coordinate.
    samples = [
        ((1.0, 1.0), 1),
        ((-1.0, 1.0), 0),
        ((1.0, -1.0), 1),
        ((-1.0, -1.0), 0),
    ]
    positive = [activation for activation, label in samples if label == 1]
    negative = [activation for activation, label in samples if label == 0]
    positive_mean = mean(positive)
    negative_mean = mean(negative)
    direction = tuple(a - b for a, b in zip(positive_mean, negative_mean))
    threshold = (dot(direction, positive_mean) + dot(direction, negative_mean)) / 2

    def predict(activation):
        return int(dot(direction, activation) > threshold)

    def downstream(activation):
        return int(activation[1] > 0)

    accuracy = sum(predict(activation) == label for activation, label in samples) / len(samples)
    before = [downstream(activation) for activation, _ in samples]
    ablated = [(0.0, activation[1]) for activation, _ in samples]
    after = [downstream(activation) for activation in ablated]

    assert accuracy == 1.0
    assert before == after
    assert all(predict(activation) == 0 for activation in ablated)
    print("difference-in-means probe accuracy before ablation:", accuracy)
    print("downstream outputs changed after removing the probed coordinate:", sum(a != b for a, b in zip(before, after)), "of", len(samples))


def overcomplete_dictionary():
    # Three directions in two dimensions.  The third direction is the sum of
    # the first two, so coefficient recovery is not unique without assumptions.
    directions = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    sparse_coefficients = (0.0, 0.0, 1.0)
    alternative_coefficients = (1.0, 1.0, 0.0)
    first = combine(directions, sparse_coefficients)
    second = combine(directions, alternative_coefficients)
    residual = tuple(a - b for a, b in zip(first, second))

    assert first == (1.0, 1.0)
    assert second == first
    assert residual == (0.0, 0.0)
    assert sum(value != 0 for value in sparse_coefficients) == 1
    assert sum(value != 0 for value in alternative_coefficients) == 2
    print("overcomplete dictionary:", len(directions), "directions in", len(directions[0]), "dimensions")
    print("same activation from two coefficient vectors:", first, second)
    print("reconstruction residual:", residual)


def main():
    print("Synthetic probe/decodability example (not a model experiment):")
    probe_without_causal_use()
    print("\nSynthetic superposition/non-identifiability example:")
    overcomplete_dictionary()
    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()

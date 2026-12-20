"""Original archive code: a tiny latent-prediction and EMA-target demo.

This is not an implementation of I-JEPA, V-JEPA, or any upstream repository.
It uses only Python's standard library and deterministic synthetic vectors.
The toy keeps the mathematics small enough to inspect: a context encoder,
a stop-gradient EMA target encoder, and a predictor are used on synthetic
pairs. The context and predictor receive gradients; the target follows by EMA.
It is a conceptual illustration, not a vision benchmark.
"""

from random import Random


Vector = list[float]
Matrix = list[list[float]]


def matvec(matrix: Matrix, vector: Vector) -> Vector:
    return [sum(row[j] * vector[j] for j in range(len(vector))) for row in matrix]


def zeros(rows: int, columns: int) -> Matrix:
    return [[0.0 for _ in range(columns)] for _ in range(rows)]


def add_outer(total: Matrix, left: Vector, right: Vector) -> None:
    """Accumulate left outer right into total, in place."""
    for i in range(len(total)):
        for j in range(len(total[i])):
            total[i][j] += left[i] * right[j]


def subtract_scaled(matrix: Matrix, gradient: Matrix, rate: float) -> Matrix:
    return [
        [value - rate * gradient[i][j] for j, value in enumerate(row)]
        for i, row in enumerate(matrix)
    ]


def ema_update(target: Matrix, online: Matrix, momentum: float) -> Matrix:
    """Update a target without backpropagating through the online encoder."""
    return [
        [momentum * target[i][j] + (1.0 - momentum) * online[i][j]
         for j in range(len(target[i]))]
        for i in range(len(target))
    ]


def make_synthetic_pairs() -> list[tuple[Vector, Vector]]:
    """Make context inputs x and related target inputs y, with no dataset."""
    rng = Random(19)
    pairs = []
    for _ in range(16):
        x = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
        # A known, non-identity relationship makes prediction learnable while
        # leaving the target input distinct from the context input.
        y = [0.7 * x[0] - 0.4 * x[1], -0.2 * x[0] + 0.8 * x[1]]
        pairs.append((x, y))
    return pairs


def loss_and_gradients(
    pairs: list[tuple[Vector, Vector]],
    context: Matrix,
    predictor: Matrix,
    target: Matrix,
) -> tuple[float, Matrix, Matrix]:
    """Return MSE and gradients for context and predictor only.

    The target encoder is deliberately absent from the gradient calculation:
    its latents are stop-gradient targets.  With D=2 and N pairs, the loss is
    sum((prediction-target)^2)/(N*D).
    """
    count = len(pairs)
    dimension = 2
    context_gradient = zeros(2, 2)
    predictor_gradient = zeros(2, 2)
    total_loss = 0.0

    for x, y in pairs:
        context_latent = matvec(context, x)
        prediction = matvec(predictor, context_latent)
        target_latent = matvec(target, y)  # detached: no gradient through target
        error = [prediction[j] - target_latent[j] for j in range(dimension)]
        total_loss += sum(value * value for value in error)

        prediction_gradient = [2.0 * value / (count * dimension) for value in error]
        add_outer(predictor_gradient, prediction_gradient, context_latent)
        # Backpropagate through the predictor to the context latent.
        context_latent_gradient = [
            sum(predictor[row][j] * prediction_gradient[row] for row in range(dimension))
            for j in range(dimension)
        ]
        add_outer(context_gradient, context_latent_gradient, x)

    return total_loss / (count * dimension), context_gradient, predictor_gradient


def mean_squared_loss(
    pairs: list[tuple[Vector, Vector]], context: Matrix, predictor: Matrix, target: Matrix
) -> float:
    total = 0.0
    for x, y in pairs:
        prediction = matvec(predictor, matvec(context, x))
        target_latent = matvec(target, y)
        total += sum((prediction[j] - target_latent[j]) ** 2 for j in range(2))
    return total / (len(pairs) * 2)


def target_spread(pairs: list[tuple[Vector, Vector]], target: Matrix) -> float:
    """A simple diagnostic: mean variance across synthetic target latents."""
    latents = [matvec(target, y) for _, y in pairs]
    variances = []
    for j in range(2):
        mean = sum(latent[j] for latent in latents) / len(latents)
        variances.append(sum((latent[j] - mean) ** 2 for latent in latents) / len(latents))
    return sum(variances) / 2.0


def max_difference(left: Matrix, right: Matrix) -> float:
    return max(abs(left[i][j] - right[i][j]) for i in range(2) for j in range(2))


def main() -> None:
    pairs = make_synthetic_pairs()
    context = [[0.8, 0.1], [-0.1, 0.7]]
    target = [row[:] for row in context]  # EMA target starts identically
    predictor = [[0.2, 0.0], [0.0, 0.2]]
    initial_loss = mean_squared_loss(pairs, context, predictor, target)

    learning_rate = 0.04
    momentum = 0.90
    for _ in range(250):
        _, context_gradient, predictor_gradient = loss_and_gradients(
            pairs, context, predictor, target
        )
        context = subtract_scaled(context, context_gradient, learning_rate)
        predictor = subtract_scaled(predictor, predictor_gradient, learning_rate)
        # The target follows the online context encoder with a lag.  Its
        # latents were computed with the old target in the preceding loss.
        target = ema_update(target, context, momentum)

    final_loss = mean_squared_loss(pairs, context, predictor, target)
    spread = target_spread(pairs, target)
    lag = max_difference(target, context)
    print("Original archive code; synthetic vectors only; no upstream implementation.")
    print(f"initial latent MSE: {initial_loss:.6f}")
    print(f"final latent MSE:   {final_loss:.6f}")
    print(f"target spread:      {spread:.6f}")
    print(f"EMA target lag:     {lag:.6f}")
    assert final_loss < initial_loss, "the toy predictor did not reduce latent error"
    assert spread > 1e-6, "the toy target collapsed to a constant"


if __name__ == "__main__":
    main()

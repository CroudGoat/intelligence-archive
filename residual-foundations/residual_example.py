"""Small, original arithmetic illustrations of residual-network ideas.

Everything here is synthetic. The module trains no model, reads no data, and
makes no network requests. It is not an implementation of any cited paper.
"""

from math import comb, sqrt
from typing import Callable, Sequence


Vector = Sequence[float]
Branch = Callable[[Vector], Vector]


def layer_norm(values: Vector, epsilon: float = 1e-12) -> list[float]:
    """Normalize one vector using population statistics across its features."""
    if not values:
        raise ValueError("layer_norm needs at least one value")
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    denominator = sqrt(variance + epsilon)
    if denominator == 0:
        raise ValueError("normalization is undefined for a constant zero-variance vector")
    return [(value - mean) / denominator for value in values]


def pre_norm_update(values: Vector, branch: Branch, epsilon: float = 1e-12) -> list[float]:
    """Return x + F(N(x)) for a branch F and normalization N."""
    delta = branch(layer_norm(values, epsilon))
    if len(delta) != len(values):
        raise ValueError("branch output must have the same shape as its input")
    return [value + change for value, change in zip(values, delta)]


def post_norm_update(values: Vector, branch: Branch, epsilon: float = 1e-12) -> list[float]:
    """Return N(x + F(x)) for a branch F and normalization N."""
    delta = branch(values)
    if len(delta) != len(values):
        raise ValueError("branch output must have the same shape as its input")
    return layer_norm([value + change for value, change in zip(values, delta)], epsilon)


def scaled_residual(
    x: float, branch_value: float, branch_derivative: float, scale: float
) -> tuple[float, float, float]:
    """Return y, dy/dx, and dy/d(scale) for y = x + scale * f(x)."""
    return (
        x + scale * branch_value,
        1.0 + scale * branch_derivative,
        branch_value,
    )


def linear_residual_derivative(branch_scale: float, depth: int) -> float:
    """Derivative of a scalar chain x <- x + branch_scale * x."""
    if depth < 0:
        raise ValueError("depth must be nonnegative")
    derivative = 1.0
    for _ in range(depth):
        derivative *= 1.0 + branch_scale
    return derivative


def path_length_counts(blocks: int) -> list[int]:
    """Count binary skip/branch paths by their number of branch traversals."""
    if blocks < 0:
        raise ValueError("blocks must be nonnegative")
    return [comb(blocks, branches) for branches in range(blocks + 1)]


def accumulate_writes(initial: Vector, writes: Sequence[Vector]) -> list[float]:
    """Add a sequence of fixed write vectors to an initial residual stream."""
    stream = list(initial)
    for write in writes:
        if len(write) != len(stream):
            raise ValueError("each write must have the same shape as the stream")
        stream = [value + change for value, change in zip(stream, write)]
    return stream


def main() -> None:
    print("Synthetic arithmetic only; no model or benchmark is run.")
    for scale in (-0.5, 0.0, 1.0):
        derivative = linear_residual_derivative(scale, 8)
        print(f"linear residual derivative at depth 8, branch scale {scale}: {derivative}")
    value, derivative_x, derivative_scale = scaled_residual(2.0, 4.0, 4.0, 0.0)
    print(
        "zero-scale residual: "
        f"value={value}, dy/dx={derivative_x}, dy/dscale={derivative_scale}"
    )

    def branch(values: Vector) -> Vector:
        return [values[1], -values[0]]

    print("pre-LN update:", pre_norm_update([1.0, 2.0], branch, epsilon=0.0))
    print("post-LN update:", post_norm_update([1.0, 2.0], branch, epsilon=0.0))
    print("path counts for four blocks:", path_length_counts(4))
    print(
        "fixed writes:",
        accumulate_writes([1.0, 2.0], [[0.5, -1.0], [0.25, 0.5]]),
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Original exact-arithmetic checks for DeltaNet and gated delta recurrences.

The state is a value-by-key matrix.  With decay a and write strength b,

    S' = S * (a * (I - b*k*k^T)) + b*v*k^T
       = a*S + b*(v - a*S*k)*k^T.

DeltaNet is the a=1 special case.  These routines are educational scalar/list
operations, not a replacement for the fused training or inference kernels.
"""

from fractions import Fraction as F


Vector = list[F]
Matrix = list[Vector]


def identity(size: int) -> Matrix:
    return [[F(int(row == col)) for col in range(size)] for row in range(size)]


def scale(matrix: Matrix, factor: F) -> Matrix:
    return [[factor * entry for entry in row] for row in matrix]


def add(left: Matrix, right: Matrix) -> Matrix:
    return [
        [left[i][j] + right[i][j] for j in range(len(left[0]))]
        for i in range(len(left))
    ]


def outer(left: Vector, right: Vector) -> Matrix:
    return [[a * b for b in right] for a in left]


def mat_vec(matrix: Matrix, vector: Vector) -> Vector:
    return [sum((entry * x for entry, x in zip(row, vector)), F(0)) for row in matrix]


def mat_mul(left: Matrix, right: Matrix) -> Matrix:
    columns = list(zip(*right))
    return [
        [sum((a * b for a, b in zip(row, col)), F(0)) for col in columns]
        for row in left
    ]


def direct_update(
    state: Matrix, key: Vector, value: Vector, beta: F, decay: F
) -> Matrix:
    """Evaluate the transition-matrix form without using the error identity."""
    transition = identity(len(key))
    for i in range(len(key)):
        for j in range(len(key)):
            transition[i][j] -= beta * key[i] * key[j]
    write = scale(outer(value, key), beta)
    return add(mat_mul(state, scale(transition, decay)), write)


def error_update(
    state: Matrix, key: Vector, value: Vector, beta: F, decay: F
) -> Matrix:
    """Evaluate the algebraically equivalent prediction-error form."""
    prediction = mat_vec(state, key)
    error = [v - decay * p for v, p in zip(value, prediction)]
    return add(scale(state, decay), scale(outer(error, key), beta))


def run_sequence(
    steps: list[tuple[Vector, Vector, F, F, Vector]], initial: Matrix
) -> tuple[list[Vector], Matrix]:
    state = initial
    outputs = []
    for key, value, beta, decay, query in steps:
        state = error_update(state, key, value, beta, decay)
        outputs.append(mat_vec(state, query))
    return outputs, state


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def scalar_checks() -> tuple[list[F], list[F]]:
    initial = [[F(0)]]
    common = [([F(1)], [F(2)], F(1, 2)), ([F(1)], [F(4)], F(1, 2))]

    delta_steps = [
        (key, value, beta, F(1), [F(1)]) for key, value, beta in common
    ]
    delta_outputs, delta_state = run_sequence(delta_steps, initial)
    require(delta_state == [[F(5, 2)]], "DeltaNet scalar final state")
    require(delta_outputs == [[F(1)], [F(5, 2)]], "DeltaNet scalar readouts")

    gated_steps = [
        (key, value, beta, decay, [F(1)])
        for (key, value, beta), decay in zip(common, [F(1), F(1, 2)])
    ]
    gated_outputs, gated_state = run_sequence(gated_steps, initial)
    require(gated_state == [[F(9, 4)]], "Gated scalar final state")
    require(gated_outputs == [[F(1)], [F(9, 4)]], "Gated scalar readouts")

    for steps, expected_outputs, expected_state in (
        (delta_steps, delta_outputs, delta_state),
        (gated_steps, gated_outputs, gated_state),
    ):
        first_outputs, first_state = run_sequence(steps[:1], initial)
        second_outputs, continued_state = run_sequence(steps[1:], first_state)
        require(first_outputs + second_outputs == expected_outputs, "streamed readouts")
        require(continued_state == expected_state, "streamed final state")
    return delta_outputs, gated_outputs


def matrix_check() -> None:
    initial = [
        [F(1, 3), F(-1, 4)],
        [F(2, 5), F(1, 6)],
    ]
    key = [F(1), F(1, 2)]
    value = [F(1), F(2)]
    for decay in (F(1), F(1, 2)):
        direct = direct_update(initial, key, value, F(1, 3), decay)
        error = error_update(initial, key, value, F(1, 3), decay)
        require(direct == error, "2-D direct/error update mismatch")


def main() -> None:
    delta_outputs, gated_outputs = scalar_checks()
    matrix_check()
    print("DeltaNet scalar readouts:", ", ".join(str(x[0]) for x in delta_outputs))
    print("Gated DeltaNet scalar readouts:", ", ".join(str(x[0]) for x in gated_outputs))
    print("PASS: exact direct/error equivalence, scalar states, and streamed continuation")


if __name__ == "__main__":
    main()

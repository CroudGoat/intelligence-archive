"""Small original checks for doubly stochastic residual mixing.

This file is a mathematical toy, not an implementation of the mHC paper or of
any upstream repository.  It uses only the Python standard library.
"""

import math
import unittest


def normalize_rows(matrix):
    """Scale each row to sum to one."""
    result = []
    for row in matrix:
        total = sum(row)
        if total <= 0.0:
            raise ValueError("row sums must be positive")
        result.append([value / total for value in row])
    return result


def normalize_columns(matrix):
    """Scale each column to sum to one."""
    if not matrix or not matrix[0]:
        raise ValueError("matrix must be non-empty")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError("matrix must be rectangular")
    totals = [sum(row[column] for row in matrix) for column in range(width)]
    if any(total <= 0.0 for total in totals):
        raise ValueError("column sums must be positive")
    return [
        [value / totals[column] for column, value in enumerate(row)]
        for row in matrix
    ]


def sinkhorn_project_positive(matrix, iterations=500):
    """Alternate row and column normalization on a positive matrix.

    The input is already positive, so this example does not need to exponentiate
    logits.  Finite iteration is intentional; callers should measure the
    constraint error rather than assume exact convergence.
    """
    if not matrix or not matrix[0]:
        raise ValueError("matrix must be non-empty")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError("matrix must be rectangular")
    if any(value <= 0.0 for row in matrix for value in row):
        raise ValueError("all entries must be positive")
    result = [list(row) for row in matrix]
    for _ in range(iterations):
        result = normalize_rows(result)
        result = normalize_columns(result)
    return result


def matmul(left, right):
    """Multiply two rectangular matrices using nested lists."""
    if not left or not right or not right[0]:
        raise ValueError("matrices must be non-empty")
    if any(len(row) != len(left[0]) for row in left):
        raise ValueError("left matrix must be rectangular")
    if any(len(row) != len(right[0]) for row in right):
        raise ValueError("right matrix must be rectangular")
    if len(left[0]) != len(right):
        raise ValueError("inner dimensions must agree")
    return [
        [sum(left[i][k] * right[k][j] for k in range(len(right)))
         for j in range(len(right[0]))]
        for i in range(len(left))
    ]


def apply_matrix(matrix, vector):
    """Apply a matrix to one column vector."""
    if any(len(row) != len(vector) for row in matrix):
        raise ValueError("vector dimension must match the matrix")
    return [sum(value * vector[j] for j, value in enumerate(row))
            for row in matrix]


def euclidean_norm(vector):
    return math.sqrt(sum(value * value for value in vector))


def row_sums(matrix):
    return [sum(row) for row in matrix]


def column_sums(matrix):
    return [sum(row[column] for row in matrix)
            for column in range(len(matrix[0]))]


def assert_unit_sums(test, matrix, tolerance=1e-8):
    test.assertTrue(all(value >= 0.0 for row in matrix for value in row))
    for value in row_sums(matrix) + column_sums(matrix):
        test.assertTrue(math.isclose(value, 1.0, rel_tol=0.0, abs_tol=tolerance),
                        msg="constraint error in {0}".format(matrix))


class ResidualMixingTests(unittest.TestCase):

    def test_projected_matrix_has_unit_sums(self):
        matrix = [
            [0.2, 0.8, 0.4],
            [0.7, 0.3, 0.9],
            [0.5, 0.6, 0.1],
        ]
        projected = sinkhorn_project_positive(matrix, iterations=1000)
        assert_unit_sums(self, projected)

    def test_composition_stays_doubly_stochastic(self):
        first = sinkhorn_project_positive([
            [0.2, 0.8],
            [0.7, 0.3],
        ], iterations=500)
        second = sinkhorn_project_positive([
            [0.4, 0.6],
            [0.1, 0.9],
        ], iterations=500)
        assert_unit_sums(self, matmul(first, second))

    def test_exact_matrix_is_non_expansive_on_a_column(self):
        matrix = [[0.2, 0.8], [0.8, 0.2]]
        vector = [3.0, -4.0]
        transformed = apply_matrix(matrix, vector)
        self.assertLessEqual(euclidean_norm(transformed),
                             euclidean_norm(vector) + 1e-12)

    def test_invalid_positive_input_is_rejected(self):
        with self.assertRaises(ValueError):
            sinkhorn_project_positive([[1.0, 0.0], [0.5, 0.5]])
        with self.assertRaises(ValueError):
            sinkhorn_project_positive([[1.0, 2.0], [3.0]])


def demo():
    matrix = [[0.2, 0.8], [0.7, 0.3]]
    projected = sinkhorn_project_positive(matrix, iterations=500)
    print("projected matrix:", projected)
    print("row sums:", row_sums(projected))
    print("column sums:", column_sums(projected))


if __name__ == "__main__":
    demo()
    unittest.main()

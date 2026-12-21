"""A tiny, original nonnegative sparse-coding illustration.

This is not a trained sparse autoencoder and not a benchmark.  It uses a
fixed, overcomplete dictionary in two dimensions, greedy support selection,
and nonnegative coordinate descent for the coefficients.  Only the Python
standard library is used; no data, model, or network access is needed.
"""

from math import sqrt
import unittest


def dot(left, right):
    """Return the dot product of two equally sized sequences."""
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    return sum(a * b for a, b in zip(left, right))


def unit(atom):
    """Normalize one nonzero atom."""
    length = sqrt(dot(atom, atom))
    if length == 0.0:
        raise ValueError("the zero vector is not an atom")
    return tuple(value / length for value in atom)


def fit_nonnegative(target, atoms, support, iterations=2000, tolerance=1e-13):
    """Fit coefficients on a fixed support by nonnegative coordinate descent.

    The objective is ||target - sum_j coefficient_j * atoms[support_j]||^2.
    Each coordinate update is the exact nonnegative least-squares update with
    all other coordinates held fixed.
    """
    if not support:
        return []
    gram = [[dot(atoms[i], atoms[j]) for j in support] for i in support]
    rhs = [dot(atoms[i], target) for i in support]
    coefficients = [0.0] * len(support)
    for _ in range(iterations):
        largest_change = 0.0
        for j in range(len(support)):
            old_value = coefficients[j]
            other = sum(
                gram[j][i] * coefficients[i]
                for i in range(len(support))
                if i != j
            )
            new_value = max(0.0, (rhs[j] - other) / gram[j][j])
            coefficients[j] = new_value
            largest_change = max(largest_change, abs(new_value - old_value))
        if largest_change < tolerance:
            break
    return coefficients


def decode(atoms, support, coefficients):
    """Reconstruct a vector from a support and its coefficients."""
    if len(support) != len(coefficients):
        raise ValueError("support and coefficients must have equal lengths")
    dimension = len(atoms[0])
    return tuple(
        sum(coefficient * atoms[index][axis]
            for index, coefficient in zip(support, coefficients))
        for axis in range(dimension)
    )


def sparse_reconstruct(target, atoms, k):
    """Greedily choose at most k atoms, then refit nonnegative coefficients.

    At each step the atom with the largest positive dot product with the
    current residual is added.  Coefficients are refit after every addition.
    The returned support can be smaller than k when the residual is exhausted.
    """
    if not 1 <= k <= len(atoms):
        raise ValueError("k must be between one and the dictionary size")
    if len({len(atom) for atom in atoms}) != 1 or len(atoms[0]) != len(target):
        raise ValueError("atoms and target have inconsistent dimensions")

    remaining = list(range(len(atoms)))
    support = []
    coefficients = []
    residual = tuple(target)
    for _ in range(k):
        if not remaining:
            break
        scores = {index: dot(residual, atoms[index]) for index in remaining}
        chosen = max(remaining, key=lambda index: scores[index])
        if scores[chosen] <= 1e-14:
            break
        support.append(chosen)
        remaining.remove(chosen)
        coefficients = fit_nonnegative(target, atoms, support)
        fitted = decode(atoms, support, coefficients)
        residual = tuple(a - b for a, b in zip(target, fitted))
    return support, coefficients, residual


def mean_squared_error(left, right):
    """Return mean squared error over vector coordinates."""
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    return sum((a - b) ** 2 for a, b in zip(left, right)) / len(left)


def demo():
    """Print a small, deterministic sparsity-versus-reconstruction example."""
    atoms = [unit(atom) for atom in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))]
    targets = ((0.8, 0.5), (0.2, 0.9))
    print("Dictionary atoms (rows):", [(round(a, 6), round(b, 6)) for a, b in atoms])
    for target in targets:
        print("target:", target)
        for k in (1, 2, 3):
            support, coefficients, _ = sparse_reconstruct(target, atoms, k)
            reconstructed = decode(atoms, support, coefficients)
            error = mean_squared_error(target, reconstructed)
            rounded = [round(value, 6) for value in coefficients]
            print(
                "  k=%d support=%s coefficients=%s mse=%.3e"
                % (k, support, rounded, error)
            )


class IllustrationTests(unittest.TestCase):
    """Checks for the small example; these are not SAE quality claims."""

    def setUp(self):
        self.atoms = [unit(atom) for atom in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))]

    def test_two_atoms_reconstruct_a_general_positive_target(self):
        target = (0.8, 0.5)
        support, coefficients, _ = sparse_reconstruct(target, self.atoms, 2)
        reconstructed = decode(self.atoms, support, coefficients)
        self.assertLess(mean_squared_error(target, reconstructed), 1e-20)
        self.assertTrue(all(value >= 0.0 for value in coefficients))
        self.assertLessEqual(len(support), 2)

    def test_sparsity_reconstruction_tradeoff(self):
        target = (0.2, 0.9)
        errors = []
        for k in (1, 2, 3):
            support, coefficients, _ = sparse_reconstruct(target, self.atoms, k)
            reconstructed = decode(self.atoms, support, coefficients)
            errors.append(mean_squared_error(target, reconstructed))
        self.assertGreater(errors[0], errors[1])
        self.assertLess(errors[1], 1e-20)
        self.assertLessEqual(errors[2], errors[1] + 1e-20)

    def test_invalid_dictionary_size_is_rejected(self):
        with self.assertRaises(ValueError):
            sparse_reconstruct((1.0, 0.0), self.atoms, 0)
        with self.assertRaises(ValueError):
            sparse_reconstruct((1.0, 0.0), self.atoms, 4)


if __name__ == "__main__":
    demo()

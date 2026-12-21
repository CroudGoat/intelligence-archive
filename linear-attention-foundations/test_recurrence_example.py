import math
import unittest

from recurrence_example import (
    additive_step,
    elu_plus_one,
    gated_additive_step,
    gated_delta_step,
    mat_vec,
    outer,
    zeros,
)


def mat_mul(left, right):
    return [
        [sum(left[i][k] * right[k][j] for k in range(len(right)))
         for j in range(len(right[0]))]
        for i in range(len(left))
    ]


class RecurrenceTests(unittest.TestCase):
    def assertMatrixAlmostEqual(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(len(actual_row), len(expected_row))
            for a, e in zip(actual_row, expected_row):
                self.assertTrue(math.isclose(a, e, rel_tol=1e-12, abs_tol=1e-12),
                                (actual, expected))

    def test_feature_map_is_positive_and_matches_elu_definition(self):
        self.assertAlmostEqual(elu_plus_one(-1.0), math.exp(-1.0))
        self.assertEqual(elu_plus_one(0.0), 1.0)
        self.assertEqual(elu_plus_one(2.0), 3.0)
        self.assertGreater(elu_plus_one(-100.0), 0.0)

    def test_additive_update_matches_direct_outer_product_sum(self):
        state = zeros(2, 2)
        state = additive_step(state, [1.0, 0.0], [2.0, 3.0])
        state = additive_step(state, [0.0, 1.0], [4.0, 5.0])
        self.assertMatrixAlmostEqual(state, [[2.0, 4.0], [3.0, 5.0]])
        self.assertEqual(mat_vec(state, [1.0, 1.0]), [6.0, 8.0])

    def test_gated_additive_decay_and_write_are_separate(self):
        state = [[1.0, 2.0], [3.0, 4.0]]
        actual = gated_additive_step(
            state, [1.0, 0.0], [5.0, 6.0], decay=0.5, write=0.25
        )
        self.assertMatrixAlmostEqual(actual, [[1.75, 1.0], [3.0, 2.0]])

    def test_delta_update_corrects_the_old_read(self):
        state = additive_step(zeros(2, 2), [1.0, 0.0], [2.0, 3.0])
        actual = gated_delta_step(
            state, [1.0, 0.0], [5.0, 7.0], beta=0.5, decay=1.0
        )
        self.assertMatrixAlmostEqual(actual, [[3.5, 0.0], [5.0, 0.0]])
        # On the same unit key, the read interpolates old and new values.
        self.assertEqual(mat_vec(actual, [1.0, 0.0]), [3.5, 5.0])

    def test_gated_delta_matches_explicit_matrix_equation(self):
        state = [[0.3, -0.2], [0.7, 0.4]]
        key = [0.6, 0.8]
        value = [1.5, -2.0]
        beta = 0.25
        decay = 0.5
        transition = [
            [
                decay * ((1.0 if i == j else 0.0) - beta * key[i] * key[j])
                for j in range(2)
            ]
            for i in range(2)
        ]
        expected = mat_mul(state, transition)
        write = outer(value, key)
        expected = [
            [expected[i][j] + beta * write[i][j] for j in range(2)]
            for i in range(2)
        ]
        actual = gated_delta_step(state, key, value, beta, decay)
        self.assertMatrixAlmostEqual(actual, expected)

    def test_zero_beta_has_no_write_and_validation_is_explicit(self):
        state = [[1.0, 2.0], [3.0, 4.0]]
        actual = gated_delta_step(state, [1.0, 0.0], [9.0, 9.0], 0.0, 0.5)
        self.assertMatrixAlmostEqual(actual, [[0.5, 1.0], [1.5, 2.0]])
        with self.assertRaises(ValueError):
            gated_delta_step(state, [1.0, 0.0], [1.0, 2.0], 1.1)
        with self.assertRaises(ValueError):
            additive_step(state, [1.0], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()

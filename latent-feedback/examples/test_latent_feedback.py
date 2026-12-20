"""Tests for the original latent-feedback toy reference."""

import unittest

import numpy as np

from latent_feedback import ToyLatentFeedbackRecurrence, latent_feedback_fusion


class LatentFeedbackTests(unittest.TestCase):
    def test_fusion_matches_manual_equation(self) -> None:
        rng = np.random.default_rng(11)
        token = rng.normal(size=3)
        previous = rng.normal(size=3)
        value_weight = rng.normal(size=(3, 3))
        gate_weight = rng.normal(size=(3, 3))
        expected = (previous @ value_weight.T) * (
            1.0 / (1.0 + np.exp(-(token @ gate_weight.T)))
        )
        actual = latent_feedback_fusion(token, previous, value_weight, gate_weight)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_zero_previous_state_has_zero_value_path(self) -> None:
        rng = np.random.default_rng(12)
        token = rng.normal(size=2)
        previous = np.zeros(2)
        value_weight = rng.normal(size=(2, 2))
        gate_weight = rng.normal(size=(2, 2))
        actual = latent_feedback_fusion(token, previous, value_weight, gate_weight)
        np.testing.assert_array_equal(actual, np.zeros(2))

    def test_recurrence_matches_manual_first_and_second_steps(self) -> None:
        recurrence = ToyLatentFeedbackRecurrence(
            block_weight=np.eye(2),
            value_weight=np.eye(2),
            gate_weight=np.zeros((2, 2)),
            initial_state=np.array([1.0, -1.0]),
        )
        token = np.array([0.5, -0.5])
        states = recurrence.run(np.stack([token, token]))
        # With a zero gate matrix, sigmoid(0) = 0.5 and each fused value is
        # therefore 0.5 * the preceding state. The identity block makes the
        # next state tanh of that fused value.
        expected_first = np.tanh(0.5 * np.array([1.0, -1.0]))
        expected_second = np.tanh(0.5 * expected_first)
        np.testing.assert_allclose(states[0], expected_first)
        np.testing.assert_allclose(states[1], expected_second)
        np.testing.assert_allclose(recurrence.state, expected_second)
        self.assertEqual(states.shape, (2, 2))

    def test_invalid_shapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            latent_feedback_fusion(
                np.zeros(2), np.zeros(3), np.eye(2), np.eye(2)
            )
        with self.assertRaises(ValueError):
            ToyLatentFeedbackRecurrence(
                block_weight=np.eye(2),
                value_weight=np.eye(3),
                gate_weight=np.eye(2),
            )


if __name__ == "__main__":
    unittest.main()

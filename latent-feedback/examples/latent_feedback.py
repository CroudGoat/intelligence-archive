"""Original NumPy reference for full-bandwidth latent-feedback fusion.

The fusion equation is from Wang et al., "Full-bandwidth transformer",
arXiv:2608.08888v2, equation (4).  This module is a small educational
recurrence, not a complete transformer, trainer, or serving implementation.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(value: np.ndarray) -> np.ndarray:
    """Numerically stable enough sigmoid for the toy reference."""
    value = np.clip(np.asarray(value, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-value))


def latent_feedback_fusion(
    token_embedding: np.ndarray,
    previous_hidden: np.ndarray,
    value_weight: np.ndarray,
    gate_weight: np.ndarray,
) -> np.ndarray:
    """Compute ``W^H h_prev ⊙ sigmoid(W^G e_t)``.

    Inputs have shape ``(..., D)`` and the two weights have shape ``(D, D)``.
    Row-vector multiplication is used, so ``h @ W.T`` is the row-vector
    equivalent of the paper's column-vector ``W @ h`` notation.
    """
    token_embedding = np.asarray(token_embedding, dtype=float)
    previous_hidden = np.asarray(previous_hidden, dtype=float)
    value_weight = np.asarray(value_weight, dtype=float)
    gate_weight = np.asarray(gate_weight, dtype=float)

    if token_embedding.shape != previous_hidden.shape:
        raise ValueError("token_embedding and previous_hidden must have the same shape")
    if not token_embedding.shape or token_embedding.shape[-1] == 0:
        raise ValueError("inputs must have a non-empty final dimension")
    dimension = token_embedding.shape[-1]
    if value_weight.shape != (dimension, dimension):
        raise ValueError("value_weight must have shape (D, D)")
    if gate_weight.shape != (dimension, dimension):
        raise ValueError("gate_weight must have shape (D, D)")

    value = np.matmul(previous_hidden, value_weight.T)
    gate = _sigmoid(np.matmul(token_embedding, gate_weight.T))
    return value * gate


class ToyLatentFeedbackRecurrence:
    """A minimal sequential recurrence with a tanh projection as the block.

    The block is deliberately not a transformer.  It exists only to make the
    state hand-off executable and testable without a deep-learning framework.
    A zero initial state makes the value pathway zero in this minimal block;
    pass a nonzero initial state for a meaningful toy demonstration.
    """

    def __init__(
        self,
        block_weight: np.ndarray,
        value_weight: np.ndarray,
        gate_weight: np.ndarray,
        initial_state: np.ndarray | None = None,
    ) -> None:
        self.block_weight = np.asarray(block_weight, dtype=float)
        self.value_weight = np.asarray(value_weight, dtype=float)
        self.gate_weight = np.asarray(gate_weight, dtype=float)
        if self.block_weight.ndim != 2 or self.block_weight.shape[0] != self.block_weight.shape[1]:
            raise ValueError("block_weight must be a square matrix")
        dimension = self.block_weight.shape[0]
        if self.value_weight.shape != (dimension, dimension):
            raise ValueError("value_weight must have shape (D, D)")
        if self.gate_weight.shape != (dimension, dimension):
            raise ValueError("gate_weight must have shape (D, D)")
        if initial_state is None:
            self.state = np.zeros(dimension, dtype=float)
        else:
            self.state = np.asarray(initial_state, dtype=float).copy()
            if self.state.shape != (dimension,):
                raise ValueError("initial_state must have shape (D,)")

    def step(self, token_embedding: np.ndarray) -> np.ndarray:
        """Fuse one token embedding with the current state and advance once."""
        token_embedding = np.asarray(token_embedding, dtype=float)
        if token_embedding.shape != self.state.shape:
            raise ValueError("token_embedding must have shape (D,)")
        fused = latent_feedback_fusion(
            token_embedding,
            self.state,
            self.value_weight,
            self.gate_weight,
        )
        self.state = np.tanh(np.matmul(fused, self.block_weight.T))
        return self.state.copy()

    def run(self, token_embeddings: np.ndarray) -> np.ndarray:
        """Run a ``(T, D)`` sequence and return ``(T, D)`` top-state proxies."""
        token_embeddings = np.asarray(token_embeddings, dtype=float)
        if token_embeddings.ndim != 2 or token_embeddings.shape[1] != self.state.shape[0]:
            raise ValueError("token_embeddings must have shape (T, D)")
        states = [self.step(embedding) for embedding in token_embeddings]
        if not states:
            return np.empty((0, self.state.shape[0]), dtype=float)
        return np.stack(states)


def main() -> None:
    rng = np.random.default_rng(7)
    dimension = 4
    recurrence = ToyLatentFeedbackRecurrence(
        block_weight=rng.normal(0.0, 0.1, (dimension, dimension)),
        value_weight=rng.normal(0.0, 0.02, (dimension, dimension)),
        gate_weight=rng.normal(0.0, 0.02, (dimension, dimension)),
        initial_state=rng.normal(0.0, 0.1, dimension),
    )
    embeddings = rng.normal(size=(3, dimension))
    states = recurrence.run(embeddings)
    print("state shape:", states.shape)
    print("first state:", states[0])


if __name__ == "__main__":
    main()

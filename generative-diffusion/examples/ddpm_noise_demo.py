"""Original archive code: small DDPM noise and guidance mechanics demo.

This is a teaching illustration, not a trained image model and not a copy of
an upstream implementation.  All values are synthetic runtime-generated
vectors.  The script uses only the Python standard library, performs no
network access, and writes no files.

The forward process uses
    x_t = sqrt(bar_alpha_t) * x_0 + sqrt(1 - bar_alpha_t) * epsilon.
The reverse example computes the DDPM posterior mean with a synthetic oracle
noise prediction.  CFG uses the paper's weight convention
    guided = (1 + weight) * conditional - weight * unconditional.
"""

import math
import random
from typing import List, Sequence, Tuple


Vector = Sequence[float]
Term = Tuple[float, Vector]


def linear_combination(*terms: Term) -> List[float]:
    """Return a sum of coefficient/vector pairs without third-party arrays."""
    if not terms:
        return []
    size = len(terms[0][1])
    if any(len(vector) != size for _, vector in terms):
        raise ValueError("all vectors must have the same length")
    return [
        sum(coefficient * vector[index] for coefficient, vector in terms)
        for index in range(size)
    ]


def cumulative_alpha(betas: Sequence[float]) -> List[float]:
    """Compute bar_alpha_t = product(1 - beta_s), retaining every step."""
    if not betas:
        raise ValueError("at least one beta is required")
    result = []
    product = 1.0
    for beta in betas:
        if not 0.0 < beta < 1.0:
            raise ValueError("each beta must lie strictly between zero and one")
        product *= 1.0 - beta
        result.append(product)
    return result


def forward_noising(clean: Vector, noise: Vector, bar_alpha: float) -> List[float]:
    """Sample x_t directly from its closed-form Gaussian forward marginal."""
    if not 0.0 < bar_alpha <= 1.0:
        raise ValueError("bar_alpha must be in (0, 1]")
    return linear_combination(
        (math.sqrt(bar_alpha), clean),
        (math.sqrt(1.0 - bar_alpha), noise),
    )


def predict_clean(noisy: Vector, predicted_noise: Vector, bar_alpha: float) -> List[float]:
    """Invert the forward marginal to estimate x_0 from a noise prediction."""
    if not 0.0 < bar_alpha <= 1.0:
        raise ValueError("bar_alpha must be in (0, 1]")
    root_signal = math.sqrt(bar_alpha)
    root_noise = math.sqrt(1.0 - bar_alpha)
    return linear_combination(
        (1.0 / root_signal, noisy),
        (-root_noise / root_signal, predicted_noise),
    )


def ddpm_reverse_mean(
    noisy: Vector,
    predicted_noise: Vector,
    beta: float,
    bar_alpha: float,
    previous_bar_alpha: float,
) -> List[float]:
    """Compute one DDPM posterior mean; no random reverse noise is added.

    The input noise prediction is used to form x_0_hat.  A real model would
    infer that prediction from x_t, t, and any conditioning information.
    """
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie strictly between zero and one")
    if not 0.0 < bar_alpha <= 1.0 or not 0.0 < previous_bar_alpha <= 1.0:
        raise ValueError("cumulative alpha values must be in (0, 1]")
    if previous_bar_alpha + 1e-12 < bar_alpha:
        raise ValueError("previous_bar_alpha must not be smaller than bar_alpha")
    denominator = 1.0 - bar_alpha
    if denominator <= 0.0:
        raise ValueError("a reverse step requires bar_alpha < 1")

    clean_estimate = predict_clean(noisy, predicted_noise, bar_alpha)
    clean_coefficient = (
        math.sqrt(previous_bar_alpha) * beta / denominator
    )
    noisy_coefficient = (
        math.sqrt(1.0 - beta) * (1.0 - previous_bar_alpha) / denominator
    )
    return linear_combination(
        (clean_coefficient, clean_estimate),
        (noisy_coefficient, noisy),
    )


def classifier_free_guidance(
    conditional: Vector, unconditional: Vector, weight: float
) -> List[float]:
    """Apply CFG in the Algorithm 2 convention: (1+w)cond - w uncond."""
    if weight < 0.0:
        raise ValueError("the demonstration expects a non-negative weight")
    return linear_combination(
        (1.0 + weight, conditional),
        (-weight, unconditional),
    )


def assert_close(actual: Sequence[float], expected: Sequence[float]) -> None:
    """Fail loudly if the small algebraic demo produces inconsistent values."""
    if len(actual) != len(expected) or any(
        abs(a - e) > 1e-9 for a, e in zip(actual, expected)
    ):
        raise AssertionError(f"expected {list(expected)}, got {list(actual)}")


def show(name: str, values: Sequence[float]) -> None:
    print(f"{name}: [{', '.join(f'{value:.6f}' for value in values)}]")


def main() -> None:
    clean = [0.2, -0.4, 0.8]
    betas = [0.01, 0.02, 0.03]
    bar_alphas = cumulative_alpha(betas)
    step_index = 1  # zero-based index; this is the second diffusion step
    bar_alpha = bar_alphas[step_index]
    previous_bar_alpha = bar_alphas[step_index - 1]

    rng = random.Random(20261220)
    noise = [rng.gauss(0.0, 1.0) for _ in clean]
    noisy = forward_noising(clean, noise, bar_alpha)

    # Check the inverse forward relation before using the toy predictor.
    root_signal = math.sqrt(bar_alpha)
    root_noise = math.sqrt(1.0 - bar_alpha)
    recovered_noise = linear_combination(
        (1.0 / root_noise, noisy),
        (-root_signal / root_noise, clean),
    )
    assert_close(recovered_noise, noise)

    # This oracle is only for demonstrating the algebra.  It is not a learned
    # denoiser and does not require a checkpoint.
    predicted_noise = noise
    clean_estimate = predict_clean(noisy, predicted_noise, bar_alpha)
    assert_close(clean_estimate, clean)
    reverse_mean = ddpm_reverse_mean(
        noisy,
        predicted_noise,
        betas[step_index],
        bar_alpha,
        previous_bar_alpha,
    )
    if not all(math.isfinite(value) for value in reverse_mean):
        raise AssertionError("reverse mean must contain finite values")

    # A separate two-branch example makes the CFG convention explicit.
    conditional = [0.8, -0.2, 0.4]
    unconditional = [0.2, 0.1, -0.2]
    weight = 0.5
    guided = classifier_free_guidance(conditional, unconditional, weight)
    assert_close(guided, [1.1, -0.35, 0.7])
    assert_close(
        classifier_free_guidance(conditional, unconditional, 0.0), conditional
    )

    print(f"bar_alpha_t={bar_alpha:.6f}; previous_bar_alpha={previous_bar_alpha:.6f}")
    show("clean x_0", clean)
    show("synthetic epsilon", noise)
    show("noisy x_t", noisy)
    show("predicted x_0", clean_estimate)
    show("one DDPM reverse mean", reverse_mean)
    show("conditional noise branch", conditional)
    show("unconditional noise branch", unconditional)
    show(f"CFG guided prediction (w={weight})", guided)
    print("All synthetic algebra checks passed; no network or model artifacts used.")


if __name__ == "__main__":
    main()

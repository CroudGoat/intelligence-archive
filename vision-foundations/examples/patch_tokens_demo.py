#!/usr/bin/env python3
"""Original archive code for the vision-foundations topic.

This offline, standard-library-only example converts a synthetic H x W x C
image into non-overlapping patch/token vectors, then trains a tiny two-class
softmax classifier on one toy feature per patch. It is an instructional archive
example, not a copy or reimplementation of an upstream vision model.
"""

import math
import random
from typing import List, Sequence, Tuple


Pixel = Tuple[float, ...]
Image = List[List[Pixel]]
FeatureExample = Tuple[List[float], int]


def extract_patches(image: Image, patch_size: int) -> List[List[float]]:
    """Flatten a rectangular HWC image into row-major patch vectors.

    Patches do not overlap. Within each vector, pixels are ordered by row and
    then column, and channels are ordered within each pixel. The input height
    and width must both be divisible by ``patch_size``.
    """
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if not image or not image[0]:
        raise ValueError("image must have at least one row and column")

    height = len(image)
    width = len(image[0])
    channels = len(image[0][0])
    if channels == 0:
        raise ValueError("pixels must have at least one channel")

    for row in image:
        if len(row) != width:
            raise ValueError("image rows must have equal width")
        for pixel in row:
            if len(pixel) != channels:
                raise ValueError("all pixels must have the same channel count")

    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError("image dimensions must be divisible by patch_size")

    tokens: List[List[float]] = []
    for top in range(0, height, patch_size):
        for left in range(0, width, patch_size):
            token: List[float] = []
            for y in range(top, top + patch_size):
                for x in range(left, left + patch_size):
                    token.extend(image[y][x])
            tokens.append(token)
    return tokens


def make_synthetic_dataset(images_per_class: int = 12) -> List[FeatureExample]:
    """Make spatially patterned images without reading or saving any data.

    Class 0 has a bright top half and dark bottom half; class 1 reverses the
    pattern. Four patch means therefore provide a small supervised task.
    """
    if images_per_class <= 0:
        raise ValueError("images_per_class must be positive")

    rng = random.Random(20261220)
    dataset: List[FeatureExample] = []
    for label in (0, 1):
        top_brightness = 210.0 if label == 0 else 45.0
        bottom_brightness = 45.0 if label == 0 else 210.0
        for _ in range(images_per_class):
            image: Image = []
            for y in range(8):
                center = top_brightness if y < 4 else bottom_brightness
                row: List[Pixel] = []
                for _x in range(8):
                    value = center + rng.uniform(-25.0, 25.0)
                    value = max(0.0, min(255.0, value))
                    row.append((value,))  # one grayscale channel
                image.append(row)

            tokens = extract_patches(image, patch_size=4)
            # This average is deliberately a toy projection, not a learned ViT
            # embedding. Normalize each patch mean to [0, 1] for optimization.
            features = [
                (sum(token) / len(token)) / 255.0 for token in tokens
            ]
            dataset.append((features, label))

    rng.shuffle(dataset)
    return dataset


def softmax(logits: Sequence[float]) -> List[float]:
    """Compute a stable softmax using only the standard library."""
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


def logits_for(
    features: Sequence[float], weights: Sequence[Sequence[float]], biases: Sequence[float]
) -> List[float]:
    """Evaluate a linear two-class classifier."""
    return [
        sum(weight * value for weight, value in zip(class_weights, features)) + bias
        for class_weights, bias in zip(weights, biases)
    ]


def loss_and_accuracy(
    dataset: Sequence[FeatureExample],
    weights: Sequence[Sequence[float]],
    biases: Sequence[float],
) -> Tuple[float, float]:
    """Return mean softmax cross-entropy and training accuracy."""
    total_loss = 0.0
    correct = 0
    for features, label in dataset:
        probabilities = softmax(logits_for(features, weights, biases))
        total_loss -= math.log(max(probabilities[label], 1e-15))
        prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
        correct += int(prediction == label)
    return total_loss / len(dataset), correct / len(dataset)


def train(
    dataset: Sequence[FeatureExample], epochs: int = 200, learning_rate: float = 1.0
) -> Tuple[List[List[float]], List[float]]:
    """Fit the toy classifier with full-batch gradient descent."""
    if not dataset:
        raise ValueError("dataset must not be empty")

    feature_count = len(dataset[0][0])
    weights = [[0.0 for _ in range(feature_count)] for _ in range(2)]
    biases = [0.0, 0.0]

    for _epoch in range(epochs):
        weight_gradients = [[0.0 for _ in range(feature_count)] for _ in range(2)]
        bias_gradients = [0.0, 0.0]

        for features, label in dataset:
            probabilities = softmax(logits_for(features, weights, biases))
            for class_index in range(2):
                target = 1.0 if class_index == label else 0.0
                error = probabilities[class_index] - target
                bias_gradients[class_index] += error
                for feature_index, value in enumerate(features):
                    weight_gradients[class_index][feature_index] += error * value

        count = len(dataset)
        for class_index in range(2):
            biases[class_index] -= learning_rate * bias_gradients[class_index] / count
            for feature_index in range(feature_count):
                weights[class_index][feature_index] -= (
                    learning_rate
                    * weight_gradients[class_index][feature_index]
                    / count
                )

    return weights, biases


def main() -> None:
    dataset = make_synthetic_dataset()
    initial_weights = [
        [0.0 for _ in dataset[0][0]] for _ in range(2)
    ]
    initial_biases = [0.0, 0.0]
    initial_loss, initial_accuracy = loss_and_accuracy(
        dataset, initial_weights, initial_biases
    )

    weights, biases = train(dataset)
    final_loss, final_accuracy = loss_and_accuracy(dataset, weights, biases)

    sample_image: Image = [
        [(float(x + y),) for x in range(4)]
        for y in range(4)
    ]
    sample_tokens = extract_patches(sample_image, patch_size=2)
    assert len(sample_tokens) == 4
    assert all(len(token) == 4 for token in sample_tokens)
    assert sample_tokens[0] == [0.0, 1.0, 1.0, 2.0]
    assert sample_tokens[-1] == [4.0, 5.0, 5.0, 6.0]

    print("Original archive code: synthetic patches + supervised softmax")
    print(
        f"images={len(dataset)}, image=8x8x1, patch=4x4, "
        f"tokens/image=4, values/token=16"
    )
    print(f"initial: loss={initial_loss:.6f}, accuracy={initial_accuracy:.2%}")
    print(f"final:   loss={final_loss:.6f}, accuracy={final_accuracy:.2%}")

    if not final_loss < initial_loss or final_accuracy != 1.0:
        raise RuntimeError("toy training did not produce the expected check")


if __name__ == "__main__":
    main()

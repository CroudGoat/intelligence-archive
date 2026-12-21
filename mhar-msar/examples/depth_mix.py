"""Original scalar/vector toys for depth routing and causal context views.

This module is deliberately small. It does not implement a training loop,
RMSNorm, a model checkpoint, or a production cache. It only makes the algebra
used in the accompanying notes easy to check with the Python standard library.
"""

from math import exp


def softmax(values):
    """Return a numerically stable softmax for a non-empty sequence."""
    if not values:
        raise ValueError("softmax needs at least one value")
    peak = max(values)
    exponents = [exp(value - peak) for value in values]
    total = sum(exponents)
    return [value / total for value in exponents]


def route_sources(sources, queries):
    """Route each contiguous feature slice with its own query.

    ``sources`` is a sequence of equal-width vectors. ``queries`` contains one
    query vector per head. The returned vector is the concatenation of the
    per-head mixtures; no parameters are learned here.
    """
    if not sources:
        raise ValueError("at least one source is required")
    width = len(sources[0])
    if width == 0 or any(len(source) != width for source in sources):
        raise ValueError("sources must have the same non-zero width")
    if not queries or width % len(queries) != 0:
        raise ValueError("the width must be divisible by the head count")
    head_width = width // len(queries)
    result = [0.0] * width
    for head, query in enumerate(queries):
        if len(query) != head_width:
            raise ValueError("each query must match its head width")
        start = head * head_width
        logits = [
            sum(query[k] * source[start + k] for k in range(head_width))
            for source in sources
        ]
        weights = softmax(logits)
        for index, weight in enumerate(weights):
            for k in range(head_width):
                result[start + k] += weight * sources[index][start + k]
    return result


def causal_view(tokens, coefficients):
    """Apply a causal, zero-padded scalar convolution to a token sequence."""
    if not coefficients:
        raise ValueError("at least one convolution coefficient is required")
    result = []
    for position in range(len(tokens)):
        value = 0.0
        for lag, coefficient in enumerate(coefficients):
            previous = position - lag
            if previous >= 0:
                value += coefficient * tokens[previous]
        result.append(value)
    return result


def block_summaries(outputs, block_size):
    """Sum consecutive outputs, retaining a short final block if necessary."""
    if block_size <= 0:
        raise ValueError("block size must be positive")
    return [
        sum(outputs[start:start + block_size])
        for start in range(0, len(outputs), block_size)
    ]


def fuse_streams(streams, gates):
    """Fuse equal-width streams with supplied scalar gates."""
    if not streams or len(streams) != len(gates):
        raise ValueError("streams and gates must have the same non-zero length")
    width = len(streams[0])
    if any(len(stream) != width for stream in streams):
        raise ValueError("streams must have equal width")
    return [
        sum(gate * stream[column] for gate, stream in zip(gates, streams))
        for column in range(width)
    ]


def demo():
    sources = [[1.0, 100.0], [3.0, 1.0], [5.0, 50.0]]
    queries = [[1.0], [1.0]]
    print("two-slice depth route:", route_sources(sources, queries))
    print("causal view:", causal_view([1.0, 2.0, 3.0, 4.0], [0.5, 0.25]))
    print("block summaries:", block_summaries([1.0, 2.0, 3.0, 4.0, 5.0], 2))


if __name__ == "__main__":
    demo()

"""Original toy KV-cache arithmetic; no upstream code or model artifacts.

A cache unit is one K/V pair for one sequence position in one layer.
``cache_bytes`` multiplies by K and V, ``kv_width``, and bytes per value.
The YOCO case uses sliding-window-like local state and one global K/V cache
shared by every cross-decoder layer. The CLA2 case uses consecutive pairs.
This is not a model implementation or a benchmark reproduction.
"""

MIB = 1024 ** 2


def cache_bytes(layer_positions, kv_width, bytes_per_value=2):
    """Return K/V bytes for a total layer-position count."""
    return layer_positions * kv_width * 2 * bytes_per_value


def standard_bytes(layers, positions, kv_width):
    return cache_bytes(layers * positions, kv_width)


def yoco_bytes(self_layers, positions, local_positions, kv_width):
    local = cache_bytes(self_layers * local_positions, kv_width)
    one_shared_global = cache_bytes(positions, kv_width)
    # No cross-decoder layer multiplier: they all reuse the global cache.
    return local + one_shared_global


def cla_bytes(layers, positions, sharing_factor, kv_width):
    fresh_groups = (layers + sharing_factor - 1) // sharing_factor
    # One fresh K/V per consecutive-layer group; others reuse earlier K/V.
    return cache_bytes(fresh_groups * positions, kv_width)


def main():
    layers = 26
    half = layers // 2
    positions = 1024
    local_positions = 128
    kv_width = 1024

    standard = standard_bytes(layers, positions, kv_width)
    yoco = yoco_bytes(half, positions, local_positions, kv_width)
    cla2 = cla_bytes(layers, positions, 2, kv_width)

    assert yoco < standard
    assert cla2 * 2 == standard

    print(f"Toy fp16 K/V cache, one batch (kv_width={kv_width}):")
    rows = [
        (f"standard ({layers} layers)", standard),
        (f"YOCO ({half} self + {half} cross)", yoco),
        ("CLA2 (consecutive pairs)", cla2),
    ]
    for label, value in rows:
        print(f"  {label:28} {value / MIB:6.2f} MiB")


if __name__ == "__main__":
    main()

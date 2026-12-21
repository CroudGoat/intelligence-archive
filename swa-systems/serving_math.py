"""Original analytical examples for SWA prefill, decode, and KV-cache sizing.

All outputs are exact arithmetic for the stated convention. No GPU kernel,
serving engine, allocator, or workload is executed or benchmarked here.
"""

from __future__ import annotations

import argparse


def _nonnegative_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _positive_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def decode_swa_keys(total_tokens: int, window: int) -> tuple[int, ...]:
    """Return visible keys when total_tokens includes the current decode token."""
    _nonnegative_int(total_tokens, "total_tokens")
    _positive_int(window, "window")
    return tuple(range(max(0, total_tokens - window), total_tokens))


def decode_key_count(total_tokens: int, window: int) -> int:
    return len(decode_swa_keys(total_tokens, window))


def prefill_swa_pair_count(length: int, window: int) -> int:
    """Count causal prefill pairs sum_i min(i + 1, W)."""
    _nonnegative_int(length, "length")
    _positive_int(window, "window")
    if length <= window:
        return length * (length + 1) // 2
    return length * window - window * (window - 1) // 2


def generation_decode_pairs(
    prompt_length: int, decode_steps: int, window: int
) -> int:
    """Count allowed pairs over successive one-token decode steps."""
    _nonnegative_int(prompt_length, "prompt_length")
    _nonnegative_int(decode_steps, "decode_steps")
    _positive_int(window, "window")
    return sum(
        decode_key_count(prompt_length + step, window)
        for step in range(1, decode_steps + 1)
    )


def prefill_decode_pairs(
    prompt_length: int, decode_steps: int, window: int
) -> int:
    return prefill_swa_pair_count(prompt_length, window) + generation_decode_pairs(
        prompt_length, decode_steps, window
    )


def global_generation_pairs(prompt_length: int, decode_steps: int) -> int:
    """Dense causal reference for the same prefill and decode schedule."""
    _nonnegative_int(prompt_length, "prompt_length")
    _nonnegative_int(decode_steps, "decode_steps")
    prefill = prompt_length * (prompt_length + 1) // 2
    decode = sum(prompt_length + step for step in range(1, decode_steps + 1))
    return prefill + decode


def kv_cache_bytes(
    token_count: int,
    layers: int,
    kv_heads: int,
    head_dim: int,
    bytes_per_element: int,
    include_values: bool = True,
) -> int:
    """Analytical K/V tensor bytes, excluding paging and allocator overhead."""
    _nonnegative_int(token_count, "token_count")
    _nonnegative_int(layers, "layers")
    _positive_int(kv_heads, "kv_heads")
    _positive_int(head_dim, "head_dim")
    _positive_int(bytes_per_element, "bytes_per_element")
    key_value_multiplier = 2 if include_values else 1
    return (
        token_count
        * layers
        * kv_heads
        * head_dim
        * bytes_per_element
        * key_value_multiplier
    )


def paged_block_count(token_count: int, block_size: int) -> int:
    """Minimum blocks needed to hold token_count entries at a fixed block size."""
    _nonnegative_int(token_count, "token_count")
    _positive_int(block_size, "block_size")
    return (token_count + block_size - 1) // block_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=int, default=1024)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--bytes", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    prefill = prefill_swa_pair_count(args.prompt, args.window)
    decode = generation_decode_pairs(args.prompt, args.decode, args.window)
    total_tokens = args.prompt + args.decode
    print(f"prompt={args.prompt}, decode_steps={args.decode}, window={args.window}")
    print(f"prefill SWA pairs: {prefill}")
    print(f"decode SWA pairs: {decode}")
    print(f"prefill + decode SWA pairs: {prefill + decode}")
    print(f"dense causal prefill + decode pairs: {global_generation_pairs(args.prompt, args.decode)}")
    print(
        "K/V bytes for final tokens: "
        f"{kv_cache_bytes(total_tokens, args.layers, args.kv_heads, args.head_dim, args.bytes)}"
    )
    print(f"minimum pages for final tokens: {paged_block_count(total_tokens, args.block_size)}")
    print("Analytical reference counts only; no serving benchmark was run.")


if __name__ == "__main__":
    main()

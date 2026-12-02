"""Defines EIP-1930 specification constants and helpers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceSpec:
    """Defines the reference spec version and git path."""

    git_path: str
    version: str


# The EIP text is still a Draft on the author's branch; the version is
# a placeholder until it is merged upstream.
ref_spec_1930 = ReferenceSpec("EIPS/eip-1930.md", "0" * 40)


def min_forward(gas: int) -> int:
    """
    Return the smallest gas left `g` with `g - g // 64 >= gas`.

    This is the least gas a frame can hold, after the call's own
    charges, for a strict call requesting `gas` to proceed.
    """
    if gas == 0:
        return 0
    return gas + (gas - 1) // 63

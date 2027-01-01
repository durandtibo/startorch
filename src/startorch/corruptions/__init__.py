r"""Contain the corruptions of data, such as missing values or outliers.

A corruption is a few laws, which draw, and pure operations, which apply
the draws. It gives several expressions, which read the same draws, so
they are consistent: the values and the flags of a corruption match.
"""

from __future__ import annotations

__all__ = [
    "block_missing",
    "class_conditional_label_noise",
    "irregular_sampling",
    "label_noise",
    "mask_square",
    "missing_at_random",
    "missing_not_at_random",
    "missing_values",
    "outliers",
]

from startorch.corruptions.labels import class_conditional_label_noise, label_noise
from startorch.corruptions.values import (
    block_missing,
    irregular_sampling,
    mask_square,
    missing_at_random,
    missing_not_at_random,
    missing_values,
    outliers,
)

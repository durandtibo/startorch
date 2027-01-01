r"""Contain the corruptions of labels."""

from __future__ import annotations

__all__ = ["label_noise"]

from typing import TYPE_CHECKING

from startorch import ops
from startorch.core.expr import as_expr
from startorch.laws import Bernoulli, Uniform
from startorch.utils.validation import validate_rate

if TYPE_CHECKING:
    from startorch.core.expr import Expr


def label_noise(
    value: object, num_classes: int, rate: float, *, mask: object | None = None
) -> tuple[Expr, Expr]:
    r"""Change some labels.

    Each label is changed with the probability ``rate``. A changed label
    is uniform over the other classes, so it always differs from the
    clean one.

    Args:
        value: The labels, integers in ``[0, num_classes)``.
        num_classes: The number of classes, at least 2.
        rate: The probability that a label is changed, in ``[0, 1]``.
        mask: The padding mask of the labels, if they are not the one of
            the model. The padded steps can hold any value.

    Returns:
        The noisy labels, and a copy of the clean ones.

    Raises:
        TypeError: if ``num_classes`` is not an integer or ``rate`` is
            not a number, or when a model is built, if the labels are not
            integers.
        ValueError: if ``num_classes`` is lower than 2 or ``rate`` is not
            in ``[0, 1]``, when a model is built if the labels have more
            categories than ``num_classes``, or at sampling if a label is
            not in ``[0, num_classes)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.corruptions import label_noise
    >>> noisy, clean = label_noise(torch.tensor(1), num_classes=2, rate=1.0)
    >>> noisy.sample(3), clean.sample(3)
    (tensor([0, 0, 0]), tensor([1, 1, 1]))

    ```
    """
    rate = validate_rate(rate)
    op = ops.ShiftLabels(num_classes)
    value = as_expr(value)
    flags = Bernoulli(prob=ops.FullLike(rate)(value))
    uniform = Uniform(low=ops.FullLike(0.0)(value))
    inputs = (value, flags, uniform) if mask is None else (value, flags, uniform, mask)
    return op(*inputs), ops.CleanLabels(num_classes)(value)

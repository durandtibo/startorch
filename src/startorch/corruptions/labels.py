r"""Contain the corruptions of labels."""

from __future__ import annotations

__all__ = ["class_conditional_label_noise", "label_noise"]

from typing import TYPE_CHECKING

import torch

from startorch import ops
from startorch.core.expr import as_expr
from startorch.laws import Bernoulli, Categorical, Uniform
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_rate

if TYPE_CHECKING:
    from collections.abc import Sequence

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


def class_conditional_label_noise(
    value: object, transition: torch.Tensor | Sequence[Sequence[float]]
) -> tuple[Expr, Expr]:
    r"""Change labels with probabilities that depend on the clean class.

    Args:
        value: The labels, integers in ``[0, num_classes)``.
        transition: The weights of the noisy classes, of shape
            ``(num_classes, num_classes)``: the row ``i`` is used for the
            labels of class ``i``. The probability of a class is its
            weight divided by the sum of the row.

    Returns:
        The noisy labels, and a copy of the clean ones.

    Raises:
        TypeError: when a model is built, if the labels are not integers.
        ValueError: if ``transition`` is not a square matrix of at least
            2 classes, with finite non-negative weights and a positive
            sum in each row, or when a model is built if the labels have
            more categories than ``num_classes``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.corruptions import class_conditional_label_noise
    >>> noisy, clean = class_conditional_label_noise(torch.tensor(1), [[1.0, 0.0], [1.0, 0.0]])
    >>> noisy.sample(3), clean.sample(3)
    (tensor([0, 0, 0]), tensor([1, 1, 1]))

    ```
    """
    matrix = to_data_tensor(transition)
    validate_ndim(matrix, 2, "transition")
    validate_all_finite(matrix, "transition")
    num_classes = matrix.shape[0]
    if num_classes < 2 or matrix.shape[1] != num_classes:
        msg = (
            "`transition` has to be a square matrix of at least 2 classes "
            f"(received the shape {tuple(matrix.shape)})"
        )
        raise ValueError(msg)
    if (matrix < 0).any() or (matrix.sum(dim=1) <= 0).any():
        msg = "`transition` has to be non-negative, with a positive sum in each row"
        raise ValueError(msg)
    value = as_expr(value)
    weights = ops.Lookup(matrix.to(torch.get_default_dtype()))(ops.Stack()(value))
    return Categorical(weights), ops.CleanLabels(num_classes)(value)

r"""Contain the corruptions of values."""

from __future__ import annotations

__all__ = [
    "block_missing",
    "irregular_sampling",
    "mask_square",
    "missing_at_random",
    "missing_not_at_random",
    "missing_values",
    "outliers",
]

from typing import TYPE_CHECKING

from coola.validation import validate_finite

from startorch import ops
from startorch.core.expr import as_expr
from startorch.laws import Bernoulli, Uniform
from startorch.utils.validation import validate_rate

if TYPE_CHECKING:
    from startorch.core.expr import Expr


def missing_values(value: object, rate: float) -> tuple[Expr, Expr]:
    r"""Set random values to ``nan``.

    Each element is missing with the probability ``rate``,
    independently of the others.

    Args:
        value: The floating values: an expression, its configuration, the
            name of a variable, a number or a tensor.
        rate: The probability that an element is missing, in
            ``[0, 1]``.

    Returns:
        The values, and a boolean expression that is ``True`` for the
            missing values.

    Raises:
        TypeError: if ``rate`` is not a number, or when a model is built,
            if the values are not floating.
        ValueError: if ``rate`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.corruptions import missing_values
    >>> values, missing = missing_values("clean", rate=1.0)
    >>> model = Model({"clean": 1.0, "x": values, "missing": missing})
    >>> model.sample(2)["x"]
    tensor([nan, nan])

    ```
    """
    rate = validate_rate(rate)
    value = as_expr(value)
    flags = ops.Cast("bool")(Bernoulli(prob=ops.FullLike(rate)(value)))
    return ops.SetMissing()(value, flags), flags


def missing_at_random(
    value: object, driver: object, *, slope: float = 1.0, bias: float = 0.0
) -> tuple[Expr, Expr]:
    r"""Set values to ``nan`` with a probability that depends on other,
    observed, values.

    An element is missing with the probability
    ``sigmoid(slope * driver + bias)``: it is missing at random (MAR) if
    ``driver`` is observed and does not depend on the missing values.
    ``missing_values`` gives values missing completely at random.

    Args:
        value: The floating values: an expression, its configuration, the
            name of a variable, a number or a tensor.
        driver: The values that the probability depends on, whose event
            shape broadcasts to the one of ``value``.
        slope: The effect of ``driver`` on the log odds.
        bias: The log odds where ``driver`` is 0.

    Returns:
        The values, and a boolean expression that is ``True`` for the
            missing values.

    Raises:
        TypeError: if ``slope`` or ``bias`` is not a number, or when a
            model is built, if the values are not floating.
        ValueError: if ``slope`` or ``bias`` is not finite, or when a
            model is built, if the shapes do not broadcast.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.corruptions import missing_at_random
    >>> values, missing = missing_at_random("x", "age", slope=100.0)
    >>> model = Model({"age": 1.0, "x": 5.0, "y": values, "missing": missing})
    >>> model.sample(2)["y"]
    tensor([nan, nan])

    ```
    """
    validate_finite(slope, name="slope")
    validate_finite(bias, name="bias")
    value = as_expr(value)
    # the bias has the shape of the values, so the probabilities have it too
    odds = ops.Add()(ops.FullLike(float(bias))(value), ops.Mul()(float(slope), as_expr(driver)))
    flags = ops.Cast("bool")(Bernoulli(prob=ops.Sigmoid()(odds)))
    return ops.SetMissing()(value, flags), flags


def missing_not_at_random(
    value: object, *, slope: float = 1.0, bias: float = 0.0
) -> tuple[Expr, Expr]:
    r"""Set values to ``nan`` with a probability that depends on
    themselves.

    An element is missing with the probability
    ``sigmoid(slope * value + bias)``: it is missing not at random
    (MNAR), so the observed values are a biased sample.

    Args:
        value: The floating values, see ``missing_at_random``.
        slope: The effect of the value on the log odds of being missing.
        bias: The log odds of a value of 0.

    Returns:
        The values, and a boolean expression that is ``True`` for the
            missing values.

    Raises:
        TypeError: if ``slope`` or ``bias`` is not a number, or when a
            model is built, if the values are not floating.
        ValueError: if ``slope`` or ``bias`` is not finite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.corruptions import missing_not_at_random
    >>> values, missing = missing_not_at_random(torch.tensor([-1.0, 1.0]), slope=100.0)
    >>> values.sample(1)
    tensor([[-1., nan]])

    ```
    """
    value = as_expr(value)
    return missing_at_random(value, value, slope=slope, bias=bias)


def block_missing(value: object, num_blocks: int, length: int) -> tuple[Expr, Expr]:
    r"""Remove intervals of time series.

    For each sequence, ``num_blocks`` intervals of ``length`` time
    steps are removed: all the features of these steps are set to
    ``nan``. The start of each interval is uniform over the positions
    where it fits, so intervals can overlap. In a model with sequences of
    variable length, the intervals are placed in the real steps, and a
    sequence shorter than ``length`` loses all of them.

    Args:
        value: The floating series, with a time axis.
        num_blocks: The number of intervals of each sequence.
        length: The number of time steps of an interval, at least 1.

    Returns:
        The values, and a boolean expression of the same shape that is
            ``True`` for the missing values.

    Raises:
        TypeError: if ``num_blocks`` or ``length`` is not an integer, or
            when a model is built, if the values are not floating.
        ValueError: if ``num_blocks`` is negative or ``length`` is lower
            than 1, when a model is built if the values have no time
            axis, or at sampling if an interval does not fit in a
            non-empty sequence.

    Example usage:

    ```pycon

    >>> from startorch.corruptions import block_missing
    >>> from startorch.laws import Normal
    >>> values, missing = block_missing(Normal(axes="time"), num_blocks=1, length=3)
    >>> missing.sample(2, sizes={"time": 3})
    tensor([[True, True, True],
            [True, True, True]])

    ```
    """
    op = ops.BlockMask(num_blocks, length)
    value = as_expr(value)
    flags = op(value, Uniform(shape=(num_blocks,)))
    return ops.SetMissing()(value, flags), flags


def outliers(value: object, rate: float, scale: float) -> tuple[Expr, Expr]:
    r"""Add large errors to random values.

    Each element is an outlier with the probability ``rate``. The error
    added to an outlier has a random sign and a magnitude uniform in
    ``[scale, 2 * scale)``.

    Args:
        value: The floating values.
        rate: The probability that an element is an outlier, in
            ``[0, 1]``.
        scale: The minimum magnitude of an error, in the units of the
            values.

    Returns:
        The values, and a boolean expression that is ``True`` for the
            outliers.

    Raises:
        TypeError: if ``rate`` or ``scale`` is not a number, or when a
            model is built, if the values are not floating.
        ValueError: if ``rate`` is not in ``[0, 1]`` or ``scale`` is
            negative or not finite.

    Example usage:

    ```pycon

    >>> from startorch.corruptions import outliers
    >>> values, flags = outliers(0.0, rate=1.0, scale=10.0)
    >>> bool(values.sample(4, rng=1).abs().ge(10).all())
    True

    ```
    """
    rate = validate_rate(rate)
    op = ops.AddOutliers(scale)
    value = as_expr(value)
    flags = ops.Cast("bool")(Bernoulli(prob=ops.FullLike(rate)(value)))
    magnitude = Uniform(low=ops.FullLike(0.0)(value))
    negative = Bernoulli(prob=ops.FullLike(0.5)(value))
    return op(value, flags, magnitude, negative), flags


def mask_square(value: object, num_mask: int) -> Expr:
    r"""Set to 0 some values of each row and column of square matrices.

    Each matrix has its own mask.

    Args:
        value: The matrices, of event shape ``(*, n, n)``.
        num_mask: The number of values to mask in each row and column.

    Returns:
        The masked matrices.

    Raises:
        TypeError: if ``num_mask`` is not an integer.
        ValueError: if ``num_mask`` is negative, or when a model is
            built, if the matrices are not square or have less than
            ``num_mask`` rows.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.corruptions import mask_square
    >>> mask_square(torch.ones(4, 4), num_mask=3).sample(2, rng=1).sum(dim=-1)
    tensor([[1., 1., 1., 1.],
            [1., 1., 1., 1.]])

    ```
    """
    op = ops.MaskSquare(num_mask)
    value = as_expr(value)
    # one value for each row of each matrix
    zeros = ops.Select(0)(ops.FullLike(0.0)(value))
    return op(value, Uniform(low=zeros), Uniform(low=zeros))


def irregular_sampling(value: object, prob: float = 0.5) -> tuple[Expr, Expr, Expr]:
    r"""Observe a random subset of the steps of series.

    Args:
        value: The series, with a time axis.
        prob: The probability that a step is observed, in ``[0, 1]``.

    Returns:
        The observed values, moved to the start of the series and
            followed by zeros, the index of the step of each of them, and
            the mask of the observations, ``True`` for the first
            observations of each series. In a model with sequences of
            variable length, the padded steps are not observed.

    Raises:
        TypeError: if ``prob`` is not a number.
        ValueError: if ``prob`` is not in ``[0, 1]``, or when a model is
            built, if the values have no time axis.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.corruptions import irregular_sampling
    >>> from startorch.processes import Arange
    >>> values, steps, observed = irregular_sampling("t", prob=1.0)
    >>> model = Model({"t": Arange(), "values": values, "steps": steps})
    >>> model.sample(1, sizes={"time": 3})["steps"]
    tensor([[0, 1, 2]])

    ```
    """
    prob = validate_rate(prob, name="prob")
    value = as_expr(value)
    # one value for each step
    uniform = Uniform(low=ops.FullLike(0.0, event_dims=0)(value))
    observed = ops.Less()(uniform, prob)
    return (
        ops.ObservedValues()(value, observed),
        ops.ObservedSteps()(observed),
        ops.ObservedMask()(observed),
    )

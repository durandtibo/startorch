r"""Contain the multivariate series with irregular times, several
sampling rates and informative missing values."""

from __future__ import annotations

__all__ = ["factor_series", "irregular_series"]

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch import constants as ct
from startorch.core import Constant, Ref
from startorch.core.expr import shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Bernoulli, Exponential, Integer, Normal
from startorch.ops import Abs, Cast, Cumsum, Fmod, Less, Sigmoid


def _infer_factor_series(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``factor_series``.

    Returns:
        The description of the values of a step.
    """
    return Var("float", variables[2].shape[:1])


@op(infer=_infer_factor_series, axis="time")
def factor_series(
    noise: torch.Tensor, gaps: torch.Tensor, loadings: torch.Tensor, *, theta: float
) -> torch.Tensor:
    r"""Compute series that are linear combinations of factors, which are
    Ornstein-Uhlenbeck processes of variance 1 observed at irregular
    times.

    Args:
        noise: Standard Normal values, of shape
            ``(num_examples, length, num_factors)``.
        gaps: The time since the previous step, of shape
            ``(num_examples, length)``. The one of the first step is not
            used.
        loadings: The weight of each factor in each series, of shape
            ``(num_examples, length, num_series, num_factors)``, the same
            at all the steps.
        theta: The speed of the return of a factor to 0.

    Returns:
        The series, of shape ``(num_examples, length, num_series)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.irregular import factor_series
    >>> noise = torch.tensor([[[1.0], [0.0]]])
    >>> factor_series.apply(
    ...     noise, torch.tensor([[1.0, 0.0]]), torch.ones(1, 2, 2, 1), theta=1.0
    ... )
    tensor([[[1., 1.],
             [1., 1.]]])

    ```
    """
    decay = (-theta * gaps).exp().unsqueeze(-1)
    scale = (1.0 - decay.square()).sqrt()
    factors = noise.clone()
    for t in range(1, noise.shape[1]):
        factors[:, t] = decay[:, t] * factors[:, t - 1] + scale[:, t] * noise[:, t]
    return (loadings @ factors.unsqueeze(-1)).squeeze(-1)


@recipe(
    difficulty=("max_period", "num_factors", "missing_bias"), budget_ms=25.0, defaults={"time": 100}
)
def irregular_series(
    *,
    num_series: int = 5,
    num_factors: int = 2,
    max_period: int = 4,
    theta: float = 0.5,
    noise_std: float = 0.1,
    missing_bias: float = 0.0,
    missing_slope: float = 1.0,
) -> Model:
    r"""Implement multivariate series sampled at irregular times and at
    several rates, whose missing values are informative.

    The series are linear combinations of a few factors. The loadings and
    the sampling period of each series are shared by the examples of a
    task. The times between two steps are exponential of mean 1. A series
    of period ``p`` can only be measured every ``p`` steps, and a
    measure is made with the probability
    ``sigmoid(missing_bias + missing_slope * abs(value))``, so unusual
    values are measured more often when ``missing_slope`` is positive.

    The batch has the keys ``'input'``, the measured values and 0
    elsewhere, ``'observed'``, ``True`` for the measured values, and
    ``'target'``, all the values, of shape
    ``(num_examples, time, num_series)``, and ``'timestamp'``, the time of
    each step, of shape ``(num_examples, time)``.

    Difficulty: ``max_period``, ``num_factors`` and a negative
    ``missing_bias``.

    Args:
        num_series: The number of series, at least 1.
        num_factors: The number of factors, at least 1.
        max_period: The longest period, at least 1.
        theta: The speed of the return of the factors to 0, greater than
            0.
        noise_std: The standard deviation of the noise of the values,
            greater than 0.
        missing_bias: The log odds of a measure of the value 0.
        missing_slope: The effect of the absolute value on the log odds.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import irregular_series
    >>> batch = irregular_series(num_series=3).sample(2, sizes={"time": 8}, rng=1)
    >>> batch["input"].shape, batch["timestamp"].shape
    (torch.Size([2, 8, 3]), torch.Size([2, 8]))

    ```
    """
    for name, value in (
        ("num_series", num_series),
        ("num_factors", num_factors),
        ("max_period", max_period),
    ):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    for name, value in (("theta", theta), ("noise_std", noise_std)):
        validate_finite(value, name=name)
        validate_gt(value, 0, name=name)
    validate_finite(missing_bias, name="missing_bias")
    validate_finite(missing_slope, name="missing_slope")
    series = (int(num_series),)
    # the index of the step, from 0, broadcast over the series
    step = Cumsum()(Constant(torch.ones(1, dtype=torch.long, device="cpu"), axes="time")) - 1
    variables = {
        "loadings": shared(Normal(shape=(int(num_series), int(num_factors)))),
        "period": shared(Integer(1, int(max_period) + 1, shape=series)),
        "gap": Exponential(axes="time"),
        "timestamp": Cumsum()("gap"),
        "factor_noise": Normal(shape=(int(num_factors),), axes="time"),
        "clean": factor_series("factor_noise", "gap", "loadings", theta=float(theta)),
        ct.TARGET: Ref("clean") + Normal(std=float(noise_std), shape=series, axes="time"),
        "step": step,
        "measured": Bernoulli(
            Sigmoid()(float(missing_bias) + float(missing_slope) * Abs()(ct.TARGET))
        ),
        "observed": Cast("bool")(
            Cast("long")(Less()(Fmod()("step", "period"), 1)) * Ref("measured")
        ),
        ct.INPUT: Ref(ct.TARGET) * Cast("float")("observed"),
    }
    return Model(
        variables,
        outputs=[ct.INPUT, "observed", "timestamp", ct.TARGET],
        roles={"input": "input", "observed": "input", "timestamp": "input", "target": "target"},
    )

r"""Contain the prior over tables with mixed types and missing
values."""

from __future__ import annotations

__all__ = ["TabularPrior"]

from typing import TYPE_CHECKING, Any

from coola.validation import validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.model import Model
from startorch.core.stream import Stream
from startorch.datasets.tabular.mixed import CategoryEffects
from startorch.laws import Bernoulli, Integer, Normal
from startorch.ops import Select, SetMissing
from startorch.priors.base import Prior
from startorch.priors.utils import (
    draw_int,
    draw_uniform,
    make_network,
    validate_bounds,
    validate_int_bounds,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class TabularPrior(Prior):
    r"""Implement a prior over regression tables with numerical and
    categorical features and missing values.

    The numerical features are standard Normal and the categories are
    uniform. The target is Normal, with a mean given by a random neural
    network of the numerical features plus a random effect of each
    category. Numerical values are missing completely at random.

    A task returns ``'numerical'``, with NaN for the missing values,
    ``'missing'``, the mask of the missing values, ``'categorical'`` and
    ``'target'``. The values before they go missing are the latent
    variable ``'clean_numerical'``.

    Args:
        num_numerical: The bounds of the number of numerical features.
        num_categorical: The bounds of the number of categorical
            features.
        num_categories: The bounds of the number of categories of the
            categorical features, at least 2.
        missing_rate: The bounds of the probability that a value is
            missing, at most 1.
        hidden_size: The hidden size of the network.
        noise_std: The bounds of the standard deviation of the noise of
            the target, greater than 0.

    Raises:
        TypeError: if an argument has an incorrect type.
        ValueError: if bounds are not valid or ``hidden_size`` is lower
            than 1.

    Example usage:

    ```pycon

    >>> from startorch.priors import TabularPrior
    >>> task = TabularPrior().sample(seed=1)
    >>> sorted(task.sample(4, rng=1))
    ['categorical', 'missing', 'numerical', 'target']

    ```
    """

    def __init__(
        self,
        *,
        num_numerical: Sequence[int] = (2, 10),
        num_categorical: Sequence[int] = (1, 5),
        num_categories: Sequence[int] = (2, 10),
        missing_rate: Sequence[float] = (0.0, 0.3),
        hidden_size: int = 8,
        noise_std: Sequence[float] = (0.05, 0.5),
    ) -> None:
        super().__init__()
        self._num_numerical = validate_int_bounds(num_numerical, low=1, name="num_numerical")
        self._num_categorical = validate_int_bounds(num_categorical, low=1, name="num_categorical")
        self._num_categories = validate_int_bounds(num_categories, low=2, name="num_categories")
        self._missing_rate = validate_bounds(missing_rate, low=0.0, name="missing_rate")
        if self._missing_rate[1] > 1:
            msg = f"`missing_rate` has to be at most 1 (received {self._missing_rate})"
            raise ValueError(msg)
        validate_int(hidden_size, name="hidden_size")
        validate_ge(hidden_size, 1, name="hidden_size")
        self._hidden_size = int(hidden_size)
        self._noise_std = validate_bounds(noise_std, low=0.0, name="noise_std")
        validate_gt(self._noise_std[0], 0, name="noise_std")

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "num_numerical": self._num_numerical,
            "num_categorical": self._num_categorical,
            "num_categories": self._num_categories,
            "missing_rate": self._missing_rate,
            "hidden_size": self._hidden_size,
            "noise_std": self._noise_std,
        }

    @override
    def sample(self, *, seed: int) -> Model:
        generator = Stream(seed).child("prior").torch("cpu")
        numerical = draw_int(*self._num_numerical, generator)
        categorical = draw_int(*self._num_categorical, generator)
        categories = draw_int(*self._num_categories, generator)
        weights, output = make_network(
            "network", Ref("clean_numerical"), in_size=numerical, hidden_size=self._hidden_size
        )
        effects = Normal(std=categorical**-0.5, shape=(categorical, categories, 1))
        mean = Select(0)(output) + Select(0)(CategoryEffects()("categorical", "effects"))
        variables = {
            **weights,
            "effects": shared(effects),
            "clean_numerical": Normal(shape=(numerical,)),
            "categorical": Integer(0, categories, shape=(categorical,)),
            ct.TARGET: Normal(mean=mean, std=draw_uniform(*self._noise_std, generator)),
            "missing": Bernoulli(draw_uniform(*self._missing_rate, generator), shape=(numerical,)),
            "numerical": SetMissing()("clean_numerical", "missing"),
        }
        return Model(variables, outputs=["numerical", "missing", "categorical", ct.TARGET])

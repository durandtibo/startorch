r"""Contain the in-context regression task."""

from __future__ import annotations

__all__ = ["InContextRegression"]

import math
from typing import TYPE_CHECKING, ClassVar

from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Normal
from startorch.ops import Sum

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class InContextRegression(DatasetModel):
    r"""Implement in-context linear regression: each sequence has its own
    weights, which a model has to infer from the pairs of features and
    targets that it has already read.

    The rows of the table are the axis ``'row'``:
    ``target[t] = feature[t] @ weights / sqrt(feature_size) + noise``,
    where the weights are drawn once for each sequence from a standard
    Normal law, as are the features. The batch has the keys ``'feature'``,
    of shape ``(num_examples, rows, feature_size)``, ``'target'``, of
    shape ``(num_examples, rows)``, and ``'weights'``, the truth, of
    shape ``(num_examples, feature_size)``.

    Args:
        feature_size: The number of features, at least 1.
        noise_std: The standard deviation of the noise of the target.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import InContextRegression
    >>> sorted(InContextRegression().sample(2, sizes={"row": 5}, rng=1))
    ['feature', 'target', 'weights']

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {"weights": "latent"}

    def __init__(self, *, feature_size: int = 5, noise_std: float = 0.1) -> None:
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 1, name="feature_size")
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        super().__init__(feature_size=int(feature_size), noise_std=float(noise_std))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        size = self._args["feature_size"]
        score = Sum()(Ref(ct.FEATURE) * Ref("weights")) / math.sqrt(size)
        variables = {
            "weights": Normal(shape=(size,)),
            ct.FEATURE: Normal(shape=(size,), axes="row"),
            ct.TARGET: add_noise(score, self._args["noise_std"]),
        }
        return variables, [ct.FEATURE, ct.TARGET, "weights"]

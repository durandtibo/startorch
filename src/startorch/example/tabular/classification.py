r"""Contain an example generator of classification problems with
informative, redundant and useless features."""

from __future__ import annotations

__all__ = ["Classification"]

import math
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.utils.mixture import rescale_weights
from startorch.utils.number import to_python_number
from startorch.utils.validation import validate_all_finite

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream


class Classification(FlatExampleGenerator):
    r"""Implement an example generator of classification problems with
    informative, redundant and useless features.

    The features of an example are, in this order:

    - ``informative_size`` informative features: the center of the class
      of the example plus a standard Normal noise;
    - ``redundant_size`` redundant features: fixed linear combinations
      of the informative ones;
    - the other features are useless: standard Normal values that do not
      depend on the class.

    The centers, of standard Normal coordinates multiplied by
    ``class_sep``, and the linear combinations are drawn from ``seed``
    at construction. The generator creates the keys ``target``, the
    class of each example, and ``feature``.

    Args:
        num_classes: The number of classes, at least 2.
        feature_size: The number of features.
        informative_size: The number of informative features, at
            least 1.
        redundant_size: The number of redundant features. The sum with
            ``informative_size`` is at most ``feature_size``.
        weights: The weight of each class, non-negative and not all
            zero: the probability of a class is its weight divided by
            their sum. ``None`` means the same weight.
        class_sep: The scale of the centers, finite and non-negative.
        seed: The seed of the centers and of the combinations.

    Raises:
        TypeError: if a size or ``seed`` is not an integer, or
            ``class_sep`` is not a number.
        ValueError: if a size is too small, the informative and
            redundant features are more than ``feature_size``,
            ``weights`` is invalid or ``class_sep`` is negative or not
            finite.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Classification
    >>> generator = Classification(num_classes=3, feature_size=8, weights=[0.8, 0.1, 0.1], seed=1)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        num_classes: int = 2,
        feature_size: int = 20,
        informative_size: int = 2,
        redundant_size: int = 2,
        weights: Sequence[float] | None = None,
        class_sep: float = 1.0,
        seed: int,
    ) -> None:
        super().__init__()
        for name, value, low in (
            ("num_classes", num_classes, 2),
            ("feature_size", feature_size, 1),
            ("informative_size", informative_size, 1),
            ("redundant_size", redundant_size, 0),
        ):
            validate_int(value, name=name)
            validate_ge(value, low, name=name)
        if informative_size + redundant_size > feature_size:
            msg = (
                f"`informative_size` + `redundant_size` ({informative_size} + {redundant_size}) "
                f"has to be lower or equal to `feature_size` ({feature_size})"
            )
            raise ValueError(msg)
        validate_finite(class_sep, name="class_sep")
        validate_ge(class_sep, 0, name="class_sep")
        validate_int(seed, name="seed")
        self._num_classes = int(num_classes)
        self._feature_size = int(feature_size)
        self._informative_size = int(informative_size)
        self._redundant_size = int(redundant_size)
        self._weights = None if weights is None else tuple(map(to_python_number, weights))
        self._class_sep = float(class_sep)
        self._seed = int(seed)

        self._cdf = _make_cdf(self._weights, self._num_classes)
        generator = make_torch_generator(self._seed)
        self._centers = self._class_sep * torch.randn(
            self._num_classes, self._informative_size, generator=generator, device="cpu"
        )
        self._combinations = torch.randn(
            self._informative_size, self._redundant_size, generator=generator, device="cpu"
        ) / math.sqrt(self._informative_size)
        self.spec = {
            ct.TARGET: Field("int", (), time=False),
            ct.FEATURE: Field("float", (self._feature_size,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        uniform = torch.rand(
            num_examples, generator=stream.child("target").torch(device), device=device
        )
        targets = torch.searchsorted(self._cdf.to(device), uniform, right=True)
        num_useless = self._feature_size - self._informative_size - self._redundant_size
        informative = self._centers.to(device)[targets] + torch.randn(
            num_examples,
            self._informative_size,
            generator=stream.child("informative").torch(device),
            device=device,
        )
        redundant = informative @ self._combinations.to(informative)
        useless = torch.randn(
            num_examples,
            num_useless,
            generator=stream.child("useless").torch(device),
            device=device,
        )
        features = torch.cat([informative, redundant, useless], dim=1)
        return {ct.TARGET: targets, ct.FEATURE: features}


def _make_cdf(weights: Sequence[float] | None, num_classes: int) -> torch.Tensor:
    r"""Make the cumulative probabilities of the classes.

    Args:
        weights: The weight of each class, or ``None`` for the same
            weight.
        num_classes: The number of classes.

    Returns:
        The cumulative probabilities, of shape ``(num_classes,)``. The
            last value is 1.

    Raises:
        ValueError: if there is not one finite, non-negative weight per
            class, or all the weights are zero.
    """
    values = (
        torch.ones(num_classes, device="cpu")
        if weights is None
        else torch.tensor(weights, device="cpu")
    )
    values = values.to(torch.float32).cpu()
    if values.shape != (num_classes,):
        msg = f"`weights` has to have {num_classes} values (received {tuple(values.shape)})"
        raise ValueError(msg)
    validate_all_finite(values, "weights")
    if torch.any(values < 0) or not torch.any(values > 0):
        msg = f"`weights` has to be non-negative and not all zero (received {values.tolist()})"
        raise ValueError(msg)
    cdf = rescale_weights(values).cumsum(dim=0)
    return cdf / cdf[-1]

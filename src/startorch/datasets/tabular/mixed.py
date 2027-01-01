r"""Contain the tables of numerical and categorical features."""

from __future__ import annotations

__all__ = ["CategoryEffects", "MixedTable"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.core.op import Op
from startorch.core.var import Var
from startorch.datasets.base import DatasetModel
from startorch.laws import Categorical, Normal
from startorch.ops import Exp

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class CategoryEffects(Op):
    r"""Implement the sum of the effects of categorical features.

    The inputs are the category of each feature, of shape
    ``(..., num_features)``, and the effects, of shape
    ``(..., num_features, num_categories, num_outputs)``, such as a
    shared value. The output is the sum over the features of the effects
    of their categories, of shape ``(..., num_outputs)``.

    Raises:
        ValueError: at construction of an expression, if the effects
            have not 3 dimensions or not one row for each feature.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.tabular.mixed import CategoryEffects
    >>> effects = torch.tensor([[[[1.0], [2.0]], [[10.0], [20.0]]]])
    >>> CategoryEffects().apply(torch.tensor([[1, 0]]), effects)
    tensor([[12.]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2
    min_event_ndim = 1

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        categories, effects = inputs
        index = categories[..., None, None].expand(*categories.shape, 1, effects.shape[-1])
        return effects.gather(-2, index).squeeze(-2).sum(dim=-2)

    @override
    def infer(self, *variables: Var) -> Var:
        categories, effects = variables
        if len(effects.shape) != 3 or effects.shape[0] != categories.shape[-1]:
            msg = (
                "The effects have to have the shape (num_features, num_categories, "
                f"num_outputs) with {categories.shape[-1]} features (received {effects.shape})"
            )
            raise ValueError(msg)
        return Var("float", (*categories.shape[:-1], effects.shape[-1]))


class MixedTable(DatasetModel):
    r"""Implement a classification table with numerical and categorical
    features.

    The numerical features are standard Normal, and the category ``k`` of a
    categorical feature has a probability proportional to
    ``(k + 1) ** -exponent``. The score of each class
    is a linear function of the numerical features plus an effect of the
    category of each categorical feature, and the class is drawn with the
    probabilities ``softmax(score)``. The batch has the keys
    ``'numerical'``, ``'categorical'`` and ``'target'``.

    Args:
        num_numerical: The number of numerical features, at least 1.
        num_categorical: The number of categorical features, at least 1.
        num_categories: The number of categories of each categorical
            feature, at least 2.
        num_classes: The number of classes, at least 2.
        exponent: The exponent of the frequencies of the categories,
            non-negative. 0 gives the same probability to all the
            categories, and a positive value a long tail of rare ones.
        seed: The seed of the weights and of the effects.

    Raises:
        TypeError: if an argument is not an integer.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import MixedTable
    >>> sorted(MixedTable(seed=1).sample(4, rng=1))
    ['categorical', 'numerical', 'target']

    ```
    """

    def __init__(
        self,
        *,
        num_numerical: int = 5,
        num_categorical: int = 3,
        num_categories: int = 10,
        num_classes: int = 2,
        exponent: float = 0.0,
        seed: int,
    ) -> None:
        for name, value, low in (
            ("num_numerical", num_numerical, 1),
            ("num_categorical", num_categorical, 1),
            ("num_categories", num_categories, 2),
            ("num_classes", num_classes, 2),
        ):
            validate_int(value, name=name)
            validate_ge(value, low, name=name)
        validate_finite(exponent, name="exponent")
        validate_ge(exponent, 0, name="exponent")
        validate_int(seed, name="seed")
        super().__init__(
            num_numerical=int(num_numerical),
            num_categorical=int(num_categorical),
            num_categories=int(num_categories),
            num_classes=int(num_classes),
            exponent=float(exponent),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_numerical, num_categorical = (
            self._args["num_numerical"],
            self._args["num_categorical"],
        )
        num_categories, num_classes = self._args["num_categories"], self._args["num_classes"]
        generator = make_torch_generator(self._args["seed"])
        weights = torch.randn(
            num_numerical, num_classes, generator=generator, device="cpu"
        ) / math.sqrt(num_numerical)
        effects = torch.randn(
            num_categorical, num_categories, num_classes, generator=generator, device="cpu"
        ) / math.sqrt(num_categorical)
        score = Ref("numerical") @ Constant(weights) + CategoryEffects()(
            "categorical", Constant(effects)
        )
        ranks = torch.arange(1, num_categories + 1, dtype=torch.float32, device="cpu")
        variables = {
            "numerical": Normal(shape=(num_numerical,)),
            "categorical": Categorical(ranks ** -self._args["exponent"], shape=(num_categorical,)),
            ct.TARGET: Categorical(Exp()(score)),
        }
        return variables, ["numerical", "categorical", ct.TARGET]

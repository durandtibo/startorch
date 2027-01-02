r"""Contain the base class of the datasets."""

from __future__ import annotations

__all__ = ["DatasetModel", "add_noise"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from startorch import constants as ct
from startorch.core.model import Model
from startorch.laws import Normal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr


# the roles that the names of the constants give
_ROLES_OF_NAMES = {ct.FEATURE: "input", ct.INPUT: "input", ct.TARGET: "target"}


class DatasetModel(Model, ABC):
    r"""Define the base class of the datasets: the models with fixed
    variables.

    A child class implements ``_define``. It reads the arguments of the
    child class in ``self._args``.

    The outputs ``'feature'`` and ``'input'`` are inputs and the output
    ``'target'`` is a target. A child class gives the other roles in
    ``roles``.

    Args:
        args: The arguments of the child class, used by its
            representation and its configuration.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import CheckerboardClassification
    >>> batch = CheckerboardClassification().sample(4, rng=1)
    >>> sorted(batch)
    ['feature', 'target']

    ```
    """

    # the roles of the variables whose name does not give it
    roles: ClassVar[Mapping[str, str]] = {}

    def __init__(self, **args: object) -> None:
        self._args: dict[str, Any] = args
        variables, outputs = self._define()
        named = {name: _ROLES_OF_NAMES[name] for name in outputs if name in _ROLES_OF_NAMES}
        roles = {name: role for name, role in self.roles.items() if name in variables}
        super().__init__(variables, outputs=outputs, roles=named | roles)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return dict(self._args)

    @abstractmethod
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        r"""Define the variables of the dataset.

        Returns:
            The variables, and the names of the ones of the batch.
        """


def add_noise(value: Expr, noise_std: float, shape: tuple[int, ...] = ()) -> Expr:
    r"""Add a Gaussian noise to a value.

    Args:
        value: The expression of the value.
        noise_std: The standard deviation of the noise, non-negative.
        shape: The event shape of the value.

    Returns:
        The expression of the noisy value, ``value`` itself if
            ``noise_std`` is 0.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import Ref
    >>> from startorch.datasets.base import add_noise
    >>> add_noise(Ref("x"), 0.0)
    Ref(name='x')

    ```
    """
    if noise_std == 0:
        return value
    # a law, so that the model has a density
    return Normal(mean=value, std=float(noise_std), shape=shape)

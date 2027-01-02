r"""Contain the catalogue of the datasets, found by walking the packages
of ``startorch.datasets``."""

from __future__ import annotations

__all__ = ["DatasetInfo", "catalogue"]

import importlib
import pkgutil
from dataclasses import dataclass
from typing import TYPE_CHECKING

from coola.validation import validate_in

from startorch.core.factory import RecipeInfo, recipe_info

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core.model import Model
    from startorch.core.var import Role

# the package whose sub-packages are the domains
_PACKAGE = __name__.rpartition(".")[0]


@dataclass(frozen=True)
class DatasetInfo:
    r"""Describe a dataset of the catalogue.

    Args:
        name: The name of the recipe.
        domain: The name of its package, such as ``'decision'``.
        factory: The recipe.
        metadata: The description of the recipe, see ``RecipeInfo``.

    Example usage:

    ```pycon

    >>> from startorch.datasets import catalogue
    >>> info = catalogue()["matrix_game"]
    >>> info.domain, info.difficulty
    ('decision', ('num_actions', 'noise_std'))

    ```
    """

    name: str
    domain: str
    factory: Callable[..., Model]
    metadata: RecipeInfo

    @property
    def difficulty(self) -> tuple[str, ...]:
        r"""The arguments that make the task harder or easier."""
        return self.metadata.difficulty

    def model(self, **kwargs: object) -> Model:
        r"""Make a model of the dataset.

        Args:
            **kwargs: The arguments of the recipe, which replace the ones
                of the example of the dataset.

        Returns:
            The model.

        Raises:
            TypeError: if an argument has not the right type.
            ValueError: if an argument is not valid.

        Example usage:

        ```pycon

        >>> from startorch.datasets import catalogue
        >>> catalogue()["linear_regression"].model(noise_std=0.5).sample(2, rng=1)[
        ...     "feature"
        ... ].shape
        torch.Size([2, 2])

        ```
        """
        return self.factory(**{**self.metadata.example, **kwargs})

    def sizes(self, model: Model) -> dict[str, int] | None:
        r"""Get the default size of each axis of a model of the dataset.

        Args:
            model: The model.

        Returns:
            The sizes, as ``sample`` takes them, or ``None`` if the model
                has no axis.

        Raises:
            ValueError: if an axis of the model has no default size.

        Example usage:

        ```pycon

        >>> from startorch.datasets import catalogue
        >>> info = catalogue()["adding"]
        >>> info.sizes(info.model())
        {'time': 100}

        ```
        """
        axes = dict.fromkeys(axis for var in model.schema.values() for axis in var.axes)
        missing = [axis for axis in axes if axis not in self.metadata.defaults]
        if missing:
            msg = f"The dataset {self.name!r} has no default size for the axes {missing}"
            raise ValueError(msg)
        return {axis: self.metadata.defaults[axis] for axis in axes} or None

    def roles(self) -> dict[str, Role | None]:
        r"""Get the role of each variable of the example model.

        Returns:
            The role of each output, or ``None`` if it is not said.

        Example usage:

        ```pycon

        >>> from startorch.datasets import catalogue
        >>> catalogue()["linear_regression"].roles()
        {'target': 'target', 'feature': 'input'}

        ```
        """
        return {name: var.role for name, var in self.model().schema.items()}

    def dimensions(self) -> dict[str, tuple[int | str, ...]]:
        r"""Get the dimensions of one example of each variable of the
        example model.

        Returns:
            The names of the axes, then the sizes of the event shape, of
                each output.

        Example usage:

        ```pycon

        >>> from startorch.datasets import catalogue
        >>> catalogue()["linear_regression"].dimensions()
        {'target': (), 'feature': (2,)}

        ```
        """
        return {name: (*var.axes, *var.shape) for name, var in self.model().schema.items()}


def catalogue(*, domain: str | None = None) -> dict[str, DatasetInfo]:
    r"""Find the datasets.

    A dataset is a recipe listed in the ``__all__`` of a sub-package of
    ``startorch.datasets``, which is its domain.

    Args:
        domain: If given, only the datasets of this domain are returned.

    Returns:
        The datasets by name, in the order of the names.

    Raises:
        ValueError: if the domain is unknown or two datasets have the
            same name.

    Example usage:

    ```pycon

    >>> from startorch.datasets import catalogue
    >>> list(catalogue(domain="relational"))
    ['user_item_events']

    ```
    """
    root = importlib.import_module(_PACKAGE)
    domains = [info.name for info in pkgutil.iter_modules(root.__path__) if info.ispkg]
    if domain is not None:
        validate_in(domain, domains, name="domain")
    found: list[DatasetInfo] = []
    for name in domains:
        if domain in (None, name):
            found.extend(_find_datasets(name))
    names = [info.name for info in found]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        msg = f"Several datasets have the same name: {duplicates}"
        raise ValueError(msg)
    return {info.name: info for info in sorted(found, key=lambda info: info.name)}


def _find_datasets(domain: str) -> list[DatasetInfo]:
    r"""Find the datasets of a domain.

    Args:
        domain: The name of the package of the domain.

    Returns:
        The datasets.
    """
    module = importlib.import_module(f"{_PACKAGE}.{domain}")
    output = []
    for name in module.__all__:
        factory = getattr(module, name)
        metadata = recipe_info(factory)
        if metadata is not None:
            output.append(DatasetInfo(name, domain, factory, metadata))
    return output

r"""Contain the base class of the objects that can be configured."""

from __future__ import annotations

__all__ = ["Configurable"]

import inspect
from abc import ABC
from typing import Any, Self

from coola.display import MultilineDisplayMixin
from coola.factory import OBJECT_TARGET, import_object, resolve_object
from coola.factory.target import builds


class Configurable(MultilineDisplayMixin, ABC):
    r"""Define the base class of the objects that can be built from a
    configuration.

    A child class stores each argument ``x`` of its constructor in the
    attribute ``self._x``, which is what ``repr`` prints.

    Example usage:

    ```pycon

    >>> from startorch.base import Configurable
    >>> class Point(Configurable):
    ...     def __init__(self, x: float, y: float = 0.0) -> None:
    ...         self._x = x
    ...         self._y = y
    ...
    >>> Point(1.0)
    Point(
      (x): 1.0
      (y): 0.0
    )
    >>> Point.resolve(Point(2.0, 3.0))
    Point(
      (x): 2.0
      (y): 3.0
    )

    ```
    """

    def _display_fields(self) -> dict[str, Any]:
        return self._get_repr_args()

    def _get_repr_args(self) -> dict[str, Any]:
        r"""Get the constructor arguments to show in the representation.

        Returns:
            The value of each constructor argument, in the order of the
                signature.
        """
        parameters = inspect.signature(type(self).__init__).parameters
        variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        return {
            name: getattr(self, f"_{name}")
            for name, parameter in list(parameters.items())[1:]
            if parameter.kind not in variadic
        }

    @classmethod
    def resolve(cls, value: Any) -> Self:
        r"""Get an object of this class from an object or its
        configuration.

        The target of a configuration is called only if it is known to
        build an instance of this class: a class, or a function or a
        class method with a return type annotation.

        Args:
            value: An object of this class, or a configuration with the
                key ``_target_`` to build one.

        Returns:
            The object.

        Raises:
            TypeError: if the object, or the object that the
                configuration builds, is not an instance of this class.

        Example usage:

        ```pycon

        >>> from startorch.tensor import TensorGenerator
        >>> TensorGenerator.resolve({"_target_": "startorch.tensor.Uniform"})
        Uniform(
          (low): 0.0
          (high): 1.0
        )

        ```
        """
        return resolve_object(value, cls, strict=not _is_classmethod_factory(value, cls))


def _is_classmethod_factory(config: object, cls: type) -> bool:
    r"""Indicate if a value is a configuration whose target is a class
    method that builds an instance of a class.

    ``coola`` reads the return type annotation of a function, not of a
    class method, so the annotation of a class method is read here.

    Args:
        config: The value to check.
        cls: The expected class.

    Returns:
        ``True`` if ``config`` is a configuration whose target is a
            class method annotated to return a ``cls``, otherwise
            ``False``.

    Example usage:

    ```pycon

    >>> from startorch.base import _is_classmethod_factory
    >>> from startorch.tensor import TensorGenerator
    >>> _is_classmethod_factory(
    ...     {"_target_": "startorch.tensor.Multinomial.create_uniform_weights"},
    ...     TensorGenerator,
    ... )
    True

    ```
    """
    if not (isinstance(config, dict) and OBJECT_TARGET in config):
        return False
    target = import_object(config[OBJECT_TARGET])
    return inspect.ismethod(target) and builds(target.__func__, cls) is True

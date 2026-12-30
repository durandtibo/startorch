r"""Contain the base class of the objects that can be configured."""

from __future__ import annotations

__all__ = ["Configurable", "is_config"]

import inspect
from abc import ABC
from typing import Any, Self

from coola.factory import is_object_config, resolve_object
from coola.formatting.structure import str_indent


class Configurable(ABC):  # noqa: B024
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
    Point(x=1.0, y=0.0)
    >>> Point.resolve(Point(2.0, 3.0))
    Point(x=2.0, y=3.0)

    ```
    """

    def __repr__(self) -> str:
        args = self._get_repr_args()
        name = type(self).__qualname__
        if any(_has_configurable(value) for value in args.values()):
            lines = "\n".join(f"({key}): {_format_value(value)}" for key, value in args.items())
            return f"{name}(\n  {str_indent(lines)}\n)"
        inline = ", ".join(f"{key}={value!r}" for key, value in args.items())
        return f"{name}({inline})"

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
    def resolve(cls, value: Self | dict) -> Self:
        r"""Get an object of this class from an object or its
        configuration.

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

        >>> from startorch.sequence import BaseSequenceGenerator
        >>> BaseSequenceGenerator.resolve({"_target_": "startorch.sequence.RandUniform"})
        RandUniformSequenceGenerator(low=0.0, high=1.0, feature_size=(1,))

        ```
        """
        if isinstance(value, dict):
            value = resolve_object(value, cls)
        if not isinstance(value, cls):
            msg = f"expected a {cls.__name__}, got {type(value).__qualname__}"
            raise TypeError(msg)
        return value


def is_config(config: dict, base: type) -> bool:
    r"""Indicate if the input configuration builds an instance of a class.

    This function only checks if the value of the key ``_target_``
    is valid. It does not check the other values. If ``_target_``
    indicates a function, the returned type hint is used to check
    the class.

    Args:
        config: The configuration to check.
        base: The expected class.

    Returns:
        ``True`` if the input configuration is a configuration for a
            ``base`` object.

    Example usage:

    ```pycon

    >>> from startorch.base import is_config
    >>> from startorch.sequence import BaseSequenceGenerator
    >>> is_config({"_target_": "startorch.sequence.RandUniform"}, BaseSequenceGenerator)
    True

    ```
    """
    return is_object_config(config, base)


def _has_configurable(value: Any) -> bool:
    r"""Indicate if a value is, or contains, a ``Configurable`` object.

    Args:
        value: The value to check. Lists, tuples and dictionaries are
            searched recursively.

    Returns:
        ``True`` if a ``Configurable`` object is found, otherwise
            ``False``.
    """
    if isinstance(value, Configurable):
        return True
    if isinstance(value, dict):
        return any(_has_configurable(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_configurable(item) for item in value)
    return False


def _format_value(value: Any) -> str:
    r"""Format a value for a multi-line representation.

    Args:
        value: The value to format. A container of ``Configurable``
            objects is shown with one item per line.

    Returns:
        The formatted value, whose lines after the first one are not
            indented relative to the first one.
    """
    if isinstance(value, Configurable) or not _has_configurable(value):
        return str_indent(repr(value))
    items = value.items() if isinstance(value, dict) else enumerate(value)
    lines = "\n".join(f"({key}): {_format_value(item)}" for key, item in items)
    opening, closing = ("{", "}") if isinstance(value, dict) else ("(", ")")
    return str_indent(f"{opening}\n  {str_indent(lines)}\n{closing}")

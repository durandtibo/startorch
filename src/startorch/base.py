r"""Contain the base class of the objects that can be configured."""

from __future__ import annotations

__all__ = ["Configurable"]

import inspect
from abc import ABC
from typing import Any, Self

from coola.factory import OBJECT_TARGET, import_object, resolve_object
from coola.factory.target import builds
from coola.formatting.structure import str_indent


class Configurable(ABC):  # noqa: B024
    r"""Define the base class of the objects that can be built from a
    configuration.

    A child class stores each argument ``x`` of its constructor in the
    attribute ``self._x``, which is what ``repr`` prints. The
    representation is on one line, except if an argument is another
    configurable object or its representation has several lines.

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
        if not any(_has_configurable(value) for value in args.values()):
            inline = ", ".join(f"{key}={value!r}" for key, value in args.items())
            if "\n" not in inline:
                return f"{name}({inline})"
        lines = "\n".join(f"({key}): {_format_value(value)}" for key, value in args.items())
        return f"{name}(\n  {str_indent(lines)}\n)"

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
        Uniform(low=0.0, high=1.0)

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


def _has_configurable(value: object) -> bool:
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

r"""Contain the base class of the objects that can be configured."""

from __future__ import annotations

__all__ = ["Component"]

import inspect
import math
import sys
from typing import Any, Self

import torch
from coola.factory import resolve_object
from coola.formatting.structure import str_indent

from startorch.utils.number import make_float
from startorch.utils.tensor import make_tensor

# the target of the configuration of a tensor
_TENSOR_TARGET = "startorch.utils.tensor.make_tensor"
# the target of the configuration of a float that is not finite
_FLOAT_TARGET = "startorch.utils.number.make_float"


class Component:
    r"""Define the base class of the objects that can be built from a
    configuration.

    A child class stores each argument ``x`` of its constructor in the
    attribute ``self._x``, which is what ``repr`` prints. The
    representation is on one line, except if an argument is another
    configurable object or its representation has several lines.

    ``to_config`` returns the configuration of an object, and
    ``resolve`` builds an equivalent object from it.

    Example usage:

    ```pycon

    >>> from startorch.core.component import Component
    >>> class Point(Component):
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

    def to_config(self) -> dict[str, Any]:
        r"""Get the configuration of the object.

        The configuration has the key ``_target_``, the import path of
        the class, and one key per constructor argument. It contains
        only dictionaries, lists, strings, numbers, booleans and
        ``None``, so it is standard JSON: a float that is not finite is
        written by its name. A tensor is written with its values, data
        type and shape, so the configuration of an object with a large
        tensor is large. The device of a tensor is not kept.

        Returns:
            The configuration. ``resolve`` builds an equivalent object
                from it.

        Raises:
            TypeError: if an argument cannot be written in a
                configuration.
            ValueError: if the class cannot be imported, for example
                because it is defined in a function.

        Example usage:

        ```pycon

        >>> from startorch.laws import Uniform
        >>> Uniform(high=2.0).to_config()
        {'_target_': 'startorch.laws.Uniform', 'low': 0.0, 'high': 2.0, 'shape': None, 'time': False}

        ```
        """
        config = {"_target_": _find_target(type(self))}
        for name, value in self._get_repr_args().items():
            config[name] = _to_config_value(value)
        return config

    @classmethod
    def resolve(cls, value: Any) -> Self:
        r"""Get an object of this class from an object or its
        configuration.

        The target of a configuration is called only if it is known to
        build an instance of this class: a class, or a function with a
        return type annotation.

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

        >>> from startorch.core import Expr
        >>> Expr.resolve({"_target_": "startorch.laws.Uniform"})
        Uniform(low=0.0, high=1.0, shape=None, time=False)

        ```
        """
        return resolve_object(_decode_arguments(value), cls, strict=True)


def _has_configurable(value: object) -> bool:
    r"""Indicate if a value is, or contains, a ``Component`` object.

    Args:
        value: The value to check. Lists, tuples and dictionaries are
            searched recursively.

    Returns:
        ``True`` if a ``Component`` object is found, otherwise
            ``False``.
    """
    if isinstance(value, Component):
        return True
    if isinstance(value, dict):
        return any(_has_configurable(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_configurable(item) for item in value)
    return False


def _format_value(value: Any) -> str:
    r"""Format a value for a multi-line representation.

    Args:
        value: The value to format. A container of ``Component``
            objects is shown with one item per line.

    Returns:
        The formatted value, whose lines after the first one are not
            indented relative to the first one.
    """
    if isinstance(value, Component) or not _has_configurable(value):
        return str_indent(repr(value))
    items = value.items() if isinstance(value, dict) else enumerate(value)
    lines = "\n".join(f"({key}): {_format_value(item)}" for key, item in items)
    opening, closing = ("{", "}") if isinstance(value, dict) else ("(", ")")
    return str_indent(f"{opening}\n  {str_indent(lines)}\n{closing}")


def _find_target(cls: type) -> str:
    r"""Find the import path of a class.

    The shortest package that exports the class is used, such as
    ``startorch.laws.Uniform``.

    Args:
        cls: The class.

    Returns:
        The import path.

    Raises:
        ValueError: if the class cannot be imported.
    """
    parts = cls.__module__.split(".")
    for end in range(1, len(parts) + 1):
        module = ".".join(parts[:end])
        if getattr(sys.modules.get(module), cls.__name__, None) is cls:
            return f"{module}.{cls.__name__}"
    msg = f"The class {cls.__qualname__!r} of the module {cls.__module__!r} cannot be imported"
    raise ValueError(msg)


def _to_config_value(value: Any) -> Any:
    r"""Convert the value of an argument to its configuration.

    Args:
        value: The value. Lists, tuples and dictionaries are converted
            item by item.

    Returns:
        The value written with dictionaries, lists, strings, numbers,
            booleans and ``None``.

    Raises:
        TypeError: if the value cannot be written in a configuration.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return _scalar_to_config(value)
    if isinstance(value, Component):
        return value.to_config()
    if isinstance(value, torch.Tensor):
        return {
            "_target_": _TENSOR_TARGET,
            "data": _encode_tensor_data(value.tolist()),
            "dtype": _to_config_value(value.dtype),
            "shape": list(value.shape),
        }
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, dict):
        return {key: _to_config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_config_value(item) for item in value]
    msg = f"A value of type {type(value).__name__} cannot be written in a configuration"
    raise TypeError(msg)


def _scalar_to_config(value: float | str | None) -> Any:
    r"""Convert a scalar argument to its configuration.

    Args:
        value: A number, a ``bool``, a string or ``None``.

    Returns:
        The value itself, or the configuration of a float that is not
            finite, which standard JSON cannot write.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return {"_target_": _FLOAT_TARGET, "value": str(float(value))}
    return value


def _encode_tensor_data(data: Any) -> Any:
    r"""Write the values of a tensor that are not finite by their name.

    Args:
        data: The values, as nested lists or a single value.

    Returns:
        The values, standard JSON.
    """
    if isinstance(data, list):
        return [_encode_tensor_data(item) for item in data]
    if isinstance(data, float) and not math.isfinite(data):
        return str(data)
    return data


def _decode_arguments(value: Any) -> Any:
    r"""Build the tensors and the non-finite floats written in the
    arguments of a configuration.

    Args:
        value: An object or a configuration with the key ``_target_``.

    Returns:
        The configuration with the values in its arguments, or ``value``
            if it is not a configuration. The input is not modified.
    """
    if not isinstance(value, dict) or "_target_" not in value:
        return value
    return {key: _decode_tensors(item) for key, item in value.items()}


def _decode_tensors(value: Any) -> Any:
    r"""Build the tensors and the non-finite floats written in a
    configuration.

    The configurations of other objects are not built: their
    constructor arguments are decoded when they are resolved.

    Args:
        value: A value of a configuration. Lists and dictionaries
            without ``_target_`` are searched recursively.

    Returns:
        The value with tensors and floats instead of their
            configurations. The input is not modified.
    """
    if isinstance(value, dict):
        if value.get("_target_") == _TENSOR_TARGET:
            return make_tensor(**{key: item for key, item in value.items() if key != "_target_"})
        if value.get("_target_") == _FLOAT_TARGET:
            return make_float(value["value"])
        if "_target_" in value:
            return value
        return {key: _decode_tensors(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_tensors(item) for item in value]
    return value

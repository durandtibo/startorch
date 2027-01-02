r"""Contain the base class of the objects that can be configured."""

from __future__ import annotations

__all__ = ["Component"]

import inspect
import math
import sys
from typing import TYPE_CHECKING, Any, ClassVar, Self

import torch
from coola.factory import resolve_object
from coola.formatting.structure import str_indent

from startorch.utils.number import make_float
from startorch.utils.recursion import gather_calls, run_recursion
from startorch.utils.tensor import make_tensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.utils.recursion import Call

# the largest indentation of a representation: without a limit, the size of
# the one of a deep object is quadratic in its depth
_MAX_INDENT = 200
# the key of the name of an object that is used several times
_SHARED = "_shared_"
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
    ``resolve`` builds an equivalent object from it. An object with
    ``shareable`` that is used several times is written once, with a name
    under ``_shared_``, and the other uses give this name, so it is still
    one object after ``resolve``.

    Objects can be nested to any depth: none of these methods is limited
    by the recursion limit of Python. The representation stops indenting
    after 200 spaces.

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

    # ``True`` if it matters that several uses are the same object
    shareable: ClassVar[bool] = False

    def __repr__(self) -> str:
        parts: list[str] = []
        run_recursion(_write_component(self, 0, parts))
        return "".join(parts)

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

    def _get_target(self) -> str:
        r"""Get the import path of what builds the object.

        Returns:
            The value of ``_target_`` in the configuration.

        Raises:
            ValueError: if it cannot be imported.
        """
        return _find_target(type(self))

    def _get_repr_name(self) -> str:
        r"""Get the name of the object in its representation.

        Returns:
            The name.
        """
        return type(self).__qualname__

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
        {'_target_': 'startorch.laws.Uniform', 'low': 0.0, 'high': 2.0, 'shape': None, 'axes': []}

        ```
        """
        return _to_config_value(self, _name_shared(self), set())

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
            ValueError: if the configuration of a shared object is
                missing.

        Example usage:

        ```pycon

        >>> from startorch.core import Expr
        >>> Expr.resolve({"_target_": "startorch.laws.Uniform"})
        Uniform(low=0.0, high=1.0, shape=None, axes=())

        ```
        """
        definitions: dict[str, dict] = {}
        _find_definitions(value, definitions)
        built: dict[str, object] = {}
        # the arguments are built first, so a constructor has no nested
        # configuration to resolve, which would take one call per level
        if isinstance(value, dict) and "_target_" in value and _SHARED not in value:
            value = {key: _build_shared(item, definitions, built) for key, item in value.items()}
        else:
            value = _build_shared(value, definitions, built)
        return resolve_object(_decode_arguments(value), cls, strict=True)


def _name_shared(root: Component) -> dict[int, str]:
    r"""Name the shareable objects that an object uses several times.

    Args:
        root: The object.

    Returns:
        The name of each of these objects, by its ``id``.
    """
    counts: dict[int, int] = {}
    order: list[int] = []

    def visit(value: object) -> Call:
        r"""Count the uses of the objects of a value."""
        if isinstance(value, Component):
            if value.shareable:
                counts[id(value)] = counts.get(id(value), 0) + 1
                if counts[id(value)] > 1:
                    return
                order.append(id(value))
            yield visit(value._get_repr_args())
        elif isinstance(value, dict):
            for item in value.values():
                yield visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield visit(item)

    run_recursion(visit(root))
    shared = (key for key in order if counts[key] > 1)
    return {key: f"shared{i}" for i, key in enumerate(shared)}


def _find_definitions(value: object, definitions: dict[str, dict]) -> None:
    r"""Find the configurations of the shared objects.

    Args:
        value: A value of a configuration.
        definitions: The configuration of each name. The found ones are
            added.
    """
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if _SHARED in item and "_target_" in item:
                definitions[item[_SHARED]] = item
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def _build_shared(value: Any, definitions: dict[str, dict], built: dict[str, object]) -> Any:
    r"""Build the objects of a configuration, from the inner ones to the
    outer ones.

    Args:
        value: A value of a configuration.
        definitions: The configuration of each shared name.
        built: The shared objects already built, by name. The new ones
            are added.

    Returns:
        The value with objects instead of their configurations. The
            input is not modified.

    Raises:
        ValueError: if a name has no configuration.
    """

    def visit(value: Any) -> Call:
        r"""Build the objects of a value."""
        if isinstance(value, list):
            return (yield gather_calls(map(visit, value)))
        if not isinstance(value, dict):
            return value
        name = value.get(_SHARED)
        if name is not None:
            if name not in built:
                if name not in definitions:
                    msg = f"The configuration of the shared object {name!r} is missing"
                    raise ValueError(msg)
                config = {k: item for k, item in definitions[name].items() if k != _SHARED}
                built[name] = yield visit(config)
            return built[name]
        values = yield gather_calls(map(visit, value.values()))
        items = dict(zip(value, values, strict=True))
        if "_target_" not in value or value["_target_"] in (_TENSOR_TARGET, _FLOAT_TARGET):
            return items
        return resolve_object(_decode_arguments(items), Component, strict=True)

    return run_recursion(visit(value))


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


def _write_component(component: Component, indent: int, parts: list[str]) -> Call:
    r"""Write the representation of an object.

    Args:
        component: The object.
        indent: The number of spaces before the lines that follow the
            first one.
        parts: The parts of the representation. The new ones are added.

    Returns:
        The recursive call, see ``startorch.utils.recursion``.
    """
    args = component._get_repr_args()
    name = component._get_repr_name()
    if not any(_has_configurable(value) for value in args.values()):
        inline = ", ".join(f"{key}={value!r}" for key, value in args.items())
        if "\n" not in inline:
            parts.append(f"{name}({inline})")
            return
    parts.append(f"{name}(")
    for key, value in args.items():
        parts.append(f"{_new_line(indent + 2)}({key}): ")
        yield _write_value(value, indent + 2, parts)
    parts.append(f"{_new_line(indent)})")


def _write_value(value: Any, indent: int, parts: list[str]) -> Call:
    r"""Write the representation of the value of an argument.

    Args:
        value: The value. A container of ``Component`` objects is shown
            with one item per line.
        indent: The number of spaces before the line where the value
            starts.
        parts: The parts of the representation. The new ones are added.

    Returns:
        The recursive call, see ``startorch.utils.recursion``.
    """
    if isinstance(value, Component):
        yield _write_component(value, indent + 2, parts)
        return
    if not _has_configurable(value):
        parts.append(str_indent(repr(value), num_spaces=min(indent + 2, _MAX_INDENT)))
        return
    items = value.items() if isinstance(value, dict) else enumerate(value)
    opening, closing = ("{", "}") if isinstance(value, dict) else ("(", ")")
    parts.append(opening)
    for key, item in items:
        parts.append(f"{_new_line(indent + 4)}({key}): ")
        yield _write_value(item, indent + 4, parts)
    parts.append(f"{_new_line(indent + 2)}{closing}")


def _new_line(indent: int) -> str:
    r"""Start a line of a representation.

    Args:
        indent: The number of spaces, at most ``_MAX_INDENT``.

    Returns:
        The line break and the indentation.
    """
    return "\n" + " " * min(indent, _MAX_INDENT)


def _find_target(cls: type | Callable) -> str:
    r"""Find the import path of a class or of a function.

    The shortest package that exports the class is used, such as
    ``startorch.laws.Uniform``.

    Args:
        cls: The class or the function.

    Returns:
        The import path.

    Raises:
        ValueError: if it cannot be imported.
    """
    name = getattr(cls, "__name__", "")
    parts = cls.__module__.split(".")
    for end in range(1, len(parts) + 1):
        module = ".".join(parts[:end])
        if getattr(sys.modules.get(module), name, None) is cls:
            return f"{module}.{name}"
    kind = "class" if isinstance(cls, type) else "function"
    msg = f"The {kind} {name!r} of the module {cls.__module__!r} cannot be imported"
    raise ValueError(msg)


def _to_config_value(
    value: Any, names: dict[int, str] | None = None, written: set[int] | None = None
) -> Any:
    r"""Convert the value of an argument to its configuration.

    Args:
        value: The value. Lists, tuples and dictionaries are converted
            item by item, and an object is written with its arguments.
        names: The names of the shared objects, by ``id``.
        written: The shared objects already written. The new ones are
            added.

    Returns:
        The value written with dictionaries, lists, strings, numbers,
            booleans and ``None``.

    Raises:
        TypeError: if the value cannot be written in a configuration.
    """
    names = {} if names is None else names
    written = set() if written is None else written
    return run_recursion(_write_config(value, names, written))


def _write_config(value: Any, names: dict[int, str], written: set[int]) -> Call:
    r"""Convert a value to its configuration, see ``_to_config_value``.

    Args:
        value: The value.
        names: The names of the shared objects, by ``id``.
        written: The shared objects already written. The new ones are
            added.

    Returns:
        The recursive call, see ``startorch.utils.recursion``, which
            gives the configuration.

    Raises:
        TypeError: if the value cannot be written in a configuration.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return _scalar_to_config(value)
    if isinstance(value, Component):
        return (yield _write_component_config(value, names, written))
    if isinstance(value, dict):
        calls = (_write_config(item, names, written) for item in value.values())
        return dict(zip(value, (yield gather_calls(calls)), strict=True))
    if isinstance(value, (list, tuple)):
        return (yield gather_calls(_write_config(item, names, written) for item in value))
    return _leaf_to_config(value)


def _write_component_config(component: Component, names: dict[int, str], written: set[int]) -> Call:
    r"""Get the configuration of an object.

    Args:
        component: The object.
        names: The names of the shared objects, by ``id``.
        written: The shared objects already written. The new ones are
            added.

    Returns:
        The recursive call, which gives the configuration, or the name
            of a shared object that is already written.
    """
    name = names.get(id(component))
    if name is not None and id(component) in written:
        return {_SHARED: name}
    config = {"_target_": component._get_target()}
    if name is not None:
        written.add(id(component))
        config[_SHARED] = name
    for key, value in component._get_repr_args().items():
        config[key] = yield _write_config(value, names, written)
    return config


def _leaf_to_config(value: object) -> Any:
    r"""Convert a tensor or a data type to its configuration.

    Args:
        value: The value.

    Returns:
        The configuration.

    Raises:
        TypeError: if the value cannot be written in a configuration.
    """
    if isinstance(value, torch.Tensor):
        return {
            "_target_": _TENSOR_TARGET,
            "data": _encode_tensor_data(value.tolist()),
            "dtype": _leaf_to_config(value.dtype),
            "shape": list(value.shape),
        }
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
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

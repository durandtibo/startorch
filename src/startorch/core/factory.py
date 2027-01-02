r"""Contain the decorator of the recipes, the functions that make
models."""

from __future__ import annotations

__all__ = ["recipe"]

import functools
import inspect
from typing import TYPE_CHECKING, Any, ParamSpec

import torch

from startorch.core.model import Model

if TYPE_CHECKING:
    from collections.abc import Callable

P = ParamSpec("P")


def recipe(function: Callable[P, Model]) -> Callable[P, Model]:
    r"""Make a function that returns a model record its call.

    The configuration and the representation of the model are then the
    call, not the variables of the model, so they stay short, also after
    ``do`` and ``update``. The function has to be importable, and its
    return type annotated, to build the model again from its
    configuration.

    Args:
        function: The function, which returns a new model. Its arguments
            have to be values that a configuration can hold.

    Returns:
        The function that makes the models.

    Raises:
        TypeError: at a call, if the function does not return a model or
            the arguments do not match its signature.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.core import recipe
    >>> from startorch.laws import Normal
    >>> @recipe
    ... def noise(*, std: float = 1.0) -> Model:
    ...     return Model({"value": Normal(std=std)})
    ...
    >>> noise(std=2.0)
    noise(std=2.0)

    ```
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def make(*args: P.args, **kwargs: P.kwargs) -> Model:
        bound = signature.bind(*args, **kwargs)
        # the values are copied, so the caller cannot change the model
        arguments = {name: _copy(value) for name, value in bound.arguments.items()}
        model = function(*bound.args, **bound.kwargs)
        if not isinstance(model, Model):
            name = getattr(function, "__qualname__", "")
            msg = f"The recipe {name!r} has to return a Model (received {model!r})"
            raise TypeError(msg)
        model.set_recipe(make, arguments)
        return model

    # the configuration of a model checks the return type, and the ones of the
    # arguments may only be imported for the type checkers
    make.__annotations__ = {"return": Model}
    return make


def _copy(value: Any) -> Any:
    r"""Copy the value of an argument, to write it in a configuration.

    Args:
        value: The value of an argument.

    Returns:
        A copy of a tensor, the Python value of a NumPy scalar or array,
            a copy of a list, a tuple or a dictionary with copied values,
            otherwise the value itself.
    """
    if isinstance(value, torch.Tensor):
        return value.clone()
    if type(value) in (list, tuple):
        return type(value)(_copy(item) for item in value)
    if type(value) is dict:
        return {key: _copy(item) for key, item in value.items()}
    # NumPy is not imported: only its scalars and arrays have `__array__`
    if hasattr(value, "__array__"):
        return value.tolist()
    return value

r"""Contain the decorator of the recipes, the functions that make
models."""

from __future__ import annotations

__all__ = ["RecipeInfo", "recipe", "recipe_info"]

import functools
import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ParamSpec, overload

import torch
from coola.validation import validate_ge, validate_gt, validate_int, validate_isinstance

from startorch.core.model import Model

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

P = ParamSpec("P")

# the attribute of a recipe that holds its metadata
_INFO = "startorch_recipe_info"


@dataclass(frozen=True)
class RecipeInfo:
    r"""Describe a recipe, for the code that has to use all of them, such
    as the catalogue of the datasets.

    Args:
        difficulty: The names of the arguments that make the task of the
            recipe harder or easier.
        budget_ms: The longest time, in milliseconds, to sample 64
            examples with the sizes of ``defaults``, or ``None`` if it is
            not said.
        defaults: The size of each axis of the model, such as
            ``{"time": 100}``.
        example: The arguments of one model of the recipe, needed for the
            ones that have no default value.
        no_density: The variables that have no density, with the reason.

    Example usage:

    ```pycon

    >>> from startorch.core.factory import RecipeInfo
    >>> RecipeInfo(difficulty=("noise_std",)).difficulty
    ('noise_std',)

    ```
    """

    difficulty: tuple[str, ...] = ()
    budget_ms: float | None = None
    defaults: Mapping[str, int] = field(default_factory=dict)
    example: Mapping[str, object] = field(default_factory=dict)
    no_density: Mapping[str, str] = field(default_factory=dict)


@overload
def recipe(function: Callable[P, Model]) -> Callable[P, Model]: ...


@overload
def recipe(
    *,
    difficulty: Sequence[str] = (),
    budget_ms: float | None = None,
    defaults: Mapping[str, int] | None = None,
    example: Mapping[str, object] | None = None,
    no_density: Mapping[str, str] | None = None,
) -> Callable[[Callable[P, Model]], Callable[P, Model]]: ...


def recipe(
    function: Callable[P, Model] | None = None,
    *,
    difficulty: Sequence[str] = (),
    budget_ms: float | None = None,
    defaults: Mapping[str, int] | None = None,
    example: Mapping[str, object] | None = None,
    no_density: Mapping[str, str] | None = None,
) -> Callable[P, Model] | Callable[[Callable[P, Model]], Callable[P, Model]]:
    r"""Make a function that returns a model record its call.

    The configuration and the representation of the model are then the
    call, not the variables of the model, so they stay short, also after
    ``do`` and ``update``. The function has to be importable, and its
    return type annotated, to build the model again from its
    configuration.

    The other arguments describe the recipe, see ``RecipeInfo``, and are
    read with ``recipe_info``.

    Args:
        function: The function, which returns a new model. Its arguments
            have to be values that a configuration can hold. ``None``
            gives the decorator of a function with the other arguments.
        difficulty: See ``RecipeInfo``.
        budget_ms: See ``RecipeInfo``.
        defaults: See ``RecipeInfo``.
        example: See ``RecipeInfo``.
        no_density: See ``RecipeInfo``.

    Returns:
        The function that makes the models, or its decorator.

    Raises:
        TypeError: if a description has not the right type, and at a
            call, if the function does not return a model or the
            arguments do not match its signature.
        ValueError: if ``difficulty`` or ``example`` has a name that is
            not an argument of the function, ``budget_ms`` is not
            positive or a size of ``defaults`` is lower than 1.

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
    >>> @recipe(difficulty=("std",), budget_ms=5.0)
    ... def easy_noise(*, std: float = 1.0) -> Model:
    ...     return Model({"value": Normal(std=std)})
    ...
    >>> from startorch.core.factory import recipe_info
    >>> recipe_info(easy_noise).difficulty
    ('std',)

    ```
    """
    info = _make_info(
        difficulty=difficulty,
        budget_ms=budget_ms,
        defaults=defaults,
        example=example,
        no_density=no_density,
    )
    if function is not None:
        return _wrap(function, info=info)

    def decorate(target: Callable[P, Model]) -> Callable[P, Model]:
        r"""Make the recipe of a function, with the description.

        Args:
            target: The function.

        Returns:
            The function that makes the models.
        """
        return _wrap(target, info=info)

    return decorate


def recipe_info(function: object) -> RecipeInfo | None:
    r"""Get the description of a recipe.

    Args:
        function: Any object.

    Returns:
        The description, or ``None`` if the object is not a recipe.

    Example usage:

    ```pycon

    >>> from startorch.core.factory import recipe_info
    >>> recipe_info(print) is None
    True

    ```
    """
    return getattr(function, _INFO, None)


def _make_info(
    *,
    difficulty: Sequence[str],
    budget_ms: float | None,
    defaults: Mapping[str, int] | None,
    example: Mapping[str, object] | None,
    no_density: Mapping[str, str] | None,
) -> RecipeInfo:
    r"""Check the description of a recipe.

    Args:
        difficulty: See ``RecipeInfo``.
        budget_ms: See ``RecipeInfo``.
        defaults: See ``RecipeInfo``.
        example: See ``RecipeInfo``.
        no_density: See ``RecipeInfo``.

    Returns:
        The description.

    Raises:
        TypeError: if a value has not the right type.
        ValueError: if ``budget_ms`` is not positive or a size is lower
            than 1.
    """
    validate_isinstance(difficulty, (tuple, list), name="difficulty")
    if budget_ms is not None:
        validate_gt(budget_ms, 0, name="budget_ms")
    for axis, size in (defaults or {}).items():
        validate_int(size, name=f"defaults[{axis!r}]")
        validate_ge(size, 1, name=f"defaults[{axis!r}]")
    return RecipeInfo(
        difficulty=tuple(difficulty),
        budget_ms=budget_ms,
        defaults=dict(defaults or {}),
        example=dict(example or {}),
        no_density=dict(no_density or {}),
    )


def _wrap(function: Callable[P, Model], *, info: RecipeInfo) -> Callable[P, Model]:
    r"""Make a recipe, see ``recipe``.

    Args:
        function: The function.
        info: The description of the recipe.

    Returns:
        The function that makes the models.

    Raises:
        TypeError: at a call, if the function does not return a model or
            the arguments do not match its signature.
        ValueError: if the description has a name that is not an
            argument of the function.
    """
    signature = inspect.signature(function)
    for name in (*info.difficulty, *info.example):
        if name not in signature.parameters:
            msg = (
                f"{getattr(function, '__qualname__', function)!r} has no argument {name!r}, "
                "which its description names"
            )
            raise ValueError(msg)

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
    setattr(make, _INFO, info)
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

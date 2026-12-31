r"""Contain the function that samples random configurations from a
template."""

from __future__ import annotations

__all__ = ["sample_recipe"]

import math
from typing import Any

import torch
from coola.validation import validate_finite, validate_int

from startorch.core.rng import split
from startorch.utils.device import get_device

_SAMPLE_KEY = "_sample_"

# the keys of the arguments of each kind of value
_ARGUMENTS = {
    "choice": {"values"},
    "int": {"low", "high"},
    "log_uniform": {"low", "high"},
    "uniform": {"low", "high"},
}


def sample_recipe(template: Any, *, rng: torch.Generator | None = None) -> Any:
    r"""Sample a configuration from a template with random values.

    A dictionary with the key ``_sample_`` is replaced by a random
    value of one of these kinds:

    - ``{"_sample_": "int", "low": 5, "high": 100}``: an integer in
      ``[low, high]``, both included;
    - ``{"_sample_": "uniform", "low": 0.0, "high": 1.0}``: a float in
      ``[low, high)``;
    - ``{"_sample_": "log_uniform", "low": 0.01, "high": 1.0}``: a float
      whose logarithm is uniform, with ``0 < low``;
    - ``{"_sample_": "choice", "values": [...]}``: one of the values,
      which can be a configuration with random values of its own.

    The other values are kept. Each item of a dictionary, a list or a
    tuple is sampled from its own random stream, named by its key or its
    position (``core.split``), so adding, removing or reordering the
    keys of a dictionary does not change the other values.

    Args:
        template: The template: usually a configuration, which can
            contain dictionaries, lists and tuples.
        rng: An optional random number generator.

    Returns:
        A new configuration. The template is not modified.

    Raises:
        TypeError: if a bound of an ``int`` value is not an integer, a
            bound of another value is not a number, or the values of a
            ``choice`` are not a list or a tuple.
        ValueError: if the kind of a random value is unknown, its
            arguments are not the expected ones or its range is empty
            or invalid.

    Example usage:

    ```pycon

    >>> from coola.random import make_torch_generator
    >>> from startorch.core import sample_recipe
    >>> template = {
    ...     "_target_": "startorch.example.tabular.Friedman1Regression",
    ...     "feature_size": {"_sample_": "int", "low": 5, "high": 100},
    ...     "noise_std": {"_sample_": "log_uniform", "low": 0.01, "high": 1.0},
    ... }
    >>> sample_recipe(template, rng=make_torch_generator(1))
    {'_target_': 'startorch.example.tabular.Friedman1Regression', 'feature_size': ..., 'noise_std': ...}

    ```
    """
    if isinstance(template, dict):
        if _SAMPLE_KEY in template:
            return _sample_value(template, rng=rng)
        streams = _split_containers(rng, {repr(key): value for key, value in template.items()})
        return {
            key: sample_recipe(value, rng=streams.get(repr(key), rng))
            for key, value in template.items()
        }
    if isinstance(template, (list, tuple)):
        streams = _split_containers(rng, {str(i): item for i, item in enumerate(template)})
        return type(template)(
            sample_recipe(item, rng=streams.get(str(i), rng)) for i, item in enumerate(template)
        )
    return template


def _split_containers(
    rng: torch.Generator | None, children: dict[str, Any]
) -> dict[str, torch.Generator]:
    r"""Make the random streams of the children that can have random
    values.

    Args:
        rng: An optional random number generator.
        children: The children of a container, by name.

    Returns:
        The random number generator of each child that is a dictionary,
            a list or a tuple. The other children draw nothing.
    """
    names = [name for name, child in children.items() if isinstance(child, (dict, list, tuple))]
    return split(rng, names)


def _sample_value(spec: dict[str, Any], *, rng: torch.Generator | None) -> Any:
    r"""Sample the value of a dictionary with the key ``_sample_``.

    Args:
        spec: The description of the random value.
        rng: An optional random number generator.

    Returns:
        The value.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if the kind or an argument is invalid.
    """
    kind = spec[_SAMPLE_KEY]
    if kind not in _ARGUMENTS:
        msg = f"Unknown kind of random value: {kind!r} (the kinds are {sorted(_ARGUMENTS)})"
        raise ValueError(msg)
    received = set(spec) - {_SAMPLE_KEY}
    if received != _ARGUMENTS[kind]:
        msg = (
            f"A {kind!r} value needs the keys {sorted(_ARGUMENTS[kind])} "
            f"(received {sorted(received, key=str)})"
        )
        raise ValueError(msg)
    device = get_device(rng)
    if kind == "choice":
        values = spec["values"]
        if not isinstance(values, (list, tuple)):
            msg = f"`values` has to be a list or a tuple (received {type(values).__name__})"
            raise TypeError(msg)
        if not values:
            msg = "`values` cannot be empty"
            raise ValueError(msg)
        streams = split(rng, ["index", "value"])
        index = torch.randint(len(values), (1,), generator=streams["index"], device=device)
        return sample_recipe(values[int(index.item())], rng=streams["value"])
    low, high = spec["low"], spec["high"]
    validate = validate_int if kind == "int" else validate_finite
    validate(low, name="low")
    validate(high, name="high")
    if low > high:
        msg = f"`low` has to be lower or equal to `high` (received {low} and {high})"
        raise ValueError(msg)
    if kind == "int":
        return int(torch.randint(low, high + 1, (1,), generator=rng, device=device).item())
    uniform = torch.rand(1, generator=rng, device=device).item()
    if kind == "uniform":
        validate_finite(high - low, name="high - low")
        return low + uniform * (high - low)
    if low <= 0:
        msg = f"`low` has to be greater than 0 for a log-uniform value (received {low})"
        raise ValueError(msg)
    return math.exp(math.log(low) + uniform * (math.log(high) - math.log(low)))

r"""Contain the model, a graph of named random variables."""

from __future__ import annotations

__all__ = ["MASK", "Model"]

import heapq
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import (
    validate_int,
    validate_isinstance,
    validate_not_empty,
    validate_range,
)
from typing_extensions import override

from startorch.core.component import Component
from startorch.core.expr import (
    Expr,
    Ref,
    as_expr,
    check_length,
    evaluate,
    infer_tree,
    make_context,
    unwrap,
)
from startorch.utils.mask import make_mask

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Context
    from startorch.core.stream import Stream
    from startorch.core.var import Schema, Var


# the key of the padding mask in a batch
MASK = "mask"


class Model(Component):
    r"""Implement a graph of named random variables.

    Each variable is an expression, which can read other variables by
    their names. The variables are sampled so that a variable comes
    after the ones that it reads. Each variable has its own random
    stream, named by its name, so adding, removing or reordering the
    variables does not change the values of the others.

    Args:
        variables: The variables by name: expressions, their
            configurations, names of other variables, numbers or
            tensors.
        outputs: The variables to return, in this order. ``None`` means
            all the variables, in the order of ``variables``.

    Raises:
        TypeError: if ``variables`` is not a mapping, a name is not a
            string, a value does not give an expression, ``outputs`` is
            not a list or a tuple, or an expression does not support the
            kind of its inputs.
        ValueError: if there is no variable, a name is unknown, the
            variables have a cycle, an output is repeated or an
            expression does not support its inputs.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> model = Model(
    ...     {
    ...         "x": Normal(shape=(8,)),
    ...         "scale": 0.5,
    ...         "y": Normal(mean="x", std="scale"),
    ...     },
    ...     outputs=["x", "y"],
    ... )
    >>> batch = model.sample(128, rng=1)
    >>> {key: tuple(value.shape) for key, value in batch.items()}
    {'x': (128, 8), 'y': (128, 8)}

    ```
    """

    def __init__(
        self,
        variables: Mapping[str, object],
        *,
        outputs: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        validate_isinstance(variables, Mapping, name="variables")
        validate_not_empty(variables, name="variables")
        for name in variables:
            validate_isinstance(name, str, name="name")
        self._variables = {name: as_expr(value) for name, value in variables.items()}
        self._outputs = None if outputs is None else _validate_outputs(outputs, self._variables)
        self._order = _sort_variables(self._variables)
        self._descriptions, schema = _describe(self._variables, self._order)
        self._time = any(var.time for var in schema.values())
        self._schema = {name: schema[name] for name in self._outputs or self._variables}

    def __getstate__(self) -> dict[str, Any]:
        # the descriptions are keyed by the identity of the expressions,
        # which a copy does not keep
        return {**self.__dict__, "_descriptions": {}}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._descriptions, _ = _describe(self._variables, self._order)

    @property
    def has_time(self) -> bool:
        r"""``True`` if a variable has a time axis, so ``sample`` needs a
        ``length``."""
        return self._time

    @property
    def schema(self) -> Schema:
        r"""The description of each output."""
        return dict(self._schema)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        outputs = None if self._outputs is None else list(self._outputs)
        return {"variables": unwrap(self._variables), "outputs": outputs}

    def sample(
        self,
        num_examples: int,
        *,
        length: int | None = None,
        min_length: int | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        r"""Sample the variables.

        Args:
            num_examples: The number of examples, at least 0.
            length: The number of time steps, at least 0. It is required
                if, and only if, a variable has a time axis.
            min_length: If given, the length of each example is drawn
                uniformly in ``[min_length, length]``. The batch then has
                a ``'mask'`` of shape ``(num_examples, length)``, ``True``
                on the real steps, and the padded steps of the values
                with a time axis are 0.
            rng: The source of randomness, see ``Stream.from_rng``.
            device: The device of the values. ``None`` means the device
                of ``rng`` if it is a ``torch.Generator``, otherwise the
                default device of ``torch``.

        Returns:
            A new tensor of shape ``(num_examples, *event)``, or
                ``(num_examples, length, *event)``, for each output.

        Raises:
            TypeError: if ``num_examples``, ``length`` or
                ``min_length`` is not an integer or ``rng`` is not a
                source of randomness.
            ValueError: if ``num_examples`` or ``length`` is negative,
                ``length`` does not match the time axis, ``min_length``
                is not in ``[0, length]`` or is given to a model with a
                variable named ``'mask'``, or a parameter is not valid.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Uniform
        >>> Model({"x": Uniform()}).sample(3, rng=1)
        {'x': tensor([...])}

        ```
        """
        context = make_context(num_examples, length=length, rng=rng, device=device)
        check_length(length, self._time)
        if min_length is not None:
            context = replace(context, mask=self._sample_mask(min_length, context))
        values: dict[str, torch.Tensor] = {}
        for name in self._order:
            expr = self._variables[name]
            value, _ = evaluate(
                expr,
                values,
                self._descriptions[name],
                context=context,
                stream=context.stream.child(name),
            )
            # a variable that is another variable has its own tensor
            values[name] = value.clone() if isinstance(expr, Ref) else value
        batch = {name: values[name] for name in self._schema}
        if context.mask is None:
            return batch
        for name, var in self._schema.items():
            if var.time:
                value = batch[name]
                padding = ~context.mask.view(*context.mask.shape, *[1] * (value.ndim - 2))
                batch[name] = value.masked_fill(padding, 0)
        batch[MASK] = context.mask
        return batch

    def _sample_mask(self, min_length: int, context: Context) -> torch.Tensor:
        r"""Draw the length of each example and make the padding mask.

        Args:
            min_length: The minimum length.
            context: The context of the call.

        Returns:
            The mask of shape ``(num_examples, length)``.

        Raises:
            TypeError: if ``min_length`` is not an integer.
            ValueError: if the model has no time axis or has a variable
                named ``'mask'``, or ``min_length`` is not in
                ``[0, length]``.
        """
        validate_int(min_length, name="min_length")
        length = context.length
        if not self._time or length is None:
            msg = "`min_length` cannot be given: no variable has a time axis"
            raise ValueError(msg)
        validate_range(min_length, 0, length, name="min_length")
        if MASK in self._variables:
            msg = f"`min_length` adds {MASK!r} to the batch, which is already a variable"
            raise ValueError(msg)
        lengths = torch.randint(
            min_length,
            length + 1,
            (context.num_examples,),
            generator=context.stream.child(MASK).torch(context.device),
            device=context.device,
        )
        return make_mask(lengths, length)


def _describe(
    variables: Mapping[str, Expr], order: Sequence[str]
) -> tuple[dict[str, dict[int, Var]], dict[str, Var]]:
    r"""Describe the expressions of the variables.

    Args:
        variables: The expression of each variable.
        order: The names of the variables, each one after the ones it
            reads.

    Returns:
        The description of each expression of each variable, see
            ``infer_tree``, and the description of each variable.

    Raises:
        TypeError: if a kind is not supported.
        ValueError: if a shape is not supported.
    """
    descriptions: dict[str, dict[int, Var]] = {}
    schema: dict[str, Var] = {}
    for name in order:
        expr = variables[name]
        descriptions[name] = infer_tree(expr, schema)
        schema[name] = descriptions[name][id(expr)]
    return descriptions, schema


def _validate_outputs(outputs: Sequence[str], variables: Mapping[str, Expr]) -> tuple[str, ...]:
    r"""Check the variables that a model returns.

    Args:
        outputs: The names to return.
        variables: The variables of the model.

    Returns:
        The names.

    Raises:
        TypeError: if ``outputs`` is not a list or a tuple.
        ValueError: if a name is unknown or repeated, or there is none.
    """
    validate_isinstance(outputs, (list, tuple), name="outputs")
    validate_not_empty(outputs, name="outputs")
    unknown = [name for name in outputs if name not in variables]
    if unknown:
        msg = f"Unknown outputs: {unknown}. The variables are {list(variables)}"
        raise ValueError(msg)
    if len(set(outputs)) != len(outputs):
        msg = f"The `outputs` have to be different (received {list(outputs)})"
        raise ValueError(msg)
    return tuple(outputs)


def _find_references(expr: Expr) -> list[str]:
    r"""Find the variables that a tree of expressions reads.

    Args:
        expr: The root of the tree.

    Returns:
        The names, which can be repeated.
    """
    if type(expr) is Ref:
        return [expr.name]
    return [name for child in expr.inputs.values() for name in _find_references(child)]


def _sort_variables(variables: Mapping[str, Expr]) -> list[str]:
    r"""Sort the variables so that a variable comes after the ones that
    it reads.

    Among the variables that can be sampled, the one that comes first in
    ``variables`` comes first.

    Args:
        variables: The variables by name.

    Returns:
        The sorted names.

    Raises:
        ValueError: if a variable reads an unknown name, or the
            variables have a cycle.
    """
    names = list(variables)
    positions = {name: i for i, name in enumerate(names)}
    waiting: dict[str, set[str]] = {}
    readers: dict[str, list[str]] = {name: [] for name in names}
    for name, expr in variables.items():
        references = dict.fromkeys(_find_references(expr))
        for reference in references:
            if reference not in variables:
                msg = f"{name!r} reads {reference!r}, which is not a variable of the model"
                raise ValueError(msg)
            readers[reference].append(name)
        waiting[name] = set(references)
    ready = [positions[name] for name, references in waiting.items() if not references]
    heapq.heapify(ready)
    order = []
    while ready:
        name = names[heapq.heappop(ready)]
        order.append(name)
        for reader in readers[name]:
            waiting[reader].discard(name)
            if not waiting[reader]:
                heapq.heappush(ready, positions[reader])
    if len(order) != len(variables):
        cycle = sorted(set(variables) - set(order))
        msg = f"The variables have a cycle. The ones that cannot be sorted are {cycle}"
        raise ValueError(msg)
    return order

r"""Contain the model, a graph of named random variables."""

from __future__ import annotations

__all__ = ["MASK", "Model", "check_min_length"]

import heapq
import math
import numbers
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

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
    Constant,
    Expr,
    Ref,
    as_expr,
    check_in_categories,
    check_length,
    check_value,
    evaluate,
    infer_tree,
    make_context,
    unwrap,
)
from startorch.core.law import Law
from startorch.core.stream import Stream
from startorch.core.var import kind_of
from startorch.utils.mask import make_mask
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from startorch.core.expr import Context
    from startorch.core.var import Schema, Var


# the method ``_NoDraw.torch`` hides the module in its annotations
_Device = torch.device
_Generator = torch.Generator

# the key of the padding mask in a batch
MASK = "mask"
# separates the name of a variable and the number of an update in a stream name
SEPARATOR = "@"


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
        updates: The successive updates of the variables, see
            ``update``.

    Raises:
        TypeError: if ``variables`` or an update is not a mapping,
            ``updates`` is not a list or a tuple, a name is not a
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
        updates: Sequence[Mapping[str, object]] | None = None,
    ) -> None:
        super().__init__()
        validate_isinstance(variables, Mapping, name="variables")
        validate_not_empty(variables, name="variables")
        if updates is not None:
            validate_isinstance(updates, (list, tuple), name="updates")
        for name in updates or ():
            validate_isinstance(name, Mapping, name="update")
        for name in [*variables, *(name for update in updates or () for name in update)]:
            validate_isinstance(name, str, name="name")
            if SEPARATOR in name:
                msg = f"A name cannot contain {SEPARATOR!r} (received {name!r})"
                raise ValueError(msg)
        self._variables = {name: as_expr(value) for name, value in variables.items()}
        self._updates = tuple(
            {name: as_expr(value) for name, value in update.items()} for update in updates or ()
        )
        self._nodes, self._current = _build_nodes(self._variables, self._updates)
        self._outputs = None if outputs is None else _validate_outputs(outputs, self._current)
        self._order = _sort_variables(
            {key: list(node.reads.values()) for key, node in self._nodes.items()}
        )
        self._descriptions, described = _describe(self._nodes, self._order)
        self._full_schema = {name: described[key] for name, key in self._current.items()}
        self._time = any(var.time for var in described.values())
        self._schema = {
            name: self._full_schema[name] for name in self._outputs or self._full_schema
        }

    def __getstate__(self) -> dict[str, Any]:
        # the descriptions are keyed by the identity of the expressions,
        # which a copy does not keep
        return {**self.__dict__, "_descriptions": {}}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._descriptions, _ = _describe(self._nodes, self._order)

    @property
    def has_time(self) -> bool:
        r"""``True`` if a variable has a time axis, so ``sample`` needs a
        ``length``."""
        return self._time

    @property
    def variable_names(self) -> tuple[str, ...]:
        r"""The names of the variables, the latent ones included."""
        return tuple(self._current)

    @property
    def schema(self) -> Schema:
        r"""The description of each output."""
        return dict(self._schema)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        outputs = None if self._outputs is None else list(self._outputs)
        updates = [unwrap(update) for update in self._updates] or None
        return {"variables": unwrap(self._variables), "outputs": outputs, "updates": updates}

    def sample(
        self,
        num_examples: int,
        *,
        length: int | None = None,
        min_length: int | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
        keep: str = "outputs",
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
            keep: ``'outputs'`` to return the outputs, ``'all'`` to
                return all the variables, the latent ones included.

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
                variable named ``'mask'``, ``keep`` is unknown, or a
                parameter is not valid.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Uniform
        >>> Model({"x": Uniform()}).sample(3, rng=1)
        {'x': tensor([...])}

        ```
        """
        if keep not in ("outputs", "all"):
            msg = f"`keep` has to be 'outputs' or 'all' (received {keep!r})"
            raise ValueError(msg)
        context = make_context(num_examples, length=length, rng=rng, device=device)
        check_length(length, self._time)
        if min_length is not None:
            context = replace(context, mask=self._sample_mask(min_length, context))
        values: dict[str, torch.Tensor] = {}
        for key in self._order:
            node = self._nodes[key]
            value, _ = evaluate(
                node.expr,
                {name: values[source] for name, source in node.reads.items()},
                self._descriptions[key],
                context=context,
                stream=context.stream.child(key),
            )
            # a variable that is another variable has its own tensor
            values[key] = value.clone() if isinstance(node.expr, Ref) else value
        names = self._schema if keep == "outputs" else self._full_schema
        batch = {name: values[self._current[name]] for name in names}
        if context.mask is None:
            return batch
        for name, value in batch.items():
            if self._full_schema[name].time:
                padding = ~context.mask.view(*context.mask.shape, *[1] * (value.ndim - 2))
                batch[name] = value.masked_fill(padding, 0)
        batch[MASK] = context.mask
        return batch

    def do(self, **values: object) -> Model:
        r"""Make the model of an intervention: the variables are set, so
        they do not depend on what they were reading.

        With the same ``rng``, the two models share the noise of all the
        other variables, so they give paired counterfactual data.

        Args:
            **values: The value of each intervened variable: a number or
                a tensor, broadcast to its event shape and used for all
                the steps, or an expression, a configuration or the name
                of a variable, with the same kind, event shape and time
                axis. A variable with categories keeps them: a value has
                to be one of them, and an expression cannot have more.

        Returns:
            The new model. The updates of the intervened variables are
                removed.

        Raises:
            TypeError: if the kind of a value is not the one of its
                variable.
            ValueError: if there is no value, a variable is unknown, a
                value does not fit in its variable, is not one of its
                categories or the variables have a cycle.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Normal
        >>> model = Model({"x": Normal(), "y": Normal(mean="x", std=0.1)})
        >>> model.do(x=1.0).sample(2, rng=1)["x"]
        tensor([1., 1.])

        ```
        """
        validate_not_empty(values, name="values")
        self._check_names(values)
        variables: dict[str, object] = dict(self._variables)
        for name, value in values.items():
            variables[name] = _make_intervention(value, self._full_schema[name], name)
        updates = [
            {name: expr for name, expr in update.items() if name not in values}
            for update in self._updates
        ]
        # a variable created by an update is now a variable of the model
        model = Model(variables, outputs=self._outputs, updates=updates or None)
        for name in values:
            var, previous = model._full_schema[name], self._full_schema[name]
            if (var.kind, var.shape, var.time) != (previous.kind, previous.shape, previous.time):
                msg = (
                    f"The intervention on {name!r} has to keep its kind, event shape and time "
                    f"axis (received {var} for {previous})"
                )
                raise ValueError(msg)
            if previous.categories is not None and (
                var.categories is None or var.categories > previous.categories
            ):
                msg = (
                    f"The intervention on {name!r} can have at most {previous.categories} "
                    f"categories (received {var})"
                )
                raise ValueError(msg)
        return model

    def update(self, **variables: object) -> Model:
        r"""Make a model whose variables are changed after they are
        computed, as in a corruption or a distribution shift.

        In the new expressions, the name of a variable reads its value
        before this update. The variables that read an updated variable
        see its new value. A new name adds a variable.

        Args:
            **variables: The new expression of each variable.

        Returns:
            The new model.

        Raises:
            TypeError: if a kind is not supported.
            ValueError: if there is no variable, an expression reads an
                unknown name, a shape is not supported or the variables
                have a cycle.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Uniform
        >>> from startorch.ops import Quantize
        >>> model = Model({"x": Uniform(shape=(3,))})
        >>> model.update(x=Quantize(step=0.5)("x")).sample(2, rng=1)["x"].shape
        torch.Size([2, 3])

        ```
        """
        validate_not_empty(variables, name="variables")
        outputs = self._outputs
        if outputs is not None:
            outputs = (*outputs, *(name for name in variables if name not in self._current))
        return Model(self._variables, outputs=outputs, updates=[*self._updates, variables])

    def log_prob(self, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        r"""Compute the log density of examples.

        It is the sum of the log densities of the variables that are
        laws. A deterministic variable adds nothing, and it is computed
        if it is not given. The padded steps of a batch with a ``'mask'``
        are ignored. In a model with a variable named ``'mask'``, it is
        the value of this variable, not a padding mask.

        Args:
            values: The values of the variables, as given by ``sample``
                with ``keep='all'``.

        Returns:
            The log density of each example, of shape
                ``(num_examples,)``.

        Raises:
            TypeError: if ``values`` is not a mapping, a value is not a
                tensor or has not the kind of its variable, or the mask is
                not boolean.
            ValueError: if there is no value, a name is unknown, the
                value of a random variable is missing, a value has not
                the shape of its variable, the mask has not the shape
                ``(num_examples, length)`` or is given to a model without
                time axis, or a parameter is not valid.
            NotImplementedError: if the model has updates, a variable is
                random but is not a law, such as a process, or a law or one
                of its parameters has no density.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Normal
        >>> model = Model({"x": Normal(), "y": Normal(mean="x", std=0.1)})
        >>> model.log_prob(model.sample(3, rng=1, keep="all")).shape
        torch.Size([3])

        ```
        """
        if any(self._updates):
            msg = "A model with updates has no density"
            raise NotImplementedError(msg)
        validate_isinstance(values, Mapping, name="values")
        given = dict(values)
        # a model can have a variable of this name, which is then not the padding mask
        mask = None if MASK in self._current else given.pop(MASK, None)
        validate_not_empty(given, name="values")
        self._check_names(given)
        for name, value in given.items():
            validate_isinstance(value, torch.Tensor, name=name)
            var = self._full_schema[name]
            if value.ndim != 1 + var.time + len(var.shape):
                msg = (
                    f"The value of {name!r} has to have {1 + var.time + len(var.shape)} "
                    f"dimension(s) (received the shape {tuple(value.shape)})"
                )
                raise ValueError(msg)
        first = next(iter(given.values()))
        lengths = [value.shape[1] for name, value in given.items() if self._full_schema[name].time]
        if self._time and not lengths:
            msg = "The value of a variable with a time axis is missing"
            raise ValueError(msg)
        context = make_context(
            first.shape[0], length=lengths[0] if lengths else None, rng=0, device=first.device
        )
        if mask is not None:
            _check_mask(mask, context)
        context = replace(context, stream=_NoDraw(), mask=mask)
        total = torch.zeros(context.num_examples, device=context.device)
        known: dict[str, torch.Tensor] = {}
        for name in self._order:
            node, var = self._nodes[name], self._full_schema[name]
            env = {key: known[source] for key, source in node.reads.items()}
            if name not in given:
                known[name] = self._compute_deterministic(name, node.expr, env, context)
                continue
            value = known[name] = given[name]
            check_value(value, var, context, node.expr)
            if not isinstance(node.expr, Law):
                # raises if the variable is random, so it has no density
                self._compute_deterministic(name, node.expr, env, context)
                continue
            total = total + self._log_density(node.expr, name, value, env, context)
        return total

    def _check_names(self, names: Iterable[str]) -> None:
        r"""Check that names are variables of the model.

        Args:
            names: The names.

        Raises:
            ValueError: if a name is unknown.
        """
        unknown = [name for name in names if name not in self._current]
        if unknown:
            msg = f"Unknown variables: {unknown}. The variables are {list(self._current)}"
            raise ValueError(msg)

    def _compute_deterministic(
        self, name: str, expr: Expr, env: Mapping[str, torch.Tensor], context: Context
    ) -> torch.Tensor:
        r"""Compute the value of a variable that draws no random number.

        Args:
            name: The name of the variable.
            expr: Its expression.
            env: The values of the variables that it reads.
            context: The context, whose stream cannot draw.

        Returns:
            The value.

        Raises:
            ValueError: if the variable is a law, whose value is missing.
            NotImplementedError: if the variable is random but is not a
                law, so it has no density.
        """
        try:
            value, _ = evaluate(
                expr, env, self._descriptions[name], context=context, stream=context.stream
            )
        except _DrawError as exc:
            if not isinstance(expr, Law):
                msg = f"{name!r} has no density: it is random and is not a law"
                raise NotImplementedError(msg) from exc
            msg = f"`log_prob` cannot compute {name!r}: give its value, see `sample(keep='all')`"
            raise ValueError(msg) from exc
        return value

    def _log_density(
        self,
        law: Law,
        name: str,
        value: torch.Tensor,
        env: Mapping[str, torch.Tensor],
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the log density of a variable that is a law.

        Args:
            law: The expression of the variable.
            name: The name of the variable.
            value: Its value.
            env: The values of the variables that it reads.
            context: The context, whose stream cannot draw.

        Returns:
            The log density of each example.

        Raises:
            ValueError: if a parameter is not valid.
            NotImplementedError: if the law has no density or a parameter
                is random.
        """
        descriptions = self._descriptions[name]
        parameters, variables = {}, {}
        for key, child in law.inputs.items():
            try:
                parameters[key], variables[key] = evaluate(
                    child, env, descriptions, context=context, stream=context.stream
                )
            except _DrawError as exc:
                msg = (
                    f"{name!r} has no density: its parameter {key!r} is random and is not a "
                    "variable of the model"
                )
                raise NotImplementedError(msg) from exc
        var = self._full_schema[name]
        if not var.time:
            context = replace(context, length=None, mask=None)
        density = law.log_density(value, parameters, variables, context=context)
        if var.time and context.mask is not None:
            padding = ~context.mask.view(*context.mask.shape, *[1] * (density.ndim - 2))
            density = density.masked_fill(padding, 0)
        return density.reshape(context.num_examples, math.prod(density.shape[1:])).sum(dim=1)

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
        length = check_min_length(min_length, context.length, self.variable_names)
        lengths = torch.randint(
            min_length,
            length + 1,
            (context.num_examples,),
            generator=context.stream.child(MASK).torch(context.device),
            device=context.device,
        )
        return make_mask(lengths, length)


def check_min_length(min_length: int, length: int | None, names: Iterable[str]) -> int:
    r"""Check the minimum length of the sequences of a model.

    Args:
        min_length: The minimum length.
        length: The number of time steps, or ``None`` if no variable has
            a time axis.
        names: The names of the variables of the model.

    Returns:
        The number of time steps.

    Raises:
        TypeError: if ``min_length`` is not an integer.
        ValueError: if there is no time axis, a variable is named
            ``'mask'`` or ``min_length`` is not in ``[0, length]``.

    Example usage:

    ```pycon

    >>> from startorch.core.model import check_min_length
    >>> check_min_length(2, length=5, names=["value"])
    5

    ```
    """
    validate_int(min_length, name="min_length")
    if length is None:
        msg = "`min_length` cannot be given: no variable has a time axis"
        raise ValueError(msg)
    validate_range(min_length, 0, length, name="min_length")
    if MASK in names:
        msg = f"`min_length` adds {MASK!r} to the batch, which is already a variable"
        raise ValueError(msg)
    return length


class _Node(NamedTuple):
    r"""Describe one version of a variable.

    Args:
        expr: The expression.
        reads: For each name that the expression reads, the key of the
            version that it reads.
    """

    expr: Expr
    reads: dict[str, str]


class _DrawError(Exception):
    r"""Raised when a stream that cannot draw is asked for a
    generator."""


class _NoDraw(Stream):
    r"""Implement a stream that cannot draw random numbers, to compute
    the deterministic values."""

    def __init__(self) -> None:
        super().__init__(0)

    @override
    def child(self, name: str) -> Stream:
        return self

    @override
    def torch(self, device: _Device | str) -> _Generator:
        msg = "The value is random"
        raise _DrawError(msg)


def _build_nodes(
    variables: Mapping[str, Expr], updates: Sequence[Mapping[str, Expr]]
) -> tuple[dict[str, _Node], dict[str, str]]:
    r"""Find the versions of the variables and what each one reads.

    The version of a variable is keyed by its name, and the one of its
    update ``i`` by ``name@i``.

    Args:
        variables: The expression of each variable.
        updates: The successive updates.

    Returns:
        The versions by key, and the key of the last version of each
            variable.

    Raises:
        ValueError: if an expression reads an unknown name.
    """

    def read(name: str, expr: Expr, current: Mapping[str, str]) -> _Node:
        r"""Make the node of an expression."""
        reads = {}
        for reference in _find_references(expr):
            if reference not in current:
                msg = f"{name!r} reads {reference!r}, which is not a variable of the model"
                raise ValueError(msg)
            reads[reference] = current[reference]
        return _Node(expr, reads)

    current = {name: name for name in variables}
    updated = {}
    for i, update in enumerate(updates, start=1):
        nodes = {name: read(name, expr, current) for name, expr in update.items()}
        for name, node in nodes.items():
            current[name] = f"{name}{SEPARATOR}{i}"
            updated[current[name]] = node
    # the variables read the last versions
    nodes = {name: read(name, expr, current) for name, expr in variables.items()}
    return nodes | updated, current


def _describe(
    nodes: Mapping[str, _Node], order: Sequence[str]
) -> tuple[dict[str, dict[int, Var]], dict[str, Var]]:
    r"""Describe the expressions of the variables.

    Args:
        nodes: The versions of the variables by key.
        order: The keys, each one after the ones it reads.

    Returns:
        The description of each expression of each version, see
            ``infer_tree``, and the description of each version.

    Raises:
        TypeError: if a kind is not supported.
        ValueError: if a shape is not supported.
    """
    descriptions: dict[str, dict[int, Var]] = {}
    schema: dict[str, Var] = {}
    for key in order:
        node = nodes[key]
        env = {name: schema[source] for name, source in node.reads.items()}
        descriptions[key] = infer_tree(node.expr, env)
        schema[key] = descriptions[key][id(node.expr)]
    return descriptions, schema


def _make_intervention(value: object, var: Var, name: str) -> object:
    r"""Make the expression that sets a variable.

    Args:
        value: A number, a tensor, or what ``as_expr`` accepts.
        var: The description of the variable.
        name: The name of the variable.

    Returns:
        A constant of the shape of the variable for a number or a tensor,
            otherwise ``value``.

    Raises:
        TypeError: if the kind of the value is not the one of the
            variable.
        ValueError: if the value does not fit in the event shape or is
            not one of the categories of the variable.
    """
    if not isinstance(value, (numbers.Real, torch.Tensor)):
        return value
    tensor = to_data_tensor(value)
    kind = kind_of(tensor.dtype)
    if var.kind == "float" and kind != "float":
        tensor = tensor.to(torch.get_default_dtype())
    elif var.kind != kind:
        msg = f"{name!r} has the kind {var.kind!r} (received a value of kind {kind!r})"
        raise TypeError(msg)
    try:
        tensor = tensor.broadcast_to(var.shape)
    except RuntimeError as exc:
        msg = (
            f"A value of shape {tuple(tensor.shape)} does not fit in the event shape "
            f"{var.shape} of {name!r}"
        )
        raise ValueError(msg) from exc
    if var.categories is not None:
        check_in_categories(tensor, var.categories)
    return Constant(tensor, time=var.time, categories=var.categories)


def _check_mask(mask: torch.Tensor, context: Context) -> None:
    r"""Check the padding mask of a batch.

    Args:
        mask: The mask.
        context: The context of the call.

    Raises:
        TypeError: if the mask is not boolean.
        ValueError: if there is no time axis or the mask has not the
            shape ``(num_examples, length)``.
    """
    if mask.dtype != torch.bool:
        msg = f"The {MASK!r} has to be boolean (received {mask.dtype})"
        raise TypeError(msg)
    if context.length is None:
        msg = f"A {MASK!r} is given, but no value has a time axis"
        raise ValueError(msg)
    shape = (context.num_examples, context.length)
    if mask.shape != shape:
        msg = f"The {MASK!r} has to have the shape {shape} (received {tuple(mask.shape)})"
        raise ValueError(msg)


def _validate_outputs(outputs: Sequence[str], variables: Mapping[str, object]) -> tuple[str, ...]:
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


def _sort_variables(references: Mapping[str, Sequence[str]]) -> list[str]:
    r"""Sort the variables so that a variable comes after the ones that
    it reads.

    Among the variables that can be sampled, the one that comes first in
    ``references`` comes first.

    Args:
        references: For each variable, the variables that it reads.

    Returns:
        The sorted names.

    Raises:
        ValueError: if the variables have a cycle.
    """
    names = list(references)
    positions = {name: i for i, name in enumerate(names)}
    waiting = {name: set(read) for name, read in references.items()}
    readers: dict[str, list[str]] = {name: [] for name in names}
    for name, read in waiting.items():
        for reference in read:
            readers[reference].append(name)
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
    if len(order) != len(references):
        cycle = sorted(set(references) - set(order))
        msg = f"The variables have a cycle. The ones that cannot be sorted are {cycle}"
        raise ValueError(msg)
    return order

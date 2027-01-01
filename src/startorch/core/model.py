r"""Contain the model, a graph of named random variables."""

from __future__ import annotations

__all__ = ["MASK", "Model", "check_min_length"]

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
    as_expr,
    check_in_categories,
    check_length,
    check_value,
    make_context,
    unwrap,
)
from startorch.core.graph import find_reads, sort_variables
from startorch.core.law import Law
from startorch.core.plan import Plan, assign_paths, compute_node
from startorch.core.stream import Stream
from startorch.core.var import kind_of
from startorch.utils.mask import make_mask
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from startorch.core.expr import Context
    from startorch.core.var import Schema, Var


# the method ``_NoDraw.torch`` hides the module in its annotations

# the key of the padding mask in a batch
MASK = "mask"
# separates the name of a variable and the number of an update in a stream name
SEPARATOR = "@"
# separates the name of a nested model and the one of its variable
NAMESPACE = "/"


class Model(Component):
    r"""Implement a graph of named random variables.

    Each variable is an expression, which can read other variables by
    their names. The variables are sampled so that a variable comes
    after the ones that it reads. Each variable has its own random
    stream, named by its name, so adding, removing or reordering the
    variables does not change the values of the others.

    An expression object used twice is one value: using the object of a
    variable in another expression reads the variable, and an object
    that is not a variable is drawn once, with the random stream of its
    first use.

    A variable can be a model. Its variables are variables of this model,
    named ``name/variable``, which its expressions read by their short
    name and the other expressions by their full name. ``name`` in
    ``outputs`` means the outputs of the nested model.

    Args:
        variables: The variables by name: expressions, models, their
            configurations, names of other variables, numbers or
            tensors.
        outputs: The variables to return, in this order. ``None`` means
            all the variables, in the order of ``variables``.
        updates: The successive updates of the variables, see
            ``update``.
        interventions: The expressions that replace the ones of
            variables, see ``do``.

    Raises:
        TypeError: if ``variables`` or an update is not a mapping,
            ``updates`` is not a list or a tuple, a name is not a
            string, a value does not give an expression, ``outputs`` is
            not a list or a tuple, or an expression does not support the
            kind of its inputs.
        ValueError: if there is no variable, a name is unknown or
            contains ``'@'`` or, for a variable, ``'/'``, the variables
            have a cycle, an output is repeated or an expression does
            not support its inputs.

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
        interventions: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        validate_isinstance(variables, Mapping, name="variables")
        validate_not_empty(variables, name="variables")
        if updates is not None:
            validate_isinstance(updates, (list, tuple), name="updates")
        for update in updates or ():
            validate_isinstance(update, Mapping, name="update")
        if interventions is not None:
            validate_isinstance(interventions, Mapping, name="interventions")
        for name in variables:
            _check_name(name, NAMESPACE + SEPARATOR)
        # a name of an update or of an intervention can be the one of a nested variable
        for name in [*(n for update in updates or () for n in update), *(interventions or {})]:
            _check_name(name, SEPARATOR)
        self._variables = {name: _as_variable(value) for name, value in variables.items()}
        self._updates = tuple(
            {name: as_expr(value) for name, value in update.items()} for update in updates or ()
        )
        self._interventions = {
            name: as_expr(value) for name, value in (interventions or {}).items()
        }
        flat = _flatten(self)
        graph = _compile(flat)
        self._plan, self._current = graph.plan, graph.current
        self._groups = flat.groups
        self._outputs = None if outputs is None else _validate_outputs(outputs, self._names)
        self._defined = graph.defined
        self._updated = any(flat.updates)
        self._order = graph.order
        self._full_schema = {
            name: self._plan.nodes[index].var for name, index in self._current.items()
        }
        self._time = any(self._plan.nodes[index].var.time for index in graph.versions.values())
        selected = flat.outputs if self._outputs is None else _expand(self._outputs, flat.groups)
        self._selected = tuple(selected)
        self._schema = {name: self._full_schema[name] for name in self._selected}

    @property
    def _names(self) -> dict[str, object]:
        r"""The names that ``outputs`` accepts: the variables and the
        nested models."""
        return {**self._current, **self._groups}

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
        return {
            "variables": unwrap(self._variables),
            "outputs": outputs,
            "updates": updates,
            "interventions": unwrap(self._interventions) or None,
        }

    def sample(
        self,
        num_examples: int | None = None,
        *,
        index: Sequence[int] | torch.Tensor | None = None,
        length: int | None = None,
        min_length: int | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
        keep: str = "outputs",
    ) -> dict[str, torch.Tensor]:
        r"""Sample the variables.

        Args:
            num_examples: The number of examples, at least 0: the
                examples 0 to ``num_examples - 1``.
            index: The index of each example, instead of
                ``num_examples``, such as ``range(64, 128)``. The values
                of an example only depend on its index, the model and
                ``rng``.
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
        context = make_context(num_examples, index=index, length=length, rng=rng, device=device)
        check_length(length, self._time)
        if min_length is not None:
            context = replace(context, mask=self._sample_mask(min_length, context))
        values = self._plan.bind(context, context.stream)({})
        names = self._selected if keep == "outputs" else self._full_schema
        batch, seen = {}, set()
        for name in names:
            value = values[self._current[name]]
            # two variables that are one value have their own tensors
            batch[name] = value.clone() if id(value) in seen else value
            seen.add(id(value))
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
        interventions: dict[str, object] = dict(self._interventions)
        for name, value in values.items():
            interventions[name] = _make_intervention(value, self._full_schema[name], name)
        updates = [
            {name: expr for name, expr in update.items() if name not in values}
            for update in self._updates
        ]
        model = Model(
            self._variables,
            outputs=self._outputs,
            updates=updates or None,
            interventions=interventions,
        )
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
        return Model(
            self._variables,
            outputs=outputs,
            updates=[*self._updates, variables],
            interventions=self._interventions or None,
        )

    def log_prob(self, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        r"""Compute the log density of examples.

        It is the sum of the log densities of the variables that are
        laws or mixtures. A mixture sums out its index if it is random and
        is not a variable: its components have to be laws that nothing else reads.
        A deterministic variable adds nothing, and it is computed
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
        if self._updated:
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
        known: dict[int, torch.Tensor] = {}
        for name in self._order:
            index = self._current[name]
            node, var = self._plan.nodes[index], self._full_schema[name]
            # a variable that only reads another one has no node of its own
            own = self._defined[name]
            if name not in given:
                self._compute_deterministic(name, index, known, context)
                continue
            value = given[name]
            check_value(value, var, context, node.expr)
            if not own or not _has_density(node.expr):
                # raises if the variable is random, so it has no density
                self._compute_deterministic(name, index, dict(known), context)
                known[index] = value if own else known.get(index, value)
                continue
            known[index] = value
            density = self._log_density(name, index, value=value, known=known, context=context)
            total = total + density.reshape(len(total), math.prod(density.shape[1:])).sum(dim=1)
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
        self, name: str, index: int, known: dict[int, torch.Tensor], context: Context
    ) -> torch.Tensor:
        r"""Compute the value of a node that draws no random number, from
        the given values.

        Args:
            name: The name of the variable that needs the value.
            index: The index of the node.
            known: The values of nodes, by index. The computed ones are
                added.
            context: The context, whose stream cannot draw.

        Returns:
            The value.

        Raises:
            ValueError: if the value of a law is missing.
            NotImplementedError: if a node is random but is not a law, so
                it has no density.
        """
        try:
            return self._evaluate(index, known, context)
        except _DrawError as exc:
            if not _has_density(self._plan.nodes[index].expr):
                msg = f"{name!r} has no density: it is random and is not a law"
                raise NotImplementedError(msg) from exc
            msg = f"`log_prob` cannot compute {name!r}: give its value, see `sample(keep='all')`"
            raise ValueError(msg) from exc

    def _evaluate(
        self, index: int, known: dict[int, torch.Tensor], context: Context
    ) -> torch.Tensor:
        r"""Compute the value of a node and of the ones that it reads.

        Args:
            index: The index of the node.
            known: The values of nodes, by index. The computed ones are
                added.
            context: The context of the call.

        Returns:
            The value.
        """
        if index not in known:
            node = self._plan.nodes[index]
            if node.length is not None:
                context = replace(context, length=node.length, mask=None)
            known[index] = compute_node(
                node,
                {name: self._evaluate(i, known, context) for name, i in node.inputs.items()},
                {name: self._plan.nodes[i].var for name, i in node.inputs.items()},
                context=context,
                stream=context.stream,
            )
        return known[index]

    def _log_density(
        self,
        name: str,
        index: int,
        *,
        value: torch.Tensor,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the log density of the value of a node that is a law
        or a selection, such as a mixture.

        Args:
            name: The name of the variable, for the error messages.
            index: The index of the node.
            value: Its value.
            known: The values of nodes, by index.
            context: The context, whose stream cannot draw.

        Returns:
            The log density of each example, of shape
                ``(num_examples,)``, or of each step, of shape
                ``(num_examples, length)``, if the steps are
                independent. The padded steps have a density of 0.

        Raises:
            ValueError: if a parameter is not valid.
            NotImplementedError: if there is no density.
        """
        node = self._plan.nodes[index]
        selection = node.expr.selection
        if selection is not None:
            return self._selection_density(
                name, index, selection, value=value, known=known, context=context
            )
        if not isinstance(node.expr, Law):
            msg = f"{name!r} has no density: a part of it is not a law"
            raise NotImplementedError(msg)
        parameters, variables = {}, {}
        for key, i in node.inputs.items():
            try:
                parameters[key] = self._evaluate(i, known, context)
            except _DrawError as exc:
                msg = (
                    f"{name!r} has no density: its parameter {key!r} is random and is not a "
                    "variable of the model"
                )
                raise NotImplementedError(msg) from exc
            variables[key] = self._plan.nodes[i].var
        if not node.var.time:
            context = replace(context, length=None, mask=None)
        density = node.expr.log_density(value, parameters, variables, context=context)
        leading = value.shape[: 1 + node.var.time]
        density = density.reshape(*leading, math.prod(density.shape[len(leading) :])).sum(dim=-1)
        if node.var.time and context.mask is not None:
            density = density.masked_fill(~context.mask, 0)
        return density

    def _selection_density(
        self,
        name: str,
        index: int,
        selection: tuple[str, tuple[str, ...]],
        *,
        value: torch.Tensor,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the log density of the value of a selection.

        If the selector is given or deterministic, it is the density of
        the selected input. Otherwise, the selector has to be a law, and
        it is summed out.

        Args:
            name: The name of the variable, for the error messages.
            index: The index of the node.
            selection: Its selection, see ``Expr.selection``.
            value: Its value.
            known: The values of nodes, by index.
            context: The context, whose stream cannot draw.

        Returns:
            The log densities, see ``_log_density``.

        Raises:
            ValueError: if the value of the selector is not valid.
            NotImplementedError: if there is no density: an input is not
                a law or is used elsewhere, or does not have the time
                axis of the value.
        """
        node = self._plan.nodes[index]
        selector, names = selection
        components = [node.inputs[key] for key in names]
        for i in components:
            self._check_summed_out(name, i)
            if self._plan.nodes[i].var.time != node.var.time:
                msg = f"{name!r} has no density: a component does not have its time axis"
                raise NotImplementedError(msg)
        densities = torch.stack(
            [
                self._log_density(name, i, value=value, known=known, context=context)
                for i in components
            ]
        )
        selected = node.inputs[selector]
        try:
            choice = self._evaluate(selected, known, context)
        except _DrawError:
            self._check_summed_out(name, selected)
            time = self._plan.nodes[selected].var.time
            if time and densities.ndim == 2:
                msg = f"{name!r} has no density: its components are not independent in time"
                raise NotImplementedError(msg) from None
            if not time and densities.ndim == 3:
                # one choice for all the steps
                densities = densities.sum(dim=2)
            weights = [
                self._log_density(
                    name,
                    selected,
                    value=torch.full(densities.shape[1:], k, device=context.device),
                    known=known,
                    context=context,
                )
                for k in range(len(components))
            ]
            return torch.logsumexp(densities + torch.stack(weights), dim=0)
        if ((choice < 0) | (choice >= len(components))).any():
            msg = f"The selector of {name!r} has to be in [0, {len(components)})"
            raise ValueError(msg)
        if choice.ndim > densities.ndim - 1:
            msg = f"{name!r} has no density: its components are not independent in time"
            raise NotImplementedError(msg)
        if choice.ndim < densities.ndim - 1:
            choice = choice.unsqueeze(1).expand(densities.shape[1:])
        return densities.gather(0, choice.unsqueeze(0)).squeeze(0)

    def _check_summed_out(self, name: str, index: int) -> None:
        r"""Check that the random values of a node can be summed out of
        the density of one variable.

        Args:
            name: The name of the variable, for the error message.
            index: The index of the node.

        Raises:
            NotImplementedError: if the node is a variable of the model
                or is read several times.
        """
        readers = sum(i == index for node in self._plan.nodes for i in node.inputs.values())
        if index in self._current.values() or readers > 1:
            msg = f"{name!r} has no density: a part of it is used elsewhere in the model"
            raise NotImplementedError(msg)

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
        keys = context.keys(context.stream.child(MASK))
        uniform = keys.uniform((context.num_examples,), dtype=torch.float64)
        lengths = (uniform * (length + 1 - min_length)).long() + min_length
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
    def key(self) -> tuple[int, int]:
        msg = "The value is random"
        raise _DrawError(msg)


def _has_density(expr: Expr) -> bool:
    r"""Indicate if an expression can have a density.

    Args:
        expr: The expression.

    Returns:
        ``True`` for a law or a selection, such as a mixture.
    """
    return isinstance(expr, Law) or expr.selection is not None


def _check_name(name: str, reserved: str) -> None:
    r"""Check the name of a variable.

    Args:
        name: The name.
        reserved: The characters that the name cannot contain.

    Raises:
        TypeError: if ``name`` is not a string.
        ValueError: if ``name`` contains a reserved character.
    """
    validate_isinstance(name, str, name="name")
    for character in reserved:
        if character in name:
            msg = f"A name cannot contain {character!r} (received {name!r})"
            raise ValueError(msg)


def _as_variable(value: object) -> Expr | Model:
    r"""Get the expression or the model of a variable.

    Args:
        value: A model, its configuration, or what ``as_expr`` accepts.

    Returns:
        The model or the expression.

    Raises:
        TypeError: if the value gives neither.
    """
    if isinstance(value, dict) and "_target_" in value:
        value = Component.resolve(value)
    return value if isinstance(value, Model) else as_expr(value)


class _Definition(NamedTuple):
    r"""Describe the expression of one version of a variable.

    Args:
        expr: The expression.
        scope: The prefix of the names that the expression reads, such
            as ``'user/'`` for a nested model.
    """

    expr: Expr
    scope: str


class _Flat(NamedTuple):
    r"""Describe a model and its nested models with full names.

    Args:
        variables: The original expression of each variable.
        interventions: The expression of each intervened variable.
        updates: The successive updates.
        outputs: The names that the model returns by default.
        groups: The outputs of each nested model, by its name.
    """

    variables: dict[str, _Definition]
    interventions: dict[str, _Definition]
    updates: list[dict[str, _Definition]]
    outputs: list[str]
    groups: dict[str, list[str]]


def _flatten(model: Model, prefix: str = "") -> _Flat:
    r"""Give the variables of nested models their full names.

    Args:
        model: The model.
        prefix: The prefix of the names of the model.

    Returns:
        The flat description.
    """
    flat = _Flat({}, {}, [], [], {})
    names = []
    for name, value in model._variables.items():
        full = f"{prefix}{name}"
        if not isinstance(value, Model):
            flat.variables[full] = _Definition(value, prefix)
            names.append(full)
            continue
        child = _flatten(value, f"{full}{NAMESPACE}")
        flat.variables.update(child.variables)
        flat.interventions.update(child.interventions)
        flat.updates.extend(child.updates)
        flat.groups.update(child.groups)
        outputs = value._outputs
        selected = (
            child.outputs
            if outputs is None
            else _expand([f"{full}{NAMESPACE}{output}" for output in outputs], child.groups)
        )
        flat.groups[full] = selected
        names.extend(selected)
    for name, expr in model._interventions.items():
        full = f"{prefix}{name}"
        flat.interventions[full] = _Definition(expr, prefix)
        for update in flat.updates:
            update.pop(full, None)
    for update in model._updates:
        flat.updates.append(
            {f"{prefix}{name}": _Definition(expr, prefix) for name, expr in update.items()}
        )
    flat.outputs.extend(names)
    # a variable that only an update or an intervention creates
    created = [*flat.interventions, *(name for update in flat.updates for name in update)]
    flat.outputs.extend(
        name
        for name in dict.fromkeys(created)
        if name not in flat.variables and name not in flat.outputs
    )
    return flat


def _expand(names: Sequence[str], groups: Mapping[str, Sequence[str]]) -> list[str]:
    r"""Replace the names of nested models by their outputs.

    Args:
        names: The names of variables and of nested models.
        groups: The outputs of each nested model.

    Returns:
        The names of variables, without repetition.
    """
    return list(dict.fromkeys(item for name in names for item in groups.get(name, [name])))


class _Graph(NamedTuple):
    r"""Describe the compiled graph of a model.

    Args:
        plan: The plan.
        current: The index of the node of the last version of each
            variable.
        versions: The index of the node of each version, by key: the
            name of the variable, or ``name@i`` for its update ``i``.
        order: The names of the variables, each one after the ones it
            reads.
        defined: For each variable, ``True`` if its node is its own, not
            the one of another variable.
    """

    plan: Plan
    current: dict[str, int]
    versions: dict[str, int]
    order: list[str]
    defined: dict[str, bool]


def _read_versions(
    flat: _Flat,
    base: Mapping[str, _Definition],
    owners: Mapping[str, Mapping[int, str]],
) -> tuple[dict[str, str], dict[str, tuple[_Definition, dict[str, str]]]]:
    r"""Find the versions of the variables and what each one reads.

    Args:
        flat: The variables of the model.
        base: The expression of each variable before the updates, the
            interventions included.
        owners: The variable of each expression object, by scope.

    Returns:
        The key of the last version of each variable, and for each
            version its expression and the version that each of its
            names reads.

    Raises:
        ValueError: if an expression reads an unknown name.
    """
    current = {name: name for name in base}
    # the expression of each version, and the version that each of its names reads
    nodes: dict[str, tuple[_Definition, dict[str, str]]] = {}

    def read(name: str, key: str, item: _Definition, versions: Mapping[str, str]) -> None:
        r"""Find what a version reads."""
        scope = item.scope
        local = name.removeprefix(scope)
        # in an update, the name of the variable is its previous version
        own = local if key == name else ""
        reads = {}
        for reference in find_reads(item.expr, owners.get(scope, {}), name=own):
            full = f"{scope}{reference}"
            if full not in versions:
                msg = f"{name!r} reads {full!r}, which is not a variable of the model"
                raise ValueError(msg)
            reads[reference] = versions[full]
        nodes[key] = (item, reads)

    updated: dict[str, str] = {}
    for i, update in enumerate(flat.updates, start=1):
        keys = {name: f"{name}{SEPARATOR}{i}" for name in update}
        for name, item in update.items():
            read(name, keys[name], item, current)
        current.update(keys)
        updated.update(keys)
    # the variables read the last versions
    for name, item in base.items():
        if name in flat.variables or name in flat.interventions:
            read(name, name, item, current)
        else:
            # only an update creates it: the version is the one of the update
            current[name] = updated[name]

    return current, nodes


def _compile(flat: _Flat) -> _Graph:
    r"""Compile the expressions of a model into a plan.

    The version of a variable is keyed by its name, and the one of its
    update ``i`` by ``name@i``. The random streams are the ones of the
    model without its interventions, so the two share their noise.

    Args:
        flat: The variables of the model.

    Returns:
        The graph.

    Raises:
        TypeError: if a kind is not supported.
        ValueError: if an expression reads an unknown name or does not
            support its inputs, or the variables have a cycle.
    """
    # the variable of each expression object that is the one of a variable
    owners: dict[str, dict[int, str]] = {}
    for name, item in flat.variables.items():
        if item.expr.shareable:
            local = name[len(item.scope) :]
            owners.setdefault(item.scope, {}).setdefault(id(item.expr), local)
    base = {**flat.variables, **flat.interventions}
    for update in flat.updates:
        base.update({name: item for name, item in update.items() if name not in base})
    current, nodes = _read_versions(flat, base, owners)
    keys = [*(name for name in base if name in nodes), *(k for k in nodes if k not in base)]
    order = sort_variables({key: list(nodes[key][1].values()) for key in keys})
    paths = _assign_model_paths(flat, order, nodes)

    plan = Plan()
    versions: dict[str, int] = {}
    defined: dict[str, bool] = {}
    for key in order:
        item, reads = nodes[key]
        inputs = {reference: versions[source] for reference, source in reads.items()}
        aliases = {
            identity: reference
            for identity, reference in owners.get(item.scope, {}).items()
            if reference in inputs
        }
        before = len(plan.nodes)
        # the root is the expression itself, except if it is the one of another
        # variable, or the one of the previous version in an update
        reference = aliases.get(id(item.expr))
        if reference is not None and f"{item.scope}{reference}" != key:
            versions[key] = inputs[reference]
        else:
            versions[key] = plan.add(
                item.expr, inputs=inputs, paths=paths[item.scope], aliases=aliases, scope=item.scope
            )
        defined[key] = versions[key] >= before
    return _Graph(
        plan,
        {name: versions[key] for name, key in current.items()},
        versions,
        [key for key in order if key in current],
        {name: defined[key] for name, key in current.items()},
    )


def _assign_model_paths(
    flat: _Flat, order: Sequence[str], nodes: Mapping[str, tuple[_Definition, dict[str, str]]]
) -> dict[str, dict[int, tuple[str, ...]]]:
    r"""Find the random stream of each expression of a model.

    Args:
        flat: The variables of the model.
        order: The keys of the versions, each one after the ones it
            reads.
        nodes: The expression of each version.

    Returns:
        The streams by scope, then by the ``id`` of the expression.
    """
    paths: dict[str, dict[int, tuple[str, ...]]] = {}

    def root(key: str, item: _Definition) -> tuple[str, ...]:
        r"""Get the stream of a version, and seed the one of its
        expression."""
        path = tuple(key.split(NAMESPACE))
        table = paths.setdefault(item.scope, {})
        if item.expr.shareable:
            table.setdefault(id(item.expr), path)
        return path

    # the original variables first, so the interventions do not change the streams
    originals = [(name, item) for name, item in flat.variables.items()]
    others = [(key, nodes[key][0]) for key in order if key not in flat.variables]
    others += [(name, item) for name, item in flat.interventions.items() if name in flat.variables]
    for group in (originals, others):
        seeds = [(key, item, root(key, item)) for key, item in group]
        for _, item, path in seeds:
            table = paths[item.scope]
            assign_paths(item.expr, table, path=path)
            # a constant or a reference has the stream of its version
            if not item.expr.shareable:
                table[id(item.expr)] = path
    return paths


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

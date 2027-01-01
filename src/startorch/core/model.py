r"""Contain the model, a graph of named random variables."""

from __future__ import annotations

__all__ = ["Model", "Particles", "mask_name", "split_sizes"]

import itertools
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from coola.validation import (
    validate_ge,
    validate_int,
    validate_isinstance,
    validate_not_empty,
    validate_range,
)
from typing_extensions import override

from startorch.core.axes import align_axes
from startorch.core.component import Component
from startorch.core.expr import (
    Constant,
    Expr,
    as_expr,
    check_in_categories,
    check_sizes,
    check_value,
    make_context,
    unwrap,
)
from startorch.core.graph import check_one_value, find_reads, sort_variables
from startorch.core.law import Law
from startorch.core.op import Apply, Op
from startorch.core.plan import (
    NamePath,
    Plan,
    assign_paths,
    compute_node,
    flatten_inputs,
    node_context,
)
from startorch.core.stream import Stream
from startorch.core.var import kind_of
from startorch.utils.mask import make_mask
from startorch.utils.tensor import insert_dims, to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from startorch.core.expr import Context
    from startorch.core.var import Kind, Schema, Var


# the method ``_NoDraw.torch`` hides the module in its annotations

# separates the name of a variable and the number of an update in a stream name
SEPARATOR = "@"
# separates the name of a nested model and the one of its variable
NAMESPACE = "/"


# the largest number of values of the target that ``posterior`` enumerates
_MAX_VALUES = 4096


@dataclass(frozen=True)
class Particles:
    r"""Implement the weighted samples of a model given observed values,
    see ``Model.condition``.

    Args:
        values: The values of all the variables, by name, with one example
            per particle. The observed ones are repeated.
        weights: The weight of each particle, of shape
            ``(num_particles,)``, that sum to 1.
        effective_sample_size: The number of particles of equal weight
            that would give an estimate as precise.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> model = Model({"x": Normal(), "y": Normal(mean="x")})
    >>> particles = model.condition({"y": 2.0}, num_particles=100, rng=1)
    >>> particles.weights.shape
    torch.Size([100])

    ```
    """

    values: dict[str, torch.Tensor]
    weights: torch.Tensor
    effective_sample_size: float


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
    first use. A random expression object cannot be used in two models,
    such as a model and its nested model, or both inside and outside the
    step of a ``Scan``, because it would give two values.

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
        TypeError: if ``variables``, an update or ``interventions``
            is not a mapping, ``updates`` is not a list or a tuple, a name is not a
            string, a value does not give an expression, ``outputs`` is
            not a list or a tuple, or an expression does not support the
            kind of its inputs.
        ValueError: if there is no variable, a name is unknown or
            contains ``'@'`` or, for a variable, ``'/'``, the variables
            have a cycle, an output is repeated, an expression does not
            support its inputs or a random expression object is used in
            two places.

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
        self._order = graph.order
        self._full_schema = {
            name: self._plan.nodes[index].var for name, index in self._current.items()
        }
        self._axes = tuple(
            dict.fromkeys(axis for node in self._plan.nodes for axis in node.var.axes)
        )
        selected = flat.outputs if self._outputs is None else _expand(self._outputs, flat.groups)
        self._selected = tuple(selected)
        self._schema = {name: self._full_schema[name] for name in self._selected}

    @property
    def _names(self) -> dict[str, object]:
        r"""The names that ``outputs`` accepts: the variables and the
        nested models."""
        return {**self._current, **self._groups}

    @property
    def axes(self) -> tuple[str, ...]:
        r"""The names of the axes of the variables, whose sizes
        ``sample`` needs."""
        return self._axes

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
        sizes: Mapping[str, int | tuple[int, int]] | None = None,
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
            sizes: The number of steps of each axis, by name, such as
                ``{"time": 100}``: one for each of ``axes``. With a pair
                ``(min, max)``, the size of each example is drawn
                uniformly in ``[min, max]`` and the axis has ``max``
                steps. The batch then has a ``'<axis>_mask'`` of shape
                ``(num_examples, max)``, ``True`` on the real steps, and
                the padded steps of the values with this axis are 0.
            rng: The source of randomness, see ``Stream.from_rng``.
            device: The device of the values. ``None`` means the device
                of ``rng`` if it is a ``torch.Generator``, otherwise the
                default device of ``torch``.
            keep: ``'outputs'`` to return the outputs, ``'all'`` to
                return all the variables, the latent ones included.

        Returns:
            A new tensor of shape ``(num_examples, *axes, *event)`` for
                each output.

        Raises:
            TypeError: if ``num_examples`` or a size is not an integer,
                ``sizes`` is not a mapping, ``index`` is not a sequence of
                integers or ``rng`` is not a source of randomness.
            ValueError: if both or none of ``num_examples`` and
                ``index`` are given, ``index`` is not 1-dimensional,
                ``num_examples``, an index or a size is negative,
                ``sizes`` are not the ones of the axes, a minimum is
                greater than its maximum or adds a mask named as a
                variable, ``keep`` is unknown, or a parameter is not
                valid.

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
        sizes, minima = split_sizes(sizes, self._axes, self.variable_names)
        context = make_context(num_examples, index=index, sizes=sizes, rng=rng, device=device)
        masks = {axis: self._sample_mask(axis, low, context) for axis, low in minima.items()}
        context = replace(context, masks=masks)
        values = self._plan.bind(context, context.stream)({})
        names = self._selected if keep == "outputs" else self._full_schema
        batch, seen = {}, set()
        for name in names:
            value = values[self._current[name]]
            # two variables that are one value have their own tensors
            batch[name] = value.clone() if id(value) in seen else value
            seen.add(id(value))
        for name, value in batch.items():
            batch[name] = _apply_masks(value, self._full_schema[name].axes, masks)
        batch.update({mask_name(axis): mask for axis, mask in masks.items()})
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
                of a variable, with the same kind, event shape and axes. A
                variable with categories keeps them: a value has to be one
                of them, and an expression cannot have more.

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
            if (var.kind, var.shape, var.axes) != (previous.kind, previous.shape, previous.axes):
                msg = (
                    f"The intervention on {name!r} has to keep its kind, event shape and "
                    f"axes (received {var} for {previous})"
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

    def log_prob(
        self, values: Mapping[str, torch.Tensor], *, names: Sequence[str] | None = None
    ) -> torch.Tensor:
        r"""Compute the log density of examples.

        It is the sum of the log densities of the variables that are
        laws or mixtures, or a law transformed by operations that can be
        inverted, such as ``mean + std * noise``, see ``Op.invert``. A
        mixture sums out its index if it is random and
        is not a variable: its components have to be laws that nothing else reads.
        A deterministic variable adds nothing, and it is computed
        if it is not given. The padded steps of a batch with a
        ``'<axis>_mask'`` are ignored. In a model with a variable of this
        name, it is the value of this variable, not a padding mask.

        Args:
            values: The values of the variables, as given by ``sample``
                with ``keep='all'``.
            names: If given, only the densities of these variables are
                summed, given the values of the other ones. It is the
                log score of an oracle that knows the model and the
                values of the variables that they read.

        Returns:
            The log density of each example, of shape
                ``(num_examples,)``.

        Raises:
            TypeError: if ``values`` is not a mapping, a value is not a
                tensor or has not the kind of its variable, or a mask is
                not boolean.
            ValueError: if there is no value, a name is unknown, the
                value of a random variable is missing, a value has not
                the shape of its variable, a mask has not the shape
                ``(num_examples, size)``, a parameter is not valid, or a
                variable of ``names`` has no value.
            NotImplementedError: if a variable is random but has no
                density, such as a process, or a law or one of its
                parameters has no density.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Normal
        >>> model = Model({"x": Normal(), "y": Normal(mean="x", std=0.1)})
        >>> model.log_prob(model.sample(3, rng=1, keep="all")).shape
        torch.Size([3])

        ```
        """
        given, context = self._read_values(values)
        if names is None:
            return self._log_joint(given, context)
        validate_isinstance(names, (list, tuple), name="names")
        self._check_names(dict.fromkeys(names))
        given = self._split_values(given)
        missing = [name for name in names if name not in given]
        if missing:
            msg = f"The value of {missing[0]!r} is missing"
            raise ValueError(msg)
        return self._log_joint(given, context, names=frozenset(names))

    def resample(
        self,
        name: str,
        values: Mapping[str, torch.Tensor],
        *,
        num_samples: int,
        rng: torch.Generator | Stream | int | None = None,
    ) -> torch.Tensor:
        r"""Draw new values of one variable from its law, given the values
        of the variables that it reads.

        These are the draws of an oracle that knows the model and the
        latent variables of the examples, such as to compute its CRPS
        with ``startorch.utils.scores.crps``.

        Args:
            name: The name of the variable, which has to be a law.
            values: The values of variables, as for ``log_prob``. The
                value of ``name`` is not read.
            num_samples: The number of draws of each example, at least 1.
            rng: The source of randomness, see ``sample``.

        Returns:
            The draws, of shape
                ``(num_samples, num_examples, *axes, *event)``.

        Raises:
            TypeError: if an argument has not the right type.
            ValueError: if a name is unknown, ``num_samples`` is lower
                than 1 or a value that is needed is missing.
            NotImplementedError: if the variable is not a law.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Normal
        >>> model = Model({"x": Normal(), "y": Normal(mean="x", std=0.1)})
        >>> batch = model.sample(3, rng=1, keep="all")
        >>> model.resample("y", batch, num_samples=5, rng=2).shape
        torch.Size([5, 3])

        ```
        """
        validate_isinstance(name, str, name="name")
        self._check_names({name: None})
        validate_int(num_samples, name="num_samples")
        validate_ge(num_samples, 1, name="num_samples")
        node = self._plan.nodes[self._current[name]]
        if not self._defined[name] or not isinstance(node.expr, Law):
            msg = f"{name!r} cannot be drawn alone: it is not a law"
            raise NotImplementedError(msg)
        given, context = self._read_values(values)
        given = self._split_values(given)
        known = {
            self._current[key]: value
            for key, value in given.items()
            if self._defined[key] and key != name
        }
        inputs = {
            key: self._compute_deterministic(name, i, known, context)
            for key, i in node.inputs.items()
        }
        variables = {key: self._plan.nodes[i].var for key, i in node.inputs.items()}
        stream = make_context(1, rng=rng, device=context.device).stream
        context = replace(context, stream=stream)
        return torch.stack(
            [
                compute_node(node, inputs, variables, context=context, stream=stream.child(str(i)))
                for i in range(num_samples)
            ]
        )

    def _read_values(
        self, values: Mapping[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], Context]:
        r"""Check the values of variables, as given to ``log_prob``.

        Args:
            values: The values and the padding masks, by name.

        Returns:
            The values without the masks, and the context to compute
                their densities.

        Raises:
            TypeError: if ``values`` is not a mapping, a value is not a
                tensor or a mask is not boolean.
            ValueError: if there is no value, a name is unknown, or a
                value or a mask has not the right shape.
        """
        validate_isinstance(values, Mapping, name="values")
        given = dict(values)
        # a model can have a variable of this name, which is then not a padding mask
        masks = {
            axis: given.pop(mask_name(axis))
            for axis in self._axes
            if mask_name(axis) in given and mask_name(axis) not in self._current
        }
        validate_not_empty(given, name="values")
        self._check_names(given)
        sizes: dict[str, int] = {}
        for name, value in given.items():
            validate_isinstance(value, torch.Tensor, name=name)
            var = self._full_schema[name]
            ndim = 1 + len(var.axes) + len(var.shape)
            if value.ndim != ndim:
                msg = (
                    f"The value of {name!r} has to have {ndim} dimension(s) "
                    f"(received the shape {tuple(value.shape)})"
                )
                raise ValueError(msg)
            for i, axis in enumerate(var.axes):
                sizes.setdefault(axis, value.shape[1 + i])
        missing = [axis for axis in self._axes if axis not in sizes]
        if missing:
            msg = f"The value of a variable with the axis {missing[0]!r} is missing"
            raise ValueError(msg)
        first = next(iter(given.values()))
        context = make_context(first.shape[0], sizes=sizes, rng=0, device=first.device)
        for axis, mask in masks.items():
            _check_mask(mask, axis, context)
        return given, replace(context, stream=_NoDraw(), masks=masks)

    def _log_joint(
        self,
        given: Mapping[str, torch.Tensor],
        context: Context,
        *,
        needed: frozenset[int] | None = None,
        verify: bool = False,
        names: frozenset[str] | None = None,
    ) -> torch.Tensor:
        r"""Compute the log density of checked values.

        Args:
            given: The values of variables, by name.
            context: The context, whose stream cannot draw.
            needed: The indices of the nodes that cannot be ignored if
                their variable has no value. ``None`` means all of them.
            verify: If ``True``, an example whose value of a
                deterministic variable is not the computed one has a
                density of 0.
            names: The variables whose densities are summed. ``None``
                means all of them.

        Returns:
            The log density of each example.

        Raises:
            TypeError: if a value has not the kind of its variable.
            ValueError: if a needed value is missing or a parameter is
                not valid.
            NotImplementedError: if there is no density.
        """
        given = self._split_values(given)
        total = torch.zeros(context.num_examples, device=context.device)
        known: dict[int, torch.Tensor] = {}
        for name in self._order:
            index = self._current[name]
            node, var = self._plan.nodes[index], self._full_schema[name]
            # a variable that only reads another one has no node of its own
            own = self._defined[name]
            if name not in given:
                if needed is not None and index not in needed:
                    continue
                self._compute_deterministic(name, index, known, context)
                continue
            value = given[name]
            check_value(value, var, context, node.expr)
            deterministic = isinstance(node.expr, Apply) and not self._is_random(
                index, known, context
            )
            if not own or deterministic or not _has_density(node.expr):
                # raises if the variable is random, so it has no density
                computed = self._compute_deterministic(name, index, dict(known), context)
                if verify:
                    total = total.masked_fill(
                        _differs(computed, value, var.axes, context), -torch.inf
                    )
                known[index] = value if own else known.get(index, value)
                continue
            known[index] = value
            if names is not None and name not in names:
                continue
            density = self._log_density(name, index, value=value, known=known, context=context)
            total = total + density.reshape(len(total), math.prod(density.shape[1:])).sum(dim=1)
        return total

    def _split_values(self, given: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        r"""Add the values of the variables that are a part of a given
        value, such as the inputs of a concatenation.

        Args:
            given: The values of variables, by name.

        Returns:
            The given values and the ones found from them.
        """
        values = dict(given)
        names = {index: name for name, index in self._current.items() if self._defined[name]}
        # backwards, so a value that was found can be split too
        for name in reversed(self._order):
            node = self._plan.nodes[self._current[name]]
            if name not in values or not isinstance(node.expr, Apply):
                continue
            inputs = list(node.inputs.values())
            if not all(i in names for i in inputs):
                continue
            shapes = [self._plan.nodes[i].var.shape for i in inputs]
            parts = node.expr.op.split(values[name], shapes)
            if parts is None:
                continue
            for i, part in zip(inputs, parts, strict=True):
                values.setdefault(names[i], _as_kind(part, self._plan.nodes[i].var.kind))
        return values

    def posterior(self, target: str, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        r"""Compute the exact probabilities of the values of a variable
        with categories, given the values of other variables.

        It computes the density of the values for each category of the
        target, and normalizes them. For a target with several
        components, it enumerates all their combinations and gives the
        probabilities of each component. The variables that are not
        given, and that neither the target nor a given variable reads,
        are ignored.

        Args:
            target: The name of the variable, without axes.
            values: The values of the observed variables, by name, as for
                ``log_prob``. A value of ``target`` is ignored.

        Returns:
            The probabilities, of shape
                ``(num_examples, *event, num_categories)``.

        Raises:
            TypeError: if a value is not a tensor or has not the kind of
                its variable.
            ValueError: if the target is unknown, has no categories, axes
                or too many values, the value of a latent variable that
                is needed is missing, or an example has a density of 0
                for all the categories.
            NotImplementedError: if there is no density.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch import Model
        >>> from startorch.laws import Categorical, Normal
        >>> from startorch.ops import Cast
        >>> model = Model({"y": Categorical(torch.ones(2)), "x": 10.0 * Cast("float")("y") + Normal()})
        >>> model.posterior("y", {"x": torch.tensor([0.0, 10.0])})
        tensor([[1.0000e+00, ...],
                [..., 1.0000e+00]])

        ```
        """
        self._check_names([target])
        var = self._full_schema[target]
        if var.categories is None or var.axes:
            msg = f"The target has to have categories and no axes (received {var} for {target!r})"
            raise ValueError(msg)
        size = math.prod(var.shape)
        if var.categories**size > _MAX_VALUES:
            msg = (
                f"{target!r} has too many values to enumerate: {var.categories}**{size} "
                f"(at most {_MAX_VALUES})"
            )
            raise ValueError(msg)
        validate_isinstance(values, Mapping, name="values")
        observed = {name: value for name, value in values.items() if name != target}
        given, context = self._read_values(observed)
        needed = self._find_ancestors([target, *given])
        candidates = list(itertools.product(range(var.categories), repeat=size))
        scores = []
        for candidate in candidates:
            value = torch.tensor(candidate, device=context.device).reshape(var.shape)
            value = value.expand(context.num_examples, *var.shape)
            scores.append(
                self._log_joint({**given, target: value}, context, needed=needed, verify=True)
            )
        joint = torch.stack(scores, dim=1)
        if (joint == -torch.inf).all(dim=1).any():
            msg = f"The values are impossible for every category of {target!r}"
            raise ValueError(msg)
        probabilities = torch.softmax(joint, dim=1)
        # the marginal of each component
        choices = torch.tensor(candidates, device=context.device).reshape(len(candidates), size)
        one_hot = torch.nn.functional.one_hot(choices, var.categories).to(probabilities.dtype)
        marginals = torch.einsum("nc,cik->nik", probabilities, one_hot)
        return marginals.reshape(context.num_examples, *var.shape, var.categories)

    def condition(
        self,
        observed: Mapping[str, object],
        *,
        num_particles: int = 10000,
        sizes: Mapping[str, int] | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
    ) -> Particles:
        r"""Sample the variables given observed values, by likelihood
        weighting.

        The observed variables are set to their values, and each sample
        is weighted by their density given the other variables. This is
        an estimate: check its effective sample size.

        Args:
            observed: The value of each observed variable, by name, of
                shape ``(*axes, *event)``, or broadcastable to it. They
                are the values of one example.
            num_particles: The number of samples, at least 1.
            sizes: The number of steps of each axis, see ``sample``. The
                ones of the axes of the observed variables can be
                omitted.
            rng: The source of randomness, see ``sample``.
            device: The device of the values, see ``sample``.

        Returns:
            The samples and their weights.

        Raises:
            TypeError: if ``observed`` is not a mapping, a value has not
                the kind of its variable or ``num_particles`` is not an
                integer.
            ValueError: if there is no value, a variable is unknown or is
                deterministic, a value does not fit in its variable,
                ``num_particles`` is lower than 1, or the values are
                impossible for all the samples.
            NotImplementedError: if an observed variable has no density.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Normal
        >>> model = Model({"x": Normal(), "y": Normal(mean="x")})
        >>> particles = model.condition({"y": 2.0}, rng=1)
        >>> mean = (particles.weights * particles.values["x"]).sum()
        >>> bool(abs(mean - 1.0) < 0.1)
        True

        ```
        """
        validate_isinstance(observed, Mapping, name="observed")
        validate_not_empty(observed, name="observed")
        self._check_names(observed)
        validate_int(num_particles, name="num_particles")
        validate_ge(num_particles, 1, name="num_particles")
        context, given = self._read_observed(
            observed,
            num_particles=num_particles,
            sizes=sizes,
            rng=rng,
            device=device,
        )
        results = self._plan.bind(context, context.stream)(given)
        values = {name: results[index].clone() for name, index in self._current.items()}
        context = replace(context, stream=_NoDraw())
        log_weights = torch.zeros(num_particles, device=context.device)
        for name in observed:
            index = self._current[name]
            # the values of the other named variables are known
            known = {i: results[i] for i in self._current.values()}
            if isinstance(self._plan.nodes[index].expr, Apply) and not self._is_random(
                index, {i: v for i, v in known.items() if i != index}, context
            ):
                msg = f"Cannot condition on {name!r}: it is deterministic"
                raise ValueError(msg)
            density = self._log_density(
                name, index, value=results[index], known=known, context=context
            )
            log_weights = log_weights + density.reshape(
                num_particles, math.prod(density.shape[1:])
            ).sum(dim=1)
        if (log_weights == -torch.inf).all():
            msg = "The observed values are impossible for all the particles"
            raise ValueError(msg)
        weights = torch.softmax(log_weights, dim=0)
        return Particles(values, weights, (1 / weights.square().sum()).item())

    def _read_observed(
        self,
        observed: Mapping[str, object],
        *,
        num_particles: int,
        sizes: Mapping[str, int] | None,
        rng: torch.Generator | Stream | int | None,
        device: torch.device | str | None,
    ) -> tuple[Context, dict[int, torch.Tensor]]:
        r"""Check the observed values of ``condition``, and repeat them
        for each particle.

        Args:
            observed: The value of each observed variable, by name.
            num_particles: The number of particles.
            sizes: The number of steps of the axes, see ``condition``.
            rng: The source of randomness.
            device: The device of the values.

        Returns:
            The context of the particles, and the observed values, by
                index of their node.

        Raises:
            TypeError: if a value has not the kind of its variable.
            ValueError: if a value does not fit in its variable or a size
                is not valid.
            NotImplementedError: if an observed variable has no density.
        """
        tensors = {name: to_data_tensor(value) for name, value in observed.items()}
        found = dict(sizes or {})
        for name, tensor in tensors.items():
            var = self._full_schema[name]
            if tensor.ndim == len(var.axes) + len(var.shape):
                for axis, size in zip(var.axes, tensor.shape, strict=False):
                    found.setdefault(axis, size)
        lengths, minima = split_sizes(found, self._axes, self.variable_names)
        if minima:
            msg = f"`sizes` of `condition` cannot be ranges (received {sizes})"
            raise ValueError(msg)
        context = make_context(num_particles, sizes=lengths, rng=rng, device=device)
        given = {}
        for name, tensor in tensors.items():
            index, var = self._current[name], self._full_schema[name]
            expr = self._plan.nodes[index].expr
            if not self._defined[name] or not _has_density(expr):
                msg = f"Cannot condition on {name!r}: it is not a law or a transformed law"
                raise NotImplementedError(msg)
            shape = (num_particles, *(context.sizes[axis] for axis in var.axes), *var.shape)
            try:
                repeated = tensor.to(context.device).expand(shape).clone()
            except RuntimeError as exc:
                msg = f"The value of {name!r} does not fit in the shape {shape[1:]}"
                raise ValueError(msg) from exc
            check_value(repeated, var, context, expr)
            given[index] = repeated
        return context, given

    def _find_ancestors(self, names: Iterable[str]) -> frozenset[int]:
        r"""Find the nodes that variables read, directly or not.

        Args:
            names: The names of the variables.

        Returns:
            The indices of their nodes and of the ones that they read.
        """
        found: set[int] = set()
        stack = [self._current[name] for name in names]
        while stack:
            index = stack.pop()
            if index not in found:
                found.add(index)
                stack.extend(self._plan.nodes[index].inputs.values())
        return frozenset(found)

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

    def _is_random(self, index: int, known: dict[int, torch.Tensor], context: Context) -> bool:
        r"""Indicate if a node cannot be computed from the known values.

        Args:
            index: The index of the node.
            known: The values of nodes, by index. They are not changed.
            context: The context, whose stream cannot draw.

        Returns:
            ``True`` if the node needs a draw.
        """
        try:
            self._evaluate(index, dict(known), context)
        except _DrawError:
            return True
        return False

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
            context = node_context(context, node)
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
                ``(num_examples, *axes)``, if the steps are independent.
                The padded steps have a density of 0.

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
        if isinstance(node.expr, Apply):
            return self._transformed_density(
                name, node.expr.op, index, value=value, known=known, context=context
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
        context = node_context(context, node)
        axes = node.var.axes
        if not axes:
            density = node.expr.log_density(value, parameters, variables, context=context)
            return density.reshape(len(value), math.prod(density.shape[1:])).sum(dim=-1)
        # a name that no parameter has
        flat = flatten_inputs(
            {**parameters, "": value},
            {**variables, "": node.var},
            axes=axes,
            axis=node.expr.axis,
            context=context,
        )
        inputs = dict(flat.values)
        inner = inputs.pop("")
        density = node.expr.log_density(
            inner,
            inputs,
            {key: var for key, var in flat.variables.items() if key},
            context=flat.context,
        )
        leading = inner.shape[: 1 + (flat.context.length is not None)]
        density = density.reshape(*leading, math.prod(density.shape[len(leading) :])).sum(dim=-1)
        return _apply_masks(flat.restore(density), axes, context.masks)

    def _transformed_density(
        self,
        name: str,
        op: Op,
        index: int,
        *,
        value: torch.Tensor,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the log density of the value of an operation that is
        a bijection of its only random input.

        Args:
            name: The name of the variable, for the error messages.
            op: The operation.
            index: The index of the node.
            value: Its value.
            known: The values of nodes, by index.
            context: The context, whose stream cannot draw.

        Returns:
            The log densities, see ``_log_density``.

        Raises:
            ValueError: if a parameter is not valid.
            NotImplementedError: if there is no density: the operation
                cannot be inverted, has not one random input, or this
                input is used elsewhere or has another shape.
        """
        node = self._plan.nodes[index]
        keys = list(node.inputs)
        random = [key for key in keys if self._is_random(node.inputs[key], known, context)]
        if len(random) != 1:
            msg = f"{name!r} has no density: an operation has {len(random)} random inputs"
            raise NotImplementedError(msg)
        child = node.inputs[random[0]]
        self._check_summed_out(name, child)
        var, inner = node.var, self._plan.nodes[child].var
        if (inner.kind, inner.shape, inner.axes) != ("float", var.shape, var.axes):
            msg = (
                f"{name!r} has no density: an operation changes the shape or the kind of its "
                f"random input (from {inner} to {var})"
            )
            raise NotImplementedError(msg)
        inputs = []
        for key in keys:
            if key == random[0]:
                inputs.append(None)
                continue
            i = node.inputs[key]
            item = self._evaluate(i, known, context)
            if var.axes:
                item = align_axes(item, self._plan.nodes[i].var.axes, var.axes, context.sizes)
            inputs.append(insert_dims(item, value.ndim))
        inverted = op.invert(value, inputs)
        if inverted is None:
            msg = f"{name!r} has no density: {type(op).__qualname__} cannot be inverted"
            raise NotImplementedError(msg)
        source, log_abs_det = inverted
        density = self._log_density(name, child, value=source, known=known, context=context)
        log_abs_det = log_abs_det.broadcast_to(value.shape)
        dims = tuple(range(density.ndim, log_abs_det.ndim))
        if dims:
            log_abs_det = log_abs_det.sum(dim=dims)
        return density - _apply_masks(log_abs_det, var.axes[: density.ndim - 1], context.masks)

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
        axes = node.var.axes
        for i in components:
            self._check_summed_out(name, i)
            if sorted(self._plan.nodes[i].var.axes) != sorted(axes):
                msg = f"{name!r} has no density: a component does not have its axes"
                raise NotImplementedError(msg)
        densities = []
        for i in components:
            own = self._plan.nodes[i].var.axes
            aligned = value if not axes else align_axes(value, axes, own, context.sizes)
            density = self._log_density(name, i, value=aligned, known=known, context=context)
            if density.ndim > 1:
                density = align_axes(density, own, axes, context.sizes)
            densities.append(density)
        densities = torch.stack(densities)
        # the densities have one value for each step if the components have independent steps
        steps = densities.ndim - 2
        selected = node.inputs[selector]
        choice_axes = self._plan.nodes[selected].var.axes
        try:
            choice = self._evaluate(selected, known, context)
        except _DrawError:
            self._check_summed_out(name, selected)
            if choice_axes and not steps:
                msg = f"{name!r} has no density: its components are not independent along its axes"
                raise NotImplementedError(msg) from None
            return self._summed_density(
                name, selected, densities=densities, axes=axes, known=known, context=context
            )
        if ((choice < 0) | (choice >= len(components))).any():
            msg = f"The selector of {name!r} has to be in [0, {len(components)})"
            raise ValueError(msg)
        if choice.ndim != 1 + len(choice_axes) or (choice_axes and not steps):
            msg = f"{name!r} has no density: its components are not independent along its axes"
            raise NotImplementedError(msg)
        if steps:
            choice = align_axes(choice, choice_axes, axes, context.sizes)
        return densities.gather(0, choice.unsqueeze(0)).squeeze(0)

    def _summed_density(
        self,
        name: str,
        selected: int,
        *,
        densities: torch.Tensor,
        axes: Sequence[str],
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor:
        r"""Sum a random selector out of the densities of the components.

        Args:
            name: The name of the variable, for the error messages.
            selected: The index of the node of the selector.
            densities: The density of each component, of shape
                ``(num_components, num_examples)``, followed by the sizes
                of ``axes`` if the components have independent steps.
            axes: The axes of the variable.
            known: The values of nodes, by index.
            context: The context, whose stream cannot draw.

        Returns:
            The log densities, see ``_log_density``.

        Raises:
            ValueError: if a parameter of the selector is not valid.
            NotImplementedError: if the selector has no density.
        """
        choice_axes = self._plan.nodes[selected].var.axes
        reduced = tuple(axis for axis in axes if axis in choice_axes)
        if densities.ndim > 2:
            # one choice for all the steps of the axes that the selector does not have
            extra = [2 + i for i, axis in enumerate(axes) if axis not in choice_axes]
            densities = densities.sum(dim=extra) if extra else densities
        weights = []
        for k in range(len(densities)):
            choices = torch.full(densities.shape[1:], k, device=context.device)
            if choice_axes:
                choices = align_axes(choices, reduced, choice_axes, context.sizes)
            weight = self._log_density(name, selected, value=choices, known=known, context=context)
            if choice_axes:
                weight = align_axes(weight, choice_axes, reduced, context.sizes)
            weights.append(weight)
        return torch.logsumexp(densities + torch.stack(weights), dim=0)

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

    def _sample_mask(self, axis: str, minimum: int, context: Context) -> torch.Tensor:
        r"""Draw the size of each example and make the padding mask of an
        axis.

        Args:
            axis: The name of the axis.
            minimum: The minimum size.
            context: The context of the call.

        Returns:
            The mask of shape ``(num_examples, size)``.
        """
        size = context.sizes[axis]
        keys = context.keys(context.stream.child(mask_name(axis)))
        uniform = keys.uniform((context.num_examples,), dtype=torch.float64)
        lengths = (uniform * (size + 1 - minimum)).long() + minimum
        return make_mask(lengths, size)


def mask_name(axis: str) -> str:
    r"""Get the key of the padding mask of an axis in a batch.

    Args:
        axis: The name of the axis.

    Returns:
        The key.

    Example usage:

    ```pycon

    >>> from startorch.core.model import mask_name
    >>> mask_name("time")
    'time_mask'

    ```
    """
    return f"{axis}_mask"


def split_sizes(
    sizes: Mapping[str, int | tuple[int, int]] | None,
    axes: Sequence[str],
    names: Iterable[str],
) -> tuple[dict[str, int], dict[str, int]]:
    r"""Check the sizes given to a model.

    Args:
        sizes: The size of each axis, or a pair ``(min, max)`` for a
            variable size. ``None`` means no size.
        axes: The names of the axes of the model.
        names: The names of the variables of the model.

    Returns:
        The largest size of each axis, and the minimum size of the axes
            of variable size.

    Raises:
        TypeError: if ``sizes`` is not a mapping or a size is not an
            integer or a pair of integers.
        ValueError: if a size is missing or useless, is negative, a
            minimum is greater than its maximum, or a mask has the name
            of a variable.

    Example usage:

    ```pycon

    >>> from startorch.core.model import split_sizes
    >>> split_sizes({"time": (2, 5)}, axes=["time"], names=["value"])
    ({'time': 5}, {'time': 2})

    ```
    """
    if sizes is not None:
        validate_isinstance(sizes, Mapping, name="sizes")
    sizes = dict(sizes or {})
    check_sizes(sizes, axes)
    maxima, minima = {}, {}
    names = set(names)
    for axis, value in sizes.items():
        name = f"sizes[{axis!r}]"
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                msg = f"`{name}` has to be an integer or a pair (min, max) (received {value})"
                raise ValueError(msg)
            low, high = value
            validate_int(high, name=name)
            validate_int(low, name=name)
            validate_range(low, 0, high, name=name)
            if mask_name(axis) in names:
                msg = f"`{name}` adds {mask_name(axis)!r} to the batch, which is already a variable"
                raise ValueError(msg)
            minima[axis] = int(low)
        else:
            high = value
            validate_int(high, name=name)
            validate_ge(high, 0, name=name)
        maxima[axis] = int(high)
    return maxima, minima


def _apply_masks(
    value: torch.Tensor, axes: Sequence[str], masks: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    r"""Set the padded steps of a value to zero.

    Args:
        value: The value, of shape ``(num_examples, *axes, *event)``.
        axes: The axes of the value.
        masks: The padding mask of the axes of variable size.

    Returns:
        The value, a new tensor if a step can be padded.
    """
    for i, axis in enumerate(axes):
        if axis in masks:
            mask = masks[axis]
            shape = [len(mask), *[1] * (value.ndim - 1)]
            shape[1 + i] = mask.shape[1]
            value = value.masked_fill(~mask.reshape(shape), 0)
    return value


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


def _as_kind(value: torch.Tensor, kind: Kind) -> torch.Tensor:
    r"""Convert a value to the data type of a kind, if it has another
    one.

    Args:
        value: The value.
        kind: The kind.

    Returns:
        The value, as ``float``, ``long`` or ``bool`` values.
    """
    if kind_of(value.dtype) == kind:
        return value
    dtypes = {"float": torch.get_default_dtype(), "int": torch.long, "bool": torch.bool}
    return value.to(dtypes[kind])


def _differs(
    computed: torch.Tensor, value: torch.Tensor, axes: tuple[str, ...], context: Context
) -> torch.Tensor:
    r"""Indicate the examples whose value is not the computed one.

    Args:
        computed: The computed values.
        value: The given values, of the same shape.
        axes: The axes of the values.
        context: The context, with the padding masks.

    Returns:
        A boolean tensor of shape ``(num_examples,)``. The padded steps
            are ignored.
    """
    if value.is_floating_point():
        different = ~torch.isclose(computed, value, rtol=1e-5, atol=1e-5, equal_nan=True)
    else:
        different = computed != value
    count = _apply_masks(different.long(), axes, context.masks)
    return count.reshape(len(count), math.prod(count.shape[1:])).sum(dim=1) > 0


def _has_density(expr: Expr) -> bool:
    r"""Indicate if an expression can have a density.

    Args:
        expr: The expression.

    Returns:
        ``True`` for a law, a selection, such as a mixture, or an
            operation that can be inverted.
    """
    if isinstance(expr, Apply):
        return type(expr.op).invert is not Op.invert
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


def _place(scope: str) -> str:
    r"""Describe the model of a scope, for the error messages.

    Args:
        scope: The prefix of the names of the model.

    Returns:
        The description.
    """
    return f"the nested model {scope.removesuffix(NAMESPACE)!r}" if scope else "the model"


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
            support its inputs, a random expression object is used in
            two places, or the variables have a cycle.
    """
    # the variable of each expression object that is the one of a variable
    owners: dict[str, dict[int, str]] = {}
    for name, item in flat.variables.items():
        if item.expr.shareable:
            local = name[len(item.scope) :]
            owners.setdefault(item.scope, {}).setdefault(id(item.expr), local)
    definitions = [*flat.variables.items(), *flat.interventions.items()]
    definitions.extend(item for update in flat.updates for item in update.items())
    check_one_value((_place(item.scope), item.expr) for _, item in definitions)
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
) -> dict[str, dict[int, NamePath | None]]:
    r"""Find the random stream of each expression of a model.

    Args:
        flat: The variables of the model.
        order: The keys of the versions, each one after the ones it
            reads.
        nodes: The expression of each version.

    Returns:
        The streams by scope, then by the ``id`` of the expression.
    """
    paths: dict[str, dict[int, NamePath | None]] = {}

    def root(key: str, item: _Definition) -> NamePath | None:
        r"""Get the stream of a version, and seed the one of its
        expression."""
        path = NamePath.from_names(key.split(NAMESPACE))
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
    return Constant(tensor, axes=var.axes, categories=var.categories)


def _check_mask(mask: torch.Tensor, axis: str, context: Context) -> None:
    r"""Check the padding mask of an axis of a batch.

    Args:
        mask: The mask.
        axis: The name of the axis.
        context: The context of the call.

    Raises:
        TypeError: if the mask is not boolean.
        ValueError: if the mask has not the shape
            ``(num_examples, size)``.
    """
    name = mask_name(axis)
    if mask.dtype != torch.bool:
        msg = f"The {name!r} has to be boolean (received {mask.dtype})"
        raise TypeError(msg)
    shape = (context.num_examples, context.sizes[axis])
    if mask.shape != shape:
        msg = f"The {name!r} has to have the shape {shape} (received {tuple(mask.shape)})"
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

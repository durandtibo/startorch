r"""Contain the model, a graph of named random variables."""

from __future__ import annotations

__all__ = ["Model", "ModelGraph", "Particles"]

import numbers
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import torch
from coola.validation import (
    validate_in,
    validate_isinstance,
    validate_not_empty,
)
from typing_extensions import override

from startorch.core.component import Component, _find_target
from startorch.core.density import Particles
from startorch.core.describe import describe_model
from startorch.core.expr import (
    Constant,
    Expr,
    Shared,
    as_expr,
    check_in_categories,
    make_context,
    make_tasks,
    mask_name,
    run_checked,
    sample_masks,
    split_sizes,
    split_tasks,
    unwrap,
)
from startorch.core.graph import check_one_value, find_reads, sort_variables
from startorch.core.plan import (
    NamePath,
    Plan,
    assign_paths,
    execute,
    task_contexts,
)
from startorch.core.var import ROLES, kind_of
from startorch.utils.mask import apply_masks
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from startorch.core.density import Estimate, Queries
    from startorch.core.stream import Stream
    from startorch.core.var import Schema, Var


# separates the name of a variable and the number of an update in a stream name
SEPARATOR = "@"
# separates the name of a nested model and the one of its variable
NAMESPACE = "/"


class ModelGraph(NamedTuple):
    r"""Describe the compiled graph of a model, which the queries read.
    It must not be modified.

    Args:
        plan: The plan.
        current: The index of the node of each variable.
        defined: For each variable, ``True`` if its node is its own, not
            the one of another variable.
        order: The names of the variables, each one after the ones it
            reads.
        schema: The description of each variable.
        axes: The names of the axes.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Uniform
    >>> Model({"x": Uniform()}).graph.order
    ['x']

    ```
    """

    plan: Plan
    current: dict[str, int]
    defined: dict[str, bool]
    order: list[str]
    schema: Schema
    axes: tuple[str, ...]

    def check_names(self, names: Iterable[str]) -> None:
        r"""Check that names are variables of the model.

        Args:
            names: The names.

        Raises:
            ValueError: if a name is unknown.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Uniform
        >>> Model({"x": Uniform()}).graph.check_names(["x"])

        ```
        """
        unknown = [name for name in names if name not in self.current]
        if unknown:
            msg = f"Unknown variables: {unknown}. The variables are {list(self.current)}"
            raise ValueError(msg)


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
        roles: The role of variables in the task, by name:
            ``'input'``, ``'target'`` or ``'latent'``. The variables of a
            nested model keep their roles, which the ones given here
            replace. A variable that is not an output and has no role is
            ``'latent'``.
        base: A model to start from, instead of ``variables``, usually
            made by a recipe. ``updates`` and ``interventions`` are
            applied after its ones, and ``outputs`` and ``roles``
            replace its ones. ``do`` and ``update`` of a model made by a
            recipe give such a model, whose configuration stays short.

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

    # the implementation of the queries, which ``startorch`` gives
    queries: ClassVar[Queries]

    def __init__(
        self,
        variables: Mapping[str, object] | None = None,
        *,
        outputs: Sequence[str] | None = None,
        updates: Sequence[Mapping[str, object]] | None = None,
        interventions: Mapping[str, object] | None = None,
        roles: Mapping[str, str] | None = None,
        base: Model | Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self._recipe: tuple[Callable[..., Model], dict[str, Any]] | None = None
        variables = _check_source(variables, base)
        self._base = None if base is None else Model.resolve(base)
        if updates is not None:
            validate_isinstance(updates, (list, tuple), name="updates")
        for update in updates or ():
            validate_isinstance(update, Mapping, name="update")
        if interventions is not None:
            validate_isinstance(interventions, Mapping, name="interventions")
        if roles is not None:
            validate_isinstance(roles, Mapping, name="roles")
        for name in variables:
            _check_name(name, NAMESPACE + SEPARATOR)
        # a name of an update or of an intervention can be the one of a nested variable
        for name in [*(n for update in updates or () for n in update), *(interventions or {})]:
            _check_name(name, SEPARATOR)
        self._variables = {name: _as_variable(value) for name, value in variables.items()}
        # the updates and interventions that are added to the ones of the base
        self._new_updates = tuple(
            {name: as_expr(value) for name, value in update.items()} for update in updates or ()
        )
        self._new_interventions = {
            name: as_expr(value) for name, value in (interventions or {}).items()
        }
        self._new_outputs = None if outputs is None else tuple(outputs)
        self._new_roles = None if roles is None else dict(roles)
        self._updates = self._new_updates
        self._interventions = self._new_interventions
        self._roles = self._new_roles
        if self._base is not None:
            self._variables = self._base._variables
            removed = self._new_interventions
            self._updates = (
                *(
                    {name: expr for name, expr in update.items() if name not in removed}
                    for update in self._base._updates
                ),
                *self._new_updates,
            )
            self._interventions = {**self._base._interventions, **self._new_interventions}
            if outputs is None:
                outputs = self._base._outputs
            self._roles = {**(self._base._roles or {}), **(self._new_roles or {})} or None
        flat = _flatten(self)
        graph = _compile(flat)
        self._plan, self._current = graph.plan, graph.current
        self._groups = flat.groups
        self._outputs = None if outputs is None else _validate_outputs(outputs, self._names)
        self._defined = graph.defined
        self._order = graph.order
        full_schema = {name: self._plan.nodes[index].var for name, index in self._current.items()}
        self._axes = tuple(
            dict.fromkeys(axis for node in self._plan.nodes for axis in node.var.axes)
        )
        selected = flat.outputs if self._outputs is None else _expand(self._outputs, flat.groups)
        self._selected = tuple(selected)
        _check_roles(flat.roles, full_schema)
        self._full_schema = {
            name: replace(var, role=flat.roles.get(name, None if name in selected else "latent"))
            for name, var in full_schema.items()
        }
        self._schema = {name: self._full_schema[name] for name in self._selected}

    def set_recipe(self, function: Callable[..., Model], arguments: Mapping[str, Any]) -> None:
        r"""Record the call that made the model, which is then its
        configuration and its representation.

        It is called by ``startorch.core.recipe``, on a model that it
        just made.

        Args:
            function: The recipe.
            arguments: The arguments of the call, by name.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Uniform
        >>> model = Model({"x": Uniform()})
        >>> model.set_recipe(Model, {"variables": {"x": Uniform()}})

        ```
        """
        self._recipe = (function, dict(arguments))

    @property
    def graph(self) -> ModelGraph:
        r"""The compiled graph, which the queries read."""
        return ModelGraph(
            self._plan,
            self._current,
            self._defined,
            self._order,
            self._full_schema,
            self._axes,
        )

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

    def describe(self) -> str:
        r"""Make the text card of the model: a table of its variables,
        with their kind, shape, axes, role and what they read.

        Returns:
            The table, see ``startorch.core.describe.describe_model``.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Uniform
        >>> print(Model({"x": Uniform()}).describe())
        name  kind   shape  axes  categories  random  shared  role  output  reads
        x     float  ()     -     -           yes     no      -     yes     -

        ```
        """
        return describe_model(self)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        if self._recipe is not None:
            return dict(self._recipe[1])
        outputs = self._outputs if self._base is None else self._new_outputs
        updates = [unwrap(update) for update in self._new_updates] or None
        source = (
            {"variables": unwrap(self._variables)} if self._base is None else {"base": self._base}
        )
        args = source | {
            "outputs": None if outputs is None else list(outputs),
            "updates": updates,
            "interventions": unwrap(self._new_interventions) or None,
            "roles": self._new_roles,
        }
        # the representation of a model with variables shows that it has no base
        return args if self._base is not None else args | {"base": None}

    def _get_target(self) -> str:
        if self._recipe is not None:
            return _find_target(self._recipe[0])
        return super()._get_target()

    def _get_repr_name(self) -> str:
        if self._recipe is not None:
            return getattr(self._recipe[0], "__name__", "")
        return super()._get_repr_name()

    def _derive(
        self,
        *,
        updates: Sequence[Mapping[str, object]],
        interventions: Mapping[str, object],
        outputs: Sequence[str] | None,
        removed: Iterable[str] = (),
    ) -> Model:
        r"""Make a model with other updates and interventions.

        The model of a recipe, or of a base, keeps it as its base.

        Args:
            updates: The added updates.
            interventions: The added interventions.
            outputs: The outputs.
            removed: The variables removed from the previous updates.

        Returns:
            The new model.
        """
        removed = set(removed)
        previous = [
            {name: expr for name, expr in update.items() if name not in removed}
            for update in (self._new_updates if self._base is not None else self._updates)
        ]
        # an update of the base is removed by its intervention
        previous = [update for update in previous if update]
        added = [*previous, *updates]
        before = self._new_interventions if self._base is not None else self._interventions
        merged = {**before, **interventions}
        base = self._base if self._base is not None else self if self._recipe else None
        if base is self:
            added, merged = list(updates), dict(interventions)
        if base is None:
            return Model(
                self._variables,
                outputs=outputs,
                updates=added or None,
                interventions=merged or None,
                roles=self._roles,
            )
        changed = None if outputs == base._outputs else outputs
        return Model(
            base=base,
            outputs=changed,
            updates=added or None,
            interventions=merged or None,
            roles=self._new_roles if self._base is not None else None,
        )

    def sample(
        self,
        num_examples: int | None = None,
        *,
        index: Sequence[int] | torch.Tensor | None = None,
        sizes: Mapping[str, int | tuple[int, int]] | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
        keep: str = "outputs",
        split: str | None = None,
        tasks: int | Sequence[int] | torch.Tensor | None = None,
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
            split: The name of the split. Two splits of a seed have the
                same shared values and independent examples.
            tasks: The tasks: their number, for the tasks 0 to
                ``tasks - 1``, or the index of each one. ``None`` means
                the task 0, without a dimension for the tasks. The
                values of a task only depend on its index.

        Returns:
            A new tensor of shape ``(num_examples, *axes, *event)`` for
                each output, or ``(*axes, *event)`` if it is shared.
                With ``tasks``, these shapes start with the number of
                tasks.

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
        task_indices = None if tasks is None else make_tasks(tasks, context.device)
        stream = context.stream
        if split is not None:
            validate_isinstance(split, str, name="split")
            context = replace(context, stream=stream.child(split))
        # the number of tasks and of examples of each one
        leading = context.num_examples
        if task_indices is not None:
            leading = (len(task_indices), leading)
        context, shared = task_contexts(context, task_indices, stream)
        masks = sample_masks(minima, context)
        context = replace(context, masks=masks)
        values = run_checked(lambda ctx: execute(self._plan, ctx, shared), context)
        names = self._selected if keep == "outputs" else self._full_schema
        batch, seen = {}, set()
        for name in names:
            value = values[self._current[name]]
            # two variables that are one value have their own tensors
            batch[name] = value.clone() if id(value) in seen else value
            seen.add(id(value))
        for name, value in batch.items():
            var = self._full_schema[name]
            if var.shared:
                batch[name] = value.squeeze(0) if tasks is None else value
                continue
            batch[name] = split_tasks(apply_masks(value, var.axes, masks), leading)
        batch.update({mask_name(axis): split_tasks(mask, leading) for axis, mask in masks.items()})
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
        self.graph.check_names(values)
        interventions: dict[str, object] = {}
        for name, value in values.items():
            var = self._full_schema[name]
            expr = _make_intervention(value, var, name)
            # a shared variable stays one value per task
            interventions[name] = Shared(expr) if var.shared else expr
        model = self._derive(
            updates=[], interventions=interventions, outputs=self._outputs, removed=values
        )
        for name in values:
            var, previous = model._full_schema[name], self._full_schema[name]
            if (var.kind, var.shape, var.axes, var.shared) != (
                previous.kind,
                previous.shape,
                previous.axes,
                previous.shared,
            ):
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
        return self._derive(updates=[variables], interventions={}, outputs=outputs)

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

        The density is the one of the values of each example, given the
        shared values. In a model whose variables are all shared, there
        is one example per task, whose density is the one of the shared
        values.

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
        return self.queries.log_prob(self, values, names=names)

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
        return self.queries.resample(self, name, values, num_samples=num_samples, rng=rng)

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
        return self.queries.posterior(self, target, values)

    def effect(
        self,
        name: str,
        *,
        do: Mapping[str, object],
        versus: Mapping[str, object],
        num_examples: int | None = None,
        index: Sequence[int] | torch.Tensor | None = None,
        sizes: Mapping[str, int | tuple[int, int]] | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
        split: str | None = None,
        tasks: int | Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Sample the effect of an intervention on a variable, example
        by example.

        The two interventions share the noise of all the other
        variables, so each effect compares the same example in two
        worlds. The mean of the effects estimates the average treatment
        effect, and the mean of a group the conditional one.

        Args:
            name: The name of the variable.
            do: The values of the intervention, see ``do``.
            versus: The values of the other intervention.
            num_examples: See ``sample``.
            index: See ``sample``.
            sizes: See ``sample``.
            rng: See ``sample``.
            device: See ``sample``.
            split: See ``sample``.
            tasks: See ``sample``.

        Returns:
            The value of each example with ``do`` minus its value with
                ``versus``, as integers for a variable of integers or
                booleans.

        Raises:
            TypeError: if ``name`` is not a string or ``do`` or
                ``versus`` is not a mapping, or see ``sample`` and
                ``do``.
            ValueError: if a variable is unknown or ``do`` or
                ``versus`` is empty, or see ``sample`` and ``do``.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.laws import Normal
        >>> model = Model({"t": Normal(), "y": Normal(mean="t")})
        >>> model.effect("y", do={"t": 2.0}, versus={"t": 0.0}, num_examples=2, rng=1)
        tensor([2., 2.])

        ```
        """
        return self.queries.effect(
            self,
            name,
            do=do,
            versus=versus,
            num_examples=num_examples,
            index=index,
            sizes=sizes,
            rng=rng,
            device=device,
            split=split,
            tasks=tasks,
        )

    def filter(
        self,
        target: str,
        values: Mapping[str, torch.Tensor],
        *,
        num_particles: int = 1000,
        rng: torch.Generator | Stream | int | None = None,
    ) -> torch.Tensor | Estimate:
        r"""Compute the state of each step given the values up to this
        step.

        For a ``Markov`` chain, it gives the exact probabilities of the
        states, and ``posterior`` gives them given all the values. For a
        ``Scan`` of floats that reads its previous value only, it gives
        an estimate by a particle filter, see
        ``queries.particle_filter``. In both cases, the density of the
        observed values of a step has to depend only on the state of
        this step.

        Args:
            target: The name of the states: a ``Markov`` chain of
                scalar states or a ``Scan``.
            values: The values of the observed variables. The value of
                ``target`` is ignored.

            num_particles: The number of particles of each example, not
                used for a chain.
            rng: The source of randomness of the particles, not used
                for a chain.

        Returns:
            For a chain, the probabilities, of shape
                ``(num_examples, length, num_states)``, otherwise an
                ``Estimate``. The padded steps are 0.

        Raises:
            TypeError: if ``values`` is not a mapping or a value has not
                the kind of its variable.
            ValueError: if the target is unknown, a value is missing or
                the values are impossible.
            NotImplementedError: if the target is not a chain or such
                a recurrence, or an
                observed variable does not only depend on the state of
                its step.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch import Model
        >>> from startorch.laws import Normal
        >>> from startorch.processes import Markov
        >>> model = Model({"s": Markov([[0.9, 0.1], [0.1, 0.9]]), "x": Normal(mean="s")})
        >>> model.filter("s", {"x": torch.tensor([[0.0, 1.0, 1.0]])}).shape
        torch.Size([1, 3, 2])

        ```
        """
        return self.queries.filter(self, target, values, num_particles=num_particles, rng=rng)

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
        return self.queries.condition(
            self,
            observed,
            num_particles=num_particles,
            sizes=sizes,
            rng=rng,
            device=device,
        )


def _check_source(variables: Any, base: object) -> Mapping[str, object]:
    r"""Check that a model has variables or a base.

    Args:
        variables: The variables, or ``None``.
        base: The base, or ``None``.

    Returns:
        The variables, empty with a base.

    Raises:
        TypeError: if the variables are not a mapping.
        ValueError: if both or none are given, or the variables are
            empty.
    """
    if (variables is None) == (base is None):
        msg = "One of `variables` and `base` has to be given"
        raise ValueError(msg)
    if variables is None:
        return {}
    validate_isinstance(variables, Mapping, name="variables")
    validate_not_empty(variables, name="variables")
    return variables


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
        roles: The role of variables.
    """

    variables: dict[str, _Definition]
    interventions: dict[str, _Definition]
    updates: list[dict[str, _Definition]]
    outputs: list[str]
    groups: dict[str, list[str]]
    roles: dict[str, str]


def _flatten(model: Model, prefix: str = "") -> _Flat:
    r"""Give the variables of nested models their full names.

    Args:
        model: The model.
        prefix: The prefix of the names of the model.

    Returns:
        The flat description.
    """
    flat = _Flat({}, {}, [], [], {}, {})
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
        flat.roles.update(child.roles)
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
    flat.roles.update({f"{prefix}{name}": role for name, role in (model._roles or {}).items()})
    flat.outputs.extend(names)
    # a variable that only an update or an intervention creates
    created = [*flat.interventions, *(name for update in flat.updates for name in update)]
    flat.outputs.extend(
        name
        for name in dict.fromkeys(created)
        if name not in flat.variables and name not in flat.outputs
    )
    return flat


def _check_roles(roles: Mapping[str, str], schema: Schema) -> None:
    r"""Check the roles of variables.

    Args:
        roles: The role of variables, by name.
        schema: The description of the variables.

    Raises:
        ValueError: if a name is not a variable or a role is unknown.
    """
    for name, role in roles.items():
        if name not in schema:
            msg = f"`roles` has an unknown variable {name!r} (available: {list(schema)})"
            raise ValueError(msg)
        validate_in(role, ROLES, name=f"role of {name!r}")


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

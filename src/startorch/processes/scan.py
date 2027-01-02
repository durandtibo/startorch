r"""Contain the recurrence, and the expressions that read the previous
steps."""

from __future__ import annotations

__all__ = ["Lags", "Position", "Prev", "Scan", "lags", "position", "prev"]

import functools
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from coola.validation import (
    validate_ge,
    validate_int,
    validate_isinstance,
    validate_not_empty,
)
from typing_extensions import override

from startorch.core.expr import Expr, Ref, Shared, as_expr, unwrap
from startorch.core.graph import find_reads, find_references, is_random, sort_variables
from startorch.core.law import Law
from startorch.core.optimize import find_accumulation, find_foldable, find_invariant
from startorch.core.plan import NamePath, Plan, assign_paths, compute_node
from startorch.core.var import Var
from startorch.utils.mask import apply_masks
from startorch.utils.tensor import insert_dims

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from startorch.core.density import DensityInputs
    from startorch.core.expr import Context
    from startorch.core.stream import Stream


class Prev(Ref):
    r"""Implement the value of a variable at the previous step, in the
    step of a ``Scan``.

    Args:
        name: The name of a variable of the step.

    Raises:
        TypeError: if ``name`` is not a string.

    Example usage:

    ```pycon

    >>> from startorch.processes import Scan, prev
    >>> Scan(init={"x": 0.0}, step={"x": prev("x") + 1}, output="x").sample(1, sizes={"time": 3})
    tensor([[1., 2., 3.]])

    ```
    """

    @property
    @override
    def key(self) -> str:
        return f"prev:{self._name}"

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        msg = f"The previous value of {self._name!r} can only be read in the step of a Scan"
        raise ValueError(msg)


class Lags(Ref):
    r"""Implement the last values of a variable, in the step of a
    ``Scan``.

    The values have the shape ``(num, *event)``: the previous value
    first, then the older ones.

    Args:
        name: The name of a variable of the step.
        num: The number of values, at least 1.

    Raises:
        TypeError: if ``name`` is not a string or ``num`` is not an
            integer.
        ValueError: if ``num`` is lower than 1.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.processes import Scan, lags
    >>> fibonacci = lags("x", 2) @ torch.ones(2)
    >>> Scan(init={"x": 1.0}, step={"x": fibonacci}, output="x").sample(1, sizes={"time": 5})
    tensor([[ 2.,  3.,  5.,  8., 13.]])

    ```
    """

    def __init__(self, name: str, num: int) -> None:
        super().__init__(name)
        validate_int(num, name="num")
        validate_ge(num, 1, name="num")
        self._num = int(num)

    @property
    def num(self) -> int:
        r"""The number of values."""
        return self._num

    @property
    @override
    def key(self) -> str:
        return f"lags:{self._num}:{self._name}"

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {"name": self._name, "num": self._num}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        msg = f"The lags of {self._name!r} can only be read in the step of a Scan"
        raise ValueError(msg)


def prev(name: str) -> Prev:
    r"""Get the value of a variable at the previous step, see ``Prev``.

    Args:
        name: The name of the variable.

    Returns:
        The expression.

    Raises:
        TypeError: if ``name`` is not a string.

    Example usage:

    ```pycon

    >>> from startorch.processes import prev
    >>> prev("x")
    Prev(name='x')

    ```
    """
    return Prev(name)


def lags(name: str, num: int) -> Lags:
    r"""Get the last values of a variable, see ``Lags``.

    Args:
        name: The name of the variable.
        num: The number of values.

    Returns:
        The expression.

    Raises:
        TypeError: if ``name`` is not a string or ``num`` is not an
            integer.
        ValueError: if ``num`` is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.processes import lags
    >>> lags("x", 2).num
    2

    ```
    """
    return Lags(name, num)


class Position(Ref):
    r"""Implement the index of the current step, in the step of a
    ``Scan``.

    The index is 0 at the first value of the output, so it is negative
    during the warmup.

    Args:
        name: The name of the dimension of the recurrence, see
            ``Scan(over=...)``.

    Raises:
        TypeError: if ``name`` is not a string.

    Example usage:

    ```pycon

    >>> from startorch.processes import Scan, position, prev
    >>> scan = Scan(init={"x": 0}, step={"x": prev("x") + position("time")}, output="x")
    >>> scan.sample(1, sizes={"time": 5})
    tensor([[ 0,  1,  3,  6, 10]])

    ```
    """

    @property
    @override
    def key(self) -> str:
        return f"position:{self._name}"

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        msg = f"The position along {self._name!r} can only be read in the step of a Scan"
        raise ValueError(msg)


def position(name: str) -> Position:
    r"""Get the index of the current step, see ``Position``.

    Args:
        name: The name of the dimension of the recurrence.

    Returns:
        The expression.

    Raises:
        TypeError: if ``name`` is not a string.

    Example usage:

    ```pycon

    >>> from startorch.processes import position
    >>> position("time")
    Position(name='time')

    ```
    """
    return Position(name)


class _Graph(NamedTuple):
    r"""Describe the step of a ``Scan`` for given inputs.

    Args:
        variables: The description of each variable of the step.
        plan: The plan of one step.
        inputs: The index in the plan of each value that the step reads.
        outputs: The index in the plan of each variable of the step.
    """

    variables: dict[str, Var]
    plan: Plan
    inputs: dict[str, int]
    outputs: dict[str, int]


class Scan(Expr):
    r"""Implement a recurrence: a step that is computed for each step of
    a dimension, by default the time, from the values of the previous
    ones.

    The step is a graph of named expressions, like a ``Model``. In the
    step, a name is the value of a variable at the current step,
    ``prev(name)`` the one at the previous step and ``lags(name, p)``
    the last ``p`` ones, and ``position(over)`` the index of the step. A
    name that is not a variable of the step is a variable of the model
    that contains the ``Scan``: a value with the axis ``over`` is read
    at the current step.

    The recurrence has a density if its past before the first step is
    not random, ``warmup`` is 0, and the random values of each step can
    be found from its output and the earlier steps by inverting
    operations.

    The laws of the step draw new values at each step, in order, so the
    values of a step depend only on the noise of this step and of the
    earlier ones, up to rounding.

    Args:
        init: The value, before the first step, of each variable that
            ``prev`` or ``lags`` reads. It has no time axis, and its
            event shape broadcasts to the one of the variable. All the
            lags of a variable start with this value.
        step: The expression of each variable of the step.
        output: The variable that the recurrence gives.
        warmup: The number of steps that are computed and discarded
            before the first one.
        over: The name of the dimension of the steps, which the output
            has as an axis.

    Raises:
        TypeError: if an argument has not the right type, or a kind is
            not the same in ``init`` and in ``step``.
        ValueError: if the step is empty, has a cycle or reads the past
            of a value without ``init``, ``output`` is not a variable of
            the step, ``warmup`` is negative, ``position`` does not name
            ``over``, a variable of the step has an axis, shapes do not
            match, or at sampling if the values diverge.

    Example usage:

    ```pycon

    >>> from startorch.laws import Normal
    >>> from startorch.processes import Scan, prev
    >>> walk = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x")
    >>> walk.sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        init: Mapping[str, object],
        step: Mapping[str, object],
        *,
        output: str,
        warmup: int = 0,
        over: str = "time",
    ) -> None:
        super().__init__()
        validate_isinstance(init, Mapping, name="init")
        validate_isinstance(step, Mapping, name="step")
        validate_not_empty(step, name="step")
        for name in [*init, *step]:
            validate_isinstance(name, str, name="name")
        self._init = {name: as_expr(value) for name, value in init.items()}
        self._step = {name: as_expr(value) for name, value in step.items()}
        validate_isinstance(output, str, name="output")
        if output not in self._step:
            msg = f"`output` has to be a variable of the step (received {output!r})"
            raise ValueError(msg)
        self._output = output
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        self._warmup = int(warmup)
        validate_isinstance(over, str, name="over")
        self._over = over

        self._draws = any(is_random(expr) for expr in self._step.values())

        references = [ref for expr in self._step.values() for ref in find_references(expr)]
        positions = [ref.name for ref in references if isinstance(ref, Position)]
        if any(name != over for name in positions):
            msg = f"`position` has to name the dimension of the recurrence, {over!r}"
            raise ValueError(msg)
        self._positional = bool(positions)
        self._lags: dict[str, int] = {}
        for ref in references:
            if not isinstance(ref, (Prev, Lags)):
                continue
            if ref.name not in self._step or ref.name not in self._init:
                msg = f"The past of {ref.name!r} is read, so it has to be in `init` and `step`"
                raise ValueError(msg)
            num = ref.num if isinstance(ref, Lags) else 1
            self._lags[ref.name] = max(num, self._lags.get(ref.name, 1))
        unused = [name for name in self._init if name not in self._lags]
        if unused:
            msg = f"The past of the variables {unused} of `init` is never read"
            raise ValueError(msg)
        self._reads = list(dict.fromkeys((type(ref), ref.key, ref.name) for ref in references))
        self._external = list(
            dict.fromkeys(
                ref.name for ref in references if type(ref) is Ref and ref.name not in self._step
            )
        )
        # the same objects at each call: the descriptions are found by their ``id``
        self._inputs = {
            **{f"init.{name}": expr for name, expr in self._init.items()},
            **{f"external.{name}": Ref(name) for name in self._external},
        }
        # a step variable whose expression is used in another one is read by it
        self._aliases: dict[int, str] = {}
        for name, expr in self._step.items():
            if expr.shareable:
                self._aliases.setdefault(id(expr), name)
        # the external variables are known before the variables of the step
        read = {
            name: find_reads(expr, self._aliases, name=name) for name, expr in self._step.items()
        }
        order = sort_variables({**{name: [] for name in self._external}, **read})
        self._order = [name for name in order if name in self._step]
        _check_no_shared(self._step)

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return dict(self._inputs)

    @property
    @override
    def draws(self) -> bool:
        return self._draws

    @property
    @override
    def step(self) -> dict[str, Expr]:
        return dict(self._step)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "init": unwrap(self._init),
            "step": unwrap(self._step),
            "output": self._output,
            "warmup": self._warmup,
            "over": self._over,
        }

    @property
    @override
    def axis(self) -> str | None:
        return self._over

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        graph = self._describe(variables)
        return replace(graph.variables[self._output], axes=(self._over,))

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        if context.length is None:
            msg = f"The size of the {self._over!r} axis is required, see `sizes`"
            raise ValueError(msg)
        graph = self._describe(variables)
        var = graph.variables[self._output]
        num_steps = self._warmup + context.length
        steps = self._run(values, variables, graph, num_steps, context=context, stream=stream)
        outputs = list(steps)[self._warmup :]
        if not outputs:
            dtype = {"float": torch.get_default_dtype(), "int": torch.int64, "bool": torch.bool}
            return torch.empty(
                (context.num_examples, 0, *var.shape), dtype=dtype[var.kind], device=context.device
            )
        output = torch.stack(outputs, dim=1)
        # the values of the meta device cannot be read
        if output.is_floating_point() and not output.is_meta and not torch.isfinite(output).all():
            msg = f"The recurrence diverges: the values of {self._output!r} are not finite"
            raise ValueError(msg)
        return output

    @property
    @override
    def has_transition(self) -> bool:
        # the state is the output, which is all that the next step reads
        return (
            self._lags == {self._output: 1}
            and not self._external
            and not self._warmup
            and not self._positional
        )

    @override
    def initial_state(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        num_examples: int,
    ) -> torch.Tensor:
        self._check_transition()
        history = self._start_history(values, self._describe(variables), num_examples)
        return history[self._output][0]

    @override
    def next_state(
        self,
        previous: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        self._check_transition()
        graph = self._describe(variables)
        step_context = replace(context, length=None, mask=None, loop={}, noise=None)
        history = {self._output: deque([previous], maxlen=1)}
        program = graph.plan.lower(step_context, stream, check=False)
        step = program(self._feed_steps(values, variables, graph, history)(0))
        return step[graph.outputs[self._output]]

    def _check_transition(self) -> None:
        r"""Check that the recurrence only reads the previous value of its
        output.

        Raises:
            NotImplementedError: if it reads something else.
        """
        if not self.has_transition:
            msg = "The recurrence does not only read the previous value of its output"
            raise NotImplementedError(msg)

    def _describe(self, variables: Mapping[str, Var]) -> _Graph:
        r"""Describe the variables of the step.

        The description of a variable and the one of its past depend on
        each other, so the step is described twice.

        Args:
            variables: The description of each input.

        Returns:
            The description of the step.

        Raises:
            TypeError: if a kind of ``init`` is not the one of ``step``.
            ValueError: if an input or a variable of the step is not
                supported.
        """
        init = {name: variables[f"init.{name}"] for name in self._init}
        for name, var in init.items():
            if var.axes:
                msg = f"The `init` of {name!r} cannot have a time axis"
                raise ValueError(msg)
        external = {name: variables[f"external.{name}"] for name in self._external}
        temporal = [name for name, var in external.items() if var.axes]
        if temporal and self._warmup:
            msg = f"`warmup` needs values before the first step of {temporal}"
            raise ValueError(msg)
        external = {name: replace(var, axes=()) for name, var in external.items()}
        first = self._describe_step(init, external)
        past = {name: first.variables[name] for name in init}
        graph = self._describe_step(past, external)
        for name, var in init.items():
            described = graph.variables[name]
            if var.kind != described.kind:
                msg = (
                    f"The `init` of {name!r} has the kind {var.kind!r} and its step the kind "
                    f"{described.kind!r}"
                )
                raise TypeError(msg)
            if described != past[name] or not _broadcasts_to(var.shape, described.shape):
                msg = (
                    f"The `init` of {name!r} of event shape {var.shape} does not broadcast to a "
                    f"stable event shape of its step (received {described.shape})"
                )
                raise ValueError(msg)
        return graph

    def _position_keys(self) -> list[str]:
        r"""Get the keys of the positions that the step reads.

        Returns:
            The keys.
        """
        return [key for kind, key, _ in self._reads if kind is Position]

    def _positions(
        self, num_examples: int, num_steps: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        r"""Make the positions of the steps that the step reads.

        Args:
            num_examples: The number of examples.
            num_steps: The number of steps, with the warmup.
            device: The device.

        Returns:
            The positions, of shape ``(num_examples, num_steps)``, by
                key.
        """
        steps = torch.arange(num_steps, device=device) - self._warmup
        return dict.fromkeys(self._position_keys(), steps.expand(num_examples, num_steps))

    def _describe_step(self, past: Mapping[str, Var], external: Mapping[str, Var]) -> _Graph:
        r"""Describe the variables of the step from the description of
        their past.

        Args:
            past: The description of the variables that have a past.
            external: The description of the external variables at one
                step.

        Returns:
            The description of the step.

        Raises:
            TypeError: if a kind is not supported.
            ValueError: if a shape is not supported or a variable has a
                time axis.
        """
        env = dict(external)
        for kind, key, name in self._reads:
            if kind is Prev:
                env[key] = past[name]
            elif kind is Lags:
                num = int(key.split(":")[1])
                env[key] = replace(past[name], shape=(num, *past[name].shape))
        env.update({key: Var("int") for key in self._position_keys()})
        plan = Plan()
        inputs = {key: plan.add_input(key, var) for key, var in env.items()}
        paths: dict = {}
        for name in self._order:
            if self._step[name].shareable:
                paths.setdefault(id(self._step[name]), NamePath(None, name))
        for name in self._order:
            assign_paths(self._step[name], paths, path=NamePath(None, name))
        described: dict[str, Var] = {}
        outputs: dict[str, int] = {}
        for name in self._order:
            expr = self._step[name]
            owner = self._aliases.get(id(expr), name)
            if owner != name:
                outputs[name] = outputs[owner]
            else:
                outputs[name] = plan.add(expr, inputs=inputs, paths=paths, aliases=self._aliases)
            var = plan.nodes[outputs[name]].var
            if var.axes:
                msg = f"The variable {name!r} of the step cannot have an axis"
                raise ValueError(msg)
            inputs[name] = outputs[name]
            described[name] = var
        return _Graph(described, plan, inputs, outputs)

    def _run(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        graph: _Graph,
        num_steps: int,
        *,
        context: Context,
        stream: Stream,
    ) -> Iterator[torch.Tensor]:
        r"""Compute the steps.

        Args:
            values: The value of each input.
            variables: The description of each input.
            graph: The description of the step.
            num_steps: The number of steps, with the warmup.
            context: The context of the call.
            stream: The random stream of the recurrence.

        Yields:
            The output of each step, including the ones of the warmup.
        """
        step_context = replace(context, length=None, mask=None, loop={}, noise=None)
        history = self._start_history(values, graph, context.num_examples)
        positions = self._positions(context.num_examples, num_steps, context.device)
        feed = self._feed_steps({**values, **positions}, variables, graph, history)
        fixed, temporal = {}, {}
        for name in self._external:
            target = temporal if variables[f"external.{name}"].axes else fixed
            target[graph.inputs[name]] = values[f"external.{name}"]
        temporal.update({graph.inputs[key]: value for key, value in positions.items()})
        static, per_step = _hoist(
            graph.plan,
            num_steps,
            fixed=fixed,
            temporal=temporal,
            context=step_context,
            stream=stream,
        )
        program = graph.plan.lower(step_context, stream, check=False, given={*static, *per_step})
        solved = self._solve(
            graph,
            num_steps,
            history,
            {**program.constants, **fixed, **static},
            {**temporal, **per_step},
        )
        if solved is not None:
            # what reads the solved variable does not depend on the past anymore
            more_static, more_per_step = _hoist(
                graph.plan,
                num_steps,
                fixed={**fixed, **static},
                temporal={**temporal, **per_step, **solved},
                context=step_context,
                stream=stream,
            )
            static.update(more_static)
            inputs = set(graph.inputs.values()) - set(graph.outputs.values())
            per_step.update({i: value for i, value in solved.items() if i not in inputs})
            per_step.update(more_per_step)
            program = graph.plan.lower(
                step_context, stream, check=False, given={*static, *per_step}
            )
        output = graph.outputs[self._output]
        if output in per_step:
            # no step reads the past of another one: there is no loop
            yield from per_step[output].unbind(dim=1)
            return
        drawn = [(index, value.unbind(dim=1)) for index, value in per_step.items()]
        pushes = [(past, graph.outputs[name]) for name, past in history.items()]
        for t in range(num_steps):
            given = feed(t)
            given.update(static)
            for index, steps in drawn:
                given[index] = steps[t]
            step = program(given)
            for past, slot in pushes:
                past.appendleft(step[slot])
            yield step[output]

    def _solve(
        self,
        graph: _Graph,
        num_steps: int,
        history: Mapping[str, deque[torch.Tensor]],
        fixed: Mapping[int, torch.Tensor],
        temporal: Mapping[int, torch.Tensor],
    ) -> dict[int, torch.Tensor] | None:
        r"""Compute all the steps of a variable without the loop, if
        there is a way to.

        A child class that knows how to solve its recurrence overrides
        it.

        Args:
            graph: The description of the step.
            num_steps: The number of steps.
            history: The past of the variables, before the first step.
            fixed: The known values that are the same at each step, by
                index.
            temporal: The known values that have one value per step, by
                index.

        Returns:
            The values of all the steps, by index of the node, or
                ``None``.
        """
        return self._accumulate(graph, num_steps, history, fixed, temporal)

    def _accumulate(
        self,
        graph: _Graph,
        num_steps: int,
        history: Mapping[str, deque[torch.Tensor]],
        fixed: Mapping[int, torch.Tensor],
        temporal: Mapping[int, torch.Tensor],
    ) -> dict[int, torch.Tensor] | None:
        r"""Compute all the steps at once of a variable that accumulates,
        see ``find_accumulation``, if it is the only one with a past.

        Args:
            graph: The description of the step.
            num_steps: The number of steps.
            history: The past of the variables, before the first step.
            fixed: The known values that are the same at each step, by
                index.
            temporal: The known values that have one value per step, by
                index.

        Returns:
            The values of all the steps of the variable and of its
                previous value, by index, or ``None`` if there is no
                accumulation.
        """
        if not num_steps or len(self._lags) != 1:
            return None
        name = next(iter(self._lags))
        reads = [(kind, key) for kind, key, read in self._reads if read == name]
        keys = [key for kind, key in reads if kind is Prev]
        if not keys or any(kind is Lags for kind, _ in reads):
            return None
        output, previous = graph.outputs[name], graph.inputs[keys[0]]
        found = find_accumulation(
            graph.plan.nodes, output=output, previous=previous, known={*fixed, *temporal}
        )
        if found is None:
            return None
        kind, indices = found
        init = history[name][0].unsqueeze(1)
        terms = [
            insert_dims(temporal[i], init.ndim, dim=2)
            if i in temporal
            else insert_dims(fixed[i], init.ndim - 1).unsqueeze(1)
            for i in indices
        ]
        combine = torch.add if kind == "add" else torch.mul
        term = functools.reduce(combine, terms).expand(len(init), num_steps, *init.shape[2:])
        accumulate = torch.cumsum if kind == "add" else torch.cumprod
        dtype = torch.promote_types(init.dtype, term.dtype)
        # ``cumsum`` gives 64-bit integers
        steps = accumulate(torch.cat([init, term], dim=1).to(dtype), dim=1).to(dtype)
        return {output: steps[:, 1:], previous: steps[:, :-1]}

    def _start_history(
        self, values: Mapping[str, torch.Tensor], graph: _Graph, num_examples: int
    ) -> dict[str, deque[torch.Tensor]]:
        r"""Make the past before the first step.

        Args:
            values: The value of each input.
            graph: The description of the step.
            num_examples: The number of examples.

        Returns:
            The last values of each variable that has a past, the most
                recent first.
        """
        history = {}
        for name, num in self._lags.items():
            value = values[f"init.{name}"]
            shape = graph.variables[name].shape
            missing = len(shape) - (value.ndim - 1)
            value = value.reshape(num_examples, *[1] * missing, *value.shape[1:])
            history[name] = deque([value.expand(num_examples, *shape)] * num, maxlen=num)
        return history

    def _feed_steps(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        graph: _Graph,
        history: Mapping[str, deque[torch.Tensor]],
    ) -> Callable[[int], dict[int, torch.Tensor]]:
        r"""Make the function that gives the values that a step reads.

        What is read is found once, so a step only takes the values.

        Args:
            values: The value of each input.
            variables: The description of each input.
            graph: The description of the step.
            history: The past of the variables, which is read at each
                call.

        Returns:
            A function of the index of the step, which returns a new
                mapping of the values by index of their node in the plan
                of the step.
        """
        fixed, temporal = {}, []
        for name in self._external:
            value = values[f"external.{name}"]
            if variables[f"external.{name}"].axes:
                temporal.append((graph.inputs[name], value.unbind(dim=1)))
            else:
                fixed[graph.inputs[name]] = value
        temporal.extend(
            (graph.inputs[key], values[key].unbind(dim=1)) for key in self._position_keys()
        )
        previous, lagged = [], []
        for kind, key, name in self._reads:
            if kind is Prev:
                previous.append((graph.inputs[key], history[name]))
            elif kind is Lags:
                lagged.append((graph.inputs[key], history[name], int(key.split(":")[1])))

        def feed(t: int) -> dict[int, torch.Tensor]:
            r"""Get the values that the step ``t`` reads."""
            env = dict(fixed)
            for index, steps in temporal:
                env[index] = steps[t]
            for index, past in previous:
                env[index] = past[0]
            for index, past, num in lagged:
                env[index] = torch.stack(list(past)[:num], dim=1)
            return env

        return feed

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        # the density of each step of the output given the past
        values = {}
        for key in self._inputs:
            if inputs.is_random(key):
                msg = (
                    f"{inputs.name!r} has no density: its input {key!r} is random and is not "
                    "a variable of the model"
                )
                raise NotImplementedError(msg)
            values[key] = inputs.value(key)
        if self._warmup:
            msg = (
                f"{inputs.name!r} has no density: the steps of the warmup are not observed, "
                "see `warmup=0`"
            )
            raise NotImplementedError(msg)
        graph = self._describe(inputs.variables)
        length = value.shape[1]
        context = replace(inputs.node_context, length=None, mask=None)
        if length == 0:
            return value.new_zeros(len(value), 0)
        # a variable that repeats its previous value is the one of `init`
        constant = {
            name for name, expr in self._step.items() if type(expr) is Prev and expr.name == name
        }
        if set(self._lags) <= constant | {self._output}:
            density = self._all_steps_density(value, values, graph, inputs=inputs, context=context)
        else:
            density = self._each_step_density(value, values, graph, inputs=inputs, context=context)
        return apply_masks(density, (self._over,), inputs.context.masks)

    def _all_steps_density(
        self,
        value: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        graph: _Graph,
        *,
        inputs: DensityInputs,
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the density of all the steps at once, when the past
        that the step reads is observed: the steps are then examples.

        Args:
            value: The observed values.
            values: The value of each input.
            graph: The description of the step.
            inputs: The values and densities of the inputs.
            context: The context of the recurrence.

        Returns:
            The log density of each step, of shape
                ``(num_examples, length)``.

        Raises:
            NotImplementedError: if there is no density.
        """
        num_examples, length = value.shape[:2]
        history = self._start_history(values, graph, num_examples)
        # the observed values, and the ones before the first step
        past = {}
        for name in self._lags:
            before = torch.stack(list(history[name]), dim=1)
            after = (
                value.to(before.dtype)
                if name == self._output
                else before[:, :1].expand(num_examples, length, *before.shape[2:])
            )
            past[name] = torch.cat([before.flip(1), after], dim=1)
        env = {}
        for name in self._external:
            item = values[f"external.{name}"]
            if not inputs.variables[f"external.{name}"].axes:
                item = item.unsqueeze(1).expand(num_examples, length, *item.shape[1:])
            env[graph.inputs[name]] = item.flatten(0, 1)
        steps = torch.arange(length, device=value.device).expand(num_examples, length).flatten()
        env.update({graph.inputs[key]: steps for key in self._position_keys()})
        for kind, key, name in self._reads:
            if kind is not Prev and kind is not Lags:
                continue
            num = 1 if kind is Prev else int(key.split(":")[1])
            start = self._lags[name]
            # the value ``lag`` steps before each step
            lagged = [
                past[name][:, start - lag : start - lag + length] for lag in range(1, num + 1)
            ]
            item = lagged[0] if kind is Prev else torch.stack(lagged, dim=2)
            env[graph.inputs[key]] = item.flatten(0, 1)
        context = replace(
            context,
            num_examples=num_examples * length,
            indices=torch.arange(num_examples * length, device=context.device),
        )
        density = inputs.plan_log_density(
            graph.plan,
            graph.outputs[self._output],
            value=value.flatten(0, 1),
            known=env,
            context=context,
        )
        return density.reshape(num_examples, length)

    def _each_step_density(
        self,
        value: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        graph: _Graph,
        *,
        inputs: DensityInputs,
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the density step by step, when a part of the past is
        deduced from the observed values.

        Args:
            value: The observed values.
            values: The value of each input.
            graph: The description of the step.
            inputs: The values and densities of the inputs.
            context: The context of the recurrence.

        Returns:
            The log density of each step, of shape
                ``(num_examples, length)``.

        Raises:
            NotImplementedError: if there is no density.
        """
        history = self._start_history(values, graph, len(value))
        positions = self._positions(len(value), value.shape[1], value.device)
        feed = self._feed_steps({**values, **positions}, inputs.variables, graph, history)
        densities = []
        for t in range(value.shape[1]):
            known = feed(t)
            densities.append(
                inputs.plan_log_density(
                    graph.plan,
                    graph.outputs[self._output],
                    value=value[:, t],
                    known=known,
                    context=context,
                )
            )
            for name, past in history.items():
                item = inputs.plan_value(
                    graph.plan, graph.outputs[name], known=known, context=context
                )
                if item is None:
                    msg = (
                        f"{inputs.name!r} has no density: the past of {name!r} cannot be "
                        "found from the observed values"
                    )
                    raise NotImplementedError(msg)
                past.appendleft(item)
        return torch.stack(densities, dim=1)


def _hoist(
    plan: Plan,
    num_steps: int,
    *,
    fixed: Mapping[int, torch.Tensor],
    temporal: Mapping[int, torch.Tensor],
    context: Context,
    stream: Stream,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    r"""Compute before the loop the nodes of a step that do not depend on
    the past, see ``find_invariant``.

    Args:
        plan: The plan of a step.
        num_steps: The number of steps.
        fixed: The values of the inputs that are the same at each step,
            of shape ``(num_examples, *event)``, by index.
        temporal: The values of the inputs that have one value per step,
            of shape ``(num_examples, num_steps, *event)``, by index.
        context: The context of a step.
        stream: The random stream of the plan.

    Returns:
        The values that are the same at each step, then the ones of all
            the steps, by index of the node.
    """
    if not num_steps:
        return {}, {}
    nodes = plan.nodes
    num_examples = context.num_examples
    static: dict[int, torch.Tensor] = {}
    per_step: dict[int, torch.Tensor] = {}
    folded = find_foldable(nodes, wanted=range(len(nodes)))
    known = dict(fixed)
    for index in folded:
        node = nodes[index]
        known[index] = compute_node(
            node,
            {name: known[i] for name, i in node.inputs.items()},
            {name: nodes[i].var for name, i in node.inputs.items()},
            context=context,
            stream=stream,
            check=False,
        )
    for index in find_invariant(nodes, external=[*fixed, *temporal], foldable=folded):
        node = nodes[index]
        variables = {name: nodes[i].var for name, i in node.inputs.items()}
        varying = [name for name, i in node.inputs.items() if i in temporal or i in per_step]
        values = {
            name: per_step[i] if i in per_step else temporal[i] if i in temporal else known[i]
            for name, i in node.inputs.items()
        }
        own = stream
        for name in () if node.path is None else node.path.names():
            own = own.child(name)
        if isinstance(node.expr, Law):
            per_step[index] = node.expr.draw_steps(
                values,
                variables,
                num_steps,
                context=context,
                stream=own,
                per_step=varying,
            )
        elif varying:
            # the steps are computed as examples
            flat = {
                name: (
                    value
                    if name in varying
                    else value.unsqueeze(1).expand(num_examples, num_steps, *value.shape[1:])
                ).flatten(0, 1)
                for name, value in values.items()
            }
            inner = replace(context, num_examples=num_examples * num_steps)
            output = node.expr.compute(flat, variables, context=inner, stream=own)
            per_step[index] = output.reshape(num_examples, num_steps, *output.shape[1:])
        else:
            static[index] = known[index] = node.expr.compute(
                values, variables, context=context, stream=own
            )
    return static, per_step


def _check_no_shared(step: Mapping[str, Expr]) -> None:
    r"""Check that the step of a recurrence has no shared value, which
    the loop would draw at each step.

    Args:
        step: The expression of each variable of the step.

    Raises:
        ValueError: if one of the expressions reads a ``Shared``.
    """
    for name, expr in step.items():
        if _has_shared(expr):
            msg = (
                f"The step of {name!r} cannot have a shared value: make it a variable of "
                "the model and read it by its name"
            )
            raise ValueError(msg)


def _has_shared(expr: Expr) -> bool:
    r"""Indicate if a tree of expressions has a shared value.

    Args:
        expr: The root of the tree.

    Returns:
        ``True`` if one of the expressions is a ``Shared``.
    """
    stack, found = [expr], set()
    while stack:
        item = stack.pop()
        if isinstance(item, Shared):
            return True
        if id(item) not in found:
            found.add(id(item))
            stack.extend(item.inputs.values())
    return False


def _broadcasts_to(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    r"""Check that a shape broadcasts to another one.

    Args:
        shape: The shape.
        target: The other shape.

    Returns:
        ``True`` if the broadcast of the two shapes is ``target``.
    """
    try:
        return tuple(torch.broadcast_shapes(shape, target)) == target
    except RuntimeError:
        return False

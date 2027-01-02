r"""Contain the base class of the laws."""

from __future__ import annotations

__all__ = ["Law", "RejectionLaw", "Truncation"]

import functools
import math
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import torch
from typing_extensions import override

from startorch.core.axes import normalize_axes
from startorch.core.expr import Constant, Expr, as_expr
from startorch.core.keys import NoiseRequest
from startorch.core.plan import flatten_inputs
from startorch.core.var import Var, kind_of
from startorch.utils.mask import apply_masks
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from startorch.core.density import DensityInputs
    from startorch.core.expr import Context
    from startorch.core.keys import Keys
    from startorch.core.stream import Stream
    from startorch.core.var import Kind
    from startorch.utils import standard
    from startorch.utils.domain import Domain


@functools.lru_cache(maxsize=1024)
def _broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    r"""Broadcast shapes, as ``torch.broadcast_shapes``, which is slow.

    The results are kept, because a law asks for the same shapes at each
    step of a recurrence.

    Args:
        *shapes: The shapes.

    Returns:
        The broadcast shape.

    Raises:
        RuntimeError: if the shapes cannot be broadcast.
    """
    return tuple(torch.broadcast_shapes(*shapes))


class Truncation(NamedTuple):
    r"""Describe how to truncate a law: the standardized law of which it
    is an increasing transformation.

    Attributes:
        law: The standardized law.
        forward: The function from the values of the law to the values
            of the standardized law.
        inverse: The inverse of ``forward``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws import Normal
    >>> truncation = Normal().truncation(torch.tensor(1.0), torch.tensor(2.0))
    >>> truncation.forward(torch.tensor(5.0))
    tensor(2.)

    ```
    """

    law: standard.Law
    forward: Callable[[torch.Tensor], torch.Tensor]
    inverse: Callable[[torch.Tensor], torch.Tensor]


class Law(Expr, ABC):
    r"""Define the base class of the laws: expressions whose values are
    random, written as noise then transform.

    A child class gives the domain of each parameter in ``domains``, in
    the order of the arguments of ``transform``, passes its parameters
    to ``Law.__init__`` by name and implements ``noise`` and
    ``transform``. It can implement ``log_prob``, ``relations`` for the
    conditions between parameters, ``truncation`` so that
    ``laws.Truncated`` can truncate it, and ``event_shape``,
    ``core_shape`` and ``infer`` if the values are not floating values of
    the shape of the parameters.

    A parameter is a number, a tensor, the name of a variable, an
    expression or its configuration. The value of a parameter has the
    shape ``(num_examples, *event, *core)``, where ``core`` are the last
    ``core_ndim[name]`` dimensions, such as the dimension of the
    categories. The event dimensions of the parameters are broadcast
    together, and with the declared ``shape``.

    The noise does not depend on the parameters, so two models that only
    differ by the parameters of a law share its noise for the same
    ``rng``. The noise of an example only depends on the stream, the
    index of the example and the position of the value, see
    ``startorch.core.keys.Keys``.

    Args:
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, such as ``'time'``, with one draw
            for each step. The values also have the axes of the
            parameters.
        **parameters: The parameters of the law.

    Raises:
        TypeError: if a parameter does not give an expression, a
            constant parameter is boolean, ``shape`` is not a tuple of
            integers or ``axes`` is not a name or a sequence of names.
        ValueError: if a constant parameter has not enough dimensions
            or is not in its domain, the constant parameters are not
            consistent or ``shape`` has a negative dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Law
    >>> from startorch.utils.domain import REAL
    >>> class Coin(Law):
    ...     domains = {"loc": REAL}
    ...     def __init__(self, loc=0.0, *, shape=None):
    ...         super().__init__(shape=shape, loc=loc)
    ...     def noise(self, shape, *, keys):
    ...         return (keys.uniform(shape) < 0.5).long()
    ...     def transform(self, noise, loc):
    ...         return loc + noise
    ...
    >>> Coin(loc=10.0)
    Coin(loc=10.0, shape=None)
    >>> Coin(loc=10.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    kind: ClassVar[Kind] = "float"
    r"""The kind of the values."""

    domains: ClassVar[dict[str, Domain]]
    r"""The domain of each parameter of the class, see
    ``parameter_domains``."""

    reparameterized: ClassVar[bool] = True
    r"""``True`` if the law is written as noise then transform."""

    draws_steps_at_once: ClassVar[bool] = True
    r"""``True`` if the steps of a loop can be drawn at once, see
    ``draw_steps``. A law whose ``draw`` calls its noise several times
    sets it to ``False``."""

    noise_kind: ClassVar[str | None] = None
    r"""``'uniform'`` or ``'normal'`` if ``noise`` is one call of this
    method of ``Keys`` for values of the shape of the law.

    The noise of such laws is computed together, and once for all the
    steps of a recurrence. A class has to declare it itself: it is not
    inherited, because a child can draw another noise.
    """

    noise_dtype: ClassVar[torch.dtype | None] = None
    r"""The data type of this noise, ``None`` for the default one."""

    core_ndim: ClassVar[dict[str, int]] = {}
    r"""The number of dimensions of a parameter that are not event
    dimensions, 0 for the parameters that are not listed."""

    def __init__(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
        **parameters: object,
    ) -> None:
        super().__init__()
        self._shape = None if shape is None else validate_size(shape, name="shape")
        self._axes = normalize_axes(axes)
        for name in self.parameter_domains:
            setattr(self, f"_{name}", as_expr(parameters[name]))
        self._check_constants()

    @property
    def parameter_domains(self) -> dict[str, Domain]:
        r"""The domain of each parameter, in the order of the arguments
        of ``transform``."""
        return self.domains

    @property
    @override
    def draws(self) -> bool:
        return True

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {name: getattr(self, f"_{name}") for name in self.parameter_domains}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        for name, var in variables.items():
            self._check_kind(name, var.kind)
        shape = (*self.event_shape(variables), *self.core_shape(variables))
        return Var(self.kind, shape, axes=self._axes)

    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        r"""Get the dimensions of a value that follow the event shape,
        such as the dimension of a vector of a multivariate law.

        Args:
            variables: The description of each parameter.

        Returns:
            The dimensions, empty by default.

        Example usage:

        ```pycon

        >>> from startorch.core import Var
        >>> from startorch.laws import Dirichlet, Normal
        >>> Normal().core_shape({})
        ()
        >>> Dirichlet([1.0, 1.0]).core_shape({"concentration": Var("float", (2,))})
        (2,)

        ```
        """
        del variables  # no core dimension by default
        return ()

    def event_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        r"""Get the event shape of the values.

        Args:
            variables: The description of each parameter.

        Returns:
            The declared ``shape``, otherwise the broadcast of the event
                shapes of the parameters.

        Raises:
            ValueError: if a parameter has not enough dimensions, or the
                event shapes cannot be broadcast together or to the
                declared shape.

        Example usage:

        ```pycon

        >>> from startorch.core import Var
        >>> from startorch.laws import Normal
        >>> variables = {"mean": Var("float", (3,)), "std": Var("float", ())}
        >>> Normal().event_shape(variables)
        (3,)

        ```
        """
        shapes = []
        for name, var in variables.items():
            core = self.core_ndim.get(name, 0)
            self._check_ndim(name, var.shape)
            shapes.append(var.shape[: len(var.shape) - core])
        declared = [] if self._shape is None else [self._shape]
        try:
            shape = _broadcast_shapes(*shapes, *declared)
        except RuntimeError as exc:
            msg = f"The event shapes of the parameters {shapes} cannot be broadcast together"
            raise ValueError(msg) from exc
        if self._shape is not None and shape != self._shape:
            msg = f"The parameters of event shapes {shapes} do not fit in the shape {self._shape}"
            raise ValueError(msg)
        return shape

    @property
    @override
    def batches_steps(self) -> bool:
        return type(self).compute is Law.compute and self.draws_steps_at_once

    @override
    def lower(
        self,
        names: Sequence[str],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> Callable[..., torch.Tensor]:
        # outside a loop, the noise of a stream is a new object at each call
        if type(self).compute is not Law.compute or context.loop is None:
            return super().lower(names, variables, context=context, stream=stream)
        event = self.event_shape(variables)
        shape = (context.num_examples, *event, *self.core_shape(variables))
        positions = [(name, names.index(name)) for name in self.parameter_domains]
        align, cast, check, draw = self._align, self.cast, self._check_values, self.draw
        checks = context.checks
        keys = None

        def function(*values: torch.Tensor) -> torch.Tensor:
            r"""Draw the values of a step."""
            nonlocal keys
            if keys is None:
                # at the first step only: a program that is not run draws nothing
                keys = context.keys(stream)
            parameters = [cast(align(name, values[i], event)) for name, i in positions]
            check(parameters, checks)
            return draw(shape, parameters, keys=keys)

        return function

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        event = self.event_shape(variables)
        parameters = [
            self.cast(self._align(name, values[name], event)) for name in self.parameter_domains
        ]
        self._check_values(parameters, context.checks)
        return self.draw(
            (context.num_examples, *event, *self.core_shape(variables)),
            parameters,
            keys=context.keys(stream),
        )

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        parameters = {}
        for key in self.inputs:
            if inputs.is_random(key):
                msg = (
                    f"{inputs.name!r} has no density: its parameter {key!r} is random and is "
                    "not a variable of the model"
                )
                raise NotImplementedError(msg)
            parameters[key] = inputs.value(key)
        context, axes = inputs.node_context, inputs.var.axes
        if not axes:
            density = self.batch_log_prob(value, parameters, inputs.variables, context=context)
            return density.reshape(len(value), math.prod(density.shape[1:])).sum(dim=-1)
        # a name that no parameter has
        flat = flatten_inputs(
            {**parameters, "": value},
            {**inputs.variables, "": inputs.var},
            axes=axes,
            axis=self.axis,
            context=context,
        )
        values = dict(flat.values)
        inner = values.pop("")
        density = self.batch_log_prob(
            inner,
            values,
            {key: var for key, var in flat.variables.items() if key},
            context=flat.context,
        )
        leading = inner.shape[: 1 + (flat.context.length is not None)]
        density = density.reshape(*leading, math.prod(density.shape[len(leading) :])).sum(dim=-1)
        return apply_masks(flat.restore(density), axes, context.masks)

    def batch_log_prob(
        self,
        value: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the log density of values from the values of the
        parameters.

        Args:
            value: The values, of shape ``(num_examples, *event)``: the
                steps of the axes are examples.
            values: The value of each parameter, by name.
            variables: The description of each parameter.
            context: The context of the call.

        Returns:
            The log densities, of shape ``(num_examples, ...)``.

        Raises:
            NotImplementedError: if the law has no density.
            ValueError: if a parameter is not valid.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream, Var
        >>> from startorch.core.expr import Context
        >>> from startorch.laws import Uniform
        >>> Uniform(0.0, 2.0).batch_log_prob(
        ...     torch.tensor([1.0]),
        ...     {"low": torch.tensor([0.0]), "high": torch.tensor([2.0])},
        ...     {"low": Var("float"), "high": Var("float")},
        ...     context=Context(1, torch.device("cpu"), Stream(1)),
        ... )
        tensor([-0.6931])

        ```
        """
        del context  # only a law over an axis needs it
        event = self.event_shape(variables)
        parameters = [
            self.cast(self._align(name, values[name], event)) for name in self.parameter_domains
        ]
        self._check_values(parameters)
        return self.log_prob(value, *parameters)

    @override
    def noise_request(self, var: Var, *, context: Context, stream: Stream) -> NoiseRequest | None:
        r"""Describe the noise that the law will draw, to compute it in
        advance.

        Args:
            var: The description of the values.
            context: The context of the law.
            stream: The random stream of the law.

        Returns:
            The description, or ``None`` if the noise is not one call, see
                ``noise_kind``.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream, Var
        >>> from startorch.core.expr import Context
        >>> from startorch.laws import Normal
        >>> context = Context(2, torch.device("cpu"), Stream(1))
        >>> Normal().noise_request(Var("float", (3,)), context=context, stream=Stream(1)).count
        3

        ```
        """
        # a child of a class that declares its noise can draw another one
        kind = self.noise_kind if "noise_kind" in type(self).__dict__ else None
        if kind is None:
            return None
        if var.axes:
            # the steps that are not the positions of an example are examples
            context = flatten_inputs({}, {}, axes=var.axes, axis=self.axis, context=context).context
        indices = context.indices
        if indices is None:
            indices = torch.arange(context.num_examples, device=context.device)
        if not len(indices):
            return None
        # the first of the flattened dimensions is shared by the values of an index
        count = math.prod(var.shape) * (context.num_examples // len(indices))
        dtype = self.noise_dtype or torch.get_default_dtype()
        return NoiseRequest(stream.key(), indices, kind, count, dtype, context.tasks)

    def draw_steps(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        num_steps: int,
        *,
        context: Context,
        stream: Stream,
        per_step: Collection[str] = (),
    ) -> torch.Tensor:
        r"""Draw at once the values of the steps of a loop.

        A law whose ``draws_steps_at_once`` is ``True`` gives the values
        that ``compute`` gives when it is called once per step.

        Args:
            values: The value of each parameter.
            variables: The description of each parameter.
            num_steps: The number of steps.
            context: The context of a step.
            stream: The random stream of the law.
            per_step: The names of the parameters whose value has one
                value per step, of shape
                ``(num_examples, num_steps, *event)``.

        Returns:
            The values, of shape ``(num_examples, num_steps, *event)``:
                the ones that the steps of the loop would draw.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream, Var
        >>> from startorch.core.expr import Context
        >>> from startorch.laws import Normal
        >>> context = Context(2, torch.device("cpu"), Stream(1))
        >>> values = {"mean": torch.zeros(2), "std": torch.ones(2)}
        >>> variables = {"mean": Var("float"), "std": Var("float")}
        >>> Normal().draw_steps(values, variables, 5, context=context, stream=Stream(1)).shape
        torch.Size([2, 5])

        ```
        """
        event = self.event_shape(variables)
        parameters = []
        for name in self.parameter_domains:
            value = values[name]
            if name in per_step:
                aligned = self._align(name, value.flatten(0, 1), event)
                value = aligned.reshape(context.num_examples, num_steps, *aligned.shape[1:])
            else:
                value = self._align(name, value, event)
                value = value.unsqueeze(1).expand(len(value), num_steps, *value.shape[1:])
            parameters.append(self.cast(value))
        self._check_values(parameters, context.checks)
        shape = (context.num_examples, num_steps, *event, *self.core_shape(variables))
        keys = replace(context, loop=None).keys(stream)
        return self.draw(shape, parameters, keys=keys)

    def cast(self, value: torch.Tensor) -> torch.Tensor:
        r"""Convert the value of a parameter to the data type that the
        law uses.

        Args:
            value: The value.

        Returns:
            The value with the default floating data type.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.laws import Normal
        >>> Normal().cast(torch.tensor(1))
        tensor(1.)

        ```
        """
        return value.to(torch.get_default_dtype())

    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        r"""Draw values from checked parameters.

        A law that cannot be written as noise then transform, such as a
        law sampled by rejection, overrides this method.

        Args:
            shape: The shape of the values,
                ``(num_examples, *event, *core_shape)``.
            parameters: The value of each parameter, in the order of
                ``domains``, broadcast to ``(*shape, *core)``.
            keys: The noise of the stream of the law.

        Returns:
            The values.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core.keys import Keys
        >>> from startorch.laws import Uniform
        >>> keys = Keys((1, 2), torch.arange(2))
        >>> Uniform().draw((2,), [torch.zeros(2), torch.ones(2)], keys=keys)
        tensor([...])

        ```
        """
        noise = self.noise(shape, keys=keys)
        return self.transform(noise, *parameters)

    @abstractmethod
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        r"""Draw the noise, which does not depend on the parameters.

        Args:
            shape: The shape of the values.
            keys: The noise of the stream of the law. A law that draws
                several times forks it.

        Returns:
            The noise.
        """

    @abstractmethod
    def transform(self, noise: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        r"""Compute the values from the noise and the parameters.

        Args:
            noise: The noise.
            *args: The value of each parameter, in the order of
                ``domains``.
            **kwargs: Not used. A child class names its parameters.

        Returns:
            The values.
        """

    def log_prob(self, value: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        r"""Compute the log of the density, or of the probability, of
        values.

        Args:
            value: The values.
            *args: The value of each parameter, in the order of
                ``domains``.
            **kwargs: Not used. A child class names its parameters.

        Returns:
            The log density of each value.

        Raises:
            NotImplementedError: if the law has no density.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.laws import Uniform
        >>> Uniform().log_prob(torch.tensor([0.5]), torch.tensor(0.0), torch.tensor(1.0))
        tensor([-0.])

        ```
        """
        del value, args, kwargs
        msg = f"{type(self).__qualname__} has no density"
        raise NotImplementedError(msg)

    def relations(self, *args: Any, **kwargs: Any) -> list[tuple[torch.Tensor, str]]:
        r"""Get the conditions between the parameters.

        Args:
            *args: The value of each parameter, in the order of
                ``domains``.
            **kwargs: Not used. A child class names its parameters.

        Returns:
            A list of pairs: a boolean tensor with no dimension, ``True``
                if the condition holds, and the error message.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.laws import Normal
        >>> Normal().relations(torch.tensor(0.0), torch.tensor(1.0))
        []

        ```
        """
        del args, kwargs  # no condition by default
        return []

    def truncation(self, *args: Any, **kwargs: Any) -> Truncation:
        r"""Describe how to truncate the law.

        Args:
            *args: The value of each parameter, in the order of
                ``domains``.
            **kwargs: Not used. A child class names its parameters.

        Returns:
            The description.

        Raises:
            NotImplementedError: if the law cannot be truncated.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.laws import Exponential
        >>> Exponential().truncation(torch.tensor(2.0)).forward(torch.tensor(1.0))
        tensor(2.)

        ```
        """
        del args, kwargs
        msg = f"{type(self).__qualname__} cannot be truncated"
        raise NotImplementedError(msg)

    def _align(self, name: str, value: torch.Tensor, event: tuple[int, ...]) -> torch.Tensor:
        r"""Broadcast the value of a parameter to the shape of the law.

        The example dimensions of the parameters and of the values are
        aligned, which the broadcasting of ``torch`` does not do.

        Args:
            name: The name of the parameter.
            value: The value, of shape ``(num_examples, *own, *core)``.
            event: The event shape of the law.

        Returns:
            A view of the value of shape
                ``(num_examples, *event, *core)``.
        """
        core = self.core_ndim.get(name, 0)
        split = value.ndim - core
        if value.shape[1:split] == event:
            return value
        missing = len(event) - (split - 1)
        shape = (value.shape[0], *[1] * missing, *value.shape[1:])
        return value.reshape(shape).expand(value.shape[0], *event, *value.shape[split:])

    def _check_kind(self, name: str, kind: Kind) -> None:
        r"""Check the kind of a parameter.

        Args:
            name: The name of the parameter.
            kind: The kind of its values.

        Raises:
            TypeError: if the values are boolean.
        """
        if kind == "bool":
            msg = f"The parameter `{name}` of {type(self).__qualname__} cannot be boolean"
            raise TypeError(msg)

    def _check_ndim(self, name: str, shape: tuple[int, ...]) -> None:
        r"""Check the number of dimensions of a parameter.

        Args:
            name: The name of the parameter.
            shape: The event shape of its values.

        Raises:
            ValueError: if the shape has less than ``core_ndim``
                dimensions.
        """
        core = self.core_ndim.get(name, 0)
        if len(shape) < core:
            msg = (
                f"The parameter `{name}` of {type(self).__qualname__} needs at least {core} "
                f"dimension(s) (received the event shape {shape})"
            )
            raise ValueError(msg)

    def _check_values(
        self, parameters: list[torch.Tensor], deferred: list[torch.Tensor] | None = None
    ) -> None:
        r"""Check the values of the parameters that are not constant.

        All the checks are combined, so there is at most one
        synchronisation with the device. The constant parameters were
        checked at construction.

        Args:
            parameters: The value of each parameter.
            deferred: If given, the condition is added to it instead of
                being read, see ``run_checked``.

        Raises:
            ValueError: if a parameter is not in its domain or the
                parameters are not consistent.
        """
        generated = [
            (name, value)
            for (name, expr), value in zip(self.inputs.items(), parameters, strict=True)
            if not isinstance(expr, Constant)
        ]
        if not generated:
            return
        relations = self.relations(*parameters)
        checks = [self.parameter_domains[name].contains(value) for name, value in generated]
        holds = torch.stack(checks + [condition for condition, _ in relations]).all()
        if deferred is not None:
            deferred.append(holds)
            return
        if holds:
            return
        for name, value in generated:
            self.parameter_domains[name].check(value, name)
        raise ValueError(next(msg for condition, msg in relations if not condition))

    def _check_constants(self) -> None:
        r"""Check the constant parameters.

        Raises:
            TypeError: if a constant parameter is boolean.
            ValueError: if a constant parameter has not enough
                dimensions or is not in its domain, or all the parameters
                are constant and not consistent.
        """
        values: list[Any] = []
        for name, expr in self.inputs.items():
            if isinstance(expr, Constant):
                tensor = expr.tensor
                self._check_kind(name, kind_of(tensor.dtype))
                self._check_ndim(name, tuple(tensor.shape))
                value = self.cast(tensor)
                self.parameter_domains[name].check(value, name)
                values.append(value)
        if len(values) == len(self.parameter_domains):
            for condition, msg in self.relations(*values):
                if not condition:
                    raise ValueError(msg)


class RejectionLaw(Law, ABC):
    r"""Define the base class of the laws that are sampled by rejection,
    so they cannot be written as noise then transform.

    A child class implements ``draw``. Each element has its own attempts,
    see ``startorch.laws.samplers``.

    Example usage:

    ```pycon

    >>> from startorch.laws import Poisson
    >>> Poisson.reparameterized
    False

    ```
    """

    reparameterized: ClassVar[bool] = False

    @abstractmethod
    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        r"""Draw values from checked parameters.

        Args:
            shape: The shape of the values.
            parameters: The value of each parameter, in the order of
                ``domains``.
            keys: The noise of the stream of the law.

        Returns:
            The values.
        """

    @override
    def _check_values(
        self, parameters: list[torch.Tensor], deferred: list[torch.Tensor] | None = None
    ) -> None:
        # the attempts of an invalid parameter may never end, so it is read now
        del deferred
        super()._check_values(parameters)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        msg = f"{type(self).__qualname__} is sampled by rejection: it has no noise"
        raise NotImplementedError(msg)

    @override
    def transform(self, noise: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        msg = f"{type(self).__qualname__} is sampled by rejection: it has no transform"
        raise NotImplementedError(msg)

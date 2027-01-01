r"""Contain the base class of the laws."""

from __future__ import annotations

__all__ = ["Law", "RejectionLaw", "Truncation"]

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import torch
from coola.validation import validate_isinstance
from typing_extensions import override

from startorch.core.expr import Constant, Context, Expr, as_expr, repeat_over_time
from startorch.core.var import Var, kind_of
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from startorch.core.stream import Stream
    from startorch.core.var import Kind
    from startorch.utils import standard
    from startorch.utils.domain import Domain


class Truncation(NamedTuple):
    r"""Describe how to truncate a law: the standardized law of which it
    is an increasing transformation.

    Args:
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
    ``rng``.

    Args:
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.
        **parameters: The parameters of the law.

    Raises:
        TypeError: if a parameter does not give an expression, a
            constant parameter is boolean or ``shape`` is not a tuple of
            integers.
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
    ...     def noise(self, shape, *, generator, device):
    ...         return torch.randint(2, shape, generator=generator, device=device)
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
    r"""The domain of each parameter of the class, see ``parameter_domains``."""

    reparameterized: ClassVar[bool] = True
    r"""``True`` if the law is written as noise then transform."""

    core_ndim: ClassVar[dict[str, int]] = {}
    r"""The number of dimensions of a parameter that are not event
    dimensions, 0 for the parameters that are not listed."""

    def __init__(
        self, *, shape: tuple[int, ...] | None = None, time: bool = False, **parameters: object
    ) -> None:
        super().__init__()
        self._shape = None if shape is None else validate_size(shape, name="shape")
        validate_isinstance(time, bool, name="time")
        self._time = time
        for name in self.parameter_domains:
            setattr(self, f"_{name}", as_expr(parameters[name]))
        self._check_constants()

    @property
    def parameter_domains(self) -> dict[str, Domain]:
        r"""The domain of each parameter, in the order of the arguments of
        ``transform``."""
        return self.domains

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {name: getattr(self, f"_{name}") for name in self.parameter_domains}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        for name, var in variables.items():
            self._check_kind(name, var.kind)
        shape = (*self.event_shape(variables), *self.core_shape(variables))
        return Var(self.kind, shape, time=self._time)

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
            shape = tuple(torch.broadcast_shapes(*shapes, *declared))
        except RuntimeError as exc:
            msg = f"The event shapes of the parameters {shapes} cannot be broadcast together"
            raise ValueError(msg) from exc
        if self._shape is not None and shape != self._shape:
            msg = f"The parameters of event shapes {shapes} do not fit in the shape {self._shape}"
            raise ValueError(msg)
        return shape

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
        self._check_values(parameters)
        return self.draw(
            (context.num_examples, *event, *self.core_shape(variables)),
            parameters,
            generator=context.generator(stream),
            device=context.device,
        )

    @override
    def prepare(
        self, variables: Mapping[str, Var], *, context: Context, stream: Stream
    ) -> Callable[[Mapping[str, torch.Tensor]], torch.Tensor]:
        if not all(isinstance(expr, Constant) for expr in self.inputs.values()):
            return super().prepare(variables, context=context, stream=stream)
        # the constant parameters were checked at construction
        event = self.event_shape(variables)
        shape = (context.num_examples, *event, *self.core_shape(variables))
        parameters = [
            self.cast(
                self._align(
                    name,
                    expr.compute({}, {}, context=context, stream=stream.child(name)),
                    event,
                )
            )
            for name, expr in self.inputs.items()
        ]
        generator = context.generator(stream)
        return lambda _: self.draw(shape, parameters, generator=generator, device=context.device)

    def log_density(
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
            value: The values, of shape ``(num_examples, *event)``, or
                ``(num_examples, length, *event)`` if the context has a
                length.
            values: The value of each parameter, by name.
            variables: The description of each parameter.
            context: The context of the call. Its ``length`` is ``None``
                if the values have no time axis.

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
        >>> Uniform(0.0, 2.0).log_density(
        ...     torch.tensor([1.0]),
        ...     {"low": torch.tensor([0.0]), "high": torch.tensor([2.0])},
        ...     {"low": Var("float"), "high": Var("float")},
        ...     context=Context(1, torch.device("cpu"), Stream(1)),
        ... )
        tensor([-0.6931])

        ```
        """
        event = self.event_shape(variables)
        leading = value.shape[:1]
        if context.length is not None:
            leading = value.shape[:2]
            aligned = repeat_over_time(values, variables, context)
            values = {
                name: item.reshape(math.prod(leading), *item.shape[2:])
                for name, item in aligned.values.items()
            }
            value = value.reshape(math.prod(leading), *value.shape[2:])
        parameters = [
            self.cast(self._align(name, values[name], event)) for name in self.parameter_domains
        ]
        self._check_values(parameters)
        output = self.log_prob(value, *parameters)
        return output.reshape(*leading, *output.shape[1:])

    def cast(self, value: torch.Tensor) -> torch.Tensor:
        r"""Convert the value of a parameter to the data type that the law
        uses.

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
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        r"""Draw values from checked parameters.

        A law that cannot be written as noise then transform, such as a
        law sampled by rejection, overrides this method.

        Args:
            shape: The shape of the values,
                ``(num_examples, *event, *core_shape)``.
            parameters: The value of each parameter, in the order of
                ``domains``, broadcast to ``(*shape, *core)``.
            generator: The random number generator.
            device: The device of the values.

        Returns:
            The values.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.laws import Uniform
        >>> Uniform().draw(
        ...     (2,),
        ...     [torch.zeros(2), torch.ones(2)],
        ...     generator=torch.Generator().manual_seed(1),
        ...     device=torch.device("cpu"),
        ... )
        tensor([...])

        ```
        """
        noise = self.noise(shape, generator=generator, device=device)
        return self.transform(noise, *parameters)

    @abstractmethod
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        r"""Draw the noise, which does not depend on the parameters.

        Args:
            shape: The shape of the values.
            generator: The random number generator.
            device: The device of the noise.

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

    def _check_values(self, parameters: list[torch.Tensor]) -> None:
        r"""Check the values of the parameters that are not constant.

        All the checks are combined, so there is at most one
        synchronisation with the device. The constant parameters were
        checked at construction.

        Args:
            parameters: The value of each parameter.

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
        if torch.stack(checks + [condition for condition, _ in relations]).all():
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

    A child class implements ``draw``. Such a law does not keep its
    noise when its parameters change.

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
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        r"""Draw values from checked parameters.

        Args:
            shape: The shape of the values.
            parameters: The value of each parameter, in the order of
                ``domains``.
            generator: The random number generator.
            device: The device of the values.

        Returns:
            The values.
        """

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        msg = f"{type(self).__qualname__} is sampled by rejection: it has no noise"
        raise NotImplementedError(msg)

    @override
    def transform(self, noise: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        msg = f"{type(self).__qualname__} is sampled by rejection: it has no transform"
        raise NotImplementedError(msg)

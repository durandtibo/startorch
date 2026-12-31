r"""Contain the base class of the laws."""

from __future__ import annotations

__all__ = ["Law"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from typing_extensions import override

from startorch.core.expr import Constant, Context, Expr, as_expr
from startorch.core.var import Var
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.stream import Stream
    from startorch.core.var import Kind
    from startorch.utils.domain import Domain


class Law(Expr, ABC):
    r"""Define the base class of the laws: expressions whose values are
    random, written as noise then transform.

    A child class gives the domain of each parameter in ``domains``, in
    the order of the arguments of ``transform``, passes its parameters
    to ``Law.__init__`` by name and implements ``noise`` and
    ``transform``. It can implement ``log_prob``, ``relations`` for the
    conditions between parameters, and ``event_shape`` and ``infer`` if
    the values are not floating values of the shape of the parameters.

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
        **parameters: The parameters of the law.

    Raises:
        TypeError: if a parameter does not give an expression or
            ``shape`` is not a tuple of integers.
        ValueError: if a constant parameter is not in its domain, the
            constant parameters are not consistent or ``shape`` has a
            negative dimension.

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
    r"""The domain of each parameter."""

    core_ndim: ClassVar[dict[str, int]] = {}
    r"""The number of dimensions of a parameter that are not event
    dimensions, 0 for the parameters that are not listed."""

    def __init__(self, *, shape: tuple[int, ...] | None = None, **parameters: object) -> None:
        super().__init__()
        self._shape = None if shape is None else validate_size(shape, name="shape")
        for name in self.domains:
            setattr(self, f"_{name}", as_expr(parameters[name]))
        self._check_constants()

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {name: getattr(self, f"_{name}") for name in self.domains}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        for name, var in variables.items():
            if var.kind == "bool":
                msg = f"The parameter `{name}` of {type(self).__qualname__} cannot be boolean"
                raise TypeError(msg)
        return Var(self.kind, self.event_shape(variables))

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
            if len(var.shape) < core:
                msg = (
                    f"The parameter `{name}` of {type(self).__qualname__} needs at least {core} "
                    f"dimension(s) (received the event shape {var.shape})"
                )
                raise ValueError(msg)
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
        parameters = [self._align(name, values[name], event) for name in self.domains]
        self._check_values(parameters)
        return self.draw(
            (context.num_examples, *event),
            parameters,
            generator=stream.torch(context.device),
            device=context.device,
        )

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
            shape: The shape of the values, ``(num_examples, *event)``.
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
                ``(num_examples, *event, *core)``, with the data type of
                the law for floating laws.
        """
        core = self.core_ndim.get(name, 0)
        split = value.ndim - core
        missing = len(event) - (split - 1)
        shape = (value.shape[0], *[1] * missing, *value.shape[1:])
        value = value.reshape(shape).expand(value.shape[0], *event, *value.shape[split:])
        return value.to(torch.get_default_dtype())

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
        checks = [self.domains[name].contains(value) for name, value in generated]
        if torch.stack(checks + [condition for condition, _ in relations]).all():
            return
        for name, value in generated:
            self.domains[name].check(value, name)
        raise ValueError(next(msg for condition, msg in relations if not condition))

    def _check_constants(self) -> None:
        r"""Check the constant parameters.

        Raises:
            ValueError: if a constant parameter is not in its domain, or
                all the parameters are constant and not consistent.
        """
        values: list[Any] = []
        for name, expr in self.inputs.items():
            if isinstance(expr, Constant):
                value = expr.tensor.to(torch.get_default_dtype())
                self.domains[name].check(value, name)
                values.append(value)
        if len(values) == len(self.domains):
            for condition, msg in self.relations(*values):
                if not condition:
                    raise ValueError(msg)

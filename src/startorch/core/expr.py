r"""Contain the base class of the expressions, and the expressions that
are a reference to a variable or a constant."""

from __future__ import annotations

__all__ = [
    "OPERATORS",
    "Constant",
    "Context",
    "Expr",
    "Ref",
    "as_expr",
    "check_in_categories",
    "check_length",
    "evaluate",
    "repeat_over_time",
]

import numbers
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance
from typing_extensions import override

from startorch.core.component import Component
from startorch.core.stream import Stream, resolve_device
from startorch.core.var import Var, kind_of
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


# the class of the operation of each operator of the expressions, filled by
# ``startorch.core.arithmetic``, which imports this module
OPERATORS: dict[str, Callable[..., Callable[..., Expr]]] = {}


@dataclass(frozen=True)
class Context:
    r"""Describe a call of ``sample``.

    Args:
        num_examples: The number of examples.
        device: The device of the values.
        stream: The random stream of the call.
        length: The number of time steps, or ``None`` if no value has a
            time axis.
        mask: The padding mask of shape ``(num_examples, length)``, or
            ``None`` if all the sequences have the same length.
        generators: In a loop over time, the generator of each stream,
            which the steps share so each step draws new values, or
            ``None`` outside a loop.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream
    >>> from startorch.core.expr import Context
    >>> Context(num_examples=2, device=torch.device("cpu"), stream=Stream(1))
    Context(num_examples=2, ...)

    ```
    """

    num_examples: int
    device: torch.device
    stream: Stream
    length: int | None = None
    mask: torch.Tensor | None = None
    generators: dict[Stream, torch.Generator] | None = None

    def rng(self, stream: Stream) -> torch.Generator | Stream:
        r"""Get the source of randomness of a stream.

        Args:
            stream: The stream.

        Returns:
            The stream, or in a loop over time the generator of the
                stream, which keeps its state between the steps.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream
        >>> from startorch.core.expr import Context
        >>> Context(2, torch.device("cpu"), Stream(1)).rng(Stream(1))
        Stream(seed=1, path=())

        ```
        """
        if self.generators is None:
            return stream
        if stream not in self.generators:
            self.generators[stream] = stream.torch(self.device)
        return self.generators[stream]

    def generator(self, stream: Stream) -> torch.Generator:
        r"""Get the random number generator of a stream.

        Args:
            stream: The stream.

        Returns:
            The generator, on the device of the call.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream
        >>> from startorch.core.expr import Context
        >>> context = Context(2, torch.device("cpu"), Stream(1))
        >>> context.generator(Stream(1)).initial_seed()
        289725068058742651

        ```
        """
        rng = self.rng(stream)
        return rng if isinstance(rng, torch.Generator) else rng.torch(self.device)


class Expr(Component, ABC):
    r"""Define the base class of the expressions: a value for each
    example.

    The values of an expression have the shape
    ``(num_examples, *event)``, or ``(num_examples, length, *event)``
    if it has a time axis, where ``event`` is the event shape that
    ``infer`` gives. An expression has a time axis if it declares one or
    if one of its inputs has one. An input without time axis is then
    repeated over time. An expression reads other expressions, its
    ``inputs``, so expressions form a tree. A child class implements
    ``infer`` and ``compute``, and ``inputs`` if it reads other
    expressions.

    Each expression of a tree has its own random stream, named by the
    names of the arguments from the root. So an expression object that
    is used twice gives two independent values: put it in a
    ``Model`` and refer to it by its name to share its values.

    ``+``, ``-``, ``*``, ``/``, ``**`` (with a number), ``@``, the
    unary ``-``, ``abs``, ``<``, ``<=``, ``>``, ``>=`` and ``[...]`` apply
    operations of ``startorch.ops``. A comparison gives the values 0 and
    1, and ``[...]`` indexes the event dimensions, not the examples or
    the time steps. ``==`` keeps its meaning for Python objects, and an
    expression has no truth value and cannot be iterated.

    Example usage:

    ```pycon

    >>> from startorch.laws import Normal, Uniform
    >>> Normal(mean=Uniform(-1.0, 1.0), shape=(3,)).sample(4, rng=1).shape
    torch.Size([4, 3])

    ```
    """

    def __add__(self, other: object) -> Expr:
        return _operate("add", self, other)

    def __radd__(self, other: object) -> Expr:
        return _operate("add", other, self)

    def __sub__(self, other: object) -> Expr:
        return _operate("sub", self, other)

    def __rsub__(self, other: object) -> Expr:
        return _operate("sub", other, self)

    def __mul__(self, other: object) -> Expr:
        return _operate("mul", self, other)

    def __rmul__(self, other: object) -> Expr:
        return _operate("mul", other, self)

    def __truediv__(self, other: object) -> Expr:
        return _operate("truediv", self, other)

    def __rtruediv__(self, other: object) -> Expr:
        return _operate("truediv", other, self)

    def __matmul__(self, other: object) -> Expr:
        return _operate("matmul", self, other)

    def __rmatmul__(self, other: object) -> Expr:
        return _operate("matmul", other, self)

    def __pow__(self, exponent: float) -> Expr:
        return _operate("pow", self, exponent=exponent)

    def __neg__(self) -> Expr:
        return _operate("neg", self)

    def __abs__(self) -> Expr:
        return _operate("abs", self)

    def __lt__(self, other: object) -> Expr:
        return _operate("lt", self, other)

    def __le__(self, other: object) -> Expr:
        return _operate("le", self, other)

    def __gt__(self, other: object) -> Expr:
        return _operate("lt", other, self)

    def __ge__(self, other: object) -> Expr:
        return _operate("le", other, self)

    def __getitem__(self, index: object) -> Expr:
        return _operate("getitem", self, index=index)

    # ``__getitem__`` alone would make an expression iterable, without end
    __iter__ = None

    def __bool__(self) -> bool:
        # ``0 < x < 1`` would otherwise be ``x < 1``
        msg = "An expression has no truth value: it is not one value, and comparisons do not chain"
        raise TypeError(msg)

    @property
    def stream_key(self) -> str | None:
        r"""The name of the random stream of the expression and of its
        inputs, which replaces the one of its position, or ``None``."""
        return None

    @property
    def inputs(self) -> dict[str, Expr]:
        r"""The expressions that this expression reads, by argument
        name."""
        return {}

    @abstractmethod
    def infer(self, variables: Mapping[str, Var]) -> Var:
        r"""Describe the values from the description of the inputs.

        Args:
            variables: The description of each input, by argument name.

        Returns:
            The description of the values.

        Raises:
            TypeError: if the kind of an input is not supported.
            ValueError: if the shape or the number of categories of an
                input is not supported.
        """

    @abstractmethod
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        r"""Compute the values from the values of the inputs.

        Args:
            values: The value of each input, by argument name. They must
                not be modified.
            variables: The description of each input.
            context: The number of examples and the device.
            stream: The random stream of the expression.

        Returns:
            A new tensor of shape ``(context.num_examples, *event)``, on
                ``context.device``.
        """

    def input_context(self, context: Context) -> Context:
        r"""Get the context in which the inputs are computed.

        A child class overrides this method if its inputs have another
        length than its values.

        Args:
            context: The context of the call.

        Returns:
            The context of the inputs, the one of the call by default.
        """
        return context

    def prepare(
        self, variables: Mapping[str, Var], *, context: Context, stream: Stream
    ) -> Callable[[Mapping[str, torch.Tensor]], torch.Tensor]:
        r"""Make the function that computes the values, to call it many
        times, see ``compile_tree``.

        A child class overrides this method to do once the work that does
        not depend on the values.

        Args:
            variables: The description of each input.
            context: The context of the calls.
            stream: The random stream of the expression.

        Returns:
            A function of the values of the inputs that gives the values
                of ``compute``.
        """
        return lambda values: self.compute(values, variables, context=context, stream=stream)

    def compute_over_time(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        r"""Compute the values of an expression with a time axis.

        By default the inputs without time axis are repeated over time and
        the steps are computed as examples with ``compute``, so no
        expression has to handle time. An expression that combines the
        time steps overrides this method.

        Args:
            values: The value of each input, by argument name.
            variables: The description of each input.
            context: The context of the call, with a ``length``.
            stream: The random stream of the expression.

        Returns:
            A new tensor of shape ``(num_examples, length, *event)``.

        Raises:
            ValueError: if the context has no length.
        """
        aligned = repeat_over_time(values, variables, context)
        num_examples, length = context.num_examples, aligned.length
        num_steps = num_examples * length
        output = self.compute(
            {
                name: value.reshape(num_steps, *value.shape[2:])
                for name, value in aligned.values.items()
            },
            variables,
            context=replace(context, num_examples=num_steps, length=None, mask=None),
            stream=stream,
        )
        return output.reshape(num_examples, length, *output.shape[1:])

    def sample(
        self,
        num_examples: int,
        *,
        length: int | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        r"""Sample the values of the expression.

        Args:
            num_examples: The number of examples, at least 0.
            length: The number of time steps, at least 0. It is required
                if, and only if, the values have a time axis.
            rng: The source of randomness, see ``Stream.from_rng``.
            device: The device of the values. ``None`` means the device
                of ``rng`` if it is a ``torch.Generator``, otherwise the
                default device of ``torch``.

        Returns:
            A new tensor of shape ``(num_examples, *event)``, or
                ``(num_examples, length, *event)``.

        Raises:
            TypeError: if ``num_examples`` or ``length`` is not an
                integer or ``rng`` is not a source of randomness.
            ValueError: if ``num_examples`` or ``length`` is negative,
                ``length`` does not match the time axis, or the
                expression refers to a variable of a model.

        Example usage:

        ```pycon

        >>> from startorch.laws import Uniform
        >>> Uniform().sample(3, rng=1).shape
        torch.Size([3])

        ```
        """
        context = make_context(num_examples, length=length, rng=rng, device=device)
        variables = infer_tree(self, {})
        check_length(length, variables[id(self)].time)
        return evaluate(self, {}, variables, context=context, stream=context.stream)[0]

    @classmethod
    def resolve(cls, value: object) -> Any:
        r"""Get an expression from an expression, a configuration, the
        name of a variable, a number, nested lists or a tensor.

        Args:
            value: The value.

        Returns:
            The expression.

        Raises:
            TypeError: if the value does not give an instance of this
                class.

        Example usage:

        ```pycon

        >>> from startorch.core import Expr
        >>> Expr.resolve("x")
        Ref(name='x')

        ```
        """
        if isinstance(value, str):
            value = Ref(value)
        elif isinstance(value, (numbers.Real, torch.Tensor)):
            value = Constant(value)
        elif isinstance(value, (list, tuple)):
            value = Constant(to_data_tensor(value))
        return super().resolve(value)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {key: unwrap(value) for key, value in super()._get_repr_args().items()}


class Ref(Expr):
    r"""Implement the reference to a variable of a model.

    Args:
        name: The name of the variable.

    Raises:
        TypeError: if ``name`` is not a string.

    Example usage:

    ```pycon

    >>> from startorch.core import Model, Ref
    >>> from startorch.laws import Uniform
    >>> batch = Model({"x": Uniform(), "y": Ref("x")}).sample(3)
    >>> list(batch)
    ['x', 'y']

    ```
    """

    def __init__(self, name: str) -> None:
        super().__init__()
        validate_isinstance(name, str, name="name")
        self._name = name

    @property
    def name(self) -> str:
        r"""The name of the variable."""
        return self._name

    @property
    def key(self) -> str:
        r"""The key of the value that the expression reads."""
        return self._name

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {"name": self._name}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        msg = f"The variable {self._name!r} can only be read in a model"
        raise ValueError(msg)

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        msg = f"The variable {self._name!r} can only be read in a model"
        raise ValueError(msg)


class Constant(Expr):
    r"""Implement an expression with the same value for all the examples.

    It draws no random number.

    Args:
        value: A number, a ``bool`` or a tensor. The shape of a tensor
            is the event shape. A tensor is copied.
        time: If ``True``, the expression has a time axis, and the value
            is the one of all the steps.
        categories: The number of categories of integer values, or
            ``None``. The values have to be in ``[0, categories)``.

    Raises:
        TypeError: if ``value`` is not a number or a tensor,
            ``time`` is not a boolean or ``categories`` is not an
            integer.
        ValueError: if ``categories`` is lower than 1, is given for
            values that are not integers or a value is not in
            ``[0, categories)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Constant
    >>> Constant(torch.tensor([1.0, 2.0])).sample(2)
    tensor([[1., 2.],
            [1., 2.]])

    ```
    """

    def __init__(
        self,
        value: bool | float | numbers.Real | torch.Tensor,
        *,
        time: bool = False,
        categories: int | None = None,
    ) -> None:
        super().__init__()
        validate_isinstance(time, bool, name="time")
        self._time = time
        validate_isinstance(value, (numbers.Real, torch.Tensor), name="value")
        if isinstance(value, torch.Tensor):
            self._value = value.detach().clone()
        elif isinstance(value, bool):
            self._value = value
        else:
            self._value = int(value) if isinstance(value, numbers.Integral) else float(value)
        self._categories = categories
        if categories is not None:
            tensor = self.tensor
            # ``Var`` checks the number of categories and the kind
            Var(kind_of(tensor.dtype), categories=categories)
            check_in_categories(tensor, categories)

    @property
    def tensor(self) -> torch.Tensor:
        r"""The value as a tensor, which must not be modified."""
        return to_data_tensor(self._value)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {"value": self._value, "time": self._time, "categories": self._categories}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        value = self.tensor
        return Var(
            kind_of(value.dtype), tuple(value.shape), time=self._time, categories=self._categories
        )

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        if isinstance(self._value, torch.Tensor):
            value = self._value.to(context.device)
            return value.expand(context.num_examples, *value.shape).clone()
        return torch.full((context.num_examples,), self._value, device=context.device)


def check_in_categories(value: torch.Tensor, categories: int) -> None:
    r"""Check that integer values are categories.

    Args:
        value: The values.
        categories: The number of categories.

    Raises:
        ValueError: if a value is not in ``[0, categories)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.expr import check_in_categories
    >>> check_in_categories(torch.tensor([0, 2]), 3)

    ```
    """
    if ((value < 0) | (value >= categories)).any():
        msg = f"The values have to be categories in [0, {categories})"
        raise ValueError(msg)


def as_expr(value: object) -> Expr:
    r"""Get an expression from a value.

    Args:
        value: An expression, its configuration, the name of a variable,
            a number, nested lists or a tensor.

    Returns:
        The expression.

    Raises:
        TypeError: if the value does not give an expression.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import as_expr
    >>> as_expr(2.0)
    Constant(value=2.0, time=False, categories=None)

    ```
    """
    return Expr.resolve(value)


def unwrap(value: Any) -> Any:
    r"""Get the short form of a value for a representation or a
    configuration.

    Args:
        value: The value.

    Returns:
        The name of a ``Ref``, the value of a ``Constant`` without time
            axis and without categories, which the value alone gives
            back, the unwrapped items of a dictionary, a list or a tuple,
            otherwise the value itself.

    Example usage:

    ```pycon

    >>> from startorch.core import Ref
    >>> from startorch.core.expr import unwrap
    >>> unwrap({"a": Ref("x")})
    {'a': 'x'}

    ```
    """
    # a child class of ``Ref`` reads another value, so it keeps its class
    if type(value) is Ref:
        return value.name
    if isinstance(value, Constant) and not value._time and value._categories is None:
        return value._value
    if isinstance(value, dict):
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(unwrap(item) for item in value)
    return value


def make_context(
    num_examples: int,
    *,
    length: int | None = None,
    rng: torch.Generator | Stream | int | None,
    device: torch.device | str | None,
) -> Context:
    r"""Check the arguments of ``sample``.

    Args:
        num_examples: The number of examples.
        length: The number of time steps, or ``None``.
        rng: The source of randomness.
        device: The requested device, or ``None``.

    Returns:
        The context of the call.

    Raises:
        TypeError: if ``num_examples`` or ``length`` is not an integer.
        ValueError: if ``num_examples`` or ``length`` is negative.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import make_context
    >>> make_context(2, rng=1, device="cpu")
    Context(num_examples=2, device=device(type='cpu'), stream=Stream(seed=1, path=()), length=None, mask=None, generators=None)

    ```
    """
    validate_int(num_examples, name="num_examples")
    if num_examples < 0:
        msg = f"`num_examples` has to be non-negative (received {num_examples})"
        raise ValueError(msg)
    if length is not None:
        validate_int(length, name="length")
        validate_ge(length, 0, name="length")
        length = int(length)
    return Context(
        int(num_examples), resolve_device(rng, device), Stream.from_rng(rng), length=length
    )


def infer_tree(expr: Expr, env: Mapping[str, Var]) -> dict[int, Var]:
    r"""Describe all the expressions of a tree.

    Args:
        expr: The root of the tree.
        env: The description of the variables that a ``Ref`` can read.

    Returns:
        The description of each expression of the tree, by the ``id``
            of the expression.

    Raises:
        TypeError: if an expression does not support the kind of its
            inputs.
        ValueError: if an expression does not support its inputs, or
            refers to a variable that is not in ``env``.

    Example usage:

    ```pycon

    >>> from startorch.core import Constant
    >>> from startorch.core.expr import infer_tree
    >>> expr = Constant(1.0)
    >>> infer_tree(expr, {})[id(expr)]
    Var(kind='float', shape=(), time=False, categories=None)

    ```
    """
    found: dict[int, Var] = {}

    def visit(node: Expr) -> Var:
        r"""Describe an expression after its inputs."""
        if isinstance(node, Ref) and node.key in env:
            var = env[node.key]
        else:
            inputs = {name: visit(child) for name, child in node.inputs.items()}
            var = node.infer(inputs)
            if any(item.time for item in inputs.values()):
                var = replace(var, time=True)
        found[id(node)] = var
        return var

    visit(expr)
    return found


def evaluate(
    expr: Expr,
    env: Mapping[str, torch.Tensor],
    variables: Mapping[int, Var],
    *,
    context: Context,
    stream: Stream,
) -> tuple[torch.Tensor, Var]:
    r"""Compute the value of a tree of expressions.

    Args:
        expr: The root of the tree.
        env: The values of the variables that a ``Ref`` can read.
        variables: The description of each expression, from
            ``infer_tree``.
        context: The context of the call.
        stream: The random stream of the root. The stream of an input is
            the child named by its argument. An expression with a
            ``stream_key`` uses the child of the stream of the call
            instead.

    Returns:
        The value and its description.

    Raises:
        TypeError: if an expression gives values of another kind than
            the one of its description.
        ValueError: if an expression gives values of another shape than
            the one of its description.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Constant, Stream
    >>> from startorch.core.expr import Context, evaluate, infer_tree
    >>> expr = Constant(1.0)
    >>> value, var = evaluate(
    ...     expr,
    ...     {},
    ...     infer_tree(expr, {}),
    ...     context=Context(2, torch.device("cpu"), Stream(1)),
    ...     stream=Stream(1),
    ... )
    >>> value
    tensor([1., 1.])

    ```
    """
    var = variables[id(expr)]
    if isinstance(expr, Ref):
        return env[expr.key], var
    if expr.stream_key is not None:
        stream = context.stream.child("outputs").child(expr.stream_key)
    values, inputs = {}, {}
    child_context = expr.input_context(context)
    for name, child in expr.inputs.items():
        values[name], inputs[name] = evaluate(
            child, env, variables, context=child_context, stream=stream.child(name)
        )
    if var.time:
        value = expr.compute_over_time(values, inputs, context=context, stream=stream)
    else:
        value = expr.compute(values, inputs, context=context, stream=stream)
    check_value(value, var, context, expr)
    return value, var


def _operate(name: str, *inputs: object, **kwargs: Any) -> Expr:
    r"""Apply an arithmetic operation to expressions.

    Args:
        name: The name of the operator in ``OPERATORS``.
        *inputs: The inputs.
        **kwargs: The arguments of the operation.

    Returns:
        The expression.
    """
    return OPERATORS[name](**kwargs)(*inputs)


def check_length(length: int | None, time: bool) -> None:
    r"""Check that a length is given if, and only if, there is a time
    axis.

    Args:
        length: The number of time steps, or ``None``.
        time: ``True`` if a value has a time axis.

    Raises:
        ValueError: if the length is missing or useless.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import check_length
    >>> check_length(5, time=True)

    ```
    """
    if time and length is None:
        msg = "`length` is required: a value has a time axis"
        raise ValueError(msg)
    if not time and length is not None:
        msg = f"`length` cannot be given: no value has a time axis (received {length})"
        raise ValueError(msg)


class Aligned(NamedTuple):
    r"""Describe the values of inputs aligned on the time axis.

    Args:
        values: The value of each input, of shape
            ``(num_examples, length, *event)``.
        length: The number of time steps.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import Aligned
    >>> Aligned({}, 3).length
    3

    ```
    """

    values: dict[str, torch.Tensor]
    length: int


def repeat_over_time(
    values: Mapping[str, torch.Tensor], variables: Mapping[str, Var], context: Context
) -> Aligned:
    r"""Repeat over time the values that have no time axis.

    Args:
        values: The value of each input.
        variables: The description of each input.
        context: The context of the call.

    Returns:
        The aligned values and the length.

    Raises:
        ValueError: if the context has no length.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream, Var
    >>> from startorch.core.expr import Context, repeat_over_time
    >>> context = Context(1, torch.device("cpu"), Stream(1), length=2)
    >>> repeat_over_time({"a": torch.tensor([3])}, {"a": Var("int")}, context).values
    {'a': tensor([[3, 3]])}

    ```
    """
    length = context.length
    if length is None:
        msg = "`length` is required: a value has a time axis"
        raise ValueError(msg)
    aligned = {
        name: (
            value
            if variables[name].time
            else value.unsqueeze(1).expand(value.shape[0], length, *value.shape[1:])
        )
        for name, value in values.items()
    }
    return Aligned(aligned, length)


def compile_tree(
    expr: Expr, variables: Mapping[int, Var], *, context: Context, stream: Stream
) -> Callable[[Mapping[str, torch.Tensor]], torch.Tensor]:
    r"""Make a function that computes a tree of expressions, to compute it
    many times, as in the loop of a recurrence.

    The values are the ones of ``evaluate``, but the streams of the
    expressions are made once, a constant is computed once and the
    values are not checked.

    Args:
        expr: The root of the tree. It has no time axis.
        variables: The description of each expression, from
            ``infer_tree``.
        context: The context of the calls.
        stream: The random stream of the root, see ``evaluate``.

    Returns:
        A function that takes the values of the variables that a ``Ref``
            can read, and returns the value of the tree. The value must
            not be modified.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Ref, Stream, Var
    >>> from startorch.core.expr import Context, compile_tree, infer_tree
    >>> expr = Ref("x") * 2
    >>> function = compile_tree(
    ...     expr,
    ...     infer_tree(expr, {"x": Var("float")}),
    ...     context=Context(1, torch.device("cpu"), Stream(1)),
    ...     stream=Stream(1),
    ... )
    >>> function({"x": torch.tensor([3.0])})
    tensor([6.])

    ```
    """
    if isinstance(expr, Ref):
        key = expr.key
        return lambda env: env[key]
    if expr.stream_key is not None:
        stream = context.stream.child("outputs").child(expr.stream_key)
    children = {
        name: compile_tree(child, variables, context=context, stream=stream.child(name))
        for name, child in expr.inputs.items()
    }
    inputs = {name: variables[id(child)] for name, child in expr.inputs.items()}
    if isinstance(expr, Constant):
        constant = expr.compute({}, inputs, context=context, stream=stream)
        return lambda _: constant

    compute = expr.prepare(inputs, context=context, stream=stream)

    def function(env: Mapping[str, torch.Tensor]) -> torch.Tensor:
        r"""Compute the value of the tree."""
        return compute({name: child(env) for name, child in children.items()})

    return function


def check_value(value: torch.Tensor, var: Var, context: Context, expr: Expr) -> None:
    r"""Check that the value of an expression matches its description.

    Only the data type and the shape are checked, so no value is read
    from the device.

    Args:
        value: The value.
        var: The description.
        context: The context of the call.
        expr: The expression, for the error messages.

    Raises:
        TypeError: if the data type is not of the described kind.
        ValueError: if the shape is not the described one.
    """
    if kind_of(value.dtype) != var.kind:
        msg = (
            f"{type(expr).__qualname__} has to give values of kind {var.kind!r} "
            f"(received {value.dtype})"
        )
        raise TypeError(msg)
    time = (context.length,) if var.time else ()
    shape = (context.num_examples, *time, *var.shape)
    if value.shape != shape:
        msg = (
            f"{type(expr).__qualname__} has to give values of shape {shape} "
            f"(received {tuple(value.shape)})"
        )
        raise ValueError(msg)

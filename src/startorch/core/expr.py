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
    "check_sizes",
    "make_tasks",
    "mask_name",
    "repeat_over_axis",
    "sample_masks",
    "split_sizes",
    "split_tasks",
]

import numbers
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Self, TypeVar

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance, validate_range
from typing_extensions import override

from startorch.core.axes import normalize_axes
from startorch.core.component import Component
from startorch.core.keys import Keys, NoiseRequest
from startorch.core.stream import Stream, resolve_device
from startorch.core.var import Var, kind_of
from startorch.utils.mask import apply_masks, make_mask
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from startorch.core.density import DensityInputs


# the class of the operation of each operator of the expressions, filled by
# ``startorch.core.arithmetic``, which imports this module
OPERATORS: dict[str, Callable[..., Callable[..., Expr]]] = {}

_T = TypeVar("_T")


@dataclass(frozen=True)
class Context:
    r"""Describe a call of ``sample``.

    Args:
        num_examples: The number of examples.
        device: The device of the values.
        stream: The random stream of the call.
        length: For an expression that works on an axis, the number of
            steps of this axis, otherwise ``None``.
        mask: The padding mask of this axis, of shape
            ``(num_examples, length)``, or ``None`` if all the sequences
            have the same length.
        loop: In a loop over time, the noise of each stream, which the
            steps share so each step draws new values, or ``None``
            outside a loop.
        checks: The conditions that the parameters computed by the
            call have to satisfy, read once at its end, see
            ``run_checked``. ``None`` means that they are read where
            they are found.
        noise: The noise computed in advance for some streams, see
            ``startorch.core.keys.fill_noise``.
        indices: The index of each example of the call, which may have
            several steps in ``num_examples``. ``None`` means
            ``0`` to ``num_examples - 1``.
        tasks: The task of each example, or ``None`` if they are all of
            the task 0.
        sizes: The number of steps of each axis, by name.
        masks: The padding mask of each axis of variable size, by name.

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
    loop: dict[Stream, Keys] | None = None
    checks: list[torch.Tensor] | None = None
    noise: dict[Stream, tuple[NoiseRequest, torch.Tensor]] | None = None
    indices: torch.Tensor | None = None
    tasks: torch.Tensor | None = None
    sizes: Mapping[str, int] = field(default_factory=dict)
    masks: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def keys(self, stream: Stream) -> Keys:
        r"""Get the noise of a stream.

        Args:
            stream: The stream.

        Returns:
            The noise of the examples, on the device of the call. In a
                loop over time, it is the same object at each step.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream
        >>> from startorch.core.expr import Context
        >>> context = Context(2, torch.device("cpu"), Stream(1))
        >>> context.keys(Stream(1)).uniform((2,)).shape
        torch.Size([2])

        ```
        """
        if self.loop is not None and stream in self.loop:
            return self.loop[stream]
        indices = self.indices
        if indices is None:
            indices = torch.arange(self.num_examples, device=self.device)
        keys = Keys(stream.key(), indices, loop=self.loop is not None, tasks=self.tasks)
        if self.noise and stream in self.noise:
            keys.prefetch(*self.noise.pop(stream))
        if self.loop is not None:
            self.loop[stream] = keys
        return keys


class Expr(Component, ABC):
    r"""Define the base class of the expressions: a value for each
    example.

    The values of an expression have the shape
    ``(num_examples, *axes, *event)``, where ``event`` is the event
    shape that ``infer`` gives and ``axes`` are named axes, such as
    ``time``. An expression has the axes that ``infer`` gives and the
    ones of its inputs: values align by axis name, and a value without
    an axis is repeated. An expression reads other expressions, its
    ``inputs``, so expressions form a graph, which is compiled into a
    ``Plan``. A child class implements ``infer`` and ``compute``, and
    ``inputs`` if it reads other expressions.

    An expression that combines the steps of an axis, such as a
    cumulative sum, gives the names of the axes with ``axis``. It then
    sees these axes as the dimensions that follow the examples. Any other
    axis is handled by the executor, so no expression has to.

    Each expression of a graph has its own random stream, named by the
    names of the arguments from the root. An expression object that is
    used twice is one value, so ``u - u`` is zero. Two objects give two
    independent values.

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

    shareable: ClassVar[bool] = True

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
    def axis(self) -> str | tuple[str, ...] | None:
        r"""The axes whose steps the expression combines, or ``None`` if
        each value only depends on the values of the same steps.

        A tuple gives several axes, such as ``('node', 'node')``.
        """
        return None

    @property
    def input_length(self) -> int | None:
        r"""The number of steps of ``axis`` of the inputs if it is not
        the one of the values, otherwise ``None``."""
        return None

    @property
    def inputs(self) -> dict[str, Expr]:
        r"""The expressions that this expression reads, by argument
        name."""
        return {}

    @property
    def draws(self) -> bool:
        r"""``True`` if the expression draws random numbers itself, not
        only through its inputs.

        An expression that draws has to give ``True``, otherwise the
        queries of a model compute its value as if it was deterministic.
        """
        return False

    @property
    def step(self) -> dict[str, Expr]:
        r"""The expressions that this expression computes itself, such
        as the step of a recurrence. Unlike ``inputs``, they are not
        computed by the plan that computes this expression."""
        return {}

    def noise_request(self, var: Var, *, context: Context, stream: Stream) -> NoiseRequest | None:
        r"""Describe the noise that the expression will draw, to compute
        it with the one of other expressions, see
        ``startorch.core.keys.fill_noise``.

        Args:
            var: The description of the values.
            context: The context of the expression.
            stream: The random stream of the expression.

        Returns:
            ``None``: the noise is not computed in advance.

        Example usage:

        ```pycon

        >>> from startorch.core import Ref, Var
        >>> Ref("x").noise_request(Var("float"), context=None, stream=None) is None
        True

        ```
        """
        del var, context, stream

    @property
    def has_density(self) -> bool:
        r"""``True`` if the expression can have a density, that is it
        overrides ``log_density``."""
        return type(self).log_density is not Expr.log_density

    @property
    def has_transition(self) -> bool:
        r"""Indicate if the values are the states of a recurrence that
        ``initial_state`` and ``next_state`` give one step at a time."""
        return False

    def initial_state(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        num_examples: int,
    ) -> torch.Tensor:
        r"""Get the state before the first step.

        Args:
            values: The value of each input.
            variables: The description of each input.
            num_examples: The number of examples.

        Returns:
            The state, of shape ``(num_examples, *event)``.

        Raises:
            NotImplementedError: if ``has_transition`` is ``False``.

        Example usage:

        ```pycon

        >>> from startorch.core import Constant
        >>> Constant(1.0).has_transition
        False

        ```
        """
        del values, variables, num_examples
        msg = f"{type(self).__qualname__} is not a recurrence"
        raise NotImplementedError(msg)

    def next_state(
        self,
        previous: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        r"""Draw the state of a step from the previous one.

        Args:
            previous: The previous state, of shape
                ``(num_examples, *event)``.
            values: The value of each input.
            variables: The description of each input.
            context: The context of the call.
            stream: The random stream of the step.

        Returns:
            The state, of the shape of ``previous``.

        Raises:
            NotImplementedError: if ``has_transition`` is ``False``.

        Example usage:

        ```pycon

        >>> from startorch.core import Constant
        >>> Constant(1.0).has_transition
        False

        ```
        """
        del previous, values, variables, context, stream
        msg = f"{type(self).__qualname__} is not a recurrence"
        raise NotImplementedError(msg)

    @property
    def is_chain(self) -> bool:
        r"""Indicate if the values are the states of a Markov chain,
        whose probabilities ``chain_parameters`` gives."""
        return type(self).chain_parameters is not Expr.chain_parameters

    def chain_parameters(self, inputs: DensityInputs) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Compute the probabilities of the Markov chain whose states are
        the values of the expression.

        Args:
            inputs: The values of the inputs.

        Returns:
            The probabilities of the first state, of shape
                ``(num_examples, num_states)``, and of the transitions,
                of shape ``(num_examples, num_states, num_states)``.

        Raises:
            NotImplementedError: if the values are not the states of a
                chain, or its probabilities are random.

        Example usage:

        ```pycon

        >>> from startorch.core import Constant
        >>> Constant(1.0).is_chain
        False

        ```
        """
        del inputs  # not a chain by default
        msg = f"{type(self).__qualname__} is not a Markov chain"
        raise NotImplementedError(msg)

    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor | None:
        r"""Compute the log density of values of the expression, from
        the values and densities of its inputs.

        Args:
            value: The values, of shape
                ``(num_examples, *axes, *event)``.
            inputs: The values and densities of the inputs.

        Returns:
            The log density of each example, or of each step if the
                steps are independent, of shape
                ``(num_examples, *axes)``, or ``None`` if there is no
                closed form.

        Raises:
            ValueError: if a parameter is not valid.
            NotImplementedError: if there is no density for these values
                of the inputs.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Constant
        >>> Constant(1.0).log_density(torch.ones(2), None) is None
        True

        ```
        """
        del value, inputs  # no closed form by default
        return None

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

        The executor computes the steps of the axes as examples, so an
        expression only sees its own ``axis``, and the descriptions of
        the values only have this one.

        Args:
            values: The value of each input, by argument name. They must
                not be modified.
            variables: The description of each input.
            context: The number of examples, the device, and the number
                of steps of ``axis``.
            stream: The random stream of the expression.

        Returns:
            A new tensor of shape ``(context.num_examples, *event)``, or
                ``(context.num_examples, context.length, *event)`` if the
                values have ``axis``, on ``context.device``.
        """

    @property
    def batches_steps(self) -> bool:
        r"""``True`` if the steps of a loop can be computed at once, as
        examples or by drawing them together, and give the values that
        the loop would give."""
        return False

    def lower(
        self,
        names: Sequence[str],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> Callable[..., torch.Tensor]:
        r"""Make the function of the inputs that ``compute`` is, for a
        program.

        A child class overrides this method to resolve once what does not
        change from one call to the next.

        Args:
            names: The argument name of each input, in the order of the
                arguments of the function.
            variables: The description of each input.
            context: The context of the node.
            stream: The random stream of the node.

        Returns:
            The function, which takes the value of each input.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Constant, Stream
        >>> from startorch.core.expr import Context
        >>> context = Context(2, torch.device("cpu"), Stream(1))
        >>> Constant(1.0).lower((), {}, context=context, stream=Stream(1))()
        tensor([1., 1.])

        ```
        """
        compute = self.compute

        def function(*values: torch.Tensor) -> torch.Tensor:
            r"""Compute the values from the values of the inputs."""
            return compute(
                dict(zip(names, values, strict=True)), variables, context=context, stream=stream
            )

        return function

    def sample(
        self,
        num_examples: int | None = None,
        *,
        index: Sequence[int] | torch.Tensor | None = None,
        sizes: Mapping[str, int | tuple[int, int]] | None = None,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
        split: str | None = None,
        tasks: int | Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Sample the values of the expression.

        Args:
            num_examples: The number of examples, at least 0: the
                examples 0 to ``num_examples - 1``.
            index: The index of each example, instead of
                ``num_examples``, such as ``range(64, 128)``. The values
                of an example only depend on its index, the expression
                and ``rng``.
            sizes: The number of steps of each axis of the values, at
                least 0, such as ``{"time": 100}``. With a pair
                ``(min, max)``, the size of each example is drawn
                uniformly in ``[min, max]``, the axis has ``max`` steps
                and the padded steps are 0. The mask of these steps is
                only given by ``Model.sample``.
            rng: The source of randomness, see ``Stream.from_rng``.
            device: The device of the values. ``None`` means the device
                of ``rng`` if it is a ``torch.Generator``, otherwise the
                default device of ``torch``.
            split: The name of the split. Two splits of a seed have the
                same shared values and independent examples.
            tasks: The tasks: their number, for the tasks 0 to
                ``tasks - 1``, or the index of each one. ``None`` means
                the task 0, without a dimension for the tasks.

        Returns:
            A new tensor of shape ``(num_examples, *axes, *event)``, or
                ``(*axes, *event)`` if it is shared. With ``tasks``, the
                shape starts with the number of tasks.

        Raises:
            TypeError: if ``num_examples`` or a size is not an integer,
                ``sizes`` is not a mapping, ``index`` is not a sequence of
                integers or ``rng`` is not a source of randomness.
            ValueError: if both or none of ``num_examples`` and
                ``index`` are given, ``index`` is not 1-dimensional,
                ``num_examples``, an index or a size is negative,
                ``sizes`` are not the ones of the axes, or the
                expression refers to a variable of a model.

        Example usage:

        ```pycon

        >>> from startorch.laws import Uniform
        >>> Uniform().sample(3, rng=1).shape
        torch.Size([3])

        ```
        """
        # these modules import this module
        from startorch.core.graph import check_one_value  # noqa: PLC0415
        from startorch.core.plan import (  # noqa: PLC0415
            Plan,
            assign_paths,
            execute,
            task_contexts,
        )

        check_one_value([("the expression", self)])

        paths: dict = {}
        assign_paths(self, paths)
        plan = Plan()
        node = plan.add(self, inputs={}, paths=paths)
        var = plan.nodes[node].var
        sizes, minima = split_sizes(sizes, var.axes, ())
        context = make_context(num_examples, sizes=sizes, rng=rng, device=device, index=index)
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
        value = run_checked(lambda ctx: execute(plan, ctx, shared), context)[node]
        if var.shared:
            # one value for each task
            return value.squeeze(0) if tasks is None else value
        return split_tasks(apply_masks(value, var.axes, masks), leading)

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

    # two uses of a reference read the same variable anyway
    shareable: ClassVar[bool] = False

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


class Shared(Expr):
    r"""Implement a value that is drawn once per task and shared by its
    examples.

    Everything that ``value`` draws is drawn once per task. It can read
    constants and other shared variables, but not a random value of each
    example. In a batch, a shared value has the shape ``(*axes,
    *event)``, or ``(num_tasks, *axes, *event)`` if ``tasks`` is given.

    Args:
        value: What ``Expr.resolve`` accepts.

    Raises:
        TypeError: if ``value`` does not give an expression.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.core import Shared
    >>> from startorch.laws import Normal
    >>> model = Model({"w": Shared(Normal()), "y": Normal(mean="w")})
    >>> batch = model.sample(4, tasks=3, rng=1, keep="all")
    >>> batch["w"].shape, batch["y"].shape
    (torch.Size([3]), torch.Size([3, 4]))

    ```
    """

    def __init__(self, value: object) -> None:
        super().__init__()
        self._value = as_expr(value)

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {"value": self._value}

    @property
    @override
    def has_density(self) -> bool:
        return True

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        return inputs.log_density("value", value, recovered=True)

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        return variables["value"]

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        return values["value"]


def shared(value: object) -> Shared:
    r"""Make a value that is drawn once per task, see ``Shared``.

    Args:
        value: What ``Expr.resolve`` accepts.

    Returns:
        The shared value.

    Raises:
        TypeError: if ``value`` does not give an expression.

    Example usage:

    ```pycon

    >>> import startorch as st
    >>> from startorch.laws import Normal
    >>> model = st.Model(
    ...     {
    ...         "w": st.shared(Normal(shape=(8,))),
    ...         "x": Normal(shape=(8,)),
    ...         "y": Normal(mean=st.ref("x") @ st.ref("w"), std=0.1),
    ...     }
    ... )
    >>> model.sample(128, tasks=16, rng=0)["y"].shape
    torch.Size([16, 128])

    ```
    """
    return Shared(value)


def ref(name: str) -> Ref:
    r"""Read the value of a variable by its name, see ``Ref``.

    Args:
        name: The name of the variable.

    Returns:
        The reference.

    Raises:
        TypeError: if ``name`` is not a string.

    Example usage:

    ```pycon

    >>> import startorch as st
    >>> st.ref("x")
    Ref(name='x')

    ```
    """
    return Ref(name)


class Constant(Expr):
    r"""Implement an expression with the same value for all the examples.

    It draws no random number. A gradient flows from the samples and the
    densities to a tensor that requires a gradient. The value is the one
    that the tensor has when the expression is built: build the model
    again after an optimizer step.

    Args:
        value: A number, a ``bool`` or a tensor. The shape of a tensor
            is the event shape. A tensor is copied.
        axes: The axes of the expression. The value is the one of all
            their steps.
        categories: The number of categories of integer values, or
            ``None``. The values have to be in ``[0, categories)``.

    Raises:
        TypeError: if ``value`` is not a number or a tensor,
            ``axes`` is not a name or a sequence of names, or
            ``categories`` is not an integer.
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

    # all the uses of a constant have the same value anyway
    shareable: ClassVar[bool] = False

    def __init__(
        self,
        value: bool | float | numbers.Real | torch.Tensor,
        *,
        axes: str | Sequence[str] = (),
        categories: int | None = None,
    ) -> None:
        super().__init__()
        self._axes = normalize_axes(axes)
        validate_isinstance(value, (numbers.Real, torch.Tensor), name="value")
        if isinstance(value, torch.Tensor):
            # the copy keeps the graph of a tensor that requires a gradient
            self._value = value.clone()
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

    def __deepcopy__(self, memo: dict) -> Self:
        # the value never changes, and `torch` cannot copy a tensor with a graph
        return self

    @property
    def tensor(self) -> torch.Tensor:
        r"""The value as a tensor, which must not be modified."""
        return to_data_tensor(self._value)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {"value": self._value, "axes": self._axes, "categories": self._categories}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        value = self.tensor
        return Var(
            kind_of(value.dtype), tuple(value.shape), axes=self._axes, categories=self._categories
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
    Constant(value=2.0, axes=(), categories=None)

    ```
    """
    return Expr.resolve(value)


def unwrap(value: Any) -> Any:
    r"""Get the short form of a value for a representation or a
    configuration.

    Args:
        value: The value.

    Returns:
        The name of a ``Ref``, the value of a ``Constant`` without axes
            and without categories, which the value alone gives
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
    if isinstance(value, Constant) and not value._axes and value._categories is None:
        return value._value
    if isinstance(value, dict):
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(unwrap(item) for item in value)
    return value


def make_context(
    num_examples: int | None = None,
    *,
    index: Sequence[int] | torch.Tensor | None = None,
    sizes: Mapping[str, int] | None = None,
    rng: torch.Generator | Stream | int | None,
    device: torch.device | str | None,
) -> Context:
    r"""Check the arguments of ``sample``.

    Args:
        num_examples: The number of examples, or ``None`` if ``index``
            is given.
        index: The index of each example, or ``None`` for ``0`` to
            ``num_examples - 1``.
        sizes: The number of steps of each axis, or ``None``.
        rng: The source of randomness.
        device: The requested device, or ``None``.

    Returns:
        The context of the call.

    Raises:
        TypeError: if ``num_examples`` or a size is not an integer,
            ``sizes`` is not a mapping or ``index`` is not a sequence of
            integers.
        ValueError: if ``num_examples`` or a size is negative, both
            or none of ``num_examples`` and ``index`` are given, or an
            index is negative.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import make_context
    >>> make_context(index=[4, 5], rng=1, device="cpu").indices
    tensor([4, 5])

    ```
    """
    if sizes is not None:
        validate_isinstance(sizes, Mapping, name="sizes")
    for name, size in (sizes or {}).items():
        validate_int(size, name=f"sizes[{name!r}]")
        validate_ge(size, 0, name=f"sizes[{name!r}]")
    device = resolve_device(rng, device)
    if num_examples is not None and index is None:
        validate_int(num_examples, name="num_examples")
        if num_examples < 0:
            msg = f"`num_examples` has to be non-negative (received {num_examples})"
            raise ValueError(msg)
        indices = torch.arange(int(num_examples), device=device)
    elif index is not None and num_examples is None:
        indices = make_indices(index, device)
    else:
        msg = "Exactly one of `num_examples` and `index` has to be given"
        raise ValueError(msg)
    return Context(
        len(indices),
        device,
        Stream.from_rng(rng),
        indices=indices,
        sizes={name: int(size) for name, size in (sizes or {}).items()},
    )


def make_indices(index: Sequence[int] | torch.Tensor, device: torch.device) -> torch.Tensor:
    r"""Check the indices of examples and make their tensor.

    Args:
        index: The indices.
        device: The device of the tensor.

    Returns:
        A new 1-dimensional ``int64`` tensor.

    Raises:
        TypeError: if ``index`` is not a sequence of integers.
        ValueError: if ``index`` is not 1-dimensional or an index is
            negative.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.expr import make_indices
    >>> make_indices(range(2, 4), torch.device("cpu"))
    tensor([2, 3])

    ```
    """
    if isinstance(index, torch.Tensor):
        tensor = index
    else:
        validate_isinstance(index, (list, tuple, range), name="index")
        tensor = torch.tensor(list(index)) if len(index) else torch.empty(0, dtype=torch.long)
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        msg = f"`index` has to contain integers (received {tensor.dtype})"
        raise TypeError(msg)
    if tensor.ndim != 1:
        msg = f"`index` has to be 1-dimensional (received the shape {tuple(tensor.shape)})"
        raise ValueError(msg)
    if (tensor < 0).any():
        msg = "`index` has to be non-negative"
        raise ValueError(msg)
    return tensor.to(device=device, dtype=torch.long, copy=True)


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


def check_sizes(sizes: Mapping[str, object], axes: Sequence[str]) -> None:
    r"""Check that a size is given for each axis, and only for the axes.

    Args:
        sizes: The size of each axis, by name.
        axes: The names of the axes of the values.

    Raises:
        ValueError: if a size is missing or useless.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import check_sizes
    >>> check_sizes({"time": 5}, ("time",))

    ```
    """
    missing = [axis for axis in dict.fromkeys(axes) if axis not in sizes]
    if missing:
        msg = f"The size of the axes {missing} is required, see `sizes`"
        raise ValueError(msg)
    useless = [axis for axis in sizes if axis not in axes]
    if useless:
        msg = f"`sizes` cannot be given for {useless}: no value has such an axis"
        raise ValueError(msg)


class Aligned(NamedTuple):
    r"""Describe the values of inputs aligned on the axis of an
    expression.

    Attributes:
        values: The value of each input, of shape
            ``(num_examples, length, *event)``.
        length: The number of steps.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import Aligned
    >>> Aligned({}, 3).length
    3

    ```
    """

    values: dict[str, torch.Tensor]
    length: int


def repeat_over_axis(
    values: Mapping[str, torch.Tensor], variables: Mapping[str, Var], context: Context
) -> Aligned:
    r"""Repeat the values that do not have the axis of an expression.

    Args:
        values: The value of each input.
        variables: The description of each input, which only has the axis
            of the expression.
        context: The context of the call.

    Returns:
        The aligned values and the number of steps.

    Raises:
        ValueError: if the context has no length.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream, Var
    >>> from startorch.core.expr import Context, repeat_over_axis
    >>> context = Context(1, torch.device("cpu"), Stream(1), length=2)
    >>> repeat_over_axis({"a": torch.tensor([3])}, {"a": Var("int")}, context).values
    {'a': tensor([[3, 3]])}

    ```
    """
    length = context.length
    if length is None:
        msg = "The number of steps is required: a value has an axis"
        raise ValueError(msg)
    aligned = {
        name: (
            value
            if variables[name].axes
            else value.unsqueeze(1).expand(value.shape[0], length, *value.shape[1:])
        )
        for name, value in values.items()
    }
    return Aligned(aligned, length)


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

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.expr import Constant, Context, check_value
    >>> from startorch.core.var import Var
    >>> context = Context(num_examples=2, device=torch.device("cpu"), stream=None)
    >>> check_value(torch.zeros(2, 3), Var("float", (3,)), context, Constant(1.0))

    ```
    """
    if kind_of(value.dtype) != var.kind:
        msg = (
            f"{type(expr).__qualname__} has to give values of kind {var.kind!r} "
            f"(received {value.dtype})"
        )
        raise TypeError(msg)
    steps = tuple(context.sizes[axis] for axis in var.axes)
    shape = (context.num_examples, *steps, *var.shape)
    if value.shape != shape:
        msg = (
            f"{type(expr).__qualname__} has to give values of shape {shape} "
            f"(received {tuple(value.shape)})"
        )
        raise ValueError(msg)


def run_checked(function: Callable[[Context], _T], context: Context) -> _T:
    r"""Call a function whose checks of computed parameters are read once
    at its end, instead of at each law.

    Reading a condition waits for the device. If one does not hold, the
    function is called again with the conditions read where they are
    found, so it raises the error of the first invalid parameter: the
    random values are the same.

    Args:
        function: The function of the context.
        context: The context.

    Returns:
        The result of the function.

    Raises:
        ValueError: if a parameter is not valid, and what ``function``
            raises.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream
    >>> from startorch.core.expr import Context, run_checked
    >>> context = Context(2, torch.device("cpu"), Stream(1))
    >>> run_checked(lambda ctx: ctx.checks, context)
    []

    ```
    """
    deferred = replace(context, checks=[])
    try:
        result = function(deferred)
    except Exception:
        # an invalid parameter can make a later computation fail
        if _all_hold(deferred):
            raise
    else:
        if _all_hold(deferred):
            return result
    return function(context)


def _all_hold(context: Context) -> bool:
    r"""Read the deferred conditions of a context.

    Args:
        context: The context.

    Returns:
        ``True`` if they all hold, or they cannot be read on the
            device.
    """
    if not context.checks or context.device.type == "meta":
        return True
    return bool(torch.stack(context.checks).all())


def mask_name(axis: str) -> str:
    r"""Get the key of the padding mask of an axis in a batch.

    Args:
        axis: The name of the axis.

    Returns:
        The key.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import mask_name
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
    r"""Check the sizes given to a model or an expression.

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

    >>> from startorch.core.expr import split_sizes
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


def sample_masks(minima: Mapping[str, int], context: Context) -> dict[str, torch.Tensor]:
    r"""Draw the size of each example and make the padding mask of each
    axis of variable size.

    Args:
        minima: The minimum size of each axis of variable size.
        context: The context of the call, whose sizes are the maxima.

    Returns:
        The mask of each axis, of shape ``(num_examples, size)``.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import make_context, sample_masks
    >>> context = make_context(2, sizes={"time": 3}, rng=1, device="cpu")
    >>> sample_masks({"time": 3}, context)["time"].shape
    torch.Size([2, 3])

    ```
    """
    masks = {}
    for axis, minimum in minima.items():
        size = context.sizes[axis]
        keys = context.keys(context.stream.child(mask_name(axis)))
        uniform = keys.uniform((context.num_examples,), dtype=torch.float64)
        lengths = (uniform * (size + 1 - minimum)).long() + minimum
        masks[axis] = make_mask(lengths, size)
    return masks


def make_tasks(tasks: object, device: torch.device) -> torch.Tensor:
    r"""Check the tasks of a call and make their tensor.

    Args:
        tasks: The number of tasks, or the index of each one.
        device: The device of the tensor.

    Returns:
        A 1-dimensional ``int64`` tensor.

    Raises:
        TypeError: if ``tasks`` is not an integer or a sequence of
            integers.
        ValueError: if ``tasks`` or an index is negative, or the indices
            are not 1-dimensional.

    Example usage:

    ```pycon

    >>> from startorch.core.expr import make_tasks
    >>> make_tasks(3, "cpu")
    tensor([0, 1, 2])

    ```
    """
    if isinstance(tasks, numbers.Integral):
        validate_ge(int(tasks), 0, name="tasks")
        return torch.arange(int(tasks), device=device)
    if not isinstance(tasks, (list, tuple, range, torch.Tensor)):
        msg = f"`tasks` has to be an integer or a sequence of integers (received {type(tasks)})"
        raise TypeError(msg)
    return make_indices(tasks, device)


def split_tasks(value: torch.Tensor, leading: int | tuple[int, int]) -> torch.Tensor:
    r"""Separate the dimension of the tasks from the one of the
    examples.

    Args:
        value: The values, whose first dimension has the examples of all
            the tasks.
        leading: The number of examples, or the numbers of tasks and of
            examples.

    Returns:
        The values, of shape ``(*leading, ...)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.expr import split_tasks
    >>> split_tasks(torch.zeros(6), (2, 3)).shape
    torch.Size([2, 3])

    ```
    """
    return value if isinstance(leading, int) else value.reshape(*leading, *value.shape[1:])

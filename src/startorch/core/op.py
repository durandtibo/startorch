r"""Contain the base class of the operations on tensors, and the
expression that applies an operation to expressions."""

from __future__ import annotations

__all__ = ["Apply", "FunctionOp", "Op", "op"]

import importlib
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

from coola.validation import validate_isinstance
from typing_extensions import override

from startorch.core.axes import align_axes
from startorch.core.component import Component
from startorch.core.expr import Expr, as_expr, repeat_over_axis, unwrap
from startorch.utils.mask import apply_masks
from startorch.utils.tensor import insert_dims

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import torch

    from startorch.core.density import DensityInputs
    from startorch.core.expr import Context
    from startorch.core.stream import Stream
    from startorch.core.var import Var


class Op(Component, ABC):
    r"""Define the base class of the operations on tensors.

    An operation is a function: it computes a new tensor from one or
    several tensors, and draws no random number, which only a law does.
    It is used on tensors, on the values of a batch and in a graph of
    variables. A child class implements ``forward`` and ``infer``, and
    ``apply`` checks the number of inputs first. ``num_inputs`` is the
    number of inputs, or ``None`` for any positive number.

    Calling an operation on expressions, names of variables, numbers or
    tensors gives an expression, see ``Apply``. ``min_event_ndim`` is
    the minimum number of event dimensions of the first input of the
    expression.

    An operation with ``takes_mask`` receives the padding mask of a
    model as its last input, if it is given ``num_data_inputs`` inputs.
    An operation that combines the steps of an axis gives its name with
    ``axis``, and receives the axis as the second dimension of its
    inputs. The inputs of ``static_inputs``, by position, do not have
    this axis.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Abs
    >>> op = Abs()
    >>> op
    Abs()
    >>> op.apply(torch.tensor([-2.0, 1.0]))
    tensor([2., 1.])

    ```
    """

    num_inputs: ClassVar[int | None] = 1
    min_event_ndim: ClassVar[int] = 0
    takes_mask: ClassVar[bool] = False
    num_data_inputs: ClassVar[int] = 1
    static_inputs: ClassVar[tuple[int, ...]] = ()

    @property
    def axis(self) -> str | tuple[str, ...] | None:
        r"""The axes whose steps the operation combines, or ``None``.

        The first input then needs this axis, and an operation with
        ``takes_mask`` receives the padding mask of the sequences of
        variable length.
        """
        return None

    def __call__(self, *inputs: object) -> Apply:
        r"""Apply the operation to expressions.

        Args:
            *inputs: The inputs: expressions, their configurations,
                names of variables, numbers or tensors.

        Returns:
            The expression.

        Raises:
            TypeError: if an input does not give an expression.
            ValueError: if the operation does not accept this number of
                inputs.

        Example usage:

        ```pycon

        >>> from startorch.ops import Abs
        >>> Abs()(-2.0).sample(2)
        tensor([2., 2.])

        ```
        """
        return Apply(self, inputs)

    def apply(self, *inputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the value of the inputs.

        Args:
            *inputs: The inputs. They are not modified.

        Returns:
            A new tensor, on the device of the inputs.

        Raises:
            ValueError: if the number of inputs is not the one of the
                operation.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.ops import Sub
        >>> Sub().apply(torch.tensor([3.0]), torch.tensor([1.0]))
        tensor([2.])

        ```
        """
        self.check_num_inputs(len(inputs))
        return self.forward(*inputs)

    def infer_var(self, *variables: Var) -> Var:
        r"""Check the inputs and describe the values of an expression
        that applies the operation.

        Args:
            *variables: The description of each input.

        Returns:
            The description of the values.

        Raises:
            TypeError: if a kind is not supported.
            ValueError: if the number of inputs or a shape is not
                supported.

        Example usage:

        ```pycon

        >>> from startorch.core import Var
        >>> from startorch.ops import Argmax
        >>> Argmax().infer_var(Var("float", (5,)))
        Var(kind='int', shape=(1,), axes=(), categories=5, random=False, shared=False, role=None)

        ```
        """
        self.check_num_inputs(len(variables))
        if len(variables[0].shape) < self.min_event_ndim:
            msg = (
                f"{type(self).__qualname__} needs at least {self.min_event_ndim} event "
                f"dimension(s) (received the event shape {variables[0].shape})"
            )
            raise ValueError(msg)
        return self.infer(*variables)

    def compute_batch(self, values: Sequence[torch.Tensor]) -> torch.Tensor:
        r"""Compute the values of an expression that applies the
        operation.

        Args:
            values: The value of each input, of shape
                ``(num_examples, *event)``.

        Returns:
            The output of ``num_examples`` examples.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.ops import Abs
        >>> Abs().compute_batch([-torch.ones(2)])
        tensor([1., 1.])

        ```
        """
        return self.apply(*values)

    def check_num_inputs(self, num_inputs: int) -> None:
        r"""Check that the operation accepts a number of inputs.

        Args:
            num_inputs: The number of inputs.

        Raises:
            ValueError: if the operation does not accept this number of
                inputs.

        Example usage:

        ```pycon

        >>> from startorch.ops import Sub
        >>> Sub().check_num_inputs(2)

        ```
        """
        expected = self.num_inputs
        if num_inputs < 1 or (expected is not None and num_inputs != expected):
            msg = (
                f"{type(self).__qualname__} takes "
                f"{'at least 1' if expected is None else expected} input(s) "
                f"(received {num_inputs})"
            )
            raise ValueError(msg)

    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        r"""Find the value of one input from the output and the other
        inputs, to compute densities.

        An operation that is a bijection of one of its inputs, when the
        others are fixed, overrides this method. The values of an output
        that the operation cannot give have an infinite
        ``log_abs_det``, so their density is 0.

        Args:
            output: The output of the operation.
            inputs: The value of each input, with the number of
                dimensions of ``output``, and ``None`` for the one to
                find.

        Returns:
            The value of the missing input and the log of the absolute
                value of the derivative of the output with respect to it,
                both broadcastable to ``output``, or ``None`` if the
                operation cannot be inverted for this input.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.ops import Abs, Sub
        >>> Sub().invert(torch.tensor([1.0]), [None, torch.tensor([2.0])])
        (tensor([3.]), tensor([0.]))
        >>> Abs().invert(torch.tensor([1.0]), [None]) is None
        True

        ```
        """
        del output, inputs  # not a bijection by default
        return None

    def split(
        self, output: torch.Tensor, shapes: Sequence[tuple[int, ...]]
    ) -> list[torch.Tensor] | None:
        r"""Find all the inputs from the output, to compute densities.

        An operation that only rearranges its inputs, such as a
        concatenation, overrides this method.

        Args:
            output: The output of the operation.
            shapes: The event shape of each input.

        Returns:
            The value of each input, or ``None`` if they cannot be found
                from the output.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.ops import Concat
        >>> Concat().split(torch.tensor([[1, 2, 3]]), [(2,), (1,)])
        [tensor([[1, 2]]), tensor([[3]])]

        ```
        """
        del output, shapes  # not a rearrangement by default
        return None

    @abstractmethod
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the value of a checked number of inputs.

        Args:
            *inputs: The inputs, which must not be modified.

        Returns:
            A new tensor.
        """

    @abstractmethod
    def infer(self, *variables: Var) -> Var:
        r"""Describe the output from the description of the inputs.

        The number of inputs and ``min_event_ndim`` are already checked,
        see ``infer_var``.

        Args:
            *variables: The description of each input.

        Returns:
            The description of the output.

        Raises:
            TypeError: if a kind is not supported.
            ValueError: if a shape is not supported.
        """


class FunctionOp(Op):
    r"""Implement the operation given by a function and by the function
    that describes its output.

    ``op`` makes it from a function. Keyword arguments of a call are
    given to the two functions, so one operation has several settings.

    Args:
        function: The function of the tensors, which must not modify
            them, or the import path of one or of an operation made by
            ``op``.
        infer: The function that describes the output from the
            description of the inputs, or its import path.
        axis: The axis whose steps the function combines, see ``Op``.
        params: The keyword arguments, given to the two functions.

    Raises:
        TypeError: if ``function`` or ``infer`` is not callable, or
            ``params`` is not a mapping. ``to_config`` raises
            ``ValueError`` if a function cannot be imported, such as a
            lambda.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Var, op
    >>> def same(x: Var, **params: object) -> Var:
    ...     return Var(x.kind, x.shape, categories=x.categories)
    ...
    >>> @op(infer=same)
    ... def scale(x: torch.Tensor, *, factor: float = 2.0) -> torch.Tensor:
    ...     return x * factor
    ...
    >>> scale.apply(torch.tensor([1.0, 2.0]))
    tensor([2., 4.])
    >>> scale(1.0, factor=3.0).sample(2)
    tensor([3., 3.])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    def __init__(
        self,
        function: Callable[..., torch.Tensor] | str,
        infer: Callable[..., Var] | str,
        *,
        axis: str | None = None,
        params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        if params is not None:
            validate_isinstance(params, Mapping, name="params")
        self._function = _import_function(function, name="function")
        self._infer = _import_function(infer, name="infer")
        self._axis = axis
        self._params = dict(params or {})

    def __getstate__(self) -> dict[str, Any]:
        # ``op`` replaces a function by its operation in its module, so
        # such a function cannot be pickled: its path is pickled
        state = self.__dict__.copy()
        state.pop("__wrapped__", None)
        for key in ("_function", "_infer"):
            state[key] = _find_reference(state[key])
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key in ("_function", "_infer"):
            state[key] = _import_function(state[key], name=key.removeprefix("_"))
        if "__name__" in state:
            state["__wrapped__"] = state["_function"]
        self.__dict__.update(state)

    @property
    @override
    def axis(self) -> str | None:
        return self._axis

    @override
    def __call__(self, *inputs: object, **params: object) -> Apply:
        if not params:
            return Apply(self, inputs)
        return Apply(
            FunctionOp(self._function, self._infer, axis=self._axis, params=self._params | params),
            inputs,
        )

    @override
    def apply(self, *inputs: torch.Tensor, **params: object) -> torch.Tensor:
        r"""Compute the value of the inputs.

        Args:
            *inputs: The inputs. They are not modified.
            **params: The keyword arguments of the function, over the
                ones of the operation.

        Returns:
            A new tensor, on the device of the inputs.
        """
        return self._function(*inputs, **self._params | params)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self._function(*inputs, **self._params)

    @override
    def infer(self, *variables: Var) -> Var:
        return self._infer(*variables, **self._params)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "function": _find_import_path(self._function),
            "infer": _find_import_path(self._infer),
            "axis": self._axis,
            "params": self._params,
        }


def op(
    *, infer: Callable[..., Var], axis: str | None = None
) -> Callable[[Callable[..., torch.Tensor]], FunctionOp]:
    r"""Make an operation from a function.

    Args:
        infer: The function that describes the output from the
            description of the inputs.
        axis: The axis whose steps the function combines, see ``Op``.

    Returns:
        The decorator, which makes a ``FunctionOp``.

    Raises:
        TypeError: if ``infer`` or the decorated object is not
            callable.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Var, op
    >>> def parity_of(x: Var) -> Var:
    ...     return Var("int", categories=2)
    ...
    >>> @op(infer=parity_of)
    ... def parity(x: torch.Tensor) -> torch.Tensor:
    ...     return x.sum(dim=-1).long() % 2
    ...
    >>> parity.apply(torch.tensor([[1, 1, 1]]))
    tensor([1])

    ```
    """

    def decorate(function: Callable[..., torch.Tensor]) -> FunctionOp:
        r"""Make the operation of a function."""
        made = FunctionOp(function, infer, axis=axis)
        made.__doc__ = function.__doc__
        made.__module__ = function.__module__
        made.__dict__["__name__"] = getattr(function, "__name__", "")
        # the doctest finder only collects the objects that wrap a function
        made.__dict__["__wrapped__"] = function
        return made

    return decorate


def _import_function(value: object, *, name: str) -> Callable[..., Any]:
    r"""Get a function from itself or its import path.

    Args:
        value: The function or its import path. The function of an
            operation made by ``op`` is the one that it applies.
        name: The name of the argument, for the error messages.

    Returns:
        The function.

    Raises:
        TypeError: if it is not callable.
        ValueError: if the path cannot be imported.
    """
    found = value
    if isinstance(value, str):
        module, _, attribute = value.rpartition(".")
        try:
            found = getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError, ValueError) as error:
            msg = f"`{name}` cannot be imported from {value!r}"
            raise ValueError(msg) from error
    if isinstance(found, FunctionOp):
        return found._function
    if not callable(found):
        msg = f"`{name}` has to be a function (received {value!r})"
        raise TypeError(msg)
    return found


def _find_reference(function: Callable[..., Any]) -> Callable[..., Any] | str:
    r"""Find what to pickle for a function.

    Args:
        function: The function.

    Returns:
        The import path of a function that ``op`` replaced by its
            operation in its module, otherwise the function itself.
    """
    module = sys.modules.get(getattr(function, "__module__", ""))
    name = getattr(function, "__qualname__", "")
    found = getattr(module, name, None)
    if isinstance(found, FunctionOp) and found._function is function:
        return f"{function.__module__}.{name}"
    return function


def _find_import_path(function: Callable[..., Any]) -> str:
    r"""Find the import path of a function.

    Args:
        function: The function.

    Returns:
        The import path.

    Raises:
        ValueError: if it cannot be imported, such as a lambda.
    """
    module = getattr(function, "__module__", "")
    name = getattr(function, "__qualname__", "")
    found = getattr(sys.modules.get(module), name, None)
    if found is not function and getattr(found, "_function", None) is not function:
        msg = f"The function {name!r} of the module {module!r} cannot be imported"
        raise ValueError(msg)
    return f"{module}.{name}"


class Apply(Expr):
    r"""Implement the expression that applies an operation to
    expressions.

    Calling an operation on expressions gives this expression. The
    values of the inputs have the shape ``(num_examples, *event)``.

    Args:
        op: The operation or its configuration.
        inputs: The inputs of the operation: expressions, their
            configurations, names of variables, numbers or tensors.

    Raises:
        TypeError: if ``op`` is not an operation, ``inputs`` is not a
            list or a tuple, or a value does not give an expression.
        ValueError: if the operation does not accept this number of
            inputs.

    Example usage:

    ```pycon

    >>> from startorch.laws import Normal
    >>> from startorch.ops import Abs
    >>> expr = Abs()(Normal())
    >>> expr
    Apply(
      (op): Abs()
      (inputs): (
          (0): Normal(mean=0.0, std=1.0, shape=None, axes=())
        )
    )
    >>> expr.sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    def __init__(self, op: Op | dict, inputs: Sequence[object]) -> None:
        super().__init__()
        self._op: Op = Op.resolve(op)
        validate_isinstance(inputs, (list, tuple), name="inputs")
        self._op.check_num_inputs(len(inputs))
        self._inputs = tuple(as_expr(value) for value in inputs)

    @property
    def op(self) -> Op:
        r"""The operation."""
        return self._op

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {str(i): expr for i, expr in enumerate(self._inputs)}

    @property
    @override
    def axis(self) -> str | tuple[str, ...] | None:
        return self._op.axis

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {"op": self._op, "inputs": unwrap(list(self._inputs))}

    @property
    @override
    def has_density(self) -> bool:
        return type(self._op).invert is not Op.invert

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        # the density of a bijection of its only random input
        keys = list(self.inputs)
        random = [key for key in keys if inputs.is_random(key)]
        if len(random) != 1:
            msg = f"{inputs.name!r} has no density: an operation has {len(random)} random inputs"
            raise NotImplementedError(msg)
        inputs.check_summed_out(random[0])
        var, inner, context = inputs.var, inputs.variables[random[0]], inputs.context
        if (inner.kind, inner.shape, inner.axes) != ("float", var.shape, var.axes):
            msg = (
                f"{inputs.name!r} has no density: an operation changes the shape or the kind of "
                f"its random input (from {inner} to {var})"
            )
            raise NotImplementedError(msg)
        values = []
        for key in keys:
            if key == random[0]:
                values.append(None)
                continue
            item = inputs.value(key)
            if var.axes:
                item = align_axes(item, inputs.variables[key].axes, var.axes, context.sizes)
            # the missing dimensions are event ones, which are after the axes
            values.append(insert_dims(item, value.ndim, dim=1 + len(var.axes)))
        inverted = self._op.invert(value, values)
        if inverted is None:
            msg = (
                f"{inputs.name!r} has no density: {type(self._op).__qualname__} cannot be inverted"
            )
            raise NotImplementedError(msg)
        source, log_abs_det = inverted
        density = inputs.log_density(random[0], source, recovered=True)
        log_abs_det = log_abs_det.broadcast_to(value.shape)
        # before the sum, so the padded steps are ignored
        log_abs_det = apply_masks(log_abs_det, var.axes, context.masks)
        dims = tuple(range(density.ndim, log_abs_det.ndim))
        if dims:
            log_abs_det = log_abs_det.sum(dim=dims)
        return density - log_abs_det

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        inputs = [variables[name] for name in self.inputs]
        axis = self._op.axis
        wanted = (axis,) if isinstance(axis, str) else axis or ()
        if any(wanted.count(name) > inputs[0].axes.count(name) for name in wanted):
            msg = f"{type(self._op).__qualname__} needs a {axis!r} axis, but its input has none"
            raise ValueError(msg)
        return self._op.infer_var(*inputs)

    @property
    @override
    def batches_steps(self) -> bool:
        # an operation is pure, so its examples are independent
        return type(self).compute is Apply.compute and self._op.axis is None

    @override
    def lower(
        self,
        names: Sequence[str],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> Callable[..., torch.Tensor]:
        op = self._op
        # an operation on an axis or on a padding mask needs ``compute``
        if (
            type(self).compute is not Apply.compute
            or op.axis is not None
            or (context.mask is not None and op.takes_mask)
        ):
            return super().lower(names, variables, context=context, stream=stream)
        compute_batch = op.compute_batch

        def function(*values: torch.Tensor) -> torch.Tensor:
            r"""Apply the operation."""
            return compute_batch(list(values))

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
        op = self._op
        if op.axis is not None:
            aligned = repeat_over_axis(values, variables, context).values
            values = {
                name: values[name] if int(name) in op.static_inputs else value
                for name, value in aligned.items()
            }
        # the values are in the order of ``inputs``, which is slow to make
        inputs = list(values.values())
        if context.mask is not None and op.takes_mask and len(inputs) == op.num_data_inputs:
            inputs.append(context.mask)
        return op.compute_batch(inputs)

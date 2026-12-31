r"""Contain the base class of the operations on tensors, and the
expression that applies an operation to expressions."""

from __future__ import annotations

__all__ = ["Apply", "Op"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from coola.validation import validate_int, validate_isinstance, validate_range
from typing_extensions import override

from startorch.core.component import Component
from startorch.core.expr import Expr, as_expr, repeat_over_time, unwrap
from startorch.core.field import Field
from startorch.core.stream import Stream
from startorch.core.var import Var

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import torch

    from startorch.core.expr import Context


class Op(Component, ABC):
    r"""Define the base class of the operations on tensors.

    An operation computes a new tensor from one or several tensors. It
    is used on the tensors of a generator, on the values of a batch and
    in a graph of variables. A child class implements ``_apply``, and
    ``apply`` checks the number of inputs first. ``num_inputs`` is the
    number of inputs, or ``None`` for any positive number.
    ``num_outputs`` is the number of outputs: an operation with more
    than one returns a tuple.

    Calling an operation on expressions, names of variables, numbers or
    tensors gives an expression, or a tuple of expressions, see
    ``Apply``. ``min_event_ndim`` is the minimum number of event
    dimensions of the first input of the expression.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Abs
    >>> op = Abs()
    >>> op
    Abs()
    >>> op.apply(torch.tensor([-2.0, 1.0]))
    tensor([2., 1.])

    ```
    """

    num_inputs: ClassVar[int | None] = 1
    num_outputs: ClassVar[int] = 1
    min_event_ndim: ClassVar[int] = 0
    takes_mask: ClassVar[bool] = False

    @property
    def over_time(self) -> bool:
        r"""``True`` if the operation combines the time steps.

        Its inputs then need a time axis, the second dimension, and an
        operation with ``takes_mask`` receives the padding mask of the
        sequences of variable length.
        """
        return False

    def __call__(self, *inputs: object, key: str | None = None) -> Any:
        r"""Apply the operation to expressions.

        Args:
            *inputs: The inputs: expressions, their configurations,
                names of variables, numbers or tensors.
            key: The name of the random stream of an operation with
                several outputs, see ``Apply``.

        Returns:
            The expression, or a tuple of ``num_outputs`` expressions.

        Raises:
            TypeError: if an input does not give an expression.
            ValueError: if the operation does not accept this number of
                inputs, or ``key`` is given for one output.

        Example usage:

        ```pycon

        >>> from startorch.op import Abs
        >>> Abs()(-2.0).sample(2)
        tensor([2., 2.])

        ```
        """
        if self.num_outputs == 1:
            return Apply(self, inputs, key=key)
        return tuple(Apply(self, inputs, output=i, key=key) for i in range(self.num_outputs))

    def apply(
        self, *inputs: torch.Tensor, rng: torch.Generator | Stream | int | None = None
    ) -> Any:
        r"""Compute the value of the inputs.

        Args:
            *inputs: The inputs. They are not modified.
            rng: The source of randomness of a stochastic operation,
                see ``Stream.from_rng``. A deterministic operation
                draws nothing.

        Returns:
            A new tensor, on the device of the inputs, or a tuple of
                ``num_outputs`` tensors if the operation has several
                outputs.

        Raises:
            ValueError: if the number of inputs is not the one of the
                operation.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.op import Sub
        >>> Sub().apply(torch.tensor([3.0]), torch.tensor([1.0]))
        tensor([2.])

        ```
        """
        self.check_num_inputs(len(inputs))
        return self._apply(*inputs, stream=Stream.from_rng(rng))

    def infer(self, *fields: Field) -> Any:
        r"""Describe the output from the description of the inputs.

        Args:
            *fields: The description of each input.

        Returns:
            The description of the output, or a tuple of one
                description for each output.

        Raises:
            ValueError: if the number of inputs is not the one of the
                operation, or a shape is not supported.
            TypeError: if a kind is not supported.

        Example usage:

        ```pycon

        >>> from startorch.core import Field
        >>> from startorch.op import Affine
        >>> Affine(4, 2, seed=1).infer(Field("float", (4,)))
        Field(kind='float', shape=(2,), time=None)

        ```
        """
        self.check_num_inputs(len(fields))
        return self._infer(*fields)

    def infer_var(self, *variables: Var) -> Any:
        r"""Describe the values of an expression that applies the
        operation.

        The event shape is described by ``infer``, and the number of
        categories by ``infer_categories``.

        Args:
            *variables: The description of each input.

        Returns:
            The description of the values, or a tuple of one
                description for each output.

        Raises:
            TypeError: if a kind is not supported.
            ValueError: if the number of inputs or a shape is not
                supported, or the operation does not describe its output.

        Example usage:

        ```pycon

        >>> from startorch.core import Var
        >>> from startorch.op import Argmax
        >>> Argmax().infer_var(Var("float", (5,)))
        Var(kind='int', shape=(1,), time=False, categories=5)

        ```
        """
        self.check_num_inputs(len(variables))
        if len(variables[0].shape) < self.min_event_ndim:
            msg = (
                f"{type(self).__qualname__} needs at least {self.min_event_ndim} event "
                f"dimension(s) (received the event shape {variables[0].shape})"
            )
            raise ValueError(msg)
        fields = self.infer(*(Field(var.kind, var.shape) for var in variables))
        categories = self.infer_categories(*variables)
        outputs = fields if self.num_outputs > 1 else (fields,)
        described = []
        for field in outputs:
            if field.kind is None or field.shape is None or None in field.shape:
                msg = f"{type(self).__qualname__} does not describe its output (received {field})"
                raise ValueError(msg)
            described.append(
                Var(
                    field.kind,
                    field.shape,
                    categories=categories if field.kind == "int" else None,
                )
            )
        return tuple(described) if self.num_outputs > 1 else described[0]

    def infer_categories(self, *variables: Var) -> int | None:
        r"""Get the number of categories of the integer outputs.

        Args:
            *variables: The description of each input.

        Returns:
            The number of categories, or ``None`` if the values are not
                categories.

        Example usage:

        ```pycon

        >>> from startorch.core import Var
        >>> from startorch.op import Threshold
        >>> Threshold().infer_categories(Var("float"))
        2

        ```
        """
        del variables  # most operations give no categories
        return None

    def compute_batch(
        self, values: Sequence[torch.Tensor], *, rng: torch.Generator | Stream | int | None = None
    ) -> Any:
        r"""Compute the values of an expression that applies the
        operation.

        Args:
            values: The value of each input, of shape
                ``(num_examples, *event)``.
            rng: The source of randomness, see ``apply``.

        Returns:
            The output, or the tuple of outputs, of ``num_examples``
                examples.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.op import Abs
        >>> Abs().compute_batch([-torch.ones(2)])
        tensor([1., 1.])

        ```
        """
        return self.apply(*values, rng=rng)

    def check_num_inputs(self, num_inputs: int) -> None:
        r"""Check that the operation accepts a number of inputs.

        Args:
            num_inputs: The number of inputs.

        Raises:
            ValueError: if the operation does not accept this number of
                inputs.

        Example usage:

        ```pycon

        >>> from startorch.op import Sub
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

    @abstractmethod
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> Any:
        r"""Compute the value of a checked number of inputs.

        Args:
            *inputs: The inputs.
            stream: The random stream of the operation.

        Returns:
            A new tensor.
        """

    def _infer(self, *fields: Field) -> Any:
        r"""Describe the output of a checked number of inputs.

        A child class describes its output, and raises on inputs that it
        does not support. By default, nothing is known.

        Args:
            *fields: The description of each input.

        Returns:
            The description of the output.
        """
        del fields  # nothing is known by default
        return Field()


class Apply(Expr):
    r"""Implement the expression that applies an operation to
    expressions.

    Calling an operation on expressions gives this expression. The
    values of the inputs have the shape ``(num_examples, *event)``.

    An operation with several outputs gives one expression for each
    output, which draws from a stream named by ``key``, not by the
    variable that reads it, so the outputs are consistent: the values
    and the flags of a corruption match. Two calls with the same
    operation, inputs and ``key`` give the same values.

    Args:
        op: The operation or its configuration.
        inputs: The inputs of the operation: expressions, their
            configurations, names of variables, numbers or tensors.
        output: The index of the output, for an operation with several
            outputs only.
        key: The name of the random stream of an operation with several
            outputs. ``None`` means a name made from the operation and
            the inputs.

    Raises:
        TypeError: if ``op`` is not an operation, ``inputs`` is not a
            list or a tuple, or a value does not give an expression.
        ValueError: if the operation does not accept this number of
            inputs, ``output`` does not match the number of outputs, or
            ``key`` is given for an operation with one output.

    Example usage:

    ```pycon

    >>> from startorch.laws import Normal
    >>> from startorch.op import Abs
    >>> expr = Abs()(Normal())
    >>> expr
    Apply(
      (op): Abs()
      (inputs): (
          (0): Normal(mean=0.0, std=1.0, shape=None, time=False)
        )
      (output): None
      (key): None
    )
    >>> expr.sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    def __init__(
        self,
        op: Op | dict,
        inputs: Sequence[object],
        *,
        output: int | None = None,
        key: str | None = None,
    ) -> None:
        super().__init__()
        self._op: Op = Op.resolve(op)
        validate_isinstance(inputs, (list, tuple), name="inputs")
        self._op.check_num_inputs(len(inputs))
        self._inputs = tuple(as_expr(value) for value in inputs)
        num_outputs = self._op.num_outputs
        if num_outputs == 1:
            if output is not None or key is not None:
                msg = f"`output` and `key` are for operations with several outputs ({self._op})"
                raise ValueError(msg)
        else:
            validate_int(output, name="output")
            validate_range(output, 0, num_outputs - 1, name="output")
        if key is not None:
            validate_isinstance(key, str, name="key")
        self._output = output
        self._key = key

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {str(i): expr for i, expr in enumerate(self._inputs)}

    @override
    def prepare(
        self, variables: Mapping[str, Var], *, context: Context, stream: Stream
    ) -> Callable[[Mapping[str, torch.Tensor]], torch.Tensor]:
        names = list(self.inputs)
        rng = context.rng(stream.child("op"))
        compute_batch, output = self._op.compute_batch, self._output
        if output is None:
            return lambda values: compute_batch([values[name] for name in names], rng=rng)
        return lambda values: compute_batch([values[name] for name in names], rng=rng)[output]

    @override
    def compute_over_time(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        if not self._op.over_time:
            return super().compute_over_time(values, variables, context=context, stream=stream)
        aligned = repeat_over_time(values, variables, context)
        return self.compute(aligned.values, variables, context=context, stream=stream)

    @property
    @override
    def stream_key(self) -> str | None:
        if self._output is None:
            return None
        if self._key is not None:
            return self._key
        return repr((self._op, unwrap(list(self._inputs))))

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "op": self._op,
            "inputs": unwrap(list(self._inputs)),
            "output": self._output,
            "key": self._key,
        }

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        inputs = [variables[name] for name in self.inputs]
        if self._op.over_time and not inputs[0].time:
            msg = f"{type(self._op).__qualname__} needs a time axis, but its input has none"
            raise ValueError(msg)
        output = self._op.infer_var(*inputs)
        return output if self._output is None else output[self._output]

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        inputs = [values[name] for name in self.inputs]
        if context.mask is not None and self._op.takes_mask and len(inputs) == 1:
            inputs.append(context.mask)
        output = self._op.compute_batch(inputs, rng=context.rng(stream.child("op")))
        return output if self._output is None else output[self._output]

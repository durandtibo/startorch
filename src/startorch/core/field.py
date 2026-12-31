r"""Contain the description of the data of the generators and of the
operations."""

from __future__ import annotations

__all__ = [
    "Field",
    "Spec",
    "add_time",
    "as_field",
    "as_fields",
    "check_value",
    "combine_fields",
    "concat_fields",
    "kind_of",
    "merge_fields",
    "merge_specs",
]

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from coola.validation import validate_in

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

Kind = Literal["float", "int", "bool"]


@dataclass(frozen=True)
class Field:
    r"""Describe a tensor. ``None`` means that a part is unknown, and it
    is never checked.

    Args:
        kind: The kind of the data type: ``'float'``, ``'int'`` or
            ``'bool'``.
        shape: The feature dimensions, which are the last dimensions of
            the tensor, after batch and time. ``None`` in the tuple is a
            dimension of unknown length. ``()`` means that there is no
            feature dimension to check.
        time: ``True`` if the second dimension is time, ``False`` if it
            has no time axis.

    Raises:
        ValueError: if ``kind`` is not a kind or a dimension is
            negative.
        TypeError: if ``shape`` is not a tuple of integers and ``None``,
            or ``time`` is not a ``bool`` or ``None``.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> Field("float", (10,), time=False)
    Field(kind='float', shape=(10,), time=False)

    ```
    """

    kind: Kind | None = None
    shape: tuple[int | None, ...] | None = None
    time: bool | None = None

    def __post_init__(self) -> None:
        validate_in(self.kind, (None, "float", "int", "bool"), name="kind")
        if self.shape is not None:
            if not isinstance(self.shape, tuple) or not all(
                dim is None or type(dim) is int for dim in self.shape
            ):
                msg = f"`shape` has to be a tuple of integers or None (received {self.shape!r})"
                raise TypeError(msg)
            if any(dim is not None and dim < 0 for dim in self.shape):
                msg = f"The dimensions of `shape` cannot be negative (received {self.shape})"
                raise ValueError(msg)
        if self.time is not None and not isinstance(self.time, bool):
            msg = f"`time` has to be a bool or None (received {self.time!r})"
            raise TypeError(msg)


# the description of the output of a generator: a tensor or a batch
Spec = Field | dict[str, Field]


def kind_of(dtype: torch.dtype) -> Kind:
    r"""Get the kind of a data type.

    Args:
        dtype: The data type.

    Returns:
        ``'float'`` for a floating or complex data type, ``'bool'`` for
            ``bool``, otherwise ``'int'``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.field import kind_of
    >>> kind_of(torch.int32)
    'int'

    ```
    """
    if dtype.is_floating_point or dtype.is_complex:
        return "float"
    # ``str`` avoids an import of torch in this module
    return "bool" if str(dtype) == "torch.bool" else "int"


def merge_fields(fields: Sequence[Field]) -> Field:
    r"""Get the description of a tensor that is one of several ones.

    Args:
        fields: The descriptions.

    Returns:
        The parts that are the same in all the descriptions; the other
            parts are unknown.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.core.field import merge_fields
    >>> merge_fields([Field("float", (2,)), Field("float", (3,))])
    Field(kind='float', shape=None, time=None)

    ```
    """
    first = fields[0] if fields else Field()
    return Field(
        kind=first.kind if all(field.kind == first.kind for field in fields) else None,
        shape=first.shape if all(field.shape == first.shape for field in fields) else None,
        time=first.time if all(field.time == first.time for field in fields) else None,
    )


def merge_specs(specs: Sequence[Spec]) -> Spec:
    r"""Get the description of the output of one of several generators.

    Args:
        specs: The descriptions, all of tensors or all of batches.

    Returns:
        The merged description. A batch has the keys of all the batches,
            in the order of the first one.

    Raises:
        TypeError: if the descriptions of tensors and batches are mixed.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.core.field import merge_specs
    >>> merge_specs([{"a": Field("int"), "b": Field()}, {"a": Field("int")}])
    {'a': Field(kind='int', shape=None, time=None)}

    ```
    """
    batches = [spec for spec in specs if isinstance(spec, dict)]
    if not batches:
        return merge_fields([spec for spec in specs if isinstance(spec, Field)])
    if len(batches) != len(specs):
        msg = "The descriptions of tensors and of batches cannot be merged"
        raise TypeError(msg)
    return {
        key: merge_fields([spec[key] for spec in batches])
        for key in batches[0]
        if all(key in spec for spec in batches)
    }


def check_value(value: torch.Tensor, field: Field, name: str) -> None:
    r"""Check that a tensor matches the known parts of its description.

    Only the data type and the shape are checked, so no value is read
    from the device.

    Args:
        value: The tensor.
        field: The description.
        name: The name of the value in the error messages.

    Raises:
        TypeError: if the data type is not of the declared kind.
        ValueError: if the last dimensions are not the declared ones.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Field
    >>> from startorch.core.field import check_value
    >>> check_value(torch.zeros(2, 3), Field("float", (3,)), "value")

    ```
    """
    if field.kind is not None and kind_of(value.dtype) != field.kind:
        msg = f"{name} has to be of kind {field.kind!r} (received {value.dtype})"
        raise TypeError(msg)
    if not field.shape:
        return
    size = len(field.shape)
    if value.ndim < size or any(
        expected is not None and expected != received
        for expected, received in zip(field.shape, value.shape[value.ndim - size :], strict=True)
    ):
        msg = f"{name} has to end with the shape {field.shape} (received {tuple(value.shape)})"
        raise ValueError(msg)


def add_time(spec: Spec, operation: str) -> Spec:
    r"""Get the description of data used along its time axis.

    Args:
        spec: The description of the data.
        operation: The name of the class that needs the time axis, for
            the error message.

    Returns:
        The description, where every value has a time axis.

    Raises:
        ValueError: if a value has no time axis.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.core.field import add_time
    >>> add_time(Field("int"), "Periodic")
    Field(kind='int', shape=None, time=True)

    ```
    """
    if isinstance(spec, dict):
        for key, field in spec.items():
            if field.time is False:
                msg = f"{operation} needs a time axis, but the values of {key!r} have none"
                raise ValueError(msg)
        return {key: replace(field, time=True) for key, field in spec.items()}
    if spec.time is False:
        msg = f"{operation} needs a time axis, but the values have none"
        raise ValueError(msg)
    return replace(spec, time=True)


def combine_fields(fields: Sequence[Field]) -> Field:
    r"""Describe the output of an elementwise operation on several
    inputs.

    Args:
        fields: The description of each input.

    Returns:
        The description: the floating kind wins, then the integer one,
            and the shape and the time are known if they are the same.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.core.field import combine_fields
    >>> combine_fields([Field("int", ()), Field("float", ())])
    Field(kind='float', shape=(), time=None)

    ```
    """
    kinds = {field.kind for field in fields}
    if "float" in kinds:
        kind = "float"
    elif None in kinds:
        kind = None
    else:
        kind = "int" if "int" in kinds else "bool"
    merged = merge_fields(fields)
    return Field(kind, merged.shape, merged.time)


def concat_fields(fields: Sequence[Field]) -> Field:
    r"""Describe the concatenation of tensors along their last dimension.

    Args:
        fields: The description of each tensor.

    Returns:
        The description of the concatenation. The last dimension is
            known if all the tensors have one feature dimension of known
            length.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.core.field import concat_fields
    >>> concat_fields([Field("float", (1,)), Field("float", (2,))])
    Field(kind='float', shape=(3,), time=None)

    ```
    """
    if len(fields) == 1:
        return fields[0]
    merged = merge_fields(fields)
    shapes = [field.shape for field in fields]
    sizes = [
        shape[0]
        for shape in shapes
        if shape is not None and len(shape) == 1 and shape[0] is not None
    ]
    if len(sizes) != len(shapes):
        return replace(merged, shape=None)
    return replace(merged, shape=(sum(sizes),))


def as_field(spec: Spec) -> Field:
    r"""Get the description of a tensor.

    Args:
        spec: The description of the output of a generator.

    Returns:
        The description.

    Raises:
        TypeError: if it describes a batch.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.core.field import as_field
    >>> as_field(Field("int"))
    Field(kind='int', shape=None, time=None)

    ```
    """
    if not isinstance(spec, Field):
        msg = f"Expected the description of a tensor (received the keys {list(spec)})"
        raise TypeError(msg)
    return spec


def as_fields(spec: Spec) -> dict[str, Field]:
    r"""Get the description of a batch.

    Args:
        spec: The description of the output of a generator.

    Returns:
        The description of each key.

    Raises:
        TypeError: if it describes a tensor.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.core.field import as_fields
    >>> as_fields({"a": Field("int")})
    {'a': Field(kind='int', shape=None, time=None)}

    ```
    """
    if not isinstance(spec, dict):
        msg = f"Expected the description of a batch (received {spec})"
        raise TypeError(msg)
    return spec

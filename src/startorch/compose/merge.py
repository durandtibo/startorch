r"""Contain the generator that merges time series by time."""

from __future__ import annotations

from coola.validation import validate_not_empty

__all__ = ["Merge"]

from typing import TYPE_CHECKING

import torch
from batchtensor.nested import (
    argsort_along_seq,
    cat_along_seq,
    index_select_along_seq,
    slice_along_seq,
)

from startorch import constants as ct
from startorch.core.field import add_time, as_fields, merge_specs
from startorch.core.generator import Generator, generate_batch
from startorch.utils.keys import find_common_keys, validate_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Merge(Generator):
    r"""Implement a generator of batches that merges several time series along
    the sequence dimension, sorted by time, and keeps the first
    ``seq_len`` steps.

    ``generate`` needs a ``size`` with at least 2 dimensions. If the
    series have a padding mask (the key ``mask``), the padded steps come
    after all the real steps.

    Args:
        generators: The time series generators or their configurations.
        time_key: The key of the time.

    Raises:
        TypeError: if a generator is not a generator of batches.
        ValueError: if there is no generator, or at generation if the
            generators create different feature shapes, the time does
            not have shape ``(batch_size, seq_len)`` or
            ``(batch_size, seq_len, 1)``, or the padding mask is not a
            boolean tensor of shape ``(batch_size, seq_len)``.
        KeyError: if the generators create different keys or no time.

    Example usage:

    ```pycon

    >>> from startorch.compose import Merge
    >>> from startorch.compose import Graph
    >>> from startorch.compose import Map
    >>> from startorch.op import Sort
    >>> from startorch.tensor import Shaped, Uniform
    >>> series = Graph({"time": Shaped(Map(Sort(), [Uniform()]), 1)})
    >>> generator = Merge([series, series])
    >>> generator.generate((2, 4))
    {'time': tensor([[[...]]])}

    ```
    """

    min_ndim = 2

    def __init__(self, generators: Sequence[Generator | dict], *, time_key: str = ct.TIME) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = tuple(Generator.resolve_batch(generator) for generator in generators)
        keys = find_common_keys([generator.keys or () for generator in self._generators])
        validate_keys(data=dict.fromkeys(keys), keys=[time_key])
        specs = [as_fields(generator.spec) for generator in self._generators]
        self.spec = add_time(
            merge_specs([{key: spec[key] for key in keys} for spec in specs]), "Merge"
        )
        self._time_key = time_key

    def _generate(
        self,
        size: Size,
        *,
        stream: Stream,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        batches = [
            generate_batch(generator, size, rng=stream.child(str(i)), device=device)
            for i, generator in enumerate(self._generators)
        ]
        data = _merge_by_time(batches, time_key=self._time_key)
        return slice_along_seq(data, stop=size[1])


def _merge_by_time(
    timeseries: Sequence[dict[str, torch.Tensor]], time_key: str = ct.TIME
) -> dict[str, torch.Tensor]:
    r"""Merge multiple time series by using the time.

    The sequence are merged based on the time information i.e. the
    merged time series is sorted by time. The input is a list of
    time series. Each time series is represented by a dictionary of
    tensors. All the values in the dictionary have to be of type
    ``torch.Tensor``. Each time series has to have a time
    tensor, and this time tensor is used to sort the merged time
    series. This function only supports the time tensor where
    the time is encoded as a single scalar (float, int, or long).
    The shape of the time batch should be
    ``(batch_size, sequence_length, 1)`` or
    ``(batch_size, sequence_length)``. For example, the time in
    second can be used to encode the time information. All the
    batches in each dictionary should have a shape
    ``(batch_size, sequence_length, *)`` where `*` means any
    number of dimensions. Only the sequence dimension can change
    between the time series. This function works for a variable
    number of features.

    Args:
        timeseries: The list of time series to merge.
            See the description above to know the format of the time
            series.
        time_key: The key that contains the time data used
            to merge the time series.

    Returns:
        The merged time series. The dictionary has the same structure
            that the input time series.

    Raises:
        KeyError: if the time series have different keys or no time.
        ValueError: if the feature shapes differ, the time does not have the
            shape ``(batch_size, seq_len)`` or ``(batch_size, seq_len, 1)``,
            or the padding mask is not a boolean tensor of shape
            ``(batch_size, seq_len)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import constants as ct
    >>> from startorch.compose.merge import _merge_by_time
    >>> batch = _merge_by_time(
    ...     [
    ...         {
    ...             ct.TIME: torch.tensor([[[5], [10], [15], [20], [25]]], dtype=torch.float),
    ...             ct.VALUE: torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.long),
    ...         },
    ...         {
    ...             ct.TIME: torch.tensor([[[6], [12], [16], [24]]], dtype=torch.float),
    ...             ct.VALUE: torch.tensor([[21, 22, 23, 24]], dtype=torch.long),
    ...         },
    ...     ]
    ... )
    >>> batch
    {'time': tensor([[[ 5.], [ 6.], [10.], [12.], [15.], [16.], [20.], [24.], [25.]]]),
     'value': tensor([[11, 21, 12, 22, 13, 23, 14, 24, 15]])}

    ```
    """
    keys = [sorted(data, key=str) for data in timeseries]
    if any(other != keys[0] for other in keys):
        msg = f"The generators have different keys: {keys}"
        raise KeyError(msg)
    for key in keys[0]:
        shapes = [tuple(data[key].shape[2:]) for data in timeseries]
        if len(set(shapes)) > 1:
            msg = f"The generators create different feature shapes for {key!r}: {shapes}"
            raise ValueError(msg)
    ts = cat_along_seq(timeseries)
    batch_time = ts.get(time_key, None)
    if batch_time is None:
        msg = (
            f"The key {time_key} is not in batch. Available keys are: {sorted(ts.keys(), key=str)}"
        )
        raise KeyError(msg)
    if batch_time.ndim not in (2, 3) or (batch_time.ndim == 3 and batch_time.shape[2] != 1):
        msg = (
            "The time has to have shape (batch_size, seq_len) or (batch_size, seq_len, 1) "
            f"(received shape: {tuple(batch_time.shape)})"
        )
        raise ValueError(msg)
    indices = argsort_along_seq(batch_time, descending=False, stable=True)
    # batchtensor only accepts 1-D or 2-D indices: remove the feature dimension of the time.
    indices = indices.squeeze(dim=-1) if indices.ndim == 3 else indices
    mask = ts.get(ct.MASK)
    if mask is not None:
        if mask.dtype != torch.bool or mask.shape != indices.shape:
            msg = (
                f"The padding mask has to be boolean with the shape (batch_size, seq_len) "
                f"(received {mask.dtype} of shape {tuple(mask.shape)})"
            )
            raise ValueError(msg)
        # a stable sort keeps the order by time among the real steps
        order = torch.argsort((~mask.gather(1, indices)).long(), dim=1, stable=True)
        indices = indices.gather(1, order)
    return index_select_along_seq(ts, indices)

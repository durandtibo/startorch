r"""Contain the generator that transforms the data of a generator."""

from __future__ import annotations

__all__ = ["Transform"]

from dataclasses import replace
from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.core.field import Field, as_field
from startorch.core.generator import Generator, generate_batch, generate_tensor
from startorch.core.op import Op
from startorch.core.transformer import Transformer

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Data, Size


class Transform(Generator):
    r"""Implement a generator that transforms the data of another
    generator.

    A generator of tensors is transformed by an operation, and a
    generator of batches by a transformer of batches.

    Args:
        generator: A generator, its configuration or a number.
        transformer: An operation of one input for a generator of
            tensors, or a transformer of batches, or a configuration.

    Raises:
        TypeError: if ``generator`` or ``transformer`` has not the right
            type.
        ValueError: if the operation does not accept one input, or at
            generation if the shape is changed: a tensor has to keep the
            shape ``size``, and the values of a batch have to start with
            ``size``.
        KeyError: if the keys of the generator are not valid for the
            transformer.

    Example usage:

    ```pycon

    >>> from startorch.compose import Transform
    >>> from startorch.op import Abs
    >>> from startorch.compose import Graph
    >>> from startorch.transformer import Apply
    >>> Transform(-2.0, Abs()).generate((2,))
    tensor([2., 2.])
    >>> Transform(Graph({"a": -1.0}), Apply(Abs(), ["a"], "b")).generate((2,))
    {'a': tensor([-1., -1.]), 'b': tensor([1., 1.])}

    ```
    """

    def __init__(
        self, generator: Generator | dict | float, transformer: Op | Transformer | dict
    ) -> None:
        super().__init__()
        self._generator = Generator.resolve(generator)
        if self._generator.keys is None:
            self._transformer = Op.resolve(transformer)
            self._transformer.check_num_inputs(1)
            output = self._transformer.infer(as_field(self._generator.spec))
            self.spec = replace(output, shape=())  # the values have the shape ``size``
        else:
            self._transformer = Transformer.resolve(transformer)
            keys = self._transformer.out_keys(self._generator.keys)
            self.spec = {key: Field() for key in keys}

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> Data:
        if isinstance(self._transformer, Op):
            tensor = generate_tensor(
                self._generator, size, rng=stream.child("generator"), device=device
            )
            output = self._transformer.apply(tensor, rng=stream.child("transformer"))
            if output.shape != size:
                msg = (
                    f"The transformer changed the shape: expected {size} but received "
                    f"{tuple(output.shape)}"
                )
                raise ValueError(msg)
            return output
        data = generate_batch(self._generator, size, rng=stream.child("generator"), device=device)
        batch = self._transformer.transform(data, rng=stream.child("transformer"))
        for key, value in batch.items():
            if value.shape[: len(size)] != size:
                msg = (
                    f"The shape of the value of {key!r} has to start with {size} "
                    f"(received {tuple(value.shape)})"
                )
                raise ValueError(msg)
        return batch

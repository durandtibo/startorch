r"""Contain the merge of several series by time."""

from __future__ import annotations

__all__ = ["Interleave"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_isinstance, validate_not_empty
from typing_extensions import override

from startorch.core.component import Component
from startorch.core.expr import make_context, mask_name, split_sizes
from startorch.core.model import Model

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream
    from startorch.core.var import Schema


class Interleave(Component):
    r"""Implement the merge of the series of several models, ordered by
    time.

    The models have the same variables, all with the axis ``'time'``
    only. The steps of all the models are sorted by the variable ``by``,
    and the first ones are kept, as many as the size of the axis. With a
    size ``(min, max)``, the padded steps are put last and the batch has
    a ``'time_mask'``.

    Args:
        models: The models or their configurations.
        by: The variable of the time, one value for each step.

    Raises:
        TypeError: if ``models`` is not a list or a tuple, or an element
            is not a model.
        ValueError: if there is no model, the models have not the same
            variables, the axes of a variable are not ``('time',)`` or
            ``by`` is not a variable with one value for each step.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.processes import Interleave, PoissonProcess
    >>> model = Model({"time": PoissonProcess()})
    >>> batch = Interleave([model, model]).sample(2, sizes={"time": 4}, rng=1)
    >>> bool((batch["time"].diff(dim=1) >= 0).all())
    True

    ```
    """

    def __init__(self, models: Sequence[Model | dict], *, by: str = "time") -> None:
        super().__init__()
        validate_isinstance(models, (list, tuple), name="models")
        validate_not_empty(models, name="models")
        self._models = tuple(Model.resolve(model) for model in models)
        validate_isinstance(by, str, name="by")
        self._by = by
        schema = self._models[0].schema
        if any(model.schema != schema for model in self._models):
            msg = "The models have to have the same variables, with the same description"
            raise ValueError(msg)
        static = [name for name, var in schema.items() if var.axes != ("time",)]
        if static:
            msg = f"All the variables need the axes ('time',) (not the case of {static})"
            raise ValueError(msg)
        if by not in schema or schema[by].shape not in ((), (1,)):
            msg = f"`by` has to be a variable with one value for each step (received {by!r})"
            raise ValueError(msg)

    @property
    def axes(self) -> tuple[str, ...]:
        r"""The names of the axes, whose sizes ``sample`` needs."""
        return ("time",)

    @property
    def schema(self) -> Schema:
        r"""The description of each variable."""
        return self._models[0].schema

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {"models": list(self._models), "by": self._by}

    def sample(
        self,
        num_examples: int | None = None,
        *,
        index: Sequence[int] | torch.Tensor | None = None,
        sizes: Mapping[str, int | tuple[int, int]],
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        r"""Sample the merged series.

        Args:
            num_examples: The number of examples, or ``None`` if
                ``index`` is given.
            index: The index of each example, instead of
                ``num_examples``, see ``Model.sample``.
            sizes: The number of time steps, ``{"time": size}``. With
                ``(min, max)``, the length of the series of each model is
                drawn, see ``Model.sample``, and the batch has a mask.
            rng: The source of randomness, see ``Stream.from_rng``.
            device: The device of the values.

        Returns:
            The batch.

        Raises:
            TypeError: see ``Model.sample``.
            ValueError: see ``Model.sample``.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.processes import Arange, Interleave
        >>> Interleave([Model({"time": Arange()})] * 2).sample(1, sizes={"time": 4})
        {'time': tensor([[0, 0, 1, 1]])}

        ```
        """
        maxima, minima = split_sizes(sizes, ("time",), self.schema)
        context = make_context(num_examples, sizes=maxima, rng=rng, device=device, index=index)
        batches = [
            model.sample(
                index=context.indices,
                sizes=sizes,
                rng=context.stream.child(str(i)),
                device=context.device,
            )
            for i, model in enumerate(self._models)
        ]
        merged = {name: torch.cat([batch[name] for batch in batches], dim=1) for name in batches[0]}
        time = merged[self._by].reshape(merged[self._by].shape[:2])
        order = time.argsort(dim=1, stable=True)
        if minima:
            # a stable sort keeps the order by time among the real steps
            padded = (~merged[mask_name("time")].gather(1, order)).long()
            order = order.gather(1, padded.argsort(dim=1, stable=True))
        order = order[:, : maxima["time"]]
        output = {}
        for name, value in merged.items():
            index = order.view(*order.shape, *[1] * (value.ndim - 2))
            output[name] = value.gather(1, index.expand(*order.shape, *value.shape[2:]))
        return output

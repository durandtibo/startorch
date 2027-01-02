r"""Contain the paired effects of interventions."""

from __future__ import annotations

__all__ = ["effect"]

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance, validate_not_empty

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.model import Model
    from startorch.core.stream import Stream


def effect(
    model: Model,
    name: str,
    *,
    do: Mapping[str, object],
    versus: Mapping[str, object],
    num_examples: int | None = None,
    index: Sequence[int] | torch.Tensor | None = None,
    sizes: Mapping[str, int | tuple[int, int]] | None = None,
    rng: torch.Generator | Stream | int | None = None,
    device: torch.device | str | None = None,
    split: str | None = None,
    tasks: int | Sequence[int] | torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Sample the effect of an intervention on a variable, see
    ``Model.effect``.

    Args:
        model: The model.
        name: The name of the variable.
        do: The values of the intervention, see ``Model.do``.
        versus: The values of the other intervention.
        num_examples: See ``Model.sample``.
        index: See ``Model.sample``.
        sizes: See ``Model.sample``.
        rng: See ``Model.sample``.
        device: See ``Model.sample``.
        split: See ``Model.sample``.
        tasks: See ``Model.sample``.

    Returns:
        The value of each example with ``do`` minus its value with
            ``versus``.

    Raises:
        TypeError: see ``Model.effect``.
        ValueError: see ``Model.effect``.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries import effect
    >>> model = Model({"t": Normal(), "y": Normal(mean="t")})
    >>> effect(model, "y", do={"t": 2.0}, versus={"t": 0.0}, num_examples=3, rng=1)
    tensor([2., 2., 2.])

    ```
    """
    validate_isinstance(name, str, name="name")
    model.graph.check_names([name])
    for label, values in (("do", do), ("versus", versus)):
        validate_isinstance(values, Mapping, name=label)
        validate_not_empty(values, name=label)
    # one seed for both, so the noise of the two worlds is the same
    if isinstance(rng, torch.Generator) or rng is None:
        rng = _draw_seed(rng)
    treated, control = (
        model.do(**values).sample(
            num_examples,
            index=index,
            sizes=sizes,
            rng=rng,
            device=device,
            split=split,
            tasks=tasks,
            keep="all",
        )[name]
        for values in (do, versus)
    )
    if not treated.is_floating_point():
        treated, control = treated.long(), control.long()
    return treated - control


def _draw_seed(generator: torch.Generator | None) -> int:
    r"""Draw a seed from a generator.

    Args:
        generator: The generator, or ``None`` for the default one of
            ``torch``.

    Returns:
        A seed.
    """
    device = "cpu" if generator is None else generator.device
    return int(torch.randint(2**62, (1,), generator=generator, device=device).item())

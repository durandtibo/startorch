r"""Contain the choice of the filter of a variable."""

from __future__ import annotations

__all__ = ["filter_values"]

from typing import TYPE_CHECKING

from startorch.queries.chain import filter_states
from startorch.queries.particle import particle_filter

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from startorch.core.density import Estimate
    from startorch.core.model import Model
    from startorch.core.stream import Stream


def filter_values(
    model: Model,
    target: str,
    values: Mapping[str, torch.Tensor],
    *,
    num_particles: int = 1000,
    rng: torch.Generator | Stream | int | None = None,
) -> torch.Tensor | Estimate:
    r"""Filter the states of a chain exactly, and the ones of another
    recurrence with particles, see ``Model.filter``.

    Args:
        model: The model.
        target: The name of the states.
        values: The values of the observed variables.
        num_particles: The number of particles.
        rng: The source of randomness.

    Returns:
        The probabilities of the states of a chain, otherwise an
            estimate.

    Raises:
        TypeError: see ``Model.filter``.
        ValueError: see ``Model.filter``.
        NotImplementedError: see ``Model.filter``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.processes import Markov
    >>> from startorch.queries.filtering import filter_values
    >>> model = Model({"s": Markov([[0.5, 0.5], [0.5, 0.5]]), "x": "s"})
    >>> filter_values(model, "s", {"x": torch.tensor([[1]])})
    tensor([[[0., 1.]]])

    ```
    """
    model.graph.check_names([target])
    if model.graph.plan.nodes[model.graph.current[target]].expr.is_chain:
        return filter_states(model, target, values)
    return particle_filter(model, target, values, num_particles=num_particles, rng=rng)

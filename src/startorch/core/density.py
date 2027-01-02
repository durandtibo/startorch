r"""Contain what an expression reads to compute the density of its
values, and what a model asks to the queries."""

from __future__ import annotations

__all__ = ["DensityInputs", "Estimate", "Particles", "Queries"]

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch

    from startorch.core.expr import Context
    from startorch.core.model import Model
    from startorch.core.plan import Plan
    from startorch.core.stream import Stream
    from startorch.core.var import Var


class DensityInputs(Protocol):
    r"""Describe what ``Expr.log_density`` reads: the values and the
    densities of the inputs of one node.

    ``startorch.queries`` implements it.

    Attributes:
        name: The name of the variable whose density is computed, for
            the error messages.
        context: The context of the call.
        node_context: The context of the node.
        var: The description of the values of the node.
        variables: The description of each input, by argument name.

    Example usage:

    ```pycon

    >>> from startorch.core.density import DensityInputs
    >>> DensityInputs.__name__
    'DensityInputs'

    ```
    """

    name: str
    context: Context
    node_context: Context
    var: Var
    variables: Mapping[str, Var]

    def is_random(self, key: str) -> bool:
        r"""Indicate if an input cannot be computed from the known
        values.

        Args:
            key: The argument name of the input.

        Returns:
            ``True`` if the input needs a draw.
        """

    def value(self, key: str) -> torch.Tensor:
        r"""Compute the value of an input that is not random.

        Args:
            key: The argument name of the input.

        Returns:
            The value.
        """

    def log_density(
        self, key: str, value: torch.Tensor, *, recovered: bool = False
    ) -> torch.Tensor:
        r"""Compute the log density of a value of an input.

        Args:
            key: The argument name of the input.
            value: The value.
            recovered: ``True`` if this is the value that the input had,
                such as the one found by inverting an operation. The
                later computations then read it.

        Returns:
            The log density of each example, or of each step.

        Raises:
            NotImplementedError: if there is no density.
        """

    def plan_value(
        self,
        plan: Plan,
        index: int,
        *,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor | None:
        r"""Compute the value of a node of another plan, such as the step
        of a recurrence.

        Args:
            plan: The plan.
            index: The index of the node.
            known: The values of nodes of this plan, by index. The
                computed ones are added.
            context: The context of the plan.

        Returns:
            The value, or ``None`` if the node needs a draw.
        """

    def plan_log_density(
        self,
        plan: Plan,
        index: int,
        *,
        value: torch.Tensor,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the log density of the value of a node of another
        plan.

        Args:
            plan: The plan.
            index: The index of the node.
            value: Its value.
            known: The values of nodes of this plan, by index. The values
                found by inverting operations are added.
            context: The context of the plan.

        Returns:
            The log density.

        Raises:
            NotImplementedError: if there is no density.
        """

    def check_summed_out(self, key: str) -> None:
        r"""Check that the random values of an input can be summed out of
        the density of one variable.

        Args:
            key: The argument name of the input.

        Raises:
            NotImplementedError: if the input is a variable of the model
                or is read several times.
        """


class Estimate(NamedTuple):
    r"""Implement the estimate of hidden states by a particle filter.

    Args:
        mean: The mean of the states, of shape
            ``(num_examples, length, *event)``.
        std: Their standard deviation, of the same shape.
        effective_sample_size: The number of particles of equal weight
            that would give an estimate as precise, of shape
            ``(num_examples, length)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.density import Estimate
    >>> Estimate(torch.zeros(1, 2), torch.ones(1, 2), torch.ones(1, 2)).mean
    tensor([[0., 0.]])

    ```
    """

    mean: torch.Tensor
    std: torch.Tensor
    effective_sample_size: torch.Tensor


@dataclass(frozen=True)
class Particles:
    r"""Implement the weighted samples of a model given observed values,
    see ``Model.condition``.

    Args:
        values: The values of all the variables, by name, with one example
            per particle. The observed ones are repeated.
        weights: The weight of each particle, of shape
            ``(num_particles,)``, that sum to 1.
        effective_sample_size: The number of particles of equal weight
            that would give an estimate as precise.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> model = Model({"x": Normal(), "y": Normal(mean="x")})
    >>> particles = model.condition({"y": 2.0}, num_particles=100, rng=1)
    >>> particles.weights.shape
    torch.Size([100])

    ```
    """

    values: dict[str, torch.Tensor]
    weights: torch.Tensor
    effective_sample_size: float


class Queries(Protocol):
    r"""Describe the passes that answer the queries of a model.

    ``core`` is below ``startorch.queries``, so ``startorch`` gives the
    implementation to ``Model`` when it is imported.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> type(Model.queries).__name__
    'ModelQueries'

    ```
    """

    def log_prob(
        self,
        model: Model,
        values: Mapping[str, torch.Tensor],
        *,
        names: Sequence[str] | None,
    ) -> torch.Tensor:
        r"""See ``Model.log_prob``."""

    def resample(
        self,
        model: Model,
        name: str,
        values: Mapping[str, torch.Tensor],
        *,
        num_samples: int,
        rng: torch.Generator | Stream | int | None,
    ) -> torch.Tensor:
        r"""See ``Model.resample``."""

    def posterior(
        self, model: Model, target: str, values: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        r"""See ``Model.posterior``."""

    def condition(
        self,
        model: Model,
        observed: Mapping[str, object],
        *,
        num_particles: int,
        sizes: Mapping[str, int] | None,
        rng: torch.Generator | Stream | int | None,
        device: torch.device | str | None,
    ) -> Particles:
        r"""See ``Model.condition``."""

    def effect(
        self,
        model: Model,
        name: str,
        *,
        do: Mapping[str, object],
        versus: Mapping[str, object],
        num_examples: int | None,
        index: Sequence[int] | torch.Tensor | None,
        sizes: Mapping[str, int | tuple[int, int]] | None,
        rng: torch.Generator | Stream | int | None,
        device: torch.device | str | None,
        split: str | None,
        tasks: int | Sequence[int] | torch.Tensor | None,
    ) -> torch.Tensor:
        r"""See ``Model.effect``."""

    def filter(
        self,
        model: Model,
        target: str,
        values: Mapping[str, torch.Tensor],
        *,
        num_particles: int,
        rng: torch.Generator | Stream | int | None,
    ) -> torch.Tensor | Estimate:
        r"""See ``Model.filter``."""

r"""Contain the prior over tabular tasks with a causal graph."""

from __future__ import annotations

__all__ = ["CausalGraphPrior"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.core.model import Model
from startorch.core.stream import Stream
from startorch.laws import Normal
from startorch.ops import Select, Stack
from startorch.priors.base import Prior
from startorch.priors.utils import draw_int, draw_uniform, make_network, validate_bounds

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr


class CausalGraphPrior(Prior):
    r"""Implement a prior over regression tasks whose variables follow a
    random causal graph.

    A task has one node for each feature and one for the target. A node
    reads a random set of the previous nodes: its value is normal, with a
    mean given by a random neural network of its parents, or 0 and a
    standard deviation of 1 without parents. The target is one of the
    nodes, so it can be a cause or an effect of the features. A task
    returns ``'feature'`` and ``'target'``; its nodes are the latent
    variables ``'node0'``, ``'node1'``, etc.

    Args:
        num_features: The bounds of the number of features.
        max_parents: The maximum number of parents of a node.
        hidden_size: The hidden size of the networks.
        noise_std: The bounds of the standard deviation of the noise of a
            node with parents, greater than 0.

    Raises:
        TypeError: if an argument has an incorrect type.
        ValueError: if bounds are not valid, ``max_parents`` is negative
            or ``hidden_size`` is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.priors import CausalGraphPrior
    >>> task = CausalGraphPrior(num_features=(4, 4)).sample(seed=12)
    >>> batch = task.sample(16, rng=0)
    >>> batch["feature"].shape, batch["target"].shape
    (torch.Size([16, 4]), torch.Size([16]))

    ```
    """

    def __init__(
        self,
        *,
        num_features: Sequence[int] = (5, 50),
        max_parents: int = 3,
        hidden_size: int = 8,
        noise_std: Sequence[float] = (0.05, 0.5),
    ) -> None:
        super().__init__()
        self._num_features = validate_bounds(num_features, low=1, name="num_features")
        for value in self._num_features:
            validate_int(value, name="num_features")
        validate_int(max_parents, name="max_parents")
        validate_ge(max_parents, 0, name="max_parents")
        validate_int(hidden_size, name="hidden_size")
        validate_ge(hidden_size, 1, name="hidden_size")
        self._max_parents = int(max_parents)
        self._hidden_size = int(hidden_size)
        self._noise_std = validate_bounds(noise_std, low=0.0, name="noise_std")
        validate_gt(self._noise_std[0], 0, name="noise_std")

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "num_features": self._num_features,
            "max_parents": self._max_parents,
            "hidden_size": self._hidden_size,
            "noise_std": self._noise_std,
        }

    @override
    def sample(self, *, seed: int) -> Model:
        generator = Stream(seed).child("prior").torch("cpu")
        num_nodes = draw_int(int(self._num_features[0]), int(self._num_features[1]), generator) + 1
        variables: dict[str, object] = {}
        for i in range(num_nodes):
            weights, variables[f"node{i}"] = self._make_node(i, generator)
            variables.update(weights)
        target = draw_int(0, num_nodes - 1, generator)
        features = [f"node{i}" for i in range(num_nodes) if i != target]
        variables[ct.FEATURE] = Stack()(*features)
        variables[ct.TARGET] = Ref(f"node{target}")
        return Model(variables, outputs=[ct.FEATURE, ct.TARGET])

    def _make_node(self, index: int, generator: torch.Generator) -> tuple[dict[str, Expr], Normal]:
        r"""Make the expression of a node.

        Args:
            index: The index of the node. Its parents have a lower one.
            generator: The random number generator, on the CPU.

        Returns:
            The variables of the weights of the mechanism, and the law of
                the node.
        """
        num_parents = draw_int(0, min(index, self._max_parents), generator)
        if num_parents == 0:
            return {}, Normal()
        order = torch.randperm(index, generator=generator, device="cpu")
        parents = [f"node{i}" for i in order[:num_parents].tolist()]
        weights, output = make_network(
            f"node{index}",
            Stack()(*parents),
            in_size=num_parents,
            hidden_size=self._hidden_size,
        )
        std = draw_uniform(*self._noise_std, generator)
        return weights, Normal(mean=Select(0)(output), std=std)

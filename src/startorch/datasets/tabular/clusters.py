r"""Contain the clustering task with an unknown number of clusters."""

from __future__ import annotations

__all__ = ["dirichlet_process_mixture"]

from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch import constants as ct
from startorch.core.expr import shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.laws import Categorical, Normal, StickBreaking
from startorch.ops import ReadRow


@recipe(difficulty=("concentration", "noise_std", "center_std"), budget_ms=5.0)
def dirichlet_process_mixture(
    *,
    feature_size: int = 2,
    max_clusters: int = 20,
    concentration: float = 2.0,
    discount: float = 0.0,
    center_std: float = 4.0,
    noise_std: float = 1.0,
) -> Model:
    r"""Implement a mixture of a Dirichlet or Pitman-Yor process, to
    cluster with an unknown number of clusters.

    The weights and the centers of the clusters are shared by the
    examples of a task. ``target`` is the cluster of each example and
    ``input`` its features, Normal around the center of its cluster.

    Difficulty: ``concentration``, which gives more clusters, and
    ``noise_std / center_std``.

    Args:
        feature_size: The number of features, at least 1.
        max_clusters: The number of weights of the truncated process, at
            least 1.
        concentration: The concentration, see ``laws.StickBreaking``.
        discount: The discount, see ``laws.StickBreaking``.
        center_std: The standard deviation of the centers, greater than
            0.
        noise_std: The standard deviation of the features around their
            center, greater than 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import dirichlet_process_mixture
    >>> batch = dirichlet_process_mixture().sample(4, rng=1)
    >>> batch["input"].shape, batch["target"].shape
    (torch.Size([4, 2]), torch.Size([4]))

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")
    validate_finite(center_std, name="center_std")
    validate_gt(center_std, 0, name="center_std")
    validate_finite(noise_std, name="noise_std")
    validate_gt(noise_std, 0, name="noise_std")
    weights = StickBreaking(max_clusters, concentration, discount)
    variables = {
        "weights": shared(weights),
        "centers": shared(
            Normal(std=float(center_std), shape=(int(max_clusters), int(feature_size)))
        ),
        ct.TARGET: Categorical("weights"),
        ct.INPUT: Normal(mean=ReadRow()(ct.TARGET, "centers"), std=float(noise_std)),
    }
    return Model(
        variables, outputs=[ct.INPUT, ct.TARGET], roles={"input": "input", "target": "target"}
    )

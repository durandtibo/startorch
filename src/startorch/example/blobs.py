r"""Contain an example generator to generate binary classification
example generator where the data are generated from isotropic Gaussian
blobs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_ge, validate_int

__all__ = ["BlobsClassification", "make_blobs_classification"]

import math

import torch
from batchtensor.nested import shuffle_along_batch, slice_along_batch

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.example.utils import make_examples
from startorch.random import normal
from startorch.utils.seed import get_torch_generator

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class BlobsClassification(ExampleGenerator):
    r"""Implement a binary classification example generator where the
    data are generated from isotropic Gaussian blobs.

    The implementation is based on
    https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_blobs.html

    Args:
        centers: The cluster centers used to generate the
            examples. It must be a float tensor of shape
            ``(num_clusters, feature_size)``.
        cluster_std: The standard deviation of the clusters.
            It must be a float tensor of shape
            ``(num_clusters, feature_size)``.

    Raises:
        TypeError: if one of the parameters has an invalid type.
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.example import BlobsClassification
    >>> generator = BlobsClassification(torch.zeros(2, 3))
    >>> generator
    BlobsClassification(
      (centers): tensor([[0., 0., 0.],
                [0., 0., 0.]])
      (cluster_std): tensor([[1., 1., 1.],
                [1., 1., 1.]])
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, centers: torch.Tensor, cluster_std: torch.Tensor | float = 1.0) -> None:
        super().__init__()
        self._centers = centers
        if not torch.is_tensor(cluster_std):
            cluster_std = torch.full_like(centers, cluster_std)
        self._cluster_std = cluster_std

        if self._centers.shape != self._cluster_std.shape:
            msg = (
                f"centers and cluster_std do not match: {self._centers.shape} "
                f"vs {self._cluster_std.shape}"
            )
            raise ValueError(msg)

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_blobs_classification(
                num_examples=num_examples,
                centers=self._centers,
                cluster_std=self._cluster_std,
                rng=rng,
            ),
            size,
        )

    @classmethod
    def create_uniform_centers(
        cls,
        num_clusters: int = 3,
        feature_size: int = 2,
        random_seed: int = ct.DEFAULT_SEED,
    ) -> BlobsClassification:
        r"""Instantiate a ``BlobsClassification`` where
        the centers are sampled from a uniform distribution.

        Args:
            num_clusters: The number of clusters.
            feature_size: The feature size.
            random_seed: The random seed used to generate
                the cluster centers.

        Returns:
            An instantiated example generator.

        Example usage:

        ```pycon
        >>> from startorch.example import BlobsClassification
        >>> generator = BlobsClassification.create_uniform_centers()
        >>> generator
        BlobsClassification(
          (centers): tensor([[ 3.8536,  2.9586],
                    [ 2.2147, -4.4290],
                    [ 4.9818,  5.1388]])
          (cluster_std): tensor([[1., 1.],
                    [1., 1.],
                    [1., 1.]])
        )
        >>> batch = generator.generate((10,))
        >>> batch
        {'target': tensor([...]), 'feature': tensor([[...]])}

        ```
        """
        return cls(
            centers=torch.rand(
                num_clusters,
                feature_size,
                generator=get_torch_generator(random_seed),
            )
            .mul(20.0)
            .sub(10.0)
        )


def make_blobs_classification(
    num_examples: int,
    centers: torch.Tensor,
    *,
    cluster_std: torch.Tensor | float = 1.0,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate a classification dataset where the data are generated
    from isotropic Gaussian blobs for clustering.

    The implementation is based on
    https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_blobs.html

    Args:
        num_examples: The number of examples.
        centers: The cluster centers used to generate the
            examples. It must be a float tensor of shape
            ``(num_clusters, feature_size)``.
        cluster_std: The standard deviation of the clusters.
            It must be a float tensor of shape
            ``(num_clusters, feature_size)``.
        rng: An optional random number generator.

    Returns:
        A dictionary with two items:
            - ``'input'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples, feature_size)``. This
                tensor represents the input features.
            - ``'target'``: a ``BatchedTensor`` of type long and
                shape ``(num_examples,)``. This tensor represents
                the targets.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.example import make_blobs_classification
    >>> batch = make_blobs_classification(num_examples=10, centers=torch.rand(5, 2))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    num_centers, feature_size = centers.shape
    if not torch.is_tensor(cluster_std):
        cluster_std = torch.full_like(centers, cluster_std)
    if centers.shape != cluster_std.shape:
        msg = f"centers and cluster_std do not match: {centers.shape} vs {cluster_std.shape}"
        raise ValueError(msg)
    num_examples_per_center = math.ceil(num_examples / num_centers)

    features = torch.empty(num_examples_per_center * num_centers, feature_size, dtype=torch.float)
    targets = torch.empty(num_examples_per_center * num_centers, dtype=torch.long)

    for i in range(num_centers):
        start_idx = i * num_examples_per_center
        end_idx = (i + 1) * num_examples_per_center
        features[start_idx:end_idx] = normal(
            mean=centers[i].view(1, feature_size).expand(num_examples_per_center, feature_size),
            std=cluster_std[i].view(1, feature_size).expand(num_examples_per_center, feature_size),
            rng=rng,
        )
        targets[start_idx:end_idx] = i

    batch: dict[str, torch.Tensor] = {ct.TARGET: targets, ct.FEATURE: features}
    batch = shuffle_along_batch(batch, generator=rng)
    return slice_along_batch(batch, stop=num_examples)

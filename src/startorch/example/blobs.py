r"""Contain an example generator to generate binary classification
example generator where the data are generated from isotropic Gaussian
blobs."""

from __future__ import annotations

from coola.utils.tensor import to_tensor

__all__ = ["BlobsClassification"]

import math
from typing import TYPE_CHECKING

import torch
from batchtensor.nested import slice_along_batch
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.base import FlatExampleGenerator
from startorch.random import normal
from startorch.utils.device import get_device
from startorch.utils.tensor import shuffle_batch

if TYPE_CHECKING:
    from collections.abc import Sequence


class BlobsClassification(FlatExampleGenerator):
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

    def __init__(
        self,
        centers: torch.Tensor | Sequence,
        cluster_std: torch.Tensor | Sequence | float = 1.0,
    ) -> None:
        super().__init__()
        centers = to_tensor(centers)
        if not centers.is_floating_point():
            centers = centers.to(torch.get_default_dtype())
        self._centers = centers.clone()
        if isinstance(cluster_std, (int, float)):
            self._cluster_std = torch.full_like(self._centers, cluster_std)
        else:
            self._cluster_std = to_tensor(cluster_std).clone()

        if self._centers.shape != self._cluster_std.shape:
            msg = (
                f"centers and cluster_std do not match: {self._centers.shape} "
                f"vs {self._cluster_std.shape}"
            )
            raise ValueError(msg)

    def _generate_flat(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_device(rng)
        dtype = torch.get_default_dtype()
        centers = self._centers.to(device=device, dtype=dtype)
        cluster_std = self._cluster_std.to(device=device, dtype=dtype)
        num_centers, feature_size = centers.shape
        num_examples_per_center = math.ceil(num_examples / num_centers)

        features = torch.empty(num_examples_per_center * num_centers, feature_size, device=device)
        targets = torch.empty(
            num_examples_per_center * num_centers, dtype=torch.long, device=device
        )

        for i in range(num_centers):
            start_idx = i * num_examples_per_center
            end_idx = (i + 1) * num_examples_per_center
            features[start_idx:end_idx] = normal(
                mean=centers[i].view(1, feature_size).expand(num_examples_per_center, feature_size),
                std=cluster_std[i]
                .view(1, feature_size)
                .expand(num_examples_per_center, feature_size),
                rng=rng,
            )
            targets[start_idx:end_idx] = i

        batch: dict[str, torch.Tensor] = {ct.TARGET: targets, ct.FEATURE: features}
        batch = shuffle_batch(batch, rng=rng)
        return slice_along_batch(batch, stop=num_examples)

    @classmethod
    def make_uniform_centers(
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
        >>> generator = BlobsClassification.make_uniform_centers()
        >>> generator
        BlobsClassification(
          (centers): tensor([[-3.1721, -0.2656],
                    [ 5.3376,  9.1881],
                    [-7.7388,  3.5301]])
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
                generator=make_torch_generator(random_seed),
                device="cpu",
            )
            .mul(20.0)
            .sub(10.0)
        )

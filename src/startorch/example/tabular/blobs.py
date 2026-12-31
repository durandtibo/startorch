r"""Contain an example generator of classification problems where the
data are generated from isotropic Gaussian blobs."""

from __future__ import annotations

from coola.validation import validate_ge, validate_int

__all__ = ["BlobsClassification", "make_uniform_blobs"]

import numbers
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.utils.domain import POSITIVE
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream


class BlobsClassification(FlatExampleGenerator):
    r"""Implement a classification example generator where the data are
    generated from isotropic Gaussian blobs.

    There is one class per center, and the key ``target`` is the index
    of the center of each example. The classes are balanced: their numbers of examples differ by at
    most 1.

    The implementation is based on
    https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_blobs.html

    Args:
        centers: The cluster centers used to generate the
            examples. It must be a float tensor of shape
            ``(num_clusters, feature_size)``.
        cluster_std: The standard deviation of the clusters: a number,
            or a float tensor of shape
            ``(num_clusters, feature_size)``.

    Raises:
        TypeError: if one of the parameters has an invalid type.
        ValueError: if ``centers`` is not a 2D tensor of finite values
            with at least one center, or if ``cluster_std`` is not a
            number or a tensor of the shape of ``centers`` with finite
            values greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.example.tabular import BlobsClassification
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
        *,
        cluster_std: torch.Tensor | Sequence | float = 1.0,
    ) -> None:
        super().__init__()
        centers = to_data_tensor(centers)
        if not centers.is_floating_point():
            centers = centers.to(torch.get_default_dtype())
        self._centers = centers.clone()
        validate_ndim(self._centers, 2, "centers")
        if not self._centers.shape[0]:
            msg = "`centers` has to have at least one center"
            raise ValueError(msg)
        validate_all_finite(self._centers, "centers")
        if isinstance(cluster_std, bool):
            msg = f"`cluster_std` has to be a number or a tensor (received {cluster_std!r})"
            raise TypeError(msg)
        if isinstance(cluster_std, (int, float, numbers.Real)):
            self._cluster_std = torch.full_like(self._centers, float(cluster_std))
        else:
            self._cluster_std = to_data_tensor(cluster_std).clone()

        if self._centers.shape != self._cluster_std.shape:
            msg = (
                f"centers and cluster_std do not match: {self._centers.shape} "
                f"vs {self._cluster_std.shape}"
            )
            raise ValueError(msg)
        POSITIVE.check(self._cluster_std, "cluster_std")
        self.spec = {
            ct.TARGET: Field("int", (), time=False),
            ct.FEATURE: Field("float", (self._centers.shape[1],), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        dtype = torch.get_default_dtype()
        centers = self._centers.to(device=device, dtype=dtype)
        cluster_std = self._cluster_std.to(device=device, dtype=dtype)
        validate_all_finite(centers, "centers")
        validate_all_finite(cluster_std, "cluster_std")
        num_centers, feature_size = centers.shape
        # A permutation of the cluster indices balances the classes.
        targets = (
            torch.randperm(
                num_examples, generator=stream.child("target").torch(device), device=device
            )
            % num_centers
        )
        noise = torch.randn(
            num_examples, feature_size, generator=stream.child("noise").torch(device), device=device
        )
        features = centers[targets] + cluster_std[targets] * noise
        return {ct.TARGET: targets, ct.FEATURE: features}


def make_uniform_blobs(
    *,
    num_clusters: int = 3,
    feature_size: int = 2,
    random_seed: int,
) -> BlobsClassification:
    r"""Create a ``BlobsClassification`` whose centers are sampled from
    a uniform distribution.

    Args:
        num_clusters: The number of clusters.
        feature_size: The feature size.
        random_seed: The random seed used to generate
            the cluster centers.

    Returns:
        The example generator.

    Raises:
        TypeError: if a size or ``random_seed`` is not an integer.
        ValueError: if ``num_clusters`` is lower than 1 or
            ``feature_size`` is negative.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import make_uniform_blobs
    >>> generator = make_uniform_blobs(random_seed=1)
    >>> generator
    BlobsClassification(
      (centers): tensor([[ 5.1526, -4.4138],
                [-1.9386,  4.6937],
                [-9.4144,  5.9972]])
      (cluster_std): tensor([[1., 1.],
                [1., 1.],
                [1., 1.]])
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_clusters, name="num_clusters")
    validate_ge(num_clusters, 1, name="num_clusters")
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 0, name="feature_size")
    return BlobsClassification(
        centers=torch.rand(
            num_clusters,
            feature_size,
            generator=make_torch_generator(random_seed),
            device="cpu",
        )
        .mul(20.0)
        .sub(10.0)
    )

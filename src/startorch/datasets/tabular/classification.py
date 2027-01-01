r"""Contain the classification datasets."""

from __future__ import annotations

__all__ = [
    "BlobsClassification",
    "CheckerboardClassification",
    "Classification",
    "HypercubeClassification",
    "MultiLabel",
    "make_uniform_blobs",
]

import math
import numbers
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int, validate_isinstance
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Bernoulli, Categorical, Integer, Normal, Uniform
from startorch.ops import Cast, Concat, Floor, Fmod, Lookup, Sigmoid, Stack, Sum
from startorch.utils.domain import POSITIVE
from startorch.utils.number import to_python_number
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class Classification(DatasetModel):
    r"""Implement a classification dataset with informative, redundant and
    useless features.

    The informative features of a class are Normal around the center of
    the class, the redundant ones are linear combinations of the
    informative ones, and the useless ones are standard Normal.

    Args:
        num_classes: The number of classes, at least 2.
        feature_size: The number of features.
        informative_size: The number of informative features.
        redundant_size: The number of redundant features.
        weights: The weight of each class. ``None`` means the same.
        class_sep: The scale of the centers of the classes.
        seed: The seed of the centers and of the combinations.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import Classification
    >>> batch = Classification(feature_size=6, seed=1).sample(4, rng=1)
    >>> batch["feature"].shape
    torch.Size([4, 6])

    ```
    """

    def __init__(
        self,
        *,
        num_classes: int = 2,
        feature_size: int = 20,
        informative_size: int = 2,
        redundant_size: int = 2,
        weights: Sequence[float] | None = None,
        class_sep: float = 1.0,
        seed: int,
    ) -> None:
        for name, value, low in (
            ("num_classes", num_classes, 2),
            ("feature_size", feature_size, 1),
            ("informative_size", informative_size, 1),
            ("redundant_size", redundant_size, 0),
        ):
            validate_int(value, name=name)
            validate_ge(value, low, name=name)
        if informative_size + redundant_size > feature_size:
            msg = (
                f"`informative_size` + `redundant_size` ({informative_size} + {redundant_size}) "
                f"has to be lower or equal to `feature_size` ({feature_size})"
            )
            raise ValueError(msg)
        validate_finite(class_sep, name="class_sep")
        validate_ge(class_sep, 0, name="class_sep")
        validate_int(seed, name="seed")
        if weights is not None:
            validate_isinstance(weights, Iterable, name="weights")
            weights = [to_python_number(weight) for weight in weights]
            if len(weights) != num_classes:
                msg = f"`weights` has to have {num_classes} values (received {len(weights)})"
                raise ValueError(msg)
        super().__init__(
            num_classes=int(num_classes),
            feature_size=int(feature_size),
            informative_size=int(informative_size),
            redundant_size=int(redundant_size),
            weights=weights,
            class_sep=float(class_sep),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        args = self._args
        informative_size, redundant_size = args["informative_size"], args["redundant_size"]
        centers, combinations = self._draw_parameters()
        weights = args["weights"] or [1.0] * args["num_classes"]
        useless_size = args["feature_size"] - informative_size - redundant_size
        variables = {
            ct.TARGET: Categorical(torch.tensor(weights, dtype=torch.float32, device="cpu")),
            "informative": Lookup(centers)(Stack()(ct.TARGET)) + Normal(shape=(informative_size,)),
            "redundant": Ref("informative") @ Constant(combinations),
            "useless": Normal(shape=(useless_size,)),
            ct.FEATURE: Concat()("informative", "redundant", "useless"),
        }
        return variables, [ct.TARGET, ct.FEATURE]

    def _draw_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Draw the centers of the classes and the combinations of the
        redundant features from the seed.

        Returns:
            The centers, of shape
                ``(num_classes, informative_size)``, and the
                combinations, of shape
                ``(informative_size, redundant_size)``.
        """
        args = self._args
        informative_size = args["informative_size"]
        generator = make_torch_generator(args["seed"])
        centers = args["class_sep"] * torch.randn(
            args["num_classes"], informative_size, generator=generator, device="cpu"
        )
        combinations = torch.randn(
            informative_size, args["redundant_size"], generator=generator, device="cpu"
        ) / math.sqrt(informative_size)
        return centers, combinations

    def class_probabilities(self, feature: torch.Tensor) -> torch.Tensor:
        r"""Compute the probability of each class given the
        features.

        Args:
            feature: The features, of shape
                ``(num_examples, feature_size)``.

        Returns:
            The probability of each class, of shape
                ``(num_examples, num_classes)``.

        Example usage:

        ```pycon

        >>> from startorch.datasets.tabular import Classification
        >>> dataset = Classification(seed=1)
        >>> dataset.class_probabilities(dataset.sample(4, rng=1)["feature"]).shape
        torch.Size([4, 2])

        ```
        """
        centers = self._draw_parameters()[0].to(feature)
        informative = feature[:, : self._args["informative_size"]]
        # the other features tell nothing more about the class
        weights = feature.new_tensor(self._args["weights"] or [1.0] * self._args["num_classes"])
        distances = (informative.unsqueeze(1) - centers).square().sum(dim=2)
        return torch.softmax(weights.log() - 0.5 * distances, dim=1)


class BlobsClassification(DatasetModel):
    r"""Implement a classification dataset with one Gaussian blob for each
    class. The classes are drawn with the same probability.

    Args:
        centers: The center of each class, of shape
            ``(num_classes, feature_size)``.
        cluster_std: The standard deviation of the blobs, a number or a
            tensor of the shape of ``centers``, greater than 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import BlobsClassification
    >>> batch = BlobsClassification([[0.0, 0.0], [5.0, 5.0]]).sample(4, rng=1)
    >>> batch["feature"].shape
    torch.Size([4, 2])

    ```
    """

    def __init__(
        self,
        centers: torch.Tensor | Sequence,
        *,
        cluster_std: torch.Tensor | Sequence | float = 1.0,
    ) -> None:
        centers = to_data_tensor(centers)
        if not centers.is_floating_point():
            centers = centers.to(torch.get_default_dtype())
        centers = centers.clone()
        validate_ndim(centers, 2, "centers")
        if not centers.shape[0]:
            msg = "`centers` has to have at least one center"
            raise ValueError(msg)
        validate_all_finite(centers, "centers")
        if isinstance(cluster_std, bool):
            msg = f"`cluster_std` has to be a number or a tensor (received {cluster_std!r})"
            raise TypeError(msg)
        if isinstance(cluster_std, numbers.Real):
            cluster_std = torch.full_like(centers, float(cluster_std))
        else:
            cluster_std = to_data_tensor(cluster_std).clone()
        if centers.shape != cluster_std.shape:
            msg = f"centers and cluster_std do not match: {centers.shape} vs {cluster_std.shape}"
            raise ValueError(msg)
        POSITIVE.check(cluster_std, "cluster_std")
        super().__init__(centers=centers, cluster_std=cluster_std)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        dtype = torch.get_default_dtype()
        centers = self._args["centers"].to(dtype)
        num_classes, feature_size = centers.shape
        index = Stack()(ct.TARGET)
        variables = {
            ct.TARGET: Integer(0, num_classes),
            ct.FEATURE: Lookup(centers)(index)
            + Lookup(self._args["cluster_std"].to(dtype))(index) * Normal(shape=(feature_size,)),
        }
        return variables, [ct.TARGET, ct.FEATURE]

    def class_probabilities(self, feature: torch.Tensor) -> torch.Tensor:
        r"""Compute the probability of each class given the
        features.

        Args:
            feature: The features, of shape
                ``(num_examples, feature_size)``.

        Returns:
            The probability of each class, of shape
                ``(num_examples, num_classes)``.

        Example usage:

        ```pycon

        >>> from startorch.datasets.tabular import BlobsClassification
        >>> dataset = BlobsClassification([[0.0], [2.0]])
        >>> dataset.class_probabilities(torch.tensor([[1.0]]))
        tensor([[0.5000, 0.5000]])

        ```
        """
        centers = self._args["centers"].to(feature)
        std = self._args["cluster_std"].to(feature)
        scaled = (feature.unsqueeze(1) - centers) / std
        return torch.softmax(-0.5 * scaled.square().sum(dim=2) - std.log().sum(dim=1), dim=1)


def make_uniform_blobs(
    *,
    num_clusters: int = 3,
    feature_size: int = 2,
    random_seed: int,
) -> BlobsClassification:
    r"""Make blobs whose centers are uniform in ``[-10, 10)``.

    Args:
        num_clusters: The number of classes, at least 1.
        feature_size: The number of features, at least 1.
        random_seed: The seed of the centers.

    Returns:
        The dataset.

    Raises:
        ValueError: if a size is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import make_uniform_blobs
    >>> make_uniform_blobs(random_seed=1).sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """
    for name, value in (("num_clusters", num_clusters), ("feature_size", feature_size)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    generator = make_torch_generator(random_seed)
    centers = torch.rand(num_clusters, feature_size, generator=generator, device="cpu")
    return BlobsClassification(centers=20.0 * centers - 10.0)


class CheckerboardClassification(DatasetModel):
    r"""Implement the classification of the squares of a checkerboard, a
    dataset with 2 features.

    Args:
        num_squares: The number of squares on a side, at least 2.
        noise_std: The standard deviation of the noise of the features.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import CheckerboardClassification
    >>> CheckerboardClassification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """

    def __init__(self, *, num_squares: int = 4, noise_std: float = 0.0) -> None:
        validate_int(num_squares, name="num_squares")
        validate_ge(num_squares, 2, name="num_squares")
        super().__init__(num_squares=int(num_squares), noise_std=validate_noise_std(noise_std))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        variables = {
            "position": float(self._args["num_squares"]) * Uniform(shape=(2,)),
            ct.TARGET: Cast("long", num_categories=2)(Fmod()(Sum()(Floor()("position")), 2.0)),
            ct.FEATURE: add_noise(Ref("position"), self._args["noise_std"], (2,)),
        }
        return variables, [ct.TARGET, ct.FEATURE]


class HypercubeClassification(DatasetModel):
    r"""Implement the classification of the vertices of a hypercube: the
    features of the class ``i`` are the ``i``-th basis vector plus a
    Gaussian noise.

    Args:
        num_classes: The number of classes, at least 1.
        feature_size: The number of features, at least ``num_classes``.
        noise_std: The standard deviation of the noise of the features.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import HypercubeClassification
    >>> batch = HypercubeClassification(num_classes=3, feature_size=4).sample(4, rng=1)
    >>> batch["feature"].shape
    torch.Size([4, 4])

    ```
    """

    def __init__(
        self, *, num_classes: int = 50, feature_size: int = 64, noise_std: float = 0.0
    ) -> None:
        validate_int(num_classes, name="num_classes")
        validate_ge(num_classes, 1, name="num_classes")
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, num_classes, name="feature_size")
        super().__init__(
            num_classes=int(num_classes),
            feature_size=int(feature_size),
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_classes, feature_size = self._args["num_classes"], self._args["feature_size"]
        vertices = torch.eye(num_classes, feature_size, device="cpu")
        variables = {
            ct.TARGET: Integer(0, num_classes),
            ct.FEATURE: add_noise(
                Lookup(vertices)(Stack()(ct.TARGET)), self._args["noise_std"], (feature_size,)
            ),
        }
        return variables, [ct.TARGET, ct.FEATURE]

    def class_probabilities(self, feature: torch.Tensor) -> torch.Tensor:
        r"""Compute the probability of each class given the
        features.

        Args:
            feature: The features, of shape
                ``(num_examples, feature_size)``.

        Returns:
            The probability of each class, of shape
                ``(num_examples, num_classes)``.

        Example usage:

        ```pycon

        >>> from startorch.datasets.tabular import HypercubeClassification
        >>> dataset = HypercubeClassification(num_classes=2, feature_size=2)
        >>> dataset.class_probabilities(torch.tensor([[0.0, 1.0]]))
        tensor([[0., 1.]])

        ```
        """
        num_classes = self._args["num_classes"]
        # the vertices have the same norm, so only the product with the features matters
        scores = feature[:, :num_classes]
        noise_std = self._args["noise_std"]
        if noise_std == 0:
            return torch.nn.functional.one_hot(scores.argmax(dim=1), num_classes).to(feature.dtype)
        return torch.softmax(scores / noise_std**2, dim=1)


class MultiLabel(DatasetModel):
    r"""Implement a multi-label classification dataset: each label is
    Bernoulli with a logistic function of the features as probability.

    Args:
        num_labels: The number of labels, at least 1.
        feature_size: The number of features, at least 1.
        scale: The scale of the weights.
        seed: The seed of the weights and of the biases.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import MultiLabel
    >>> MultiLabel(seed=1).sample(4, rng=1)["target"].shape
    torch.Size([4, 5])

    ```
    """

    def __init__(
        self, *, num_labels: int = 5, feature_size: int = 10, scale: float = 3.0, seed: int
    ) -> None:
        for name, value in (("num_labels", num_labels), ("feature_size", feature_size)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        validate_finite(scale, name="scale")
        validate_ge(scale, 0, name="scale")
        validate_int(seed, name="seed")
        super().__init__(
            num_labels=int(num_labels),
            feature_size=int(feature_size),
            scale=float(scale),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        feature_size = self._args["feature_size"]
        weights, bias = self._draw_parameters()
        variables = {
            ct.FEATURE: Normal(shape=(feature_size,)),
            ct.TARGET: Bernoulli(Sigmoid()(Ref(ct.FEATURE) @ Constant(weights) + Constant(bias))),
        }
        return variables, [ct.TARGET, ct.FEATURE]

    def _draw_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Draw the weights and the biases of the labels from the seed.

        Returns:
            The weights, of shape ``(feature_size, num_labels)``, and the
                biases, of shape ``(num_labels,)``.
        """
        num_labels, feature_size = self._args["num_labels"], self._args["feature_size"]
        generator = make_torch_generator(self._args["seed"])
        weights = torch.randn(feature_size, num_labels, generator=generator, device="cpu") * (
            self._args["scale"] / math.sqrt(feature_size)
        )
        return weights, torch.randn(num_labels, generator=generator, device="cpu")

    def class_probabilities(self, feature: torch.Tensor) -> torch.Tensor:
        r"""Compute the probability of each label given the
        features.

        Args:
            feature: The features, of shape
                ``(num_examples, feature_size)``.

        Returns:
            The probability of each label, of shape
                ``(num_examples, num_labels)``.

        Example usage:

        ```pycon

        >>> from startorch.datasets.tabular import MultiLabel
        >>> dataset = MultiLabel(seed=1)
        >>> dataset.class_probabilities(dataset.sample(4, rng=1)["feature"]).shape
        torch.Size([4, 5])

        ```
        """
        weights, bias = self._draw_parameters()
        return torch.sigmoid(feature @ weights.to(feature) + bias.to(feature))

r"""Contain the classification datasets."""

from __future__ import annotations

__all__ = [
    "RandomMask",
    "blobs_classification",
    "checkerboard_classification",
    "classification",
    "hypercube_classification",
    "make_uniform_blobs",
    "multi_label",
    "sparse_parity",
]

import math
import numbers
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_isinstance,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import Op
from startorch.core.stream import Stream
from startorch.core.var import Var
from startorch.datasets.base import add_noise
from startorch.laws import Bernoulli, Categorical, Integer, Normal, Uniform
from startorch.ops import Cast, Concat, Floor, Fmod, Lookup, ReadRow, Sigmoid, Stack, Sum
from startorch.utils.domain import POSITIVE
from startorch.utils.number import to_python_number
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Sequence


class RandomMask(Op):
    r"""Implement the mask of the smallest values of the last dimension.

    Applied to uniform values, it selects ``num_selected`` positions at
    random. The output is 1 at these positions and 0 elsewhere.

    Args:
        num_selected: The number of positions set to 1.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.tabular.classification import RandomMask
    >>> RandomMask(2).apply(torch.tensor([[0.3, 0.1, 0.9, 0.2]]))
    tensor([[0., 1., 0., 1.]])

    ```
    """

    min_event_ndim = 1

    def __init__(self, num_selected: int) -> None:
        super().__init__()
        self._num_selected = num_selected

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (values,) = inputs
        indices = values.topk(self._num_selected, dim=-1, largest=False).indices
        return torch.zeros_like(values).scatter(-1, indices, 1.0)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


@recipe(difficulty=("num_classes", "class_sep"), budget_ms=5.0)
def classification(
    *,
    num_classes: int = 2,
    feature_size: int = 20,
    informative_size: int = 2,
    redundant_size: int = 2,
    weights: Sequence[float] | None = None,
    class_sep: float = 1.0,
) -> Model:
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

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import classification
    >>> batch = classification(feature_size=6).sample(4, rng=1)
    >>> batch["feature"].shape
    torch.Size([4, 6])

    ```
    """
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
    if weights is not None:
        validate_isinstance(weights, Iterable, name="weights")
        weights = [to_python_number(weight) for weight in weights]
        if len(weights) != num_classes:
            msg = f"`weights` has to have {num_classes} values (received {len(weights)})"
            raise ValueError(msg)
    num_classes = int(num_classes)
    feature_size = int(feature_size)
    informative_size = int(informative_size)
    redundant_size = int(redundant_size)
    class_sep = float(class_sep)
    weights = weights or [1.0] * num_classes
    useless_size = feature_size - informative_size - redundant_size
    variables = {
        "centers": shared(class_sep * Normal(shape=(num_classes, informative_size))),
        "combinations": shared(
            Normal(std=informative_size**-0.5, shape=(informative_size, redundant_size))
        ),
        ct.TARGET: Categorical(torch.tensor(weights, dtype=torch.float32, device="cpu")),
        "informative": ReadRow()(ct.TARGET, "centers") + Normal(shape=(informative_size,)),
        "redundant": Ref("informative") @ Ref("combinations"),
        "useless": Normal(shape=(useless_size,)),
        ct.FEATURE: Concat()("informative", "redundant", "useless"),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )


@recipe(difficulty=("cluster_std",), budget_ms=5.0, example={"centers": [[0.0, 1.0]]})
def blobs_classification(
    centers: torch.Tensor | Sequence,
    *,
    cluster_std: torch.Tensor | Sequence | float = 1.0,
) -> Model:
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

    >>> from startorch.datasets.tabular import blobs_classification
    >>> batch = blobs_classification([[0.0, 0.0], [5.0, 5.0]]).sample(4, rng=1)
    >>> batch["feature"].shape
    torch.Size([4, 2])

    ```
    """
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
    dtype = torch.get_default_dtype()
    centers = centers.to(dtype)
    num_classes, feature_size = centers.shape
    index = Stack()(ct.TARGET)
    variables = {
        ct.TARGET: Integer(0, num_classes),
        ct.FEATURE: Lookup(centers)(index)
        + Lookup(cluster_std.to(dtype))(index) * Normal(shape=(feature_size,)),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )


def make_uniform_blobs(
    *,
    num_clusters: int = 3,
    feature_size: int = 2,
    random_seed: int,
) -> Model:
    r"""Make blobs whose centers are uniform in ``[-10, 10)``.

    Args:
        num_clusters: The number of classes, at least 1.
        feature_size: The number of features, at least 1.
        random_seed: The seed of the centers.

    Returns:
        The dataset.

    Raises:
        TypeError: if a size or the seed is not an integer.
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
    validate_int(random_seed, name="random_seed")
    keys = Stream(random_seed).child("centers").keys()
    centers = keys.uniform((1, num_clusters, feature_size))[0]
    return blobs_classification(centers=20.0 * centers - 10.0)


@recipe(difficulty=("num_squares", "noise_std"), budget_ms=5.0)
def checkerboard_classification(*, num_squares: int = 4, noise_std: float = 0.0) -> Model:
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

    >>> from startorch.datasets.tabular import checkerboard_classification
    >>> checkerboard_classification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """
    validate_int(num_squares, name="num_squares")
    validate_ge(num_squares, 2, name="num_squares")
    num_squares = int(num_squares)
    noise_std = validate_noise_std(noise_std)
    variables = {
        "position": float(num_squares) * Uniform(shape=(2,)),
        ct.TARGET: Cast("long", num_categories=2)(Fmod()(Sum()(Floor()("position")), 2.0)),
        ct.FEATURE: add_noise(Ref("position"), noise_std, (2,)),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )


@recipe(difficulty=("num_classes", "noise_std"), budget_ms=5.0)
def hypercube_classification(
    *, num_classes: int = 50, feature_size: int = 64, noise_std: float = 0.0
) -> Model:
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

    >>> from startorch.datasets.tabular import hypercube_classification
    >>> batch = hypercube_classification(num_classes=3, feature_size=4).sample(4, rng=1)
    >>> batch["feature"].shape
    torch.Size([4, 4])

    ```
    """
    validate_int(num_classes, name="num_classes")
    validate_ge(num_classes, 1, name="num_classes")
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, num_classes, name="feature_size")
    num_classes = int(num_classes)
    feature_size = int(feature_size)
    noise_std = validate_noise_std(noise_std)
    vertices = torch.eye(num_classes, feature_size, device="cpu")
    variables = {
        ct.TARGET: Integer(0, num_classes),
        ct.FEATURE: add_noise(Lookup(vertices)(Stack()(ct.TARGET)), noise_std, (feature_size,)),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )


@recipe(difficulty=("num_labels",), budget_ms=5.0)
def multi_label(*, num_labels: int = 5, feature_size: int = 10, scale: float = 3.0) -> Model:
    r"""Implement a multi-label classification dataset: each label is
    Bernoulli with a logistic function of the features as probability.

    Args:
        num_labels: The number of labels, at least 1.
        feature_size: The number of features, at least 1.
        scale: The scale of the weights.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import multi_label
    >>> multi_label().sample(4, rng=1)["target"].shape
    torch.Size([4, 5])

    ```
    """
    for name, value in (("num_labels", num_labels), ("feature_size", feature_size)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    validate_finite(scale, name="scale")
    validate_ge(scale, 0, name="scale")
    num_labels = int(num_labels)
    feature_size = int(feature_size)
    scale = float(scale)
    std = scale / math.sqrt(feature_size)
    variables = {
        "weights": shared(std * Normal(shape=(feature_size, num_labels))),
        "bias": shared(Normal(shape=(num_labels,))),
        ct.FEATURE: Normal(shape=(feature_size,)),
        ct.TARGET: Bernoulli(Sigmoid()(Ref(ct.FEATURE) @ Ref("weights") + Ref("bias"))),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )


@recipe(difficulty=("feature_size", "num_relevant"), budget_ms=5.0)
def sparse_parity(*, feature_size: int = 20, num_relevant: int = 3) -> Model:
    r"""Implement the sparse parity task: the class is the parity of a
    few of many random bits.

    ``feature`` holds the bits, as integers 0 and 1. The relevant bits
    are the shared value ``mask``. No bit is informative alone.

    Args:
        feature_size: The number of bits, at least 1.
        num_relevant: The number of bits whose parity is the class, in
            ``[1, feature_size]``.

    Raises:
        TypeError: if a parameter is not an integer.
        ValueError: if a parameter is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import sparse_parity
    >>> sparse_parity().sample(4, rng=1)["target"].shape
    torch.Size([4])

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")
    validate_int(num_relevant, name="num_relevant")
    validate_range(num_relevant, 1, feature_size, name="num_relevant")
    feature_size = int(feature_size)
    num_relevant = int(num_relevant)
    variables = {
        "mask": shared(RandomMask(num_relevant)(Uniform(shape=(feature_size,)))),
        ct.FEATURE: Bernoulli(0.5, shape=(feature_size,)),
        ct.TARGET: Cast("long", num_categories=2)(
            Fmod()(Sum()(Ref(ct.FEATURE) * Ref("mask")), 2.0)
        ),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )

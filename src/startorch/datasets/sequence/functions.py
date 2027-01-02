r"""Contain the in-context task whose function is of a chosen class."""

from __future__ import annotations

__all__ = [
    "in_context_function",
    "network_values",
    "sparse_values",
    "sum_of_waves",
    "tree_values",
]

import math

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.base import add_noise
from startorch.laws import Normal, Uniform
from startorch.ops import Sum

FUNCTION_CLASSES = ("linear", "sparse", "tree", "gp", "network")


def _infer_value(*_: Var, **__: object) -> Var:
    r"""Describe a value of each row.

    Returns:
        The description of a floating scalar.
    """
    return Var("float", ())


@op(infer=_infer_value, axis="row")
def sparse_values(
    feature: torch.Tensor, scores: torch.Tensor, weights: torch.Tensor, *, num_active: int
) -> torch.Tensor:
    r"""Apply a linear function of the features of the highest scores to
    each row.

    Args:
        feature: The features, of shape ``(..., num_features)``.
        scores: The score of each feature, of the shape of ``feature``.
        weights: The weight of each feature, of the shape of
            ``feature``.
        num_active: The number of features that are used.

    Returns:
        The values, divided by ``sqrt(num_active)``, of shape ``(...)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.functions import sparse_values
    >>> sparse_values.apply(
    ...     torch.tensor([[[2.0, 3.0]]]),
    ...     torch.tensor([[[0.1, 0.9]]]),
    ...     torch.ones(1, 1, 2),
    ...     num_active=1,
    ... )
    tensor([[3.]])

    ```
    """
    active = scores.topk(num_active, dim=-1).indices
    return (feature.gather(-1, active) * weights.gather(-1, active)).sum(dim=-1) / math.sqrt(
        num_active
    )


@op(infer=_infer_value, axis="row")
def tree_values(
    feature: torch.Tensor, scores: torch.Tensor, thresholds: torch.Tensor, leaves: torch.Tensor
) -> torch.Tensor:
    r"""Apply an oblivious decision tree to each row: all the nodes of a
    level test the same feature.

    Args:
        feature: The features, of shape ``(..., num_features)``.
        scores: The scores of the features at each level, of shape
            ``(..., depth, num_features)``. A level tests the feature
            with the highest score.
        thresholds: The threshold of each level, of shape
            ``(..., depth)``.
        leaves: The values of the leaves, of shape ``(..., 2**depth)``.
            The first level gives the lowest bit of the index.

    Returns:
        The values, of shape ``(...)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.functions import tree_values
    >>> tree_values.apply(
    ...     torch.tensor([[[-1.0], [1.0]]]),
    ...     torch.ones(1, 2, 1, 1),
    ...     torch.zeros(1, 2, 1),
    ...     torch.tensor([[[3.0, 4.0], [3.0, 4.0]]]),
    ... )
    tensor([[3., 4.]])

    ```
    """
    tested = feature.gather(-1, scores.argmax(dim=-1))
    powers = 2 ** torch.arange(thresholds.shape[-1], device=feature.device)
    leaf = ((tested > thresholds).long() * powers).sum(dim=-1, keepdim=True)
    return leaves.gather(-1, leaf).squeeze(-1)


@op(infer=_infer_value, axis="row")
def sum_of_waves(
    feature: torch.Tensor, frequencies: torch.Tensor, phases: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    r"""Compute a sum of random waves of each row, which approximates a
    Gaussian process with an RBF kernel when the frequencies and weights
    are Normal and the phases uniform in ``[0, 2 * pi]``.

    Args:
        feature: The features, of shape ``(..., num_features)``.
        frequencies: The frequencies, of shape
            ``(..., num_waves, num_features)``.
        phases: The phases, of shape ``(..., num_waves)``.
        weights: The weights, of shape ``(..., num_waves)``.

    Returns:
        The values, of shape ``(...)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.functions import sum_of_waves
    >>> sum_of_waves.apply(
    ...     torch.zeros(1, 1, 1), torch.ones(1, 1, 2, 1), torch.zeros(1, 1, 2), torch.ones(1, 1, 2)
    ... )
    tensor([[2.]])

    ```
    """
    angles = (frequencies @ feature.unsqueeze(-1)).squeeze(-1) + phases
    scale = math.sqrt(2.0 / weights.shape[-1])
    return scale * (weights * angles.cos()).sum(dim=-1)


@op(infer=_infer_value, axis="row")
def network_values(
    feature: torch.Tensor, hidden: torch.Tensor, bias: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    r"""Apply a network with one hidden layer of ``tanh`` units to each
    row.

    Args:
        feature: The features, of shape ``(..., num_features)``.
        hidden: The weights of the hidden layer, of shape
            ``(..., hidden_size, num_features)``.
        bias: The biases of the hidden layer, of shape
            ``(..., hidden_size)``.
        weights: The weights of the output, of shape
            ``(..., hidden_size)``.

    Returns:
        The values, divided by ``sqrt(hidden_size)``, of shape ``(...)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.functions import network_values
    >>> network_values.apply(
    ...     torch.zeros(1, 1, 1), torch.ones(1, 1, 4, 1), torch.zeros(1, 1, 4), torch.ones(1, 1, 4)
    ... )
    tensor([[0.]])

    ```
    """
    units = ((hidden @ feature.unsqueeze(-1)).squeeze(-1) + bias).tanh()
    return (units * weights).sum(dim=-1) / math.sqrt(weights.shape[-1])


@recipe(
    difficulty=("function_class", "feature_size", "noise_std"), budget_ms=5.0, defaults={"row": 100}
)
def in_context_function(
    *,
    function_class: str = "linear",
    feature_size: int = 5,
    noise_std: float = 0.1,
    num_active: int = 2,
    depth: int = 2,
    length_scale: float = 1.0,
    num_waves: int = 64,
    hidden_size: int = 16,
) -> Model:
    r"""Implement in-context regression where each sequence has its own
    function of a class, which a model has to infer from the pairs of
    features and targets that it has already read.

    The rows of the table are the axis ``'row'``. The features are
    standard Normal. The classes are:

    - ``'linear'``: standard Normal weights, divided by
      ``sqrt(feature_size)``.
    - ``'sparse'``: a linear function of ``num_active`` features.
    - ``'tree'``: an oblivious decision tree of ``depth`` levels with
      standard Normal thresholds and leaves.
    - ``'gp'``: a Gaussian process with an RBF kernel of
      ``length_scale``, approximated by ``num_waves`` random waves.
    - ``'network'``: a network with ``hidden_size`` ``tanh`` units and
      standard Normal weights.

    The batch has the keys ``'feature'``, of shape
    ``(num_examples, rows, feature_size)``, and ``'target'`` and
    ``'mean'``, the value of the function without noise, of shape
    ``(num_examples, rows)``.

    Difficulty: ``function_class``, ``feature_size`` and ``noise_std``.

    Args:
        function_class: The class of the functions.
        feature_size: The number of features, at least 1.
        noise_std: The standard deviation of the noise of the target,
            non-negative.
        num_active: The number of features of a sparse function, in
            ``[1, feature_size]``. Only used by ``'sparse'``.
        depth: The depth of a tree, at least 1. Only used by
            ``'tree'``.
        length_scale: The length scale of the kernel, greater than 0.
            Only used by ``'gp'``.
        num_waves: The number of waves, at least 1. Only used by
            ``'gp'``.
        hidden_size: The number of hidden units, at least 1. Only used
            by ``'network'``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import in_context_function
    >>> batch = in_context_function(function_class="tree").sample(2, sizes={"row": 6}, rng=1)
    >>> batch["feature"].shape, batch["target"].shape
    (torch.Size([2, 6, 5]), torch.Size([2, 6]))

    ```
    """
    if function_class not in FUNCTION_CLASSES:
        msg = f"`function_class` has to be one of {FUNCTION_CLASSES} (received {function_class!r})"
        raise ValueError(msg)
    for name, value in (
        ("feature_size", feature_size),
        ("num_active", num_active),
        ("depth", depth),
        ("num_waves", num_waves),
        ("hidden_size", hidden_size),
    ):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")
    validate_finite(length_scale, name="length_scale")
    validate_gt(length_scale, 0, name="length_scale")
    size = int(feature_size)
    if function_class == "sparse" and num_active > size:
        msg = f"`num_active` has to be at most {size} (received {num_active})"
        raise ValueError(msg)
    variables = _function_variables(
        function_class,
        size=size,
        num_active=int(num_active),
        depth=int(depth),
        length_scale=float(length_scale),
        num_waves=int(num_waves),
        hidden_size=int(hidden_size),
    )
    variables[ct.TARGET] = add_noise(Ref("mean"), float(noise_std))
    return Model(
        variables,
        outputs=[ct.FEATURE, ct.TARGET, "mean"],
        roles={"feature": "input", "target": "target", "mean": "latent"},
    )


def _function_variables(
    function_class: str,
    *,
    size: int,
    num_active: int,
    depth: int,
    length_scale: float,
    num_waves: int,
    hidden_size: int,
) -> dict:
    r"""Get the variables of the features and of the noiseless values of
    a function class.

    See ``in_context_function`` for the arguments.

    Returns:
        The variables, with the values under ``'mean'``.
    """
    variables = {ct.FEATURE: Normal(shape=(size,), axes="row")}
    if function_class == "linear":
        variables["weights"] = Normal(shape=(size,))
        variables["mean"] = Sum()(Ref(ct.FEATURE) * Ref("weights")) / math.sqrt(size)
    elif function_class == "sparse":
        variables["weights"] = Normal(shape=(size,))
        variables["scores"] = Uniform(shape=(size,))
        variables["mean"] = sparse_values(ct.FEATURE, "scores", "weights", num_active=num_active)
    elif function_class == "tree":
        variables["scores"] = Uniform(shape=(depth, size))
        variables["thresholds"] = Normal(shape=(depth,))
        variables["leaves"] = Normal(shape=(2**depth,))
        variables["mean"] = tree_values(ct.FEATURE, "scores", "thresholds", "leaves")
    elif function_class == "gp":
        variables["frequencies"] = Normal(std=1.0 / length_scale, shape=(num_waves, size))
        variables["phases"] = Uniform(0.0, 2.0 * math.pi, shape=(num_waves,))
        variables["weights"] = Normal(shape=(num_waves,))
        variables["mean"] = sum_of_waves(ct.FEATURE, "frequencies", "phases", "weights")
    else:
        variables["hidden"] = Normal(shape=(hidden_size, size))
        variables["bias"] = Normal(shape=(hidden_size,))
        variables["weights"] = Normal(shape=(hidden_size,))
        variables["mean"] = network_values(ct.FEATURE, "hidden", "bias", "weights")
    return variables

r"""Contain the scores of probabilistic predictions."""

from __future__ import annotations

__all__ = ["crps"]

import torch


def crps(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    r"""Compute the continuous ranked probability score of a prediction
    given by samples: ``E|X - y| - E|X - X'| / 2``, where ``X`` and
    ``X'`` are two independent draws of the prediction. Lower is better.

    The expectations are over the samples, all the pairs included, so it
    is the score of the empirical law of the samples.

    Args:
        samples: The draws of the prediction, of shape
            ``(num_samples, *shape)``.
        target: The observed values, of shape ``shape``.

    Returns:
        The score of each value, of shape ``shape``.

    Raises:
        ValueError: if there is no sample or the shapes do not match.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.scores import crps
    >>> crps(torch.tensor([[0.0], [2.0]]), torch.tensor([1.0]))
    tensor([0.5000])

    ```
    """
    if samples.ndim != target.ndim + 1 or samples.shape[1:] != target.shape or not len(samples):
        msg = (
            f"`samples` has to have the shape (num_samples, *{tuple(target.shape)}) with "
            f"num_samples >= 1 (received {tuple(samples.shape)})"
        )
        raise ValueError(msg)
    dtype = torch.promote_types(
        torch.promote_types(samples.dtype, target.dtype), torch.get_default_dtype()
    )
    samples, target = samples.to(dtype), target.to(dtype)
    num_samples = len(samples)
    # the sum of |x_i - x_j| over the pairs, from the sorted values
    ranks = torch.arange(1, num_samples + 1, dtype=dtype, device=samples.device)
    weights = (2 * ranks - num_samples - 1).reshape(num_samples, *[1] * target.ndim)
    spread = (weights * samples.sort(dim=0).values).sum(dim=0) / num_samples**2
    return (samples - target).abs().mean(dim=0) - spread

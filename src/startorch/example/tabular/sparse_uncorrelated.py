r"""Contain an example generator to generate regression data using the
sparse uncorrelated features."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["SparseUncorrelated"]


import torch

from startorch.example.tabular.base import NoisyRegression

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class SparseUncorrelated(NoisyRegression):
    r"""Implement the sparse uncorrelated regression dataset.

    Args:
        feature_size: The number of features, at least 4.
        noise_std: The standard deviation of the noise of the targets.

    Raises:
        TypeError: if ``feature_size`` is not an integer or ``noise_std`` is
            not a number.
        ValueError: if ``noise_std`` is negative or not finite, or
            ``feature_size`` is lower than 4.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import SparseUncorrelated
    >>> generator = SparseUncorrelated(feature_size=5)
    >>> generator
    SparseUncorrelated(feature_size=5, noise_std=0.0)
    >>> generator.generate((10,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__(feature_size=feature_size, noise_std=noise_std, min_feature_size=4)

    def _make_data(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.randn(
            num_examples, self._feature_size, generator=stream.torch(device), device=device
        )
        targets = features[:, 0] + 2 * features[:, 1] - 2 * features[:, 2] - 1.5 * features[:, 3]
        return features, targets

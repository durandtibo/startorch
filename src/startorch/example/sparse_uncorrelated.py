r"""Contain an example generator to generate regression data using the
sparse uncorrelated features."""

from __future__ import annotations

from coola.validation import validate_finite, validate_ge, validate_int

from startorch.utils.seed import get_generator_device

__all__ = ["SparseUncorrelated"]


import torch

from startorch import constants as ct
from startorch.example.base import FlatExampleGenerator


class SparseUncorrelated(FlatExampleGenerator):
    r"""Implement the sparse uncorrelated regression dataset.

    Args:
        feature_size: The number of features, at least 4.
        noise_std: The standard deviation of the noise of the targets.

    Raises:
        ValueError: if ``noise_std`` is negative or ``feature_size``
            is lower than 4.

    Example usage:

    ```pycon

    >>> from startorch.example import SparseUncorrelated
    >>> generator = SparseUncorrelated(feature_size=5)
    >>> generator
    SparseUncorrelated(
      (feature_size): 5
      (noise_std): 0.0
    )
    >>> generator.generate((10,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, feature_size: int = 4, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 4, name="feature_size")
        self._feature_size = int(feature_size)
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

    def _generate(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_generator_device(rng)
        features = torch.randn(num_examples, self._feature_size, generator=rng, device=device)
        targets = features[:, 0] + 2 * features[:, 1] - 2 * features[:, 2] - 1.5 * features[:, 3]
        if self._noise_std > 0.0:
            targets += self._noise_std * torch.randn(num_examples, generator=rng, device=device)
        return {ct.TARGET: targets, ct.FEATURE: features}

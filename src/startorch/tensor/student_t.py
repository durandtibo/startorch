r"""Contain the tensor generator of the Student's t distribution."""

from __future__ import annotations

__all__ = ["StudentT"]

from typing import TYPE_CHECKING

from startorch.random import student_t
from startorch.tensor.base import TensorGenerator, resolve_parameter, sample_float

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class StudentT(TensorGenerator):
    r"""Implement a tensor generator that samples values from a
    Student's t distribution.

    Its tails are heavier than those of a Normal distribution when
    ``df`` is small. Each parameter is a number, a tensor generator or
    the configuration of a tensor generator.

    Args:
        df: The degrees of freedom, greater than 0.
        loc: The location.
        scale: The scale, greater than 0.

    Raises:
        TypeError: if a parameter does not give a tensor generator.
        ValueError: if a constant parameter is not finite, or if ``df``
            or ``scale`` is not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.tensor import StudentT
    >>> generator = StudentT(df=3.0)
    >>> generator
    StudentT(df=3.0, loc=0.0, scale=1.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        df: TensorGenerator | dict | float = 1.0,
        loc: TensorGenerator | dict | float = 0.0,
        scale: TensorGenerator | dict | float = 1.0,
    ) -> None:
        super().__init__()
        self._df = resolve_parameter(df, "df", positive=True)
        self._loc = resolve_parameter(loc, "loc")
        self._scale = resolve_parameter(scale, "scale", positive=True)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        df = sample_float(self._df, size, rng)
        loc = sample_float(self._loc, size, rng)
        scale = sample_float(self._scale, size, rng)
        return student_t(df, loc, scale, rng=rng)

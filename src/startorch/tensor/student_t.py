r"""Contain the tensor generator of the Student's t distribution."""

from __future__ import annotations

__all__ = ["StudentT"]

from typing import TYPE_CHECKING

from startorch.core.domain import resolve
from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.random import kernels
from startorch.random.domains import DOMAINS
from startorch.tensor.base import sample_checked_parameters

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class StudentT(Generator):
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

    spec = Field("float", ())

    def __init__(
        self,
        df: Generator | dict | float = 1.0,
        loc: Generator | dict | float = 0.0,
        scale: Generator | dict | float = 1.0,
    ) -> None:
        super().__init__()
        self._df = resolve(df, "df", DOMAINS["student_t"]["df"])
        self._loc = resolve(loc, "loc", DOMAINS["student_t"]["loc"])
        self._scale = resolve(scale, "scale", DOMAINS["student_t"]["scale"])

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        (df, loc, scale), values = sample_checked_parameters(
            size,
            stream,
            device,
            "student_t",
            {"df": self._df, "loc": self._loc, "scale": self._scale},
        )
        return kernels.student_t(size, df, loc, scale, rng=values.torch(device))

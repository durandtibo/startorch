r"""Contain the type aliases shared by the packages."""

from __future__ import annotations

__all__ = ["Data", "Size"]

import torch

Size = tuple[int, ...] | list[int]
r"""The shape of a tensor, or the leading dimensions of a batch."""

Data = torch.Tensor | dict[str, torch.Tensor]
r"""The data of a generator: a tensor or a batch."""

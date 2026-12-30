r"""Contain the type aliases shared by the packages."""

from __future__ import annotations

__all__ = ["Size"]

Size = tuple[int, ...] | list[int]
r"""The shape of a tensor, or the leading dimensions of a batch."""

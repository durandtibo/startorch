r"""Contain the datasets of events."""

from __future__ import annotations

__all__ = [
    "competing_risks",
    "marked_hawkes",
]

from startorch.datasets.events.competing import competing_risks
from startorch.datasets.events.hawkes import marked_hawkes

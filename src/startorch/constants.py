r"""Contain the important constant values used in the library."""

from __future__ import annotations

__all__ = [
    "EVENT",
    "FEATURE",
    "GROUP",
    "INPUT",
    "ITEM",
    "STATE",
    "TARGET",
    "TIME",
    "TIME_MASK",
    "USER",
    "VALUE",
]

EVENT = "event"
r"""The name of the axis of the events."""

FEATURE = "feature"
r"""The name of the features in a batch."""

GROUP = "group"
r"""The name of the group of each example in a batch."""

INPUT = "input"
r"""The name of the inputs in a batch."""

ITEM = "item"
r"""The name of the items in a batch."""

STATE = "state"
r"""The name of the states in a batch."""

TARGET = "target"
r"""The name of the targets in a batch."""

TIME = "time"
r"""The name of the time axis."""

TIME_MASK = "time_mask"
r"""The name of the mask of the time axis in a batch."""

USER = "user"
r"""The name of the users in a batch."""

VALUE = "value"
r"""The name of the values of a series in a batch."""

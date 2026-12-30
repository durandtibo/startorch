r"""Contain some testing utility features like pytest fixtures."""

from __future__ import annotations

__all__ = ["matplotlib_available"]

import pytest
from coola.utils.imports import module_available

matplotlib_available = pytest.mark.skipif(
    not module_available("matplotlib"), reason="Requires matplotlib"
)

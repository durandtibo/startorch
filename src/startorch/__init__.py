r"""Root package that contains sub-packages to generate different types
of data."""

from __future__ import annotations

__all__ = ["Model", "__version__"]

from importlib.metadata import PackageNotFoundError, version

from startorch.core.model import Model

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # the package is used from a source tree that is not installed
    __version__ = "0.0.0"

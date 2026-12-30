r"""Root package that contains sub-packages to generated different types
of data."""

from __future__ import annotations

__all__ = ["__version__"]

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version(__name__)
except PackageNotFoundError:  # pragma: no cover
    # the package is used from a source tree that is not installed
    __version__ = "0.0.0"

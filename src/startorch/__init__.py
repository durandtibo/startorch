r"""Root package that contains sub-packages to generate different types
of data."""

from __future__ import annotations

__all__ = ["Model", "__version__", "datasets", "ref", "shared"]

from importlib.metadata import PackageNotFoundError, version

from startorch import datasets
from startorch.core.expr import ref, shared
from startorch.core.model import Model
from startorch.queries import ModelQueries

# ``core`` is below ``queries``, so the queries of the models are given here
Model.queries = ModelQueries()

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    # the package is used from a source tree that is not installed
    __version__ = "0.0.0"

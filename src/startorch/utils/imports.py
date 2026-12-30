r"""Implement some utility functions to manage optional dependencies."""

from __future__ import annotations

__all__ = [
    "check_matplotlib",
    "check_plotly",
    "is_matplotlib_available",
    "is_plotly_available",
]

from coola.utils.imports import (
    availability_cache,
    module_available,
    raise_package_missing_error,
)

######################
#     matplotlib     #
######################


def check_matplotlib() -> None:
    r"""Check if the ``matplotlib`` package is installed.

    Raises:
        MissingPackageError: if the ``matplotlib`` package is not
            installed.

    Example usage:

    ```pycon

    >>> from startorch.utils.imports import check_matplotlib
    >>> check_matplotlib()

    ```
    """
    if not is_matplotlib_available():
        raise_package_missing_error("matplotlib")


@availability_cache
def is_matplotlib_available() -> bool:
    r"""Indicate if the ``matplotlib`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``matplotlib`` is available otherwise ``False``.

    Example usage:

    ```pycon

    >>> from startorch.utils.imports import is_matplotlib_available
    >>> is_matplotlib_available()  # doctest: +SKIP

    ```
    """
    return module_available("matplotlib")


##################
#     plotly     #
##################


def check_plotly() -> None:
    r"""Check if the ``plotly`` package is installed.

    Raises:
        MissingPackageError: if the ``plotly`` package is not
            installed.

    Example usage:

    ```pycon

    >>> from startorch.utils.imports import check_plotly
    >>> check_plotly()

    ```
    """
    if not is_plotly_available():
        raise_package_missing_error("plotly")


@availability_cache
def is_plotly_available() -> bool:
    r"""Indicate if the ``plotly`` package is installed and can be
    imported.

    Returns:
        ``True`` if ``plotly`` is available otherwise ``False``.

    Example usage:

    ```pycon

    >>> from startorch.utils.imports import is_plotly_available
    >>> is_plotly_available()  # doctest: +SKIP

    ```
    """
    return module_available("plotly")

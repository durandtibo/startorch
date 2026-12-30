from unittest.mock import patch

import pytest
from coola.utils.imports import MissingPackageError

from startorch.utils.imports import (
    check_matplotlib,
    check_objectory,
    check_plotly,
    is_matplotlib_available,
    is_objectory_available,
    is_plotly_available,
)

################################
#     Tests for matplotlib     #
################################


def test_check_matplotlib_with_package() -> None:
    with patch("startorch.utils.imports.is_matplotlib_available", lambda: True):
        check_matplotlib()


def test_check_matplotlib_without_package() -> None:
    with (
        patch("startorch.utils.imports.is_matplotlib_available", lambda: False),
        pytest.raises(
            MissingPackageError, match=r"'matplotlib' package is required but not installed."
        ),
    ):
        check_matplotlib()


def test_is_matplotlib_available() -> None:
    assert isinstance(is_matplotlib_available(), bool)


def test_is_matplotlib_available_installed() -> None:
    assert is_matplotlib_available()


###############################
#     Tests for objectory     #
###############################


def test_check_objectory_with_package() -> None:
    with patch("startorch.utils.imports.is_objectory_available", lambda: True):
        check_objectory()


def test_check_objectory_without_package() -> None:
    with (
        patch("startorch.utils.imports.is_objectory_available", lambda: False),
        pytest.raises(
            MissingPackageError, match=r"'objectory' package is required but not installed."
        ),
    ):
        check_objectory()


def test_is_objectory_available() -> None:
    assert isinstance(is_objectory_available(), bool)


def test_is_objectory_available_installed() -> None:
    assert is_objectory_available()


############################
#     Tests for plotly     #
############################


def test_check_plotly_with_package() -> None:
    with patch("startorch.utils.imports.is_plotly_available", lambda: True):
        check_plotly()


def test_check_plotly_without_package() -> None:
    with (
        patch("startorch.utils.imports.is_plotly_available", lambda: False),
        pytest.raises(
            MissingPackageError, match=r"'plotly' package is required but not installed."
        ),
    ):
        check_plotly()


def test_is_plotly_available() -> None:
    assert isinstance(is_plotly_available(), bool)


def test_is_plotly_available_installed() -> None:
    assert is_plotly_available()

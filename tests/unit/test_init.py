from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

import startorch

if TYPE_CHECKING:
    from collections.abc import Iterator

#################################
#     Tests for __version__     #
#################################


@pytest.fixture
def _restore_version() -> Iterator[None]:
    yield
    importlib.reload(startorch)


@pytest.mark.usefixtures("_restore_version")
def test_version_not_installed() -> None:
    with patch("importlib.metadata.version", side_effect=PackageNotFoundError("startorch")):
        importlib.reload(startorch)
    assert startorch.__version__ == "0.0.0"

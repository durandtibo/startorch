from __future__ import annotations

import tarfile
from typing import TYPE_CHECKING
from unittest.mock import patch

import pyarrow.ipc
import pyarrow.parquet
import pytest
import torch

from startorch.data.formats import (
    _count_examples,
    _make_column,
    _make_table,
    check_format,
    write_arrow,
    write_parquet,
    write_webdataset,
)

if TYPE_CHECKING:
    from pathlib import Path

##################################
#     Tests for check_format     #
##################################


@pytest.mark.parametrize("file_format", ["pt", "webdataset", "parquet", "arrow"])
def test_check_format(file_format: str) -> None:
    check_format(file_format)


def test_check_format_unknown() -> None:
    with pytest.raises(ValueError, match=r"`file_format` has to be one of"):
        check_format("csv")


def test_check_format_missing_package() -> None:
    with (
        patch(
            "startorch.data.formats.check_package",
            side_effect=RuntimeError("missing pyarrow"),
        ),
        pytest.raises(RuntimeError, match=r"missing pyarrow"),
    ):
        check_format("arrow")


######################################
#     Tests for write_webdataset     #
######################################


def test_write_webdataset_names(tmp_path: Path) -> None:
    write_webdataset(
        {"x": torch.arange(2), "s": torch.ones(3)}, tmp_path / "a.tar", start=3, shared={"s"}
    )
    with tarfile.open(tmp_path / "a.tar") as tar:
        names = tar.getnames()
    assert names == ["00000003.x.pth", "00000003.s.pth", "00000004.x.pth", "00000004.s.pth"]


def test_write_webdataset_value(tmp_path: Path) -> None:
    write_webdataset(
        {"x": torch.tensor([[1, 2], [3, 4]])}, tmp_path / "a.tar", start=0, shared=set()
    )
    with tarfile.open(tmp_path / "a.tar") as tar:
        value = torch.load(tar.extractfile("00000001.x.pth"), weights_only=True)
    assert value.tolist() == [3, 4]


###################################
#     Tests for write_parquet     #
###################################


def test_write_parquet(tmp_path: Path) -> None:
    write_parquet(
        {"x": torch.tensor([[1, 2], [3, 4]]), "s": torch.tensor(5)},
        tmp_path / "a.parquet",
        shared={"s"},
    )
    table = pyarrow.parquet.read_table(tmp_path / "a.parquet")
    assert table.to_pydict() == {"x": [[1, 2], [3, 4]], "s": [5, 5]}


#################################
#     Tests for write_arrow     #
#################################


def test_write_arrow(tmp_path: Path) -> None:
    write_arrow({"x": torch.tensor([True, False])}, tmp_path / "a.arrow", shared=set())
    table = pyarrow.ipc.open_file(tmp_path / "a.arrow").read_all()
    assert table.to_pydict() == {"x": [True, False]}


#####################################
#     Tests for _count_examples     #
#####################################


def test_count_examples() -> None:
    assert _count_examples({"s": torch.ones(3), "x": torch.ones(2)}, {"s"}) == 2


def test_count_examples_only_shared() -> None:
    with pytest.raises(ValueError, match=r"only shared values"):
        _count_examples({"s": torch.ones(3)}, {"s"})


#################################
#     Tests for _make_table     #
#################################


def test_make_table() -> None:
    table = _make_table({"x": torch.zeros(2), "s": torch.tensor([1, 2])}, {"s"})
    assert table.to_pydict() == {"x": [0.0, 0.0], "s": [[1, 2], [1, 2]]}


##################################
#     Tests for _make_column     #
##################################


def test_make_column_nested() -> None:
    column = _make_column(torch.arange(8).reshape(2, 2, 2))
    assert column.to_pylist() == [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]


def test_make_column_empty() -> None:
    assert _make_column(torch.zeros(0, 3)).to_pylist() == []


def test_make_column_empty_event() -> None:
    assert _make_column(torch.zeros(2, 0)).to_pylist() == [[], []]
